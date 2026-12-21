"""라우터 부하·장애 주입 측정.

load: 동시성마다 요청 n건을 닫힌 루프(동시에 c건 진행)로 보내 TTFT·전체 시간·출력 토큰/초·llama-server
최대 RSS를 잰다. 라우터 대기 시간과 응답한 provider는 trace DB에서 X-Request-Id로 찾는다. --db 없이
Ollama에 직접 붙이면 라우터 오버헤드 비교용 기준선이 된다.

failover: 부하 중 kill_after초에 지정한 ollama serve 프로세스와 그 자식(llama-server)을 SIGKILL로 죽인다.
커널 OOM killer와 같은 신호다. 결과는 trace의 시도 순서(attempts)로 분석한다.

요청 본문은 Ollama /api/chat JSON 파일들이고 순서대로 돌려 쓴다. 같은 본문을 반복하면 Ollama 프롬프트
캐시가 적중해 실제보다 빨라지기 때문이다.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import signal
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
import psutil


@dataclass
class Result:
    request_id: str
    started: float  # epoch 초
    ok: bool
    ttft_ms: float | None
    total_ms: float
    output_tokens: int | None
    error: str | None


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


async def send(client: httpx.AsyncClient, url: str, payload: dict, service_id: str) -> Result:
    request_id = uuid.uuid4().hex
    started = time.time()
    t0 = time.perf_counter()
    ttft = None
    tokens = None
    error = None
    try:
        async with client.stream(
            "POST",
            f"{url}/api/chat",
            json=payload | {"stream": True},
            headers={"X-Request-Id": request_id, "X-Service-Id": service_id},
        ) as resp:
            if resp.status_code != 200:
                error = f"http_{resp.status_code}"
            else:
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        error = str(chunk["error"])[:200]
                        break
                    msg = chunk.get("message") or {}
                    if ttft is None and (msg.get("content") or msg.get("thinking")):
                        ttft = (time.perf_counter() - t0) * 1000
                    if chunk.get("done"):
                        tokens = chunk.get("eval_count")
    except httpx.HTTPError as e:
        error = type(e).__name__
    total = (time.perf_counter() - t0) * 1000
    return Result(request_id, started, error is None, ttft, total, tokens, error)


async def run(
    url: str, payloads: list[dict], n: int, concurrency: int, service_id: str
) -> list[Result]:
    results: list[Result] = []
    counter = iter(range(n))
    async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=5)) as client:

        async def worker() -> None:
            for i in counter:
                results.append(await send(client, url, payloads[i % len(payloads)], service_id))

        await asyncio.gather(*(worker() for _ in range(concurrency)))
    return results


async def sample_rss(peak: dict[str, float], stop: asyncio.Event) -> None:
    while not stop.is_set():
        total = 0.0
        for p in psutil.process_iter(["name", "memory_info"]):
            if p.info["name"] == "llama-server" and p.info["memory_info"]:
                total += p.info["memory_info"].rss / 2**20
        peak["mb"] = max(peak["mb"], total)
        try:
            await asyncio.wait_for(stop.wait(), 0.5)
        except TimeoutError:
            pass


def traces(db: str, request_ids: list[str]) -> dict[str, dict]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    marks = ",".join("?" * len(request_ids))
    rows = con.execute(
        f"SELECT request_id, served_provider, fallback_from, status, error_class, queue_ms, "
        f"ttft_ms, total_ms, attempts_json FROM traces WHERE request_id IN ({marks})",
        request_ids,
    ).fetchall()
    con.close()
    return {
        r["request_id"]: dict(r) | {"attempts": json.loads(r["attempts_json"] or "[]")}
        for r in rows
    }


def summarize(results: list[Result], by_id: dict[str, dict]) -> dict:
    ok = [r for r in results if r.ok]
    ttft = [r.ttft_ms for r in ok if r.ttft_ms is not None]
    total = [r.total_ms for r in ok]
    rates = [
        r.output_tokens / ((r.total_ms - r.ttft_ms) / 1000)
        for r in ok
        if r.output_tokens and r.ttft_ms is not None and r.total_ms > r.ttft_ms
    ]
    queue = [t["queue_ms"] for t in by_id.values() if t["queue_ms"] is not None]
    providers: dict[str, int] = {}
    for t in by_id.values():
        key = t["served_provider"] or "none"
        providers[key] = providers.get(key, 0) + 1
    return {
        "n": len(results),
        "ok": len(ok),
        "ttft_p50_ms": pct(ttft, 50),
        "ttft_p95_ms": pct(ttft, 95),
        "total_p50_ms": pct(total, 50),
        "total_p95_ms": pct(total, 95),
        "output_tok_per_s_p50": pct(rates, 50),
        "queue_p50_ms": pct(queue, 50),
        "queue_p95_ms": pct(queue, 95),
        "served_by": providers,
        "errors": sorted({r.error for r in results if r.error}),
    }


async def load(args: argparse.Namespace, payloads: list[dict]) -> dict:
    await run(args.url, payloads[-1:], 1, 1, "bench-warmup")
    out = {}
    for c in args.concurrency:
        peak = {"mb": 0.0}
        stop = asyncio.Event()
        sampler = asyncio.create_task(sample_rss(peak, stop))
        results = await run(args.url, payloads, args.n, c, args.service_id)
        stop.set()
        await sampler
        by_id = traces(args.db, [r.request_id for r in results]) if args.db else {}
        out[str(c)] = summarize(results, by_id) | {"llama_server_peak_rss_mb": peak["mb"]}
        out[str(c)]["raw"] = [asdict(r) for r in results]
        print(f"c={c}", json.dumps({k: v for k, v in out[str(c)].items() if k != "raw"}))
    return out


def kill_tree(pid: int) -> float:
    proc = psutil.Process(pid)
    procs = [*proc.children(recursive=True), proc]
    killed_at = time.time()
    for p in procs:
        try:
            p.send_signal(signal.SIGKILL)
        except psutil.NoSuchProcess:
            pass
    return killed_at


async def failover(args: argparse.Namespace, payloads: list[dict]) -> dict:
    await run(args.url, payloads[-1:], 1, 1, "bench-warmup")

    async def killer() -> float:
        await asyncio.sleep(args.kill_after)
        return kill_tree(args.kill_pid)

    start = time.time()
    kill_task = asyncio.create_task(killer())
    results = await run(args.url, payloads, args.n, args.concurrency[0], args.service_id)
    killed_at = await kill_task
    by_id = traces(args.db, [r.request_id for r in results])

    rows = []
    for r in sorted(results, key=lambda r: r.started):
        t = by_id.get(r.request_id, {})
        attempts = t.get("attempts", [])
        rows.append(
            {
                "start_s": round(r.started - killed_at, 2),  # 음수면 kill 전에 시작
                "client_ok": r.ok,
                "client_error": r.error,
                "served_provider": t.get("served_provider"),
                "error_class": t.get("error_class"),
                "attempts": [f"{a['provider']}:{a['result']}:{a['ms']}" for a in attempts],
                "ttft_ms": r.ttft_ms,
                "total_ms": round(r.total_ms, 1),
            }
        )

    after = [
        (r, by_id.get(r.request_id, {}))
        for r in results
        if r.started + r.total_ms / 1000 > killed_at
    ]
    fell_back = [
        (r, t) for r, t in after if t.get("fallback_from") == "ollama" and r.ttft_ms is not None
    ]
    detect = [t["attempts"][0]["ms"] for _, t in fell_back]
    switch = [r.ttft_ms - t["attempts"][0]["ms"] for r, t in fell_back]
    # 브레이커가 열리기 전까지 실제로 Ollama에 시도해 실패한 요청 수
    tried_before_open = 0
    breaker_open_at = None
    for r, t in sorted(after, key=lambda x: x[0].started):
        first = t.get("attempts", [{}])[0]
        if first.get("result") == "breaker_open":
            breaker_open_at = r.started - killed_at
            break
        if first.get("provider") == "ollama" and first.get("result") != "ok":
            tried_before_open += 1

    summary = {
        "kill_after_s": round(killed_at - start, 2),
        "requests_total": len(results),
        "affected_by_kill": len(after),
        "affected_ok": sum(r.ok for r, _ in after),
        "in_flight_at_kill": sum(r.started < killed_at for r, _ in after),
        "fallback_count": len(fell_back),
        "detect_p50_ms": pct(detect, 50),
        "detect_p95_ms": pct(detect, 95),
        "switch_p50_ms": pct(switch, 50),
        "switch_p95_ms": pct(switch, 95),
        "ollama_failures_before_breaker_open": tried_before_open,
        "breaker_open_after_kill_s": breaker_open_at,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return {"summary": summary, "requests": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["load", "failover"])
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument(
        "--payloads", required=True, help="Ollama /api/chat 요청 JSON 파일이 있는 디렉터리"
    )
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--db", help="라우터 trace DB. 없으면 trace를 읽지 않는다 (직접 연결 기준선)")
    ap.add_argument("--service-id", default="bench")
    ap.add_argument("--kill-pid", type=int, help="failover: 죽일 ollama serve PID")
    ap.add_argument("--kill-after", type=float, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "failover" and (args.kill_pid is None or args.db is None):
        ap.error("failover에는 --kill-pid와 --db가 필요하다")

    payloads = [json.loads(p.read_text()) for p in sorted(Path(args.payloads).glob("*.json"))]
    fn = load if args.mode == "load" else failover
    result = asyncio.run(fn(args, payloads))
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
