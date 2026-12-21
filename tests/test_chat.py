import asyncio
import contextlib
import json

import httpx
import pytest

from llmops.config import Settings
from llmops.router.app import create_app
from llmops.router.providers import ChatRequest, MockProvider, OllamaProvider, ProviderError
from llmops.router.routing import Route, Router
from llmops.store import TraceStore

REQ = {
    "model": "qwen3-vl:4b-instruct",
    "messages": [
        {"role": "system", "content": "현장 사진을 묘사하라"},
        {"role": "user", "content": "이 사진", "images": ["/9j/4AAQ"]},
    ],
    "format": {"type": "object", "properties": {"desc": {"type": "string"}}},
    "options": {"num_ctx": 4096},
}


@pytest.fixture
def store():
    s = TraceStore(":memory:")
    yield s
    s.close()


def client_for(provider_or_router, store, ollama=None):
    router = provider_or_router
    if not isinstance(router, Router):
        router = Router([Route(provider_or_router)])
    app = create_app(Settings(), router=router, store=store, ollama=ollama)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://router")


def ndjson(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


async def test_stream_relay_records_trace(store):
    provider = MockProvider(tokens=["a", "b", "c"])
    async with client_for(provider, store) as c:
        r = await c.post("/api/chat", json=REQ, headers={"X-Request-ID": "t1"})
    assert r.status_code == 200
    trace_id = r.headers["x-trace-id"]
    lines = ndjson(r.text)
    assert [x["message"]["content"] for x in lines[:-1]] == ["a", "b", "c"]
    assert lines[-1]["done"] is True and lines[-1]["eval_count"] == 3

    t = store.get_trace(trace_id)
    assert t["request_id"] == "t1"
    assert t["status"] == "ok"
    assert t["service_id"] == "team10"
    assert t["served_provider"] == "mock"
    assert t["image_count"] == 1 and t["image_bytes"] == 6
    assert t["uses_json_schema"] == 1 and t["num_ctx"] == 4096
    assert len(t["prompt_hash"]) == 12
    assert t["output_tokens"] == 3 and t["prompt_tokens"] == 10
    assert t["ttft_ms"] is not None and t["total_ms"] >= t["ttft_ms"]
    [a] = t["attempts"]
    assert a["provider"] == "mock" and a["result"] == "ok"
    assert 0 <= a["ms"] <= t["total_ms"]
    assert t["fallback_from"] is None


async def test_non_stream_aggregates(store):
    async with client_for(MockProvider(tokens=["x", "y"]), store) as c:
        r = await c.post("/api/chat", json={**REQ, "stream": False})
    body = r.json()
    assert body["done"] is True and body["message"]["content"] == "xy"
    assert store.list_traces()[0]["status"] == "ok"


async def test_failure_before_first_byte_returns_502(store):
    async with client_for(MockProvider(mode="connect_refused"), store) as c:
        r = await c.post("/api/chat", json=REQ, headers={"X-Service-Id": "svc-a"})
    assert r.status_code == 502
    t = store.list_traces()[0]
    assert t["status"] == "error" and t["error_class"] == "connect_refused"
    assert t["service_id"] == "svc-a" and t["ttft_ms"] is None


async def test_failure_after_first_byte_ends_stream_with_error(store):
    provider = MockProvider(mode="disconnect_mid", tokens=["a", "b", "c", "d"])
    async with client_for(provider, store) as c:
        r = await c.post("/api/chat", json=REQ)
    assert r.status_code == 200  # 헤더는 이미 나갔다
    lines = ndjson(r.text)
    assert [x["message"]["content"] for x in lines[:-1]] == ["a", "b"]
    assert "error" in lines[-1]
    t = store.list_traces()[0]
    assert t["status"] == "error" and t["error_class"] == "server_disconnect"
    assert provider.closed_streams == 1


async def test_invalid_request(store):
    async with client_for(MockProvider(), store) as c:
        r = await c.post("/api/chat", json={"messages": []})
    assert r.status_code == 400


# --- OllamaProvider: httpx.MockTransport로 상류를 대체 ---


def ollama_with(handler) -> OllamaProvider:
    return OllamaProvider("http://ollama", transport=httpx.MockTransport(handler))


async def collect(provider, req=REQ):
    return [c async for c in provider.stream_chat(ChatRequest.model_validate(req))]


async def test_ollama_parses_ndjson_and_durations():
    lines = [
        {"model": "m", "message": {"role": "assistant", "content": "안녕"}, "done": False},
        {
            "model": "m",
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 50,
            "eval_count": 7,
            "prompt_eval_cached_count": 40,
            "load_duration": 2_000_000,
            "eval_duration": 30_000_000,
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        assert sent["stream"] is True and sent["format"]["type"] == "object"
        return httpx.Response(200, text="\n".join(json.dumps(x) for x in lines) + "\n")

    chunks = await collect(ollama_with(handler))
    assert chunks[0].content == "안녕"
    assert chunks[-1].done and chunks[-1].output_tokens == 7
    assert chunks[-1].cached_prompt_tokens == 40
    assert chunks[-1].load_ms == 2.0 and chunks[-1].eval_ms == 30.0


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (httpx.ConnectError("refused"), "connect_refused"),
        (httpx.ConnectTimeout("syn timeout"), "connect_timeout"),
        (httpx.ReadTimeout("slow"), "read_timeout"),
        (httpx.RemoteProtocolError("peer closed"), "server_disconnect"),
    ],
)
async def test_ollama_classifies_transport_errors(exc, expected):
    def handler(request):
        raise exc

    with pytest.raises(ProviderError) as ei:
        await collect(ollama_with(handler))
    assert ei.value.error_class == expected


@pytest.mark.parametrize(
    ("status", "expected"),
    [(500, "http_5xx"), (429, "http_429"), (404, "client_error")],
)
async def test_ollama_classifies_http_status(status, expected):
    with pytest.raises(ProviderError) as ei:
        await collect(ollama_with(lambda r: httpx.Response(status, text="boom")))
    assert ei.value.error_class == expected


async def test_ollama_error_field_in_stream():
    body = json.dumps({"error": "model runner has unexpectedly stopped"}) + "\n"
    with pytest.raises(ProviderError) as ei:
        await collect(ollama_with(lambda r: httpx.Response(200, text=body)))
    assert ei.value.error_class == "provider_error"


@pytest.mark.parametrize("path", ["/api/tags", "/api/version", "/api/ps"])
async def test_passthrough_and_503(store, path):
    seen = []

    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(200, json={"ok": True})

    async with client_for(MockProvider(), store, ollama=ollama_with(handler)) as c:
        assert (await c.get(path)).json() == {"ok": True}
    assert seen == [path]

    def down(request):
        raise httpx.ConnectError("refused")

    async with client_for(MockProvider(), store, ollama=ollama_with(down)) as c:
        assert (await c.get(path)).status_code == 503


async def test_passthrough_without_ollama_is_404(store):
    async with client_for(MockProvider(), store) as c:
        assert (await c.get("/api/tags")).status_code == 404


# --- 회귀 테스트 (PR #4 리뷰) ---


@pytest.mark.parametrize(
    ("stream", "cancel_after"),
    [
        (True, 0.05),  # 첫 조각 전 (모델 로드·prefill 구간)
        (True, 0.25),  # 스트림 도중
        (False, 0.25),  # 비스트리밍 수집 도중
    ],
)
async def test_client_cancel_records_trace_and_closes_upstream(store, stream, cancel_after):
    provider = MockProvider(tokens=["a", "b", "c", "d"], delay=0.1)
    async with client_for(provider, store) as c:
        task = asyncio.create_task(c.post("/api/chat", json={**REQ, "stream": stream}))
        await asyncio.sleep(cancel_after)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    [t] = store.list_traces()
    assert t["status"] == "client_cancelled"
    assert provider.closed_streams == 1


async def test_non_stream_failure_mid_stream_returns_502(store):
    provider = MockProvider(mode="disconnect_mid", tokens=["a", "b", "c", "d"])
    async with client_for(provider, store) as c:
        r = await c.post("/api/chat", json={**REQ, "stream": False})
    assert r.status_code == 502
    [t] = store.list_traces()
    assert t["status"] == "error" and t["error_class"] == "server_disconnect"
    assert provider.closed_streams == 1


async def test_reused_request_id_does_not_overwrite_trace(store):
    async with client_for(MockProvider(), store) as c:
        for _ in range(2):
            await c.post("/api/chat", json=REQ, headers={"X-Request-ID": "same"})
        await c.post("/api/chat", json=REQ, headers={"X-Request-ID": "x" * 129})
    traces = store.list_traces()
    assert len({t["trace_id"] for t in traces}) == 3
    assert sorted(t["request_id"] or "" for t in traces) == ["", "same", "same"]


@pytest.mark.parametrize(
    "bad_line",
    [
        {"message": [], "done": False},
        {"message": {"content": "x"}, "done": True, "eval_count": "many"},
        {"error": {"nested": True}},
    ],
)
async def test_ollama_rejects_malformed_line(bad_line):
    body = json.dumps(bad_line) + "\n"
    with pytest.raises(ProviderError) as ei:
        await collect(ollama_with(lambda r: httpx.Response(200, text=body)))
    assert ei.value.error_class == "provider_error"


async def test_malformed_line_mid_stream_is_error_trace(store):
    lines = [
        {"message": {"content": "a"}, "done": False},
        {"message": {"content": "b"}, "done": True, "eval_count": "many"},
    ]
    body = "\n".join(json.dumps(x) for x in lines) + "\n"
    provider = ollama_with(lambda r: httpx.Response(200, text=body))
    async with client_for(provider, store) as c:
        r = await c.post("/api/chat", json=REQ)
    assert "error" in ndjson(r.text)[-1]
    [t] = store.list_traces()
    assert t["status"] == "error" and t["error_class"] == "provider_error"


async def test_model_digest_never_blocks_and_caches_misses():
    tag_calls = 0
    release = asyncio.Event()

    async def handler(request):
        nonlocal tag_calls
        tag_calls += 1
        await release.wait()
        return httpx.Response(200, json={"models": [{"name": "m:1", "digest": "abc"}]})

    provider = ollama_with(handler)
    assert provider.model_digest("m:1") is None  # 조회 중에도 바로 돌아온다
    release.set()
    await provider._refresh
    assert provider.model_digest("m:1") == "abc"
    assert provider.model_digest("missing") is None
    await asyncio.sleep(0)
    assert tag_calls == 1  # TTL 안에서는 없는 모델도 다시 묻지 않는다
    await provider.aclose()


async def test_model_digest_treats_untagged_name_as_latest():
    def handler(request):
        return httpx.Response(200, json={"models": [{"name": "m:latest", "digest": "abc"}]})

    provider = ollama_with(handler)
    await provider.refresh_digests()
    assert provider.model_digest("m") == provider.model_digest("m:latest") == "abc"
    await provider.aclose()


def test_list_traces_filters_combine(store):
    from llmops.store import Trace

    rows = [
        Trace("a", created_at=100, status="ok", served_provider="ollama", service_id="s1"),
        Trace("b", created_at=200, status="error", served_provider="ollama", service_id="s1"),
        Trace("c", created_at=300, status="ok", served_provider="gemini", service_id="s2"),
    ]
    for t in rows:
        store.insert_trace(t)

    def ids(**kw):
        return [t["trace_id"] for t in store.list_traces(**kw)]

    assert ids(since=150) == ["c", "b"]
    assert ids(since=100, until=300) == ["b", "a"]
    assert ids(status="ok", provider="ollama") == ["a"]
    assert ids(service_id="s2") == ["c"]
    assert ids(limit=None) == ["c", "b", "a"]


def test_readonly_store_reads_router_writes_and_refuses_writes(tmp_path):
    import sqlite3

    from llmops.store import Trace

    path = tmp_path / "t.db"
    writer = TraceStore(path)
    writer.insert_trace(Trace("x", status="ok"))
    reader = TraceStore(path, readonly=True)
    assert reader.get_trace("x")["status"] == "ok"
    with pytest.raises(sqlite3.OperationalError):
        reader.insert_trace(Trace("y"))
    reader.close()
    writer.close()


def test_readonly_store_does_not_create_missing_db(tmp_path):
    import sqlite3

    path = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        TraceStore(path, readonly=True)
    assert not path.exists()
