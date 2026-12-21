from datetime import datetime

import httpx
import pytest
from mcp import Client

from llmops.config import Settings
from llmops.mcp_server.diagnose import diagnose
from llmops.mcp_server.models import TraceRecord
from llmops.mcp_server.ollama_log import LogRead, parse_lines
from llmops.mcp_server.server import create_server
from llmops.store import Trace, TraceStore

T0 = datetime(2026, 12, 18, 12, 0, 0).astimezone().timestamp()


def at(sec: float) -> str:
    """T0 + sec 시각의 Ollama `time=` 로그 접두."""
    return "time=" + datetime.fromtimestamp(T0 + sec).astimezone().isoformat()


def failed(tid: str, sec: float, error_class: str = "connect_refused") -> Trace:
    return Trace(
        tid,
        created_at=T0 + sec,
        status="error",
        error_class=error_class,
        attempts=[{"provider": "ollama", "result": error_class, "ms": 1.0}],
    )


def ok(tid: str, sec: float, **kw) -> Trace:
    return Trace(tid, created_at=T0 + sec, status="ok", served_provider="ollama", **kw)


def records(*traces: Trace) -> list[TraceRecord]:
    rows = []
    for t in traces:
        row = t.to_row()
        row["attempts"] = t.attempts
        rows.append(TraceRecord.model_validate(row))
    return rows


# --- Ollama 로그 파싱 ---


def test_untimed_llama_server_lines_inherit_previous_timestamp():
    lines = parse_lines(
        [
            "srv  update: - cache state: 9 prompts, 99.0 MiB",  # 시각 줄 이전: 버림
            f'{at(0)} level=INFO source=llama_server.go:494 msg="starting llama-server"',
            "srv  update: - cache state: 2 prompts, 13.567 MiB (limits: 8192.000 MiB)",
            '[GIN] 2026/12/18 - 12:00:30 | 200 |  1.0s | 127.0.0.1 | POST "/api/chat"',
            "llama_kv_cache: MTL0 KV buffer size = 448.00 MiB",
            f"{at(40)} level=ERROR source=server.go:1 msg=boom",
        ]
    )
    assert [(x.kind, x.ts - T0) for x in lines] == [
        ("runner_start", 0),
        ("cache_state", 0),
        ("other", 30),
        ("other", 30),
        ("error", 40),
    ]
    assert lines[1].cache_mib == 13.567


# --- diagnose ---


def test_failures_further_apart_than_window_are_separate_incidents():
    traces = records(failed("a", 0), failed("b", 50), failed("c", 200))
    d = diagnose(traces, LogRead(), since=T0 - 10, until=T0 + 300, window=60)
    assert [i.failed for i in d.incidents] == [2, 1]
    assert d.incidents[0].error_classes == {"connect_refused": 2}
    assert d.incidents[0].attempts == {"ollama": {"connect_refused": 2}}


def test_rescued_requests_are_counted_apart_from_failures():
    rescued = ok(
        "r",
        5,
        fallback_from="ollama",
        attempts=[
            {"provider": "ollama", "result": "breaker_open", "ms": 0.0},
            {"provider": "gemini", "result": "ok", "ms": 900.0},
        ],
    )
    traces = records(failed("a", 0), rescued, failed("b", 10))
    [inc] = diagnose(traces, LogRead(), since=T0 - 10, until=T0 + 60, window=60).incidents
    assert inc.failed == 2 and inc.rescued_by_fallback == 1
    assert inc.breaker_open is not None and inc.breaker_open.count == 1
    assert inc.attempts["gemini"] == {"ok": 1}


def test_log_evidence_is_limited_to_incident_window():
    log = LogRead(
        lines=parse_lines(
            [
                f'{at(-500)} level=INFO msg="starting llama-server"',  # 창 밖
                "cache state: 1 prompts, 1.0 MiB",
                f'{at(-30)} level=INFO msg="starting llama-server"',
                "cache state: 5 prompts, 500.0 MiB",
                f"{at(5)} level=INFO msg=x",
                "cache state: 6 prompts, 700.0 MiB",
                f"{at(500)} level=WARN msg=later",  # 창 밖
            ]
        )
    )
    [inc] = diagnose(records(failed("a", 0)), log, T0 - 10, T0 + 10, window=60).incidents
    assert inc.log is not None
    assert len(inc.log.runner_starts) == 1
    assert inc.log.cache_state is not None
    assert (inc.log.cache_state.first_mib, inc.log.cache_state.max_mib) == (500.0, 700.0)
    assert inc.log.errors_and_warnings_total == 0


def test_baseline_uses_ok_requests_just_before_incident():
    traces = records(
        ok("old", -500, ttft_ms=1.0),
        ok("b1", -30, ttft_ms=100.0),
        ok("b2", -20, ttft_ms=300.0),
        failed("a", 0),
    )
    [inc] = diagnose(traces, LogRead(), T0 - 10, T0 + 10, window=60).incidents
    assert inc.baseline.ok_count == 2 and inc.baseline.p50_ttft_ms == 200.0


# --- MCP 도구 ---


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.db"
    store = TraceStore(path)
    yield store, path
    store.close()


def server_for(tmp_path, db_path, handler=None):
    settings = Settings(
        db_path=str(db_path),
        ollama_log_path=str(tmp_path / "missing.log"),
        ollama_url="http://ollama",
        router_url="http://router",
    )
    transport = httpx.MockTransport(handler or (lambda req: httpx.Response(503)))
    http = httpx.AsyncClient(transport=transport)
    return create_server(settings, http=http, clock=lambda: T0 + 60)


async def test_diagnose_returns_trace_evidence_without_log_file(tmp_path, db):
    store, path = db
    for t in (ok("o", -5), failed("a", 0), failed("b", 10, "read_timeout")):
        store.insert_trace(t)
    async with Client(server_for(tmp_path, path)) as c:
        r = await c.call_tool("diagnose", {"since_minutes": 5})
    assert not r.is_error
    out = r.structured_content
    assert out["failed"] == 2 and out["traces"] == 3
    assert "missing.log" in out["log_error"]
    [inc] = out["incidents"]
    assert inc["error_classes"] == {"connect_refused": 1, "read_timeout": 1}
    assert inc["log"] is None


async def test_tools_report_missing_db_as_tool_error(tmp_path):
    async with Client(server_for(tmp_path, tmp_path / "none.db")) as c:
        r = await c.call_tool("list_traces", {})
    assert r.is_error
    assert not (tmp_path / "none.db").exists()


async def test_llm_metrics_counts_unserved_failures_against_tried_provider(tmp_path, db):
    store, path = db
    cancelled = Trace("c", created_at=T0, status="client_cancelled", served_provider="ollama")
    for t in (
        ok("o", 0, total_ms=100.0, ttft_ms=50.0, output_tokens=10),
        failed("e", 1),
        cancelled,
    ):
        store.insert_trace(t)
    async with Client(server_for(tmp_path, path)) as c:
        r = await c.call_tool("llm_metrics", {"since_minutes": 5, "group_by": "provider"})
    [ollama] = r.structured_content["groups"]
    assert ollama["key"] == "ollama" and ollama["count"] == 3
    # 취소는 오류율에서 빠진다: ok 1, error 1
    assert ollama["client_cancelled"] == 1 and ollama["error_rate"] == 0.5
    assert ollama["output_tokens_per_s"] == 200.0


async def test_ollama_status_reports_unreachable_sources_as_fields(tmp_path, db):
    _, path = db

    def handler(req: httpx.Request) -> httpx.Response:
        match req.url.path:
            case "/api/version":
                return httpx.Response(200, json={"version": "x"})
            case "/api/ps":
                return httpx.Response(200, json={"models": [{"name": "m", "size": 1}]})
            case _:
                raise httpx.ConnectError("refused")

    async with Client(server_for(tmp_path, path, handler)) as c:
        r = await c.call_tool("ollama_status", {})
    out = r.structured_content
    assert not r.is_error
    assert out["version"] == "x" and out["loaded_models"][0]["name"] == "m"
    assert out["routes"] is None and "router" in out["errors"]
