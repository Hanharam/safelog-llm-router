import asyncio
import contextlib
import json

import httpx
import pytest

from llmops.config import Settings
from llmops.router.app import create_app
from llmops.router.breaker import CircuitBreaker
from llmops.router.providers import MockProvider
from llmops.router.routing import Route, Router
from llmops.store import TraceStore

REQ = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def store():
    s = TraceStore(":memory:")
    yield s
    s.close()


def client_for(routes, store):
    app = create_app(Settings(), router=Router(routes), store=store)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://router")


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


# --- 폴백 ---


async def test_failure_before_first_byte_falls_back(store):
    local = MockProvider("local", mode="connect_refused")
    remote = MockProvider("remote", tokens=["a", "b"])
    async with client_for([Route(local), Route(remote)], store) as c:
        r = await c.post("/api/chat", json=REQ)
    assert r.status_code == 200
    assert r.headers["x-router-provider"] == "remote"
    [t] = store.list_traces()
    assert t["status"] == "ok"
    assert t["served_provider"] == "remote" and t["fallback_from"] == "local"
    assert [(a["provider"], a["result"]) for a in t["attempts"]] == [
        ("local", "connect_refused"),
        ("remote", "ok"),
    ]


async def test_client_error_does_not_fall_back(store):
    local = MockProvider("local", mode="client_error")
    remote = MockProvider("remote")
    async with client_for([Route(local), Route(remote)], store) as c:
        r = await c.post("/api/chat", json=REQ)
    assert r.status_code == 404
    assert remote.calls == 0
    [t] = store.list_traces()
    assert t["error_class"] == "client_error"


async def test_failure_after_first_byte_does_not_fall_back(store):
    local = MockProvider("local", mode="disconnect_mid", tokens=["a", "b", "c", "d"])
    remote = MockProvider("remote")
    async with client_for([Route(local), Route(remote)], store) as c:
        r = await c.post("/api/chat", json=REQ)
    assert "error" in r.text.splitlines()[-1]
    assert remote.calls == 0
    [t] = store.list_traces()
    assert t["error_class"] == "server_disconnect" and t["fallback_from"] is None


async def test_all_routes_fail_returns_last_error(store):
    routes = [
        Route(MockProvider("a", mode="connect_refused")),
        Route(MockProvider("b", "http_5xx")),
    ]
    async with client_for(routes, store) as c:
        r = await c.post("/api/chat", json=REQ)
    assert r.status_code == 502
    [t] = store.list_traces()
    assert t["status"] == "error" and t["error_class"] == "http_5xx"
    assert [a["provider"] for a in t["attempts"]] == ["a", "b"]


# --- 서킷 브레이커 ---


def test_breaker_opens_after_consecutive_failures_and_probes_once():
    clock = FakeClock()
    b = CircuitBreaker(failures=3, cooldown=30, clock=clock)
    for _ in range(2):
        b.record_failure()
    b.record_success()  # 연속이 끊기면 처음부터 센다
    for _ in range(3):
        assert b.allow()
        b.record_failure()
    assert b.state == "open" and not b.allow()

    clock.now = 30
    assert b.state == "half_open"
    assert b.allow()
    assert not b.allow()  # 시험 요청은 하나만
    b.record_success()
    assert b.state == "closed" and b.allow()


def test_breaker_probe_failure_reopens_and_restarts_cooldown():
    clock = FakeClock()
    b = CircuitBreaker(failures=1, cooldown=30, clock=clock)
    b.record_failure()
    clock.now = 30
    assert b.allow()
    b.record_failure()
    assert b.state == "open"
    clock.now = 59
    assert not b.allow()
    clock.now = 60
    assert b.allow()


def test_breaker_abandoned_probe_lets_next_request_probe():
    clock = FakeClock()
    b = CircuitBreaker(failures=1, cooldown=30, clock=clock)
    b.record_failure()
    clock.now = 30
    assert b.allow()
    b.abandon()
    assert b.allow()


async def test_open_breaker_skips_provider_without_calling_it(store):
    local = MockProvider("local", mode="connect_refused")
    remote = MockProvider("remote")
    routes = [Route(local, CircuitBreaker(failures=2)), Route(remote)]
    async with client_for(routes, store) as c:
        for _ in range(3):
            assert (await c.post("/api/chat", json=REQ)).status_code == 200
    assert local.calls == 2
    last = store.list_traces()[0]
    assert last["attempts"][0]["result"] == "breaker_open"
    assert last["fallback_from"] == "local"


async def test_open_breaker_without_fallback_is_503(store):
    local = MockProvider("local", mode="connect_refused")
    async with client_for([Route(local, CircuitBreaker(failures=1))], store) as c:
        assert (await c.post("/api/chat", json=REQ)).status_code == 502
        assert (await c.post("/api/chat", json=REQ)).status_code == 503
    assert local.calls == 1


async def test_mid_stream_failures_open_breaker(store):
    local = MockProvider("local", mode="disconnect_mid", tokens=["a", "b"])
    remote = MockProvider("remote")
    routes = [Route(local, CircuitBreaker(failures=2)), Route(remote)]
    async with client_for(routes, store) as c:
        for _ in range(3):
            await c.post("/api/chat", json=REQ)
    assert local.calls == 2 and remote.calls == 1


async def test_client_error_does_not_count_toward_breaker(store):
    local = MockProvider("local", mode="client_error")
    route = Route(local, CircuitBreaker(failures=1))
    async with client_for([route], store) as c:
        for _ in range(2):
            assert (await c.post("/api/chat", json=REQ)).status_code == 404
    assert route.breaker.state == "closed" and local.calls == 2


# --- 동시성 제한 ---


async def test_slot_is_held_until_stream_ends(store):
    local = MockProvider("local", tokens=["a", "b", "c", "d"], delay=0.05)
    async with client_for([Route(local, max_concurrency=1)], store) as c:
        await asyncio.gather(*(c.post("/api/chat", json=REQ) for _ in range(2)))
    traces = sorted(store.list_traces(), key=lambda t: t["queue_ms"])
    assert [t["status"] for t in traces] == ["ok", "ok"]
    # 두 번째는 첫 번째 스트림 전체(조각 4개 × 50ms)가 끝날 때까지 기다렸다
    assert traces[1]["queue_ms"] >= 150


async def test_queue_timeout_falls_back(store):
    local = MockProvider("local", tokens=["a", "b", "c", "d"], delay=0.05)
    remote = MockProvider("remote")
    routes = [Route(local, max_concurrency=1, queue_timeout=0.05), Route(remote)]
    async with client_for(routes, store) as c:
        await asyncio.gather(*(c.post("/api/chat", json=REQ) for _ in range(2)))
    served = sorted(t["served_provider"] for t in store.list_traces())
    assert served == ["local", "remote"]
    fell_back = next(t for t in store.list_traces() if t["served_provider"] == "remote")
    assert fell_back["attempts"][0]["result"] == "queue_timeout"
    assert routes[0].breaker.state == "closed"


async def test_cancelled_stream_releases_slot(store):
    local = MockProvider("local", tokens=["a", "b", "c", "d"], delay=0.1)
    route = Route(local, max_concurrency=1)
    async with client_for([route], store) as c:
        task = asyncio.create_task(c.post("/api/chat", json=REQ))
        await asyncio.sleep(0.15)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        local.delay = 0
        r = await asyncio.wait_for(c.post("/api/chat", json=REQ), timeout=1)
    assert r.status_code == 200
    statuses = sorted(t["status"] for t in store.list_traces())
    assert statuses == ["client_cancelled", "ok"]


# --- 회귀 테스트 (PR #13 리뷰) ---


async def test_disconnect_before_body_starts_releases_slot(store):
    # 응답 헤더를 보내다 끊기면 Starlette는 body를 한 번도 꺼내지 않는다.
    local = MockProvider("local", tokens=["a", "b"])
    route = Route(local, max_concurrency=1)
    app = create_app(Settings(), router=Router([route]), store=store)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/chat",
        "raw_path": b"/api/chat",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("test", 1),
        "server": ("router", 80),
    }
    body = json.dumps(REQ).encode()

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            raise OSError("client gone")

    with contextlib.suppress(Exception):
        await app(scope, receive, send)

    [t] = store.list_traces()
    assert t["status"] == "client_cancelled"
    assert local.closed_streams == 1
    assert route.slots.locked() is False


# --- /router/status ---


async def test_router_status_reports_open_breaker(store):
    local = MockProvider("local", mode="connect_refused")
    remote = MockProvider("remote")
    routes = [Route(local, CircuitBreaker(failures=1)), Route(remote)]
    async with client_for(routes, store) as c:
        await c.post("/api/chat", json=REQ)
        status = (await c.get("/router/status")).json()
    by_provider = {r["provider"]: r for r in status["routes"]}
    assert by_provider["local"]["breaker"] == "open"
    assert by_provider["remote"]["breaker"] == "closed"


async def test_router_status_counts_in_flight_until_stream_ends(store):
    local = MockProvider("local", tokens=["a", "b", "c"], delay=0.1)
    route = Route(local, max_concurrency=2)
    async with client_for([route], store) as c:
        task = asyncio.create_task(c.post("/api/chat", json=REQ))
        await asyncio.sleep(0.05)
        during = (await c.get("/router/status")).json()["routes"][0]["in_use"]
        await task
        after = (await c.get("/router/status")).json()["routes"][0]["in_use"]
    assert (during, after) == (1, 0)


async def test_in_flight_returns_to_zero_after_fallback(store):
    local = MockProvider("local", mode="connect_refused")
    routes = [Route(local, max_concurrency=1), Route(MockProvider("remote"))]
    async with client_for(routes, store) as c:
        await c.post("/api/chat", json=REQ)
    assert [r.in_use for r in routes] == [0, 0]
