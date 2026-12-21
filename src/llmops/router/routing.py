"""요청 하나를 어느 provider가 처리할지 정한다.

후보(Route)를 순서대로 시도해 첫 조각을 받은 provider로 확정한다. 첫 조각 전 실패만 다음 후보로
넘기고, 그 뒤 실패는 받는 쪽에 그대로 올린다. 이미 보낸 출력에 다른 모델 출력이 섞이면 안 되기 때문이다.
client_error는 요청 쪽 잘못이라 다른 provider로 보내도 같으므로 넘기지 않는다.

요청이 쓰는 기능(이미지, JSON 스키마)을 처리하지 못하는 후보는 부르지 않고 unsupported로 남긴다.
후보마다 서킷 브레이커와 동시성 제한을 둔다. 자리는 첫 조각이 아니라 스트림이 끝날 때 반환하고,
브레이커에는 첫 바이트 이후 실패도 센다. 대기 초과는 다음 후보가 있을 때만 적용한다.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field

import anyio

from .breaker import CircuitBreaker
from .providers import ChatRequest, Chunk, Provider, ProviderError


@dataclass
class Route:
    provider: Provider
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)
    max_concurrency: int | None = None
    queue_timeout: float = 60.0
    model: str | None = None  # 이 후보가 처리할 모델. None이면 요청한 모델을 그대로 보낸다
    vision: bool = True
    json_schema: bool = True

    def __post_init__(self) -> None:
        self.slots = asyncio.Semaphore(self.max_concurrency) if self.max_concurrency else None
        self.in_use = 0  # 지금 이 후보로 나가 있는 요청 수. /router/status가 읽는다

    def supports(self, req: ChatRequest) -> bool:
        return (self.vision or not req.uses_images) and (
            self.json_schema or not req.uses_json_schema
        )


@dataclass
class Attempt:
    provider: str
    result: str  # "ok", "client_cancelled", 또는 ErrorClass
    ms: float


@dataclass
class RouteLog:
    """라우팅 중에 쌓이는 기록. 취소로 중간에 끝나도 남도록 호출하는 쪽이 만들어 넘긴다."""

    attempts: list[Attempt] = field(default_factory=list)
    queue_ms: float = 0.0


class Routed:
    """첫 조각을 받은 provider의 스트림과, 그 시도가 잡고 있는 자원(자리, 상류 연결, 시험 요청).

    close()가 자원을 한 번만 정리한다. 받는 쪽이 chunks()를 한 번도 꺼내지 않고 끝나도
    정리되도록, 정리는 제너레이터의 finally가 아니라 close()에 둔다. 받는 쪽은 어떤 경로로
    끝나든 close()를 불러야 한다.
    """

    def __init__(
        self,
        route: Route,
        upstream: AsyncGenerator[Chunk, None],
        first: Chunk,
        log: RouteLog,
        started: float,
        fallback_from: str | None,
        model: str,
    ):
        self.provider = route.provider
        self.model = model
        self.fallback_from = fallback_from
        self._route = route
        self._upstream = upstream
        self._first = first
        self._log = log
        self._started = started
        self._result = "client_cancelled"
        self._closed = False
        self.chunks = self._chunks()

    async def _chunks(self) -> AsyncGenerator[Chunk, None]:
        """첫 조각부터 done 조각까지. 첫 바이트 이후 실패는 ProviderError로 그대로 올린다."""
        try:
            chunk = self._first
            while True:
                # 받는 쪽이 done 조각을 받고 바로 닫아도 성공으로 남도록 yield 전에 정한다.
                if chunk.done:
                    self._result = "ok"
                yield chunk
                if chunk.done:
                    return
                try:
                    chunk = await anext(self._upstream)
                except StopAsyncIteration:
                    self._result = "ok"
                    return
        except ProviderError as e:
            self._result = e.error_class
            raise

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        route = self._route
        await close_shielded(self.chunks)
        await close_shielded(self._upstream)
        _release(route)
        match self._result:
            case "ok":
                route.breaker.record_success()
            case "client_cancelled":
                route.breaker.abandon()
            case _:
                route.breaker.record_failure()
        self._log.attempts.append(
            Attempt(route.provider.name, self._result, _ms_since(self._started))
        )


class RouteFailed(Exception):
    def __init__(self, error: ProviderError):
        super().__init__(str(error))
        self.error = error


async def close_shielded(gen: AsyncGenerator[Chunk, None]) -> None:
    # 클라이언트가 끊어 취소된 범위 안에서도 상류 스트림을 끝까지 닫는다.
    with anyio.CancelScope(shield=True):
        await gen.aclose()


def _ms_since(t: float) -> float:
    return round((time.perf_counter() - t) * 1000, 1)


def _needs(req: ChatRequest) -> str:
    used = (("images", req.uses_images), ("json schema", req.uses_json_schema))
    return ", ".join(name for name, on in used if on)


def _release(route: Route) -> None:
    route.in_use -= 1
    if route.slots is not None:
        route.slots.release()


class Router:
    def __init__(self, routes: list[Route]):
        if not routes:
            raise ValueError("routes is empty")
        self.routes = routes

    @property
    def providers(self) -> list[Provider]:
        return [r.provider for r in self.routes]

    async def open(self, req: ChatRequest, log: RouteLog) -> Routed:
        """첫 조각을 받은 provider의 스트림을 돌려준다. 모든 후보가 실패하면 RouteFailed."""
        last: ProviderError | None = None
        supported = [i for i, r in enumerate(self.routes) if r.supports(req)]
        for i, route in enumerate(self.routes):
            name = route.provider.name
            t = time.perf_counter()

            if i not in supported:
                log.attempts.append(Attempt(name, "unsupported", 0.0))
                # 앞 후보의 실제 실패가 더 쓸모 있는 원인이라 덮어쓰지 않는다.
                last = last or ProviderError("unsupported", f"{name}: request needs {_needs(req)}")
                continue
            is_last = i == supported[-1]

            if not route.breaker.allow():
                last = ProviderError("breaker_open", f"{name}: circuit open")
                log.attempts.append(Attempt(name, last.error_class, 0.0))
                continue

            try:
                acquired, waited = await self._acquire(route, wait_forever=is_last)
            except BaseException:
                route.breaker.abandon()
                raise
            log.queue_ms += waited
            if not acquired:
                route.breaker.abandon()
                last = ProviderError("queue_timeout", f"{name}: no slot in {route.queue_timeout}s")
                log.attempts.append(Attempt(name, last.error_class, _ms_since(t)))
                continue

            model = route.model or req.model
            upstream = route.provider.stream_chat(req.model_copy(update={"model": model}))
            try:
                first = await anext(upstream)
            except (ProviderError, StopAsyncIteration) as e:
                await close_shielded(upstream)
                _release(route)
                err = (
                    e if isinstance(e, ProviderError) else ProviderError("provider_error", "empty")
                )
                log.attempts.append(Attempt(name, err.error_class, _ms_since(t)))
                match err.error_class:
                    case "client_error":
                        route.breaker.abandon()
                        raise RouteFailed(err) from e
                    case "unsupported":
                        route.breaker.abandon()
                        last = last or err
                        continue
                    case _:
                        route.breaker.record_failure()
                        last = err
                        continue
            except BaseException:
                await close_shielded(upstream)
                _release(route)
                route.breaker.abandon()
                log.attempts.append(Attempt(name, "client_cancelled", _ms_since(t)))
                raise

            # 부르지 않고 건너뛴 후보(unsupported)는 폴백 출발점이 아니다.
            tried = [a.provider for a in log.attempts if a.result != "unsupported"]
            fallback_from = tried[0] if tried and tried[0] != name else None
            return Routed(route, upstream, first, log, t, fallback_from, model)

        assert last is not None
        raise RouteFailed(last)

    async def _acquire(self, route: Route, wait_forever: bool) -> tuple[bool, float]:
        """(자리를 얻었는지, 기다린 ms)."""
        if route.slots is None:
            route.in_use += 1
            return True, 0.0
        t = time.perf_counter()
        # 마지막 후보는 넘길 곳이 없으니 대기 초과로 실패시키지 않는다.
        timeout = None if wait_forever else route.queue_timeout
        try:
            async with asyncio.timeout(timeout):
                await route.slots.acquire()
        except TimeoutError:
            return False, _ms_since(t)
        route.in_use += 1
        return True, _ms_since(t)
