"""라우터 HTTP 계층. Ollama API와 같은 모양을 내서 클라이언트는 OLLAMA_HOST만 바꿔 붙는다.

/api/chat은 Router로 provider를 정해 스트림을 Ollama NDJSON으로 다시 내보낸다. 상류는 늘 스트리밍으로
받고, 비스트리밍 요청은 여기서 모아 한 번에 응답한다. 요청마다 trace 한 건을 남기며, 클라이언트가
끊는 경로에서도 남도록 동기로 쓴다. 본문(프롬프트, 이미지, 응답)은 저장하지 않고 길이와 지문만 남긴다.
/api/tags, /api/version, /api/ps는 Ollama로 그대로 넘긴다.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

import anyio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError
from starlette.types import Receive, Scope, Send

from ..config import Settings
from ..store import Trace, TraceStore
from .breaker import CircuitBreaker
from .providers import (
    ChatRequest,
    Chunk,
    ClovaProvider,
    GeminiProvider,
    OllamaProvider,
    ProviderError,
)
from .routing import Route, Routed, RouteFailed, RouteLog, Router

NDJSON = "application/x-ndjson"
_REQUEST_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")


def prompt_fingerprint(req: ChatRequest) -> str | None:
    system = req.system_prompt()
    return hashlib.sha256(system.encode()).hexdigest()[:12] if system else None


def _b64_size(s: str) -> int:
    return len(s) * 3 // 4 - s[-2:].count("=")


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def chunk_to_ollama(chunk: Chunk, model: str) -> dict[str, Any]:
    if chunk.raw is not None:
        return chunk.raw.model_dump(exclude_unset=True)
    message: dict[str, Any] = {"role": "assistant", "content": chunk.content}
    if chunk.thinking:
        message["thinking"] = chunk.thinking
    out: dict[str, Any] = {
        "model": model,
        "created_at": _now_iso(),
        "message": message,
        "done": chunk.done,
    }
    if chunk.done:
        out["done_reason"] = chunk.done_reason or "stop"
        if chunk.prompt_tokens is not None:
            out["prompt_eval_count"] = chunk.prompt_tokens
        if chunk.output_tokens is not None:
            out["eval_count"] = chunk.output_tokens
    return out


def _ndjson(obj: dict[str, Any]) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def _apply_final(trace: Trace, chunk: Chunk) -> None:
    trace.prompt_tokens = chunk.prompt_tokens
    trace.cached_prompt_tokens = chunk.cached_prompt_tokens
    trace.output_tokens = chunk.output_tokens
    trace.done_reason = chunk.done_reason
    trace.ollama_load_ms = chunk.load_ms
    trace.ollama_prompt_eval_ms = chunk.prompt_eval_ms
    trace.ollama_eval_ms = chunk.eval_ms


class _ClosingStream(StreamingResponse):
    """응답이 어떤 경로로 끝나든 on_close를 부르는 스트리밍 응답.

    Starlette는 응답 헤더를 보내다 클라이언트가 끊기면 body를 한 번도 꺼내지 않고 끝낸다.
    그러면 body 제너레이터의 finally도 돌지 않으므로, 정리는 응답 호출 바깥에서 한다.
    """

    def __init__(
        self, content: AsyncIterator[bytes], on_close: Callable[[], Awaitable[None]], **kw
    ):
        super().__init__(content, **kw)
        self._on_close = on_close

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self._on_close()


def _status_code(err: ProviderError) -> int:
    match err.error_class:
        case "client_error" if err.status_code:
            return err.status_code
        case "unsupported":
            return 400
        case "breaker_open" | "queue_timeout":
            return 503
        case _:
            return 502


def default_routes(settings: Settings, ollama: OllamaProvider) -> list[Route]:
    """Ollama를 먼저, 키가 있으면 Gemini, CLOVA 이미지 모델, CLOVA 추론 모델 순서로 뒤에 둔다."""

    def breaker() -> CircuitBreaker:
        return CircuitBreaker(settings.breaker_failures, settings.breaker_cooldown)

    routes = [
        Route(
            ollama,
            breaker(),
            max_concurrency=settings.ollama_max_concurrency,
            queue_timeout=settings.queue_timeout,
        )
    ]
    if settings.gemini_api_key is not None:
        if not settings.gemini_model:
            raise ValueError("LLMOPS_GEMINI_MODEL is required with LLMOPS_GEMINI_API_KEY")
        gemini = GeminiProvider(
            settings.gemini_api_key.get_secret_value(),
            connect_timeout=settings.connect_timeout,
            read_timeout=settings.read_timeout,
            penalty=settings.gemini_penalty,
        )
        routes.append(
            Route(
                gemini,
                breaker(),
                model=settings.gemini_model,
                vision=settings.gemini_vision,
                json_schema=settings.gemini_json_schema,
            )
        )
    if settings.clova_api_key is not None:
        models = [(settings.clova_vision_model, False), (settings.clova_reasoning_model, True)]
        if not any(model for model, _ in models):
            raise ValueError(
                "LLMOPS_CLOVA_VISION_MODEL or LLMOPS_CLOVA_REASONING_MODEL is required"
                " with LLMOPS_CLOVA_API_KEY"
            )
        for model, reasoning in models:
            if not model:
                continue
            clova = ClovaProvider(
                settings.clova_api_key.get_secret_value(),
                name=f"clova/{model}",
                reasoning=reasoning,
                connect_timeout=settings.connect_timeout,
                read_timeout=settings.read_timeout,
            )
            routes.append(
                Route(
                    clova,
                    breaker(),
                    model=model,
                    vision=not reasoning,
                    json_schema=reasoning,
                )
            )
    return routes


def create_app(
    settings: Settings | None = None,
    router: Router | None = None,
    store: TraceStore | None = None,
    ollama: OllamaProvider | None = None,
) -> FastAPI:
    """router는 /api/chat을 처리하고, ollama는 /api/tags 같은 Ollama 전용 경로를 전달한다."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.router is None:
            if app.state.ollama is None:
                app.state.ollama = OllamaProvider(
                    settings.ollama_url, settings.connect_timeout, settings.read_timeout
                )
            app.state.router = Router(default_routes(settings, app.state.ollama))
        if app.state.store is None:
            app.state.store = TraceStore(settings.db_path)
        if app.state.ollama is not None:
            await app.state.ollama.refresh_digests()
        yield
        providers = [*app.state.router.providers, app.state.ollama]
        for p in {id(x): x for x in providers if x}.values():
            await p.aclose()
        app.state.store.close()

    app = FastAPI(title="llm-ops router", lifespan=lifespan)
    app.state.router = router
    app.state.store = store
    app.state.ollama = ollama

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/router/status")
    async def router_status() -> dict[str, list[dict[str, Any]]]:
        router: Router = app.state.router
        return {
            "routes": [
                {
                    "provider": r.provider.name,
                    "model": r.model,
                    "breaker": r.breaker.state,
                    "in_use": r.in_use,
                    "max_concurrency": r.max_concurrency,
                }
                for r in router.routes
            ]
        }

    @app.post("/api/chat")
    async def chat(request: Request) -> Response:
        t0 = time.perf_counter()
        router: Router = app.state.router
        store: TraceStore = app.state.store

        try:
            req = ChatRequest.model_validate(await request.json())
        except (ValidationError, ValueError) as e:
            return JSONResponse({"error": f"invalid request: {e}"}, status_code=400)

        images = req.images()
        opts = req.options or {}
        request_id = request.headers.get("x-request-id")
        trace = Trace(
            trace_id=uuid.uuid4().hex,
            request_id=request_id if request_id and _REQUEST_ID.fullmatch(request_id) else None,
            service_id=request.headers.get("x-service-id") or settings.default_service_id,
            endpoint="ollama_chat",
            requested_model=req.model,
            prompt_hash=prompt_fingerprint(req),
            message_count=len(req.messages),
            image_count=len(images),
            image_bytes=sum(_b64_size(i) for i in images),
            uses_json_schema=req.uses_json_schema,
            stream=req.stream,
            num_ctx=opts.get("num_ctx"),
            num_predict=opts.get("num_predict"),
        )
        log = RouteLog()
        headers = {"X-Trace-Id": trace.trace_id}

        def finish(
            status: str, err: ProviderError | None = None, final: Chunk | None = None
        ) -> None:
            if final is not None:
                _apply_final(trace, final)
            trace.status = status
            trace.total_ms = (time.perf_counter() - t0) * 1000
            trace.queue_ms = log.queue_ms
            trace.attempts = [asdict(a) for a in log.attempts]
            if err is not None:
                trace.error_class = err.error_class
                trace.error_detail = err.detail[:500]
            # 취소 경로에서도 반드시 남도록 동기로 쓴다 (로컬 SQLite insert, 1ms 미만).
            store.insert_trace(trace)

        # 첫 조각을 응답 헤더 전에 받는다. 이 앞의 실패만 다른 provider로 넘길 수 있다.
        try:
            routed = await router.open(req, log)
        except RouteFailed as e:
            finish("error", e.error)
            return JSONResponse(
                {"error": e.error.detail or e.error.error_class},
                status_code=_status_code(e.error),
                headers=headers,
            )
        except asyncio.CancelledError:
            # 모델 로드·prefill로 첫 조각까지 가장 오래 걸리는 구간이라 여기서 끊기는 일이 많다.
            finish("client_cancelled")
            raise
        trace.ttft_ms = (time.perf_counter() - t0) * 1000
        trace.served_provider = routed.provider.name
        trace.served_model = routed.model
        trace.model_digest = routed.provider.model_digest(routed.model)
        trace.fallback_from = routed.fallback_from
        headers["X-Router-Provider"] = routed.provider.name

        if not req.stream:
            return await _collect(req, routed, headers, finish)

        # body가 시작되지 않고 끝나면 이 값 그대로 남는다.
        status: str = "client_cancelled"
        err: ProviderError | None = None

        async def body() -> AsyncIterator[bytes]:
            nonlocal status, err
            status = "error"
            try:
                async for chunk in routed.chunks:
                    if chunk.done:
                        _apply_final(trace, chunk)
                    yield _ndjson(chunk_to_ollama(chunk, req.model))
                    if chunk.done:
                        break
                status = "ok"
            except ProviderError as e:
                # 첫 바이트 이후 실패: 폴백하지 않고 스트림 안에 error를 넣어 끝낸다.
                err = e
                yield _ndjson({"error": e.detail or e.error_class})
            except (asyncio.CancelledError, GeneratorExit):
                status = "client_cancelled"
                raise

        stream = body()

        async def on_close() -> None:
            await stream.aclose()
            await routed.close()
            finish(status, err)

        return _ClosingStream(stream, on_close, media_type=NDJSON, headers=headers)

    async def _collect(
        req: ChatRequest,
        routed: Routed,
        headers: dict[str, str],
        finish: Callable[..., None],
    ) -> Response:
        parts: list[str] = []
        thinking: list[str] = []
        chunk: Chunk | None = None
        status, err = "error", None
        try:
            async for chunk in routed.chunks:
                parts.append(chunk.content)
                thinking.append(chunk.thinking)
                if chunk.done:
                    break
            status = "ok"
        except ProviderError as e:
            err = e
        except asyncio.CancelledError:
            status = "client_cancelled"
            raise
        finally:
            with anyio.CancelScope(shield=True):
                await routed.close()
            if status != "ok":
                finish(status, err)
        if err is not None:
            return JSONResponse(
                {"error": err.detail or err.error_class}, status_code=502, headers=headers
            )
        assert chunk is not None
        out = chunk_to_ollama(chunk, req.model)
        message = dict(out.get("message") or {"role": "assistant"})
        message["content"] = "".join(parts)
        if any(thinking):
            message["thinking"] = "".join(thinking)
        out["message"] = message
        finish("ok", final=chunk)
        return JSONResponse(out, headers=headers)

    async def _passthrough(request: Request, path: str) -> Response:
        ollama: OllamaProvider | None = app.state.ollama
        if ollama is None:
            return JSONResponse({"error": "not supported"}, status_code=404)
        try:
            resp = await ollama.passthrough(request.method, path, await request.body() or None)
        except ProviderError as e:
            return JSONResponse({"error": f"ollama unavailable: {e.error_class}"}, status_code=503)
        return Response(
            resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type"),
        )

    @app.get("/api/tags")
    async def tags(request: Request) -> Response:
        return await _passthrough(request, "/api/tags")

    @app.get("/api/version")
    async def version(request: Request) -> Response:
        return await _passthrough(request, "/api/version")

    @app.get("/api/ps")
    async def ps(request: Request) -> Response:
        return await _passthrough(request, "/api/ps")

    return app


def main() -> None:
    import uvicorn

    settings = Settings()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)
