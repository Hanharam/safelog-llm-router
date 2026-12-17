"""라우터 HTTP 계층 (LiteLLM의 proxy/에 해당). provider 계층 위에 얇게 둔다.

오늘 범위: Ollama 형식 /api/chat 중계 + trace 기록, /api/tags 등 통과.
다음 단계에서 provider 호출 자리에 routing.py(폴백·브레이커·동시성)를 끼운다.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import anyio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError

from ..config import Settings
from ..store import Trace, TraceStore
from .providers import ChatRequest, Chunk, OllamaProvider, Provider, ProviderError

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


async def _close_shielded(upstream: AsyncGenerator[Chunk, None]) -> None:
    # 클라이언트가 끊어도 상류 스트림을 닫는다. 취소된 범위 안이라 shield가 필요하다.
    with anyio.CancelScope(shield=True):
        await upstream.aclose()


def create_app(
    settings: Settings | None = None,
    provider: Provider | None = None,
    store: TraceStore | None = None,
    ollama: OllamaProvider | None = None,
) -> FastAPI:
    """provider는 /api/chat을 처리하고, ollama는 /api/tags 같은 Ollama 전용 경로를 전달한다."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.provider is None:
            if app.state.ollama is None:
                app.state.ollama = OllamaProvider(
                    settings.ollama_url, settings.connect_timeout, settings.read_timeout
                )
            app.state.provider = app.state.ollama
        if app.state.store is None:
            app.state.store = TraceStore(settings.db_path)
        if app.state.ollama is not None:
            await app.state.ollama.refresh_digests()
        yield
        for p in {id(x): x for x in (app.state.provider, app.state.ollama) if x}.values():
            await p.aclose()
        app.state.store.close()

    app = FastAPI(title="llm-ops router", lifespan=lifespan)
    app.state.provider = provider
    app.state.store = store
    app.state.ollama = ollama

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/chat")
    async def chat(request: Request) -> Response:
        t0 = time.perf_counter()
        provider: Provider = app.state.provider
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
            served_provider=provider.name,
            served_model=req.model,
            model_digest=provider.model_digest(req.model),
            prompt_hash=prompt_fingerprint(req),
            message_count=len(req.messages),
            image_count=len(images),
            image_bytes=sum(_b64_size(i) for i in images),
            uses_json_schema=req.uses_json_schema,
            stream=req.stream,
            num_ctx=opts.get("num_ctx"),
            num_predict=opts.get("num_predict"),
            queue_ms=0.0,
        )

        headers = {"X-Trace-Id": trace.trace_id, "X-Router-Provider": provider.name}

        def elapsed_ms() -> float:
            return (time.perf_counter() - t0) * 1000

        def finish(
            status: str, err: ProviderError | None = None, final: Chunk | None = None
        ) -> None:
            if final is not None:
                _apply_final(trace, final)
            trace.status = status
            trace.total_ms = elapsed_ms()
            if err is not None:
                trace.error_class = err.error_class
                trace.error_detail = err.detail[:500]
            trace.attempts.append(
                {
                    "provider": provider.name,
                    "result": err.error_class if err else status,
                    "ms": round(trace.total_ms, 1),
                }
            )
            # 취소 경로에서도 반드시 남도록 동기로 쓴다 (로컬 SQLite insert, 1ms 미만).
            store.insert_trace(trace)

        # 첫 조각을 응답 헤더 전에 받아 둔다. 여기가 "첫 바이트 전/후"의 경계이고,
        # 다음 단계에서 이 앞쪽 실패만 폴백 대상이 된다.
        upstream = provider.stream_chat(req)
        try:
            first = await anext(upstream)
        except ProviderError as e:
            finish("error", e)
            status = e.status_code if e.error_class == "client_error" and e.status_code else 502
            return JSONResponse(
                {"error": e.detail or e.error_class}, status_code=status, headers=headers
            )
        except StopAsyncIteration:
            err = ProviderError("provider_error", "empty stream")
            finish("error", err)
            return JSONResponse({"error": err.detail}, status_code=502, headers=headers)
        except asyncio.CancelledError:
            # 모델 로드·prefill로 첫 조각까지 가장 오래 걸리는 구간이라 여기서 끊기는 일이 많다.
            await _close_shielded(upstream)
            finish("client_cancelled")
            raise
        except Exception:
            await _close_shielded(upstream)
            finish("error")
            raise
        trace.ttft_ms = elapsed_ms()

        if not req.stream:
            return await _collect(req, first, upstream, headers, finish)

        async def body() -> AsyncIterator[bytes]:
            status, err = "error", None
            try:
                chunk = first
                while True:
                    if chunk.done:
                        _apply_final(trace, chunk)
                    yield _ndjson(chunk_to_ollama(chunk, req.model))
                    if chunk.done:
                        break
                    chunk = await anext(upstream)
                status = "ok"
            except StopAsyncIteration:
                status = "ok"
            except ProviderError as e:
                # 첫 바이트 이후 실패: 폴백하지 않고 스트림 안에 error를 넣어 끝낸다.
                err = e
                yield _ndjson({"error": e.detail or e.error_class})
            except (asyncio.CancelledError, GeneratorExit):
                status = "client_cancelled"
                raise
            finally:
                await _close_shielded(upstream)
                finish(status, err)

        return StreamingResponse(body(), media_type=NDJSON, headers=headers)

    async def _collect(
        req: ChatRequest,
        first: Chunk,
        upstream: AsyncGenerator[Chunk, None],
        headers: dict[str, str],
        finish: Callable[..., None],
    ) -> Response:
        parts, thinking, chunk = [first.content], [first.thinking], first
        status, err = "error", None
        try:
            while not chunk.done:
                chunk = await anext(upstream)
                parts.append(chunk.content)
                thinking.append(chunk.thinking)
            status = "ok"
        except StopAsyncIteration:
            status = "ok"
        except ProviderError as e:
            err = e
        except asyncio.CancelledError:
            status = "client_cancelled"
            raise
        finally:
            await _close_shielded(upstream)
            if status != "ok":
                finish(status, err)
        if err is not None:
            return JSONResponse(
                {"error": err.detail or err.error_class}, status_code=502, headers=headers
            )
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
