"""Ollama provider: /api/chat NDJSON 스트림 → Chunk."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncGenerator

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from .base import ChatRequest, Chunk, ProviderError

_NS_PER_MS = 1_000_000
DIGEST_TTL_S = 60.0


class OllamaMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    content: str = ""
    thinking: str = ""


class OllamaChatLine(BaseModel):
    """/api/chat NDJSON 한 줄. 모르는 필드는 클라이언트에 그대로 돌려주려고 보존한다."""

    model_config = ConfigDict(extra="allow")

    message: OllamaMessage | None = None
    done: bool = False
    done_reason: str | None = None
    error: str | None = None
    prompt_eval_count: int | None = None
    prompt_eval_cached_count: int | None = None
    eval_count: int | None = None
    load_duration: int | None = None
    prompt_eval_duration: int | None = None
    eval_duration: int | None = None


class OllamaModelTag(BaseModel):
    name: str
    digest: str


class OllamaTags(BaseModel):
    models: list[OllamaModelTag] = []


def _ms(ns: int | None) -> float | None:
    return ns / _NS_PER_MS if ns is not None else None


def to_chunk(line: OllamaChatLine) -> Chunk:
    msg = line.message or OllamaMessage()
    done = line.done
    return Chunk(
        content=msg.content,
        thinking=msg.thinking,
        done=done,
        done_reason=line.done_reason,
        prompt_tokens=line.prompt_eval_count if done else None,
        cached_prompt_tokens=line.prompt_eval_cached_count if done else None,
        output_tokens=line.eval_count if done else None,
        load_ms=_ms(line.load_duration) if done else None,
        prompt_eval_ms=_ms(line.prompt_eval_duration) if done else None,
        eval_ms=_ms(line.eval_duration) if done else None,
        raw=line,
    )


def classify_transport_error(exc: httpx.TransportError) -> ProviderError:
    # 순서 주의: ConnectTimeout은 TimeoutException이면서 연결 단계 오류다.
    if isinstance(exc, httpx.ConnectTimeout):
        return ProviderError("connect_timeout", str(exc))
    if isinstance(exc, httpx.ConnectError):
        return ProviderError("connect_refused", str(exc))
    if isinstance(exc, (httpx.ReadTimeout, httpx.PoolTimeout, httpx.WriteTimeout)):
        return ProviderError("read_timeout", str(exc))
    # RemoteProtocolError(peer closed), ReadError 등
    return ProviderError("server_disconnect", f"{type(exc).__name__}: {exc}")


class OllamaProvider:
    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        connect_timeout: float = 3.0,
        read_timeout: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        # 연결 타임아웃을 따로 짧게 둔다: OOM 때 135초 SYN 재시도에 묶였던 경험.
        timeout = httpx.Timeout(read_timeout, connect=connect_timeout)
        self.client = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)
        self._digests: dict[str, str] = {}
        self._digests_at = -math.inf
        self._refresh: asyncio.Task[None] | None = None

    async def stream_chat(self, req: ChatRequest) -> AsyncGenerator[Chunk, None]:
        # 상류는 항상 스트리밍으로 받는다. 비스트리밍 응답은 라우터가 모아서 만든다.
        body = req.model_dump(exclude_none=True)
        body["stream"] = True
        try:
            async with self.client.stream("POST", "/api/chat", json=body) as resp:
                if resp.status_code >= 400:
                    text = (await resp.aread()).decode(errors="replace")[:500]
                    if resp.status_code == 429:
                        raise ProviderError("http_429", text, resp.status_code)
                    if resp.status_code >= 500:
                        raise ProviderError("http_5xx", text, resp.status_code)
                    raise ProviderError("client_error", text, resp.status_code)
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        parsed = OllamaChatLine.model_validate_json(line)
                    except ValidationError as e:
                        raise ProviderError(
                            "provider_error", f"bad ndjson line: {line[:200]}"
                        ) from e
                    if parsed.error is not None:
                        raise ProviderError("provider_error", parsed.error)
                    chunk = to_chunk(parsed)
                    yield chunk
                    if chunk.done:
                        return
                raise ProviderError("server_disconnect", "stream ended without done")
        except httpx.TransportError as e:
            raise classify_transport_error(e) from e

    async def passthrough(
        self, method: str, path: str, body: bytes | None = None
    ) -> httpx.Response:
        try:
            return await self.client.request(method, path, content=body)
        except httpx.TransportError as e:
            raise classify_transport_error(e) from e

    def model_digest(self, model: str) -> str | None:
        """캐시된 digest를 돌려주고, 캐시가 오래됐으면 백그라운드로 다시 읽는다."""
        stale = time.monotonic() - self._digests_at > DIGEST_TTL_S
        if stale and (self._refresh is None or self._refresh.done()):
            self._refresh = asyncio.create_task(self.refresh_digests())
        # Ollama는 태그 없는 이름을 :latest로 처리한다. 레지스트리 host:port의 콜론은 태그가 아니다.
        if ":" not in model.rsplit("/", 1)[-1]:
            model = f"{model}:latest"
        return self._digests.get(model)

    async def refresh_digests(self) -> None:
        # 실패해도 시각을 먼저 찍어서 TTL 동안은 다시 묻지 않는다.
        self._digests_at = time.monotonic()
        try:
            resp = await self.client.get("/api/tags", timeout=2.0)
            resp.raise_for_status()
            tags = OllamaTags.model_validate_json(resp.content)
        except (httpx.HTTPError, ValidationError):
            return
        self._digests = {m.name: m.digest for m in tags.models}

    async def aclose(self) -> None:
        if self._refresh is not None:
            self._refresh.cancel()
        await self.client.aclose()
