"""테스트·장애 재현용 provider."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Literal

from .base import ChatRequest, Chunk, ProviderError

MockMode = Literal[
    "ok", "connect_refused", "disconnect_mid", "http_429", "http_5xx", "client_error"
]


class MockProvider:
    def __init__(
        self,
        name: str = "mock",
        mode: MockMode = "ok",
        tokens: list[str] | None = None,
        delay: float = 0.0,
    ):
        self.name = name
        self.mode = mode
        self.tokens = tokens if tokens is not None else ["안전", "모를 ", "착용", "하세요"]
        self.delay = delay
        self.calls = 0
        self.closed_streams = 0

    async def stream_chat(self, req: ChatRequest) -> AsyncGenerator[Chunk, None]:
        self.calls += 1
        if self.mode == "connect_refused":
            raise ProviderError("connect_refused", "mock: connection refused")
        if self.mode == "http_429":
            raise ProviderError("http_429", "mock: rate limited", status_code=429)
        if self.mode == "http_5xx":
            raise ProviderError("http_5xx", "mock: internal error", status_code=500)
        if self.mode == "client_error":
            raise ProviderError("client_error", "mock: model not found", status_code=404)

        try:
            for i, tok in enumerate(self.tokens):
                if self.delay:
                    await asyncio.sleep(self.delay)
                if self.mode == "disconnect_mid" and i == len(self.tokens) // 2:
                    raise ProviderError("server_disconnect", "mock: peer closed mid-stream")
                yield Chunk(content=tok)
            yield Chunk(
                done=True,
                done_reason="stop",
                prompt_tokens=10,
                output_tokens=len(self.tokens),
            )
        finally:
            self.closed_streams += 1

    def model_digest(self, model: str) -> str | None:
        return None

    async def aclose(self) -> None:
        return None
