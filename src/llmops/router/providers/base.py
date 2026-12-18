"""provider 공통 타입.

요청은 Ollama /api/chat 모양(ChatRequest)으로 받고, provider는 응답을 provider 중립 조각(Chunk)의
스트림으로 돌려준다. 실패는 ProviderError 하나로 올리고 종류를 ErrorClass 값으로 나눈다.
라우터는 이 값으로 폴백 여부와 브레이커 집계를 정하므로, provider는 상류 오류를 반드시 여기로 분류해 올린다.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, ConfigDict

# 실패 분류. provider 실패로 세는 것과 세지 않는 것(client_error)을 나눈다.
ErrorClass = Literal[
    "connect_refused",  # 0초 만에 거부: 프로세스가 죽음 (OOM 등)
    "connect_timeout",  # 연결 단계 무응답: 머신이 응답 없음
    "server_disconnect",  # 생성 도중 끊김
    "read_timeout",
    "http_5xx",
    "http_429",
    "provider_error",  # 스트림 안의 error 필드
    "client_error",  # 4xx: 요청 쪽 잘못, 브레이커에 세지 않음
    # 라우터가 provider를 부르기 전에 내는 실패. 브레이커에 세지 않는다.
    "breaker_open",
    "queue_timeout",
    # 요청이 쓰는 기능을 그 후보가 처리하지 못함. 다음 후보로 넘기고 브레이커에 세지 않는다.
    "unsupported",
]


class ProviderError(Exception):
    def __init__(self, error_class: ErrorClass, detail: str = "", status_code: int | None = None):
        super().__init__(f"{error_class}: {detail}")
        self.error_class = error_class
        self.detail = detail
        self.status_code = status_code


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


class ChatRequest(BaseModel):
    """Ollama /api/chat 요청 모양. 모르는 필드도 그대로 보존해 상류로 넘긴다."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[dict[str, Any]]
    stream: bool = True
    format: dict[str, Any] | str | None = None
    options: dict[str, Any] | None = None

    def system_prompt(self) -> str:
        return "\n".join(
            str(m.get("content", "")) for m in self.messages if m.get("role") == "system"
        )

    def images(self) -> list[str]:
        return [img for m in self.messages for img in (m.get("images") or [])]

    @property
    def uses_images(self) -> bool:
        return bool(self.images())

    @property
    def uses_json_schema(self) -> bool:
        return isinstance(self.format, dict)


class Chunk(BaseModel):
    """provider 중립 스트림 조각."""

    content: str = ""
    thinking: str = ""
    done: bool = False
    done_reason: str | None = None
    prompt_tokens: int | None = None
    cached_prompt_tokens: int | None = None  # 프롬프트 캐시 적중분
    output_tokens: int | None = None
    # Ollama 마지막 조각의 duration 값(ms)
    load_ms: float | None = None
    prompt_eval_ms: float | None = None
    eval_ms: float | None = None
    # provider가 경계에서 검증한 원본 조각. Ollama 형식으로 되돌릴 때 손실 없이 쓰기 위함
    raw: BaseModel | None = None


@runtime_checkable
class Provider(Protocol):
    name: str

    def stream_chat(self, req: ChatRequest) -> AsyncGenerator[Chunk, None]:
        """첫 조각 전에 실패하면 ProviderError를 첫 __anext__에서 던진다."""
        ...

    def model_digest(self, model: str) -> str | None:
        """trace에 남길 모델 digest. 요청 경로를 막지 않도록 캐시만 읽는다."""
        ...

    async def aclose(self) -> None: ...
