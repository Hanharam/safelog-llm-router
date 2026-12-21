"""Gemini provider: Ollama /api/chat 요청을 streamGenerateContent(SSE) 요청으로 바꿔 보내고,
응답을 Chunk 스트림으로 돌려준다.

SDK 없이 REST를 httpx로 부른다. 연결·읽기 오류를 Ollama와 같은 ErrorClass로 나누려면 httpx 예외를
직접 받아야 하기 때문이다. 429와 5xx는 첫 조각을 내보내기 전에만 지수 백오프로 다시 보낸다. 조각을
내보낸 뒤 다시 보내면 출력이 겹친다. 응답 JSON은 경계에서 Pydantic으로 검증하고 쓰지 않는 필드는 버린다.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncGenerator
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic.alias_generators import to_camel

from .base import ChatRequest, Chunk, ProviderError, classify_transport_error

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"

# base64 앞부분으로 이미지 형식을 판별한다. Ollama 요청에는 MIME 정보가 없다.
_IMAGE_PREFIXES = {
    "/9j/": "image/jpeg",
    "iVBORw0KGgo": "image/png",
    "R0lGOD": "image/gif",
    "UklGR": "image/webp",
}

# Ollama options 키 → Gemini generationConfig 키. 값 변환 없이 그대로 옮기는 것만.
_OPTIONS = {
    "temperature": "temperature",
    "top_p": "topP",
    "top_k": "topK",
    "seed": "seed",
    "stop": "stopSequences",
    "presence_penalty": "presencePenalty",
    "frequency_penalty": "frequencyPenalty",
}

_PENALTIES = {"presence_penalty", "frequency_penalty"}

_ROLES = {"user": "user", "assistant": "model"}


class _Camel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel)


class GeminiPart(_Camel):
    text: str = ""
    thought: bool = False


class GeminiContent(_Camel):
    parts: list[GeminiPart] = []


class GeminiCandidate(_Camel):
    content: GeminiContent | None = None
    finish_reason: str | None = None


class GeminiUsage(_Camel):
    prompt_token_count: int | None = None
    cached_content_token_count: int | None = None
    candidates_token_count: int | None = None
    thoughts_token_count: int | None = None


class GeminiPromptFeedback(_Camel):
    block_reason: str | None = None


class GeminiErrorDetail(_Camel):
    reason: str | None = None


class GeminiError(_Camel):
    code: int | None = None
    message: str = ""
    status: str | None = None
    details: list[GeminiErrorDetail] = []


class GeminiErrorBody(_Camel):
    error: GeminiError


class GeminiResponse(_Camel):
    candidates: list[GeminiCandidate] = []
    prompt_feedback: GeminiPromptFeedback | None = None
    usage_metadata: GeminiUsage | None = None
    error: GeminiError | None = None


def image_mime(b64: str) -> str:
    for prefix, mime in _IMAGE_PREFIXES.items():
        if b64.startswith(prefix):
            return mime
    return "image/jpeg"


def to_gemini_request(req: ChatRequest, penalty: bool = True) -> dict[str, Any]:
    """penalty=False면 presence·frequency penalty를 뺀다. 지원하지 않는 모델은 요청 전체를 400으로
    거절하는데, penalty는 샘플링 힌트라 빼고 보내도 응답 형식이 바뀌지 않는다."""
    system: list[str] = []
    contents: list[dict[str, Any]] = []
    for m in req.messages:
        role = m.get("role")
        text = str(m.get("content") or "")
        if role == "system":
            system.append(text)
            continue
        if role not in _ROLES:
            raise ProviderError("unsupported", f"gemini: message role {role!r}")
        # 이미지를 글보다 앞에 둔다. 이미지 하나에 지시문이 붙는 요청에서 Gemini가 권하는 순서다.
        parts: list[dict[str, Any]] = [
            {"inline_data": {"mime_type": image_mime(img), "data": img}}
            for img in m.get("images") or []
        ]
        if text:
            parts.append({"text": text})
        contents.append({"role": _ROLES[role], "parts": parts})

    config: dict[str, Any] = {}
    opts = req.options or {}
    for src, dst in _OPTIONS.items():
        if opts.get(src) is not None and (penalty or src not in _PENALTIES):
            config[dst] = opts[src]
    # Ollama는 0 이하를 "제한 없음"으로 쓴다.
    if (n := opts.get("num_predict")) is not None and n > 0:
        config["maxOutputTokens"] = n
    if req.format is not None:
        config["responseMimeType"] = "application/json"
        if isinstance(req.format, dict):
            config["responseJsonSchema"] = req.format

    body: dict[str, Any] = {"contents": contents}
    if system:
        body["systemInstruction"] = {"parts": [{"text": "\n".join(system)}]}
    if config:
        body["generationConfig"] = config
    return body


def classify_status(status: int, body: bytes) -> ProviderError:
    text = body.decode(errors="replace")[:500]
    try:
        reasons = {d.reason for d in GeminiErrorBody.model_validate_json(body).error.details}
    except ValidationError:
        reasons = set()
    match status:
        case 429:
            return ProviderError("http_429", text, status)
        case s if s >= 500:
            return ProviderError("http_5xx", text, status)
        # 키 문제는 요청 쪽 잘못이 아니라 우리 설정 문제라 provider 실패로 센다.
        # 잘못된 키는 400 INVALID_ARGUMENT로 오므로 reason으로 가린다.
        case 401 | 403:
            return ProviderError("provider_error", text, status)
        case _ if "API_KEY_INVALID" in reasons:
            return ProviderError("provider_error", text, status)
        case _:
            return ProviderError("client_error", text, status)


def done_reason(finish_reason: str) -> str:
    match finish_reason:
        case "STOP":
            return "stop"
        case "MAX_TOKENS":
            return "length"
        case other:
            return other.lower()


def _sum(*counts: int | None) -> int | None:
    present = [c for c in counts if c is not None]
    return sum(present) if present else None


def done_chunk(finish_reason: str, usage: GeminiUsage | None) -> Chunk:
    usage = usage or GeminiUsage()
    return Chunk(
        done=True,
        done_reason=done_reason(finish_reason),
        prompt_tokens=usage.prompt_token_count,
        cached_prompt_tokens=usage.cached_content_token_count,
        # thinking 토큰도 출력 토큰으로 과금된다. Ollama eval_count도 thinking을 포함한다.
        output_tokens=_sum(usage.candidates_token_count, usage.thoughts_token_count),
    )


async def _read_sse(resp: httpx.Response) -> AsyncGenerator[Chunk, None]:
    finish: str | None = None
    usage: GeminiUsage | None = None
    async for line in resp.aiter_lines():
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        try:
            parsed = GeminiResponse.model_validate_json(data)
        except ValidationError as e:
            raise ProviderError("provider_error", f"bad sse data: {data[:200]}") from e
        if parsed.error is not None:
            raise ProviderError("provider_error", parsed.error.message, parsed.error.code)
        if parsed.prompt_feedback and parsed.prompt_feedback.block_reason:
            reason = parsed.prompt_feedback.block_reason
            raise ProviderError("client_error", f"gemini: prompt blocked ({reason})")
        usage = parsed.usage_metadata or usage
        if not parsed.candidates:
            continue
        cand = parsed.candidates[0]
        parts = cand.content.parts if cand.content else []
        content = "".join(p.text for p in parts if not p.thought)
        thinking = "".join(p.text for p in parts if p.thought)
        if content or thinking:
            yield Chunk(content=content, thinking=thinking)
        finish = cand.finish_reason or finish
    if finish is None:
        raise ProviderError("server_disconnect", "stream ended without finishReason")
    yield done_chunk(finish, usage)


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        base_url: str = GEMINI_URL,
        connect_timeout: float = 3.0,
        read_timeout: float = 300.0,
        retry_delays: tuple[float, ...] = (0.5, 1.0),
        transport: httpx.AsyncBaseTransport | None = None,
        penalty: bool = True,
    ):
        timeout = httpx.Timeout(read_timeout, connect=connect_timeout)
        self.client = httpx.AsyncClient(
            base_url=base_url,
            headers={"x-goog-api-key": api_key},
            timeout=timeout,
            transport=transport,
        )
        self.retry_delays = retry_delays
        self.penalty = penalty

    async def stream_chat(self, req: ChatRequest) -> AsyncGenerator[Chunk, None]:
        body = to_gemini_request(req, self.penalty)
        path = f"/models/{req.model}:streamGenerateContent"
        try:
            for delay in (*self.retry_delays, None):
                async with self.client.stream(
                    "POST", path, params={"alt": "sse"}, json=body
                ) as resp:
                    if resp.status_code < 400:
                        async for chunk in _read_sse(resp):
                            yield chunk
                        return
                    err = classify_status(resp.status_code, await resp.aread())
                match err.error_class:
                    case "http_429" | "http_5xx" if delay is not None:
                        await asyncio.sleep(delay * random.uniform(1.0, 1.5))
                    case _:
                        raise err
        except httpx.TransportError as e:
            raise classify_transport_error(e) from e

    def model_digest(self, model: str) -> str | None:
        return None

    async def aclose(self) -> None:
        await self.client.aclose()
