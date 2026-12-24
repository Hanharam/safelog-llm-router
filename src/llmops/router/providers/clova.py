"""CLOVA Studio provider: Ollama /api/chat 요청을 Chat Completions v3 스트리밍 요청으로 바꿔 보내고,
응답(SSE)을 Chunk 스트림으로 돌려준다.

모델마다 받는 입력이 다르다. 이미지 모델(HCX-005)은 이미지를 받지만 JSON 스키마를 받지 않고, 추론 모델
(HCX-007)은 JSON 스키마를 받지만 이미지를 받지 않는다. 어느 쪽인지는 생성자 인자 reasoning으로 받는다.
CLOVA가 받지 못하는 요청(값 범위 밖, 지원하지 않는 스키마 키워드 등)은 값을 잘라 맞추지 않고 unsupported로
올려 다음 후보로 넘긴다. 잘라 맞추면 요청한 것과 다른 출력이 나오기 때문이다.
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

CLOVA_URL = "https://clovastudio.stream.ntruss.com"

# Ollama options 키 → (CLOVA 키, 최소, 최대, 최소값 포함 여부). 범위는 CLOVA 문서 기준이고 최대값은 포함한다.
_OPTIONS: dict[str, tuple[str, float, float, bool]] = {
    "temperature": ("temperature", 0.0, 1.0, True),
    "top_p": ("topP", 0.0, 1.0, False),
    "top_k": ("topK", 0, 128, True),
    "repeat_penalty": ("repetitionPenalty", 0.0, 2.0, False),
    "seed": ("seed", 0, 4294967295, True),
}

# Structured Outputs 문서에 있는 키워드. 그 밖의 키워드($ref, pattern 등)는 받지 않는다고 본다.
_SCHEMA_KEYWORDS = {
    "type",
    "properties",
    "required",
    "items",
    "enum",
    "anyOf",
    "format",
    "minimum",
    "maximum",
    "minItems",
    "maxItems",
    "description",
}

# 요청은 맞지만 이 모델이 처리하지 못한다는 오류 코드. 다른 후보는 처리할 수 있다.
_UNSUPPORTED_CODES = {"40009", "40055", "40060", "40063", "40084"}

_MAX_IMAGES = 5


class _Camel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel)


class ClovaStatus(_Camel):
    code: str
    message: str = ""


class ClovaErrorBody(_Camel):
    status: ClovaStatus


class ClovaMessage(_Camel):
    content: str = ""
    thinking_content: str = ""


class ClovaCompletionDetails(_Camel):
    thinking_tokens: int | None = None


class ClovaUsage(_Camel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    completion_tokens_details: ClovaCompletionDetails | None = None


class ClovaEvent(_Camel):
    """SSE data 한 줄. token·result 이벤트는 message를, 오류 이벤트는 status를 담는다."""

    message: ClovaMessage | None = None
    finish_reason: str | None = None
    usage: ClovaUsage | None = None
    status: ClovaStatus | None = None


def _check_schema(node: Any) -> None:
    if isinstance(node, list):
        for item in node:
            _check_schema(item)
        return
    if not isinstance(node, dict):
        return
    if unknown := set(node) - _SCHEMA_KEYWORDS:
        raise ProviderError("unsupported", f"clova: schema keywords {sorted(unknown)}")
    for key in ("items", "anyOf"):
        if key in node:
            _check_schema(node[key])
    for prop in (node.get("properties") or {}).values():
        _check_schema(prop)


def _options(opts: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for src, (dst, lo, hi, lo_inclusive) in _OPTIONS.items():
        if (v := opts.get(src)) is None:
            continue
        if not ((v >= lo if lo_inclusive else v > lo) and v <= hi):
            raise ProviderError("unsupported", f"clova: {src}={v} out of range")
        out[dst] = v
    if stop := opts.get("stop"):
        out["stop"] = stop
    return out


def _content(text: str, images: list[str]) -> str | list[dict[str, Any]]:
    if not images:
        return text
    if len(images) > 1:
        raise ProviderError("unsupported", "clova: more than one image in a message")
    # 이미지를 글보다 앞에 둔다. 문서 예시의 순서다.
    parts: list[dict[str, Any]] = [{"type": "image_url", "dataUri": {"data": images[0]}}]
    if text:
        parts.append({"type": "text", "text": text})
    return parts


def to_clova_request(req: ChatRequest, reasoning: bool = False) -> dict[str, Any]:
    """reasoning=True면 추론 모델 요청으로 만든다. 출력 한도 키가 다르고, 추론은 끈다.
    추론은 Structured Outputs·stop과 같이 쓸 수 없고, Ollama 요청에는 추론을 켜 달라는 뜻이 없다."""
    system: list[str] = []
    messages: list[dict[str, Any]] = []
    for m in req.messages:
        role = m.get("role")
        text = str(m.get("content") or "")
        if role == "system":
            system.append(text)
            continue
        if role not in ("user", "assistant"):
            raise ProviderError("unsupported", f"clova: message role {role!r}")
        messages.append({"role": role, "content": _content(text, m.get("images") or [])})
    if len(req.images()) > _MAX_IMAGES:
        raise ProviderError("unsupported", f"clova: more than {_MAX_IMAGES} images")
    # system 메시지는 요청에 하나만 허용된다.
    if system:
        messages.insert(0, {"role": "system", "content": "\n".join(system)})

    opts = req.options or {}
    body: dict[str, Any] = {"messages": messages, **_options(opts)}
    # Ollama는 0 이하를 "제한 없음"으로 쓴다.
    if (n := opts.get("num_predict")) is not None and n > 0:
        body["maxCompletionTokens" if reasoning else "maxTokens"] = n
    match req.format:
        case None:
            pass
        case dict() as schema if reasoning:
            _check_schema(schema)
            body["responseFormat"] = {"type": "json", "schema": schema}
        case _:
            raise ProviderError("unsupported", "clova: format needs the reasoning model's schema")
    if reasoning:
        body["thinking"] = {"effort": "none"}
    return body


def classify_status(status: int, body: bytes) -> ProviderError:
    text = body.decode(errors="replace")[:500]
    try:
        code = ClovaErrorBody.model_validate_json(body).status.code
    except ValidationError:
        code = None
    match status:
        case 429:
            return ProviderError("http_429", text, status)
        case s if s >= 500:
            return ProviderError("http_5xx", text, status)
        # 키 문제는 요청 쪽 잘못이 아니라 우리 설정 문제라 provider 실패로 센다.
        case 401 | 403:
            return ProviderError("provider_error", text, status)
        case _ if code in _UNSUPPORTED_CODES:
            return ProviderError("unsupported", text, status)
        case _:
            return ProviderError("client_error", text, status)


def done_chunk(finish_reason: str, usage: ClovaUsage | None) -> Chunk:
    usage = usage or ClovaUsage()
    return Chunk(
        done=True,
        done_reason=finish_reason,
        prompt_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
    )


async def _read_sse(resp: httpx.Response) -> AsyncGenerator[Chunk, None]:
    event = ""
    async for line in resp.aiter_lines():
        if line.startswith("event:"):
            event = line.removeprefix("event:").strip()
            continue
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        try:
            parsed = ClovaEvent.model_validate_json(data)
        except ValidationError as e:
            raise ProviderError("provider_error", f"bad sse data: {data[:200]}") from e
        match event:
            case "token":
                msg = parsed.message or ClovaMessage()
                if msg.content or msg.thinking_content:
                    yield Chunk(content=msg.content, thinking=msg.thinking_content)
            # result 이벤트의 message는 지금까지 보낸 token을 모은 전체 출력이라 내보내지 않는다.
            case "result":
                yield done_chunk(parsed.finish_reason or "stop", parsed.usage)
                return
            case _ if parsed.status is not None:
                status = parsed.status
                raise ProviderError("provider_error", f"{status.code}: {status.message}")
            # signal 등 출력이 없는 이벤트
            case _:
                pass
    raise ProviderError("server_disconnect", "stream ended without result event")


class ClovaProvider:
    def __init__(
        self,
        api_key: str,
        name: str = "clova",
        reasoning: bool = False,
        base_url: str = CLOVA_URL,
        connect_timeout: float = 3.0,
        read_timeout: float = 300.0,
        retry_delays: tuple[float, ...] = (0.5, 1.0),
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.name = name
        self.reasoning = reasoning
        timeout = httpx.Timeout(read_timeout, connect=connect_timeout)
        self.client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}", "Accept": "text/event-stream"},
            timeout=timeout,
            transport=transport,
        )
        self.retry_delays = retry_delays

    async def stream_chat(self, req: ChatRequest) -> AsyncGenerator[Chunk, None]:
        body = to_clova_request(req, self.reasoning)
        path = f"/v3/chat-completions/{req.model}"
        try:
            # 429와 5xx는 첫 조각 전에만 다시 보낸다. 조각을 보낸 뒤 다시 보내면 출력이 겹친다.
            for delay in (*self.retry_delays, None):
                async with self.client.stream("POST", path, json=body) as resp:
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
