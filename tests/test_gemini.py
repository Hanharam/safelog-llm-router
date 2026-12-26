import json

import httpx
import pytest

from llmops.config import Settings
from llmops.router.app import create_app, default_routes
from llmops.router.breaker import CircuitBreaker
from llmops.router.providers import (
    ChatRequest,
    GeminiProvider,
    MockProvider,
    OllamaProvider,
    ProviderError,
)
from llmops.router.providers.gemini import to_gemini_request
from llmops.router.routing import Route, Router
from llmops.store import TraceStore

JPEG = "/9j/4AAQ"
PNG = "iVBORw0KGgoAAA"
SCHEMA = {"type": "object", "properties": {"desc": {"type": "string"}}, "required": ["desc"]}
REQ = {
    "model": "qwen3-vl:4b-instruct",
    "messages": [
        {"role": "system", "content": "현장 사진을 묘사하라"},
        {"role": "user", "content": "이 사진", "images": [JPEG]},
    ],
    "format": SCHEMA,
    "options": {"num_ctx": 4096, "num_predict": 256, "temperature": 0.2, "top_p": 0.9},
}


def sse(*events: dict) -> bytes:
    return b"".join(f"data: {json.dumps(e)}\r\n\r\n".encode() for e in events)


def text_event(text: str, thought: bool = False) -> dict:
    return {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": text, "thought": thought}]}}
        ]
    }


def final_event(text: str = "", finish: str = "STOP", **usage) -> dict:
    return {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": finish}
        ],
        "usageMetadata": usage or {"promptTokenCount": 7, "candidatesTokenCount": 3},
    }


def ok_response(*events: dict) -> httpx.Response:
    return httpx.Response(200, content=sse(*events), headers={"content-type": "text/event-stream"})


class Upstream:
    """정해 둔 응답을 차례로 돌려주고 받은 요청을 모아 두는 가짜 Gemini."""

    def __init__(self, *responses: httpx.Response | Exception):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(r, Exception):
            raise r
        return r

    def provider(self, penalty: bool = True) -> GeminiProvider:
        return GeminiProvider(
            "k", retry_delays=(0.0, 0.0), transport=httpx.MockTransport(self), penalty=penalty
        )


async def collect(provider: GeminiProvider, req: dict = REQ) -> list:
    return [c async for c in provider.stream_chat(ChatRequest.model_validate(req))]


async def first_error(provider: GeminiProvider, req: dict = REQ) -> ProviderError:
    with pytest.raises(ProviderError) as e:
        await collect(provider, req)
    return e.value


# --- 요청 변환 ---


def test_request_conversion():
    body = to_gemini_request(ChatRequest.model_validate(REQ))
    assert body["systemInstruction"] == {"parts": [{"text": "현장 사진을 묘사하라"}]}
    [content] = body["contents"]
    assert content["role"] == "user"
    assert content["parts"] == [
        {"inline_data": {"mime_type": "image/jpeg", "data": JPEG}},
        {"text": "이 사진"},
    ]
    cfg = body["generationConfig"]
    assert cfg["responseMimeType"] == "application/json"
    assert cfg["responseJsonSchema"] == SCHEMA
    assert cfg["maxOutputTokens"] == 256
    assert cfg["temperature"] == 0.2 and cfg["topP"] == 0.9
    assert "num_ctx" not in json.dumps(cfg)


def test_request_conversion_roles_and_image_types():
    req = ChatRequest.model_validate(
        {
            "model": "m",
            "messages": [
                {"role": "user", "content": "", "images": [PNG]},
                {"role": "assistant", "content": "고양이"},
                {"role": "user", "content": "더"},
            ],
            "format": "json",
            "options": {"num_predict": -1},
        }
    )
    body = to_gemini_request(req)
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["contents"][0]["parts"] == [
        {"inline_data": {"mime_type": "image/png", "data": PNG}}
    ]
    assert "systemInstruction" not in body
    assert body["generationConfig"] == {"responseMimeType": "application/json"}


def test_unknown_role_is_unsupported():
    req = ChatRequest.model_validate({"model": "m", "messages": [{"role": "tool", "content": "x"}]})
    with pytest.raises(ProviderError) as e:
        to_gemini_request(req)
    assert e.value.error_class == "unsupported"


# --- 응답 변환 ---


async def test_stream_converts_sse_to_chunks():
    up = Upstream(
        ok_response(
            text_event('{"desc":'),
            final_event(
                '"헬멧"}',
                promptTokenCount=258,
                cachedContentTokenCount=0,
                candidatesTokenCount=5,
                thoughtsTokenCount=40,
            ),
        )
    )
    chunks = await collect(up.provider(), {**REQ, "model": "gemini-x"})

    assert "".join(c.content for c in chunks) == '{"desc":"헬멧"}'
    final = chunks[-1]
    assert final.done and final.done_reason == "stop"
    assert final.prompt_tokens == 258 and final.cached_prompt_tokens == 0
    assert final.output_tokens == 45
    assert all(not c.done for c in chunks[:-1])

    [r] = up.requests
    assert r.url.path.endswith("/models/gemini-x:streamGenerateContent")
    assert r.url.params["alt"] == "sse"
    assert r.headers["x-goog-api-key"] == "k"
    assert json.loads(r.content) == to_gemini_request(ChatRequest.model_validate(REQ))


async def test_penalty_dropped_when_model_lacks_it():
    # SafeLog 사진 묘사 요청은 presence_penalty를 보낸다. 지원하지 않는 모델에 그대로 보내면 400이라
    # 폴백이 전부 실패했다.
    opts = {**REQ["options"], "presence_penalty": 1.5, "frequency_penalty": 0.5}
    up = Upstream(ok_response(final_event("{}")))
    await collect(up.provider(penalty=False), {**REQ, "options": opts})

    cfg = json.loads(up.requests[0].content)["generationConfig"]
    assert "presencePenalty" not in cfg and "frequencyPenalty" not in cfg
    assert cfg["temperature"] == 0.2 and cfg["topP"] == 0.9


async def test_thought_parts_become_thinking():
    up = Upstream(ok_response(text_event("생각", thought=True), final_event("답")))
    chunks = await collect(up.provider())
    assert "".join(c.thinking for c in chunks) == "생각"
    assert "".join(c.content for c in chunks) == "답"


async def test_max_tokens_maps_to_length():
    up = Upstream(ok_response(final_event("잘", finish="MAX_TOKENS")))
    chunks = await collect(up.provider())
    assert chunks[-1].done_reason == "length"


async def test_stream_without_finish_reason_is_disconnect():
    up = Upstream(ok_response(text_event("a")))
    err = await first_error(up.provider())
    assert err.error_class == "server_disconnect"


async def test_blocked_prompt_is_client_error():
    up = Upstream(ok_response({"promptFeedback": {"blockReason": "SAFETY"}}))
    err = await first_error(up.provider())
    assert err.error_class == "client_error"


# --- 실패 분류와 재시도 ---


async def test_429_is_retried_then_succeeds():
    up = Upstream(httpx.Response(429), ok_response(final_event("ok")))
    chunks = await collect(up.provider())
    assert chunks[-1].done
    assert len(up.requests) == 2


async def test_5xx_gives_up_after_retries():
    up = Upstream(httpx.Response(503))
    err = await first_error(up.provider())
    assert err.error_class == "http_5xx" and err.status_code == 503
    assert len(up.requests) == 3


def _error(code: int, status: str, reason: str | None = None) -> httpx.Response:
    details = [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason}]
    body = {"error": {"code": code, "message": "x", "status": status}}
    if reason:
        body["error"]["details"] = details
    return httpx.Response(code, json=body)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (_error(400, "INVALID_ARGUMENT"), "client_error"),
        (_error(404, "NOT_FOUND"), "client_error"),
        (_error(400, "INVALID_ARGUMENT", "API_KEY_INVALID"), "provider_error"),
        (_error(403, "PERMISSION_DENIED"), "provider_error"),
        (httpx.Response(400, text="not json"), "client_error"),
    ],
)
async def test_error_classification_without_retry(response, expected):
    up = Upstream(response)
    err = await first_error(up.provider())
    assert err.error_class == expected
    assert len(up.requests) == 1


async def test_connect_error_is_connect_refused():
    up = Upstream(httpx.ConnectError("refused"))
    err = await first_error(up.provider())
    assert err.error_class == "connect_refused"
    assert len(up.requests) == 1


async def test_error_event_in_stream_is_provider_error():
    up = Upstream(
        ok_response({"error": {"code": 500, "message": "internal", "status": "INTERNAL"}})
    )
    err = await first_error(up.provider())
    assert err.error_class == "provider_error"


# --- 라우팅 ---


@pytest.fixture
def store():
    s = TraceStore(":memory:")
    yield s
    s.close()


def client_for(routes, store):
    app = create_app(Settings(), router=Router(routes), store=store)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://router")


async def test_ollama_down_falls_back_to_gemini(store):
    ollama = MockProvider("ollama", mode="connect_refused")
    up = Upstream(ok_response(text_event('{"desc":'), final_event('"헬멧"}')))
    routes = [Route(ollama), Route(up.provider(), model="gemini-x")]
    async with client_for(routes, store) as c:
        r = await c.post("/api/chat", json={**REQ, "stream": False})

    assert r.status_code == 200
    out = r.json()
    assert json.loads(out["message"]["content"]) == {"desc": "헬멧"}
    assert out["done"] is True and out["prompt_eval_count"] == 7 and out["eval_count"] == 3
    assert up.requests[0].url.path.endswith("/models/gemini-x:streamGenerateContent")
    [t] = store.list_traces()
    assert t["requested_model"] == REQ["model"]
    assert t["served_provider"] == "gemini" and t["served_model"] == "gemini-x"
    assert t["fallback_from"] == "ollama"
    assert [(a["provider"], a["result"]) for a in t["attempts"]] == [
        ("ollama", "connect_refused"),
        ("gemini", "ok"),
    ]


async def test_route_without_capability_is_skipped(store):
    text_only = MockProvider("text_only")
    vision = MockProvider("vision")
    routes = [Route(text_only, vision=False), Route(vision)]
    async with client_for(routes, store) as c:
        r = await c.post("/api/chat", json=REQ)
    assert r.headers["x-router-provider"] == "vision"
    assert text_only.calls == 0
    [t] = store.list_traces()
    assert [(a["provider"], a["result"]) for a in t["attempts"]] == [
        ("text_only", "unsupported"),
        ("vision", "ok"),
    ]
    assert t["fallback_from"] is None


async def test_unsupported_from_provider_falls_back_without_breaker(store):
    up = Upstream(ok_response(final_event("ok")))
    gemini_breaker = CircuitBreaker(failures=1)
    other = MockProvider("other")
    routes = [Route(up.provider(), gemini_breaker), Route(other)]
    tool_req = {"model": "m", "messages": [{"role": "tool", "content": "x"}]}
    async with client_for(routes, store) as c:
        r = await c.post("/api/chat", json=tool_req)
    assert r.headers["x-router-provider"] == "other"
    assert up.requests == []
    assert gemini_breaker.state == "closed"


async def test_route_without_capability_still_takes_plain_requests(store):
    text_only = MockProvider("text_only")
    routes = [Route(text_only, vision=False, json_schema=False)]
    plain = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    async with client_for(routes, store) as c:
        r = await c.post("/api/chat", json=plain)
    assert r.status_code == 200 and text_only.calls == 1


async def test_no_capable_route_is_400(store):
    routes = [Route(MockProvider("a"), json_schema=False), Route(MockProvider("b"), vision=False)]
    async with client_for(routes, store) as c:
        r = await c.post("/api/chat", json=REQ)
    assert r.status_code == 400
    [t] = store.list_traces()
    assert t["error_class"] == "unsupported"


async def test_unsupported_does_not_hide_earlier_failure(store):
    routes = [
        Route(MockProvider("a", mode="connect_refused")),
        Route(MockProvider("b"), vision=False),
    ]
    async with client_for(routes, store) as c:
        r = await c.post("/api/chat", json=REQ)
    assert r.status_code == 502
    [t] = store.list_traces()
    assert t["error_class"] == "connect_refused"


async def test_gemini_route_only_with_api_key():
    ollama = OllamaProvider()
    try:
        # .env에 CLOVA 키가 있어도 결과가 같도록 끈다.
        without = default_routes(Settings(gemini_api_key=None, clova_api_key=None), ollama)
        with_key = default_routes(
            Settings(gemini_api_key="k", gemini_model="gemini-x", clova_api_key=None), ollama
        )
        assert [r.provider.name for r in without] == ["ollama"]
        assert [r.provider.name for r in with_key] == ["ollama", "gemini"]
        assert with_key[1].model == "gemini-x"
        with pytest.raises(ValueError):
            default_routes(
                Settings(gemini_api_key="k", gemini_model=None, clova_api_key=None), ollama
            )
    finally:
        for r in with_key:
            await r.provider.aclose()
