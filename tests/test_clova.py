import json

import httpx
import pytest

from llmops.config import Settings
from llmops.router.app import create_app, default_routes
from llmops.router.breaker import CircuitBreaker
from llmops.router.providers import (
    ChatRequest,
    ClovaProvider,
    MockProvider,
    OllamaProvider,
    ProviderError,
)
from llmops.router.providers.clova import to_clova_request
from llmops.router.routing import Route, Router
from llmops.store import TraceStore

JPEG = "/9j/4AAQ"
SCHEMA = {"type": "object", "properties": {"desc": {"type": "string"}}, "required": ["desc"]}
PHOTO = {
    "model": "qwen3-vl:4b-instruct",
    "messages": [
        {"role": "system", "content": "현장 사진을 묘사하라"},
        {"role": "system", "content": "한국어로"},
        {"role": "user", "content": "이 사진", "images": [JPEG]},
    ],
    "options": {"num_ctx": 4096, "num_predict": 256, "temperature": 0.2, "top_p": 0.9},
}
TEXT_SCHEMA = {
    "model": "qwen3-vl:4b-instruct",
    "messages": [{"role": "user", "content": "묘사를 JSON으로"}],
    "format": SCHEMA,
    "options": {"num_predict": 256},
}


def sse(*events: tuple[str, dict]) -> bytes:
    return b"".join(
        f"id: {i}\nevent: {name}\ndata: {json.dumps(data)}\n\n".encode()
        for i, (name, data) in enumerate(events)
    )


def token(text: str = "", thinking: str = "") -> tuple[str, dict]:
    message = {"role": "assistant", "content": text}
    if thinking:
        message = {"role": "assistant", "thinkingContent": thinking}
    return "token", {"message": message, "finishReason": None, "usage": None}


def result(full: str = "", finish: str = "stop") -> tuple[str, dict]:
    usage = {"promptTokens": 7, "completionTokens": 3, "totalTokens": 10}
    message = {"role": "assistant", "content": full}
    return "result", {"message": message, "finishReason": finish, "usage": usage}


def ok_response(*events: tuple[str, dict]) -> httpx.Response:
    return httpx.Response(200, content=sse(*events), headers={"content-type": "text/event-stream"})


def error_response(http: int, code: str) -> httpx.Response:
    return httpx.Response(http, json={"status": {"code": code, "message": "x"}})


class Upstream:
    """정해 둔 응답을 차례로 돌려주고 받은 요청을 모아 두는 가짜 CLOVA."""

    def __init__(self, *responses: httpx.Response | Exception):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(r, Exception):
            raise r
        return r

    def provider(self, reasoning: bool = False, name: str = "clova") -> ClovaProvider:
        return ClovaProvider(
            "k",
            name=name,
            reasoning=reasoning,
            retry_delays=(0.0, 0.0),
            transport=httpx.MockTransport(self),
        )


async def collect(provider: ClovaProvider, req: dict = PHOTO) -> list:
    return [c async for c in provider.stream_chat(ChatRequest.model_validate(req))]


async def first_error(provider: ClovaProvider, req: dict = PHOTO) -> ProviderError:
    with pytest.raises(ProviderError) as e:
        await collect(provider, req)
    return e.value


def unsupported(req: dict, reasoning: bool = False) -> bool:
    try:
        to_clova_request(ChatRequest.model_validate(req), reasoning)
    except ProviderError as e:
        return e.error_class == "unsupported"
    return False


# --- 요청 변환 ---


def test_photo_request_conversion():
    body = to_clova_request(ChatRequest.model_validate(PHOTO))
    assert body["messages"] == [
        {"role": "system", "content": "현장 사진을 묘사하라\n한국어로"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "dataUri": {"data": JPEG}},
                {"type": "text", "text": "이 사진"},
            ],
        },
    ]
    assert body["maxTokens"] == 256
    assert body["temperature"] == 0.2 and body["topP"] == 0.9
    assert "num_ctx" not in json.dumps(body)
    assert "thinking" not in body and "responseFormat" not in body


def test_schema_request_on_reasoning_model():
    body = to_clova_request(ChatRequest.model_validate(TEXT_SCHEMA), reasoning=True)
    assert body["responseFormat"] == {"type": "json", "schema": SCHEMA}
    assert body["maxCompletionTokens"] == 256 and "maxTokens" not in body
    # 추론은 Structured Outputs와 같이 쓸 수 없다.
    assert body["thinking"] == {"effort": "none"}


def test_schema_is_unsupported_on_vision_model():
    assert unsupported(TEXT_SCHEMA, reasoning=False)
    assert unsupported({**TEXT_SCHEMA, "format": "json"}, reasoning=True)


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"id": {"type": "string", "pattern": "^a"}}},
        {"type": "array", "items": {"$ref": "#/$defs/x"}},
        {"type": "object", "$defs": {}},
    ],
)
def test_unknown_schema_keyword_is_unsupported(schema):
    assert unsupported({**TEXT_SCHEMA, "format": schema}, reasoning=True)


@pytest.mark.parametrize(
    "options",
    [{"temperature": 1.5}, {"top_p": 0}, {"top_k": 200}, {"repeat_penalty": 0}, {"seed": -1}],
)
def test_option_out_of_range_is_unsupported(options):
    assert unsupported({**PHOTO, "options": options})


def test_option_at_inclusive_bound_is_sent():
    body = to_clova_request(
        ChatRequest.model_validate({**PHOTO, "options": {"temperature": 0, "top_p": 1}})
    )
    assert body["temperature"] == 0 and body["topP"] == 1


def test_image_limits_are_unsupported():
    two_in_turn = {"role": "user", "content": "x", "images": [JPEG, JPEG]}
    assert unsupported({**PHOTO, "messages": [two_in_turn]})
    one = {"role": "user", "content": "x", "images": [JPEG]}
    assert unsupported({**PHOTO, "messages": [one] * 6})


def test_unknown_role_is_unsupported():
    assert unsupported({"model": "m", "messages": [{"role": "tool", "content": "x"}]})


# --- 응답 변환 ---


async def test_stream_converts_sse_to_chunks():
    up = Upstream(ok_response(token('{"desc":'), token('"헬멧"}'), result('{"desc":"헬멧"}')))
    chunks = await collect(up.provider(), {**PHOTO, "model": "HCX-005"})

    assert "".join(c.content for c in chunks) == '{"desc":"헬멧"}'
    final = chunks[-1]
    assert final.done and final.done_reason == "stop"
    assert final.prompt_tokens == 7 and final.output_tokens == 3
    assert all(not c.done for c in chunks[:-1])

    [r] = up.requests
    assert r.url.path == "/v3/chat-completions/HCX-005"
    assert r.headers["authorization"] == "Bearer k"
    assert r.headers["accept"] == "text/event-stream"
    assert json.loads(r.content) == to_clova_request(ChatRequest.model_validate(PHOTO))


async def test_thinking_content_becomes_thinking():
    up = Upstream(ok_response(token(thinking="생각"), token("답"), result("답")))
    chunks = await collect(up.provider(reasoning=True), TEXT_SCHEMA)
    assert "".join(c.thinking for c in chunks) == "생각"
    assert "".join(c.content for c in chunks) == "답"


async def test_length_finish_reason():
    up = Upstream(ok_response(token("잘"), result("잘", finish="length")))
    chunks = await collect(up.provider())
    assert chunks[-1].done_reason == "length"


async def test_stream_without_result_is_disconnect():
    up = Upstream(ok_response(token("a")))
    err = await first_error(up.provider())
    assert err.error_class == "server_disconnect"


async def test_error_event_in_stream_is_provider_error():
    up = Upstream(ok_response(("error", {"status": {"code": "50000", "message": "internal"}})))
    err = await first_error(up.provider())
    assert err.error_class == "provider_error"


# --- 실패 분류와 재시도 ---


async def test_429_is_retried_then_succeeds():
    up = Upstream(error_response(429, "42901"), ok_response(token("ok"), result("ok")))
    chunks = await collect(up.provider())
    assert chunks[-1].done
    assert len(up.requests) == 2


async def test_5xx_gives_up_after_retries():
    up = Upstream(error_response(503, "50000"))
    err = await first_error(up.provider())
    assert err.error_class == "http_5xx" and err.status_code == 503
    assert len(up.requests) == 3


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (error_response(400, "40001"), "client_error"),
        (error_response(400, "40003"), "client_error"),
        (error_response(400, "40060"), "unsupported"),
        (error_response(400, "40055"), "unsupported"),
        (error_response(401, "40100"), "provider_error"),
        (error_response(403, "40300"), "provider_error"),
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


# --- 라우팅 ---


@pytest.fixture
def store():
    s = TraceStore(":memory:")
    yield s
    s.close()


def client_for(routes, store):
    app = create_app(Settings(), router=Router(routes), store=store)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://router")


def clova_routes(vision: Upstream, reasoning: Upstream) -> list[Route]:
    return [
        Route(MockProvider("ollama", mode="connect_refused")),
        Route(
            vision.provider(name="clova/v"),
            model="HCX-005",
            vision=True,
            json_schema=False,
        ),
        Route(
            reasoning.provider(reasoning=True, name="clova/r"),
            model="HCX-007",
            vision=False,
            json_schema=True,
        ),
    ]


async def test_photo_falls_back_to_vision_model(store):
    vision = Upstream(ok_response(token("헬멧"), result("헬멧")))
    reasoning = Upstream(ok_response(result()))
    async with client_for(clova_routes(vision, reasoning), store) as c:
        r = await c.post("/api/chat", json={**PHOTO, "stream": False})

    assert r.status_code == 200
    assert r.json()["message"]["content"] == "헬멧"
    assert reasoning.requests == []
    [t] = store.list_traces()
    assert t["served_provider"] == "clova/v" and t["served_model"] == "HCX-005"
    assert [(a["provider"], a["result"]) for a in t["attempts"]] == [
        ("ollama", "connect_refused"),
        ("clova/v", "ok"),
    ]


async def test_text_with_schema_goes_to_reasoning_model(store):
    vision = Upstream(ok_response(result()))
    reasoning = Upstream(ok_response(token('{"desc":"헬멧"}'), result('{"desc":"헬멧"}')))
    async with client_for(clova_routes(vision, reasoning), store) as c:
        r = await c.post("/api/chat", json={**TEXT_SCHEMA, "stream": False})

    assert json.loads(r.json()["message"]["content"]) == {"desc": "헬멧"}
    assert vision.requests == []
    [t] = store.list_traces()
    assert [(a["provider"], a["result"]) for a in t["attempts"]] == [
        ("ollama", "connect_refused"),
        ("clova/v", "unsupported"),
        ("clova/r", "ok"),
    ]


async def test_photo_with_schema_skips_clova(store):
    vision = Upstream(ok_response(result()))
    reasoning = Upstream(ok_response(result()))
    async with client_for(clova_routes(vision, reasoning), store) as c:
        r = await c.post("/api/chat", json={**PHOTO, "format": SCHEMA})

    assert r.status_code == 502
    assert vision.requests == [] and reasoning.requests == []
    [t] = store.list_traces()
    assert t["error_class"] == "connect_refused"


async def test_unsupported_code_falls_back_without_breaker(store):
    breaker = CircuitBreaker(failures=1)
    up = Upstream(error_response(400, "40063"))
    other = MockProvider("other")
    routes = [Route(up.provider(), breaker), Route(other)]
    async with client_for(routes, store) as c:
        r = await c.post("/api/chat", json=PHOTO)
    assert r.headers["x-router-provider"] == "other"
    assert breaker.state == "closed"


async def test_clova_routes_from_settings():
    ollama = OllamaProvider()
    routes: list[Route] = []
    try:
        routes = default_routes(
            Settings(
                gemini_api_key=None,
                clova_api_key="k",
                clova_vision_model="HCX-005",
                clova_reasoning_model="HCX-007",
            ),
            ollama,
        )
        assert [r.model for r in routes[1:]] == ["HCX-005", "HCX-007"]
        assert [(r.vision, r.json_schema) for r in routes[1:]] == [(True, False), (False, True)]
        assert len({r.provider.name for r in routes}) == 3
        with pytest.raises(ValueError):
            default_routes(
                Settings(
                    gemini_api_key=None,
                    clova_api_key="k",
                    clova_vision_model=None,
                    clova_reasoning_model=None,
                ),
                ollama,
            )
    finally:
        for r in routes:
            await r.provider.aclose()
