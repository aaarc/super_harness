from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

from super_harness.clients.base_llm import BaseLLMClient, UnknownModelError
from super_harness.config import Settings
from super_harness.core.usage import TokenUsage
from super_harness.main import create_app

pytestmark = pytest.mark.anyio
CHAT = "/v1/chat/completions"
BODY = {"model": "super-harness", "messages": [{"role": "user", "content": "Hi"}]}


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_base_url="http://model.test/v1",
        llm_model="local-model",
        llm_context_window=8192,
        harness_api_key=None,
        harness_enabled=True,
    )


@pytest.fixture
def generate(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    # The gateway runs for real. Only the call to the model is simulated.
    answer = {
        "model": "local-model",
        "choices": [{"message": {"role": "assistant", "content": "Hello"}}],
        "usage": {"prompt_tokens_details": {"cached_tokens": 3}},
    }
    mock = AsyncMock(return_value=(answer, TokenUsage(10, 2, 12)))
    monkeypatch.setattr(BaseLLMClient, "generate", mock)
    return mock


@pytest.fixture
async def api(settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings)
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as http:
            yield http


async def test_chat(api: httpx.AsyncClient, generate: AsyncMock) -> None:
    body = {**BODY, "provider_option": 123}
    response = await api.post(CHAT, json=body)
    assert response.status_code == 200
    generate.assert_awaited_once_with(body)

    answer = response.json()
    assert answer["choices"][0]["message"]["content"] == "Hello"
    assert answer["usage"]["total_tokens"] == 12
    assert answer["usage"]["prompt_tokens_details"]["cached_tokens"] == 3
    breakdown = answer["improvement_tokens_consumed"]
    assert breakdown["base_llm"]["total_tokens"] == 12
    assert breakdown["evaluator"]["total_tokens"] == 0
    assert breakdown["overhead_tokens"] == 0


async def test_disabled_harness(
    api: httpx.AsyncClient, settings: Settings, generate: AsyncMock
) -> None:
    settings.harness_enabled = False
    response = await api.post(CHAT, json=BODY)
    assert response.json() == generate.return_value[0]
    assert "improvement_tokens_consumed" not in response.json()


async def test_optional_key(
    api: httpx.AsyncClient, settings: Settings, generate: AsyncMock
) -> None:
    settings.harness_api_key = SecretStr("test-key")
    assert (await api.get("/health")).json() == {"status": "ok"}
    assert (await api.get("/v1/models")).status_code == 401
    api.headers["Authorization"] = "Bearer wrong"
    assert (await api.post(CHAT, json=BODY)).status_code == 401
    generate.assert_not_awaited()

    api.headers["Authorization"] = "Bearer test-key"
    models = (await api.get("/v1/models")).json()
    assert [model["id"] for model in models["data"]] == ["local-model"]
    assert (await api.post(CHAT, json=BODY)).status_code == 200


@pytest.mark.parametrize(
    "body",
    [None, [], {}, {"messages": []}, {"messages": ["hi"]}, {**BODY, "stream": True}],
)
async def test_bad_request(
    api: httpx.AsyncClient, generate: AsyncMock, body: object
) -> None:
    response = await api.post(CHAT, json=body)
    assert response.status_code == 400
    assert response.json()["error"]["message"]
    generate.assert_not_awaited()


@pytest.mark.parametrize(
    "failure,status",
    [
        (UnknownModelError("Unknown model"), 400),
        (httpx.ConnectError("private host"), 502),
        (httpx.ReadTimeout("private host"), 504),
        (
            httpx.HTTPStatusError(
                "private host",
                request=httpx.Request("POST", "http://model.test"),
                response=httpx.Response(429),
            ),
            429,
        ),
    ],
)
async def test_errors(
    api: httpx.AsyncClient, generate: AsyncMock, failure: Exception, status: int
) -> None:
    generate.side_effect = failure
    response = await api.post(CHAT, json=BODY)
    assert response.status_code == status
    assert response.json()["error"]["message"]
    assert "private host" not in response.text
