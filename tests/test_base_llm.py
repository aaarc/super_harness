import json
import os
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from pydantic import SecretStr

from super_harness.clients.base_llm import BaseLLMClient, UnknownModelError
from super_harness.config import Settings

pytestmark = pytest.mark.anyio

ANSWER = {
    "model": "upstream-alias",
    "choices": [{"message": {"content": "408"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13},
}


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.casefold() in Settings.model_fields:
            monkeypatch.delenv(name)
    return Settings(
        llm_base_url="http://localhost:1234/v1/",
        llm_model="local-model",
        public_model_name="my-alias",
        llm_context_window=8192,
        llm_retry_backoff=0,
    )


@pytest.mark.parametrize("model", ["my-alias", "super-harness", "local-model"])
async def test_generate_preserves_the_request(settings: Settings, model: str) -> None:
    request = {
        "model": model,
        "messages": [{"role": "user", "content": "17 × 24?"}],
        "tools": [{"type": "function", "function": {"name": "calculator"}}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "provider_option": 42,
    }
    server = Mock(return_value=httpx.Response(200, json=ANSWER))
    async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
        answer, usage = await BaseLLMClient(settings, http).generate(request)

    sent = server.call_args.args[0]
    assert sent.method == "POST"
    assert str(sent.url) == "http://localhost:1234/v1/chat/completions"
    assert "authorization" not in sent.headers
    expected = {**request, "model": "local-model", "stream": False}
    del expected["stream_options"]
    assert request["model"] == model and request["stream"] is True
    assert json.loads(sent.content) == expected
    assert answer == {**ANSWER, "model": "local-model"}
    assert usage.total_tokens == 13 and not usage.estimated


async def test_tool_call_is_returned_as_received(settings: Settings) -> None:
    settings.llm_api_key = SecretStr("model-key")
    settings.harness_api_key = SecretStr("client-key")
    call = {"id": "call_1", "function": {"name": "lookup", "arguments": "{}"}}
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    choices = [{"message": message, "finish_reason": "tool_calls"}]
    server = Mock(return_value=httpx.Response(200, json={**ANSWER, "choices": choices}))
    async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
        client = BaseLLMClient(settings, http)
        answer, _ = await client.generate({"model": "super-harness"})
    assert server.call_args.args[0].headers["Authorization"] == "Bearer model-key"
    assert answer["choices"] == choices


@pytest.mark.parametrize("body", ["invalid", "[]", "{}", '{"choices":[{}]}'])
async def test_malformed_answer(settings: Settings, body: str) -> None:
    server = Mock(return_value=httpx.Response(200, text=body))
    async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
        with pytest.raises(httpx.RemoteProtocolError):
            await BaseLLMClient(settings, http).generate({"model": "local-model"})
    server.assert_called_once()


async def test_unknown_model_never_reaches_server(settings: Settings) -> None:
    server = Mock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
        with pytest.raises(UnknownModelError) as error:
            await BaseLLMClient(settings, http).generate({"model": "wrong"})
    assert error.value.status_code == 400
    server.assert_not_called()


@pytest.mark.parametrize(
    "status, calls",
    [(400, 1), (401, 1), (404, 1), (429, 3), (500, 2), (503, 2), (599, 2)],
)
async def test_http_retry_limits(settings: Settings, status: int, calls: int) -> None:
    server = Mock(return_value=httpx.Response(status, json={"error": "upstream"}))
    async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
        with pytest.raises(httpx.HTTPStatusError) as error:
            await BaseLLMClient(settings, http).generate({"model": "local-model"})
    assert error.value.response.status_code == status
    assert error.value.response.json() == {"error": "upstream"}
    assert server.call_count == calls


async def test_connection_failure_can_recover(settings: Settings) -> None:
    server = Mock(
        side_effect=[httpx.ConnectError("offline"), httpx.Response(200, json=ANSWER)]
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
        answer, _ = await BaseLLMClient(settings, http).generate(
            {"model": "local-model"}
        )
    assert answer["choices"] == ANSWER["choices"]
    assert server.call_count == 2


async def test_read_timeout_is_never_retried(settings: Settings) -> None:
    server = Mock(side_effect=httpx.ReadTimeout("too slow"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
        with pytest.raises(httpx.ReadTimeout):
            await BaseLLMClient(settings, http).generate({"model": "local-model"})
    server.assert_called_once()
