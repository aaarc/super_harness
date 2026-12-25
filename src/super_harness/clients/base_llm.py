"""Request one complete Chat Completions answer from the configured model."""

import asyncio
from typing import Any

import httpx

from super_harness.config import Settings
from super_harness.core.token_counter import usage_for_call
from super_harness.core.usage import TokenUsage


class UnknownModelError(ValueError):
    status_code = 400


class BaseLLMClient:
    """Reuse the caller's AsyncClient across generations."""

    def __init__(self, settings: Settings, http: httpx.AsyncClient) -> None:
        self.settings = settings
        self.http = http
        self.url = str(settings.llm_base_url).rstrip("/") + "/chat/completions"
        self.timeout = httpx.Timeout(
            settings.llm_read_timeout, connect=settings.llm_connect_timeout
        )
        self.headers = {}
        if settings.llm_api_key:
            key = settings.llm_api_key.get_secret_value()
            self.headers["Authorization"] = f"Bearer {key}"

    async def generate(
        self, request: dict[str, Any]
    ) -> tuple[dict[str, Any], TokenUsage]:
        """Return one full candidate and its usage, without evaluating it."""
        model = self.settings.llm_model
        names = (model, self.settings.public_model_name, "super-harness")
        if request.get("model") not in names:
            raise UnknownModelError("Unknown model. Check PUBLIC_MODEL_NAME.")

        # Keep the original request intact for later evaluation and streaming.
        body = request.copy()
        body["model"] = model
        body["stream"] = False
        body.pop("stream_options", None)

        response = await self._post(body)
        answer = _read_answer(response)
        answer["model"] = model

        # A fallback token count can load a vocabulary. Keep the event loop free.
        usage = await asyncio.to_thread(usage_for_call, body, answer, role="base_llm")
        return answer, usage

    async def _post(self, body: dict[str, Any]) -> httpx.Response:
        """Retry connection failures and rate limits, and at most one server error."""
        retries_left = self.settings.llm_max_retries
        delay = self.settings.llm_retry_backoff
        while True:
            try:
                response = await self.http.post(
                    self.url, json=body, headers=self.headers, timeout=self.timeout
                )
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if not retries_left:
                    raise
            else:
                if response.is_server_error:
                    retries_left = min(retries_left, 1)
                elif response.status_code != 429:
                    return response.raise_for_status()
                if not retries_left:
                    response.raise_for_status()

            await asyncio.sleep(delay)
            delay *= 2
            retries_left -= 1


def _read_answer(response: httpx.Response) -> dict[str, Any]:
    """Check only the fields needed to read and count an answer."""
    try:
        answer = response.json()
    except ValueError as error:
        raise httpx.RemoteProtocolError("Expected a JSON response.") from error

    if not isinstance(answer, dict):
        raise httpx.RemoteProtocolError("Expected a JSON object.")
    choices = answer.get("choices")
    if not isinstance(choices, list) or not choices:
        raise httpx.RemoteProtocolError("Missing chat completion choices.")
    for choice in choices:
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            raise httpx.RemoteProtocolError("Missing chat completion message.")
    return answer
