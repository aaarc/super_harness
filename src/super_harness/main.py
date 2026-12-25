"""Start the gateway with python -m super_harness.main."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from secrets import compare_digest
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from super_harness.clients.base_llm import BaseLLMClient, UnknownModelError
from super_harness.config import Settings
from super_harness.core.usage import summarize_usage


def error(status: int, message: str) -> JSONResponse:
    kind = "server_error" if status >= 500 else "invalid_request_error"
    return JSONResponse(
        {"error": {"message": message, "type": kind}}, status_code=status
    )


def create_app(settings: Settings) -> FastAPI:
    # Open one HTTP client at startup. Close it when the server stops.
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with httpx.AsyncClient() as http:
            app.state.client = BaseLLMClient(settings, http)
            yield

    app = FastAPI(title="Super Harness", lifespan=lifespan)

    def authorized(request: Request) -> bool:
        key = settings.harness_api_key
        if key is None:
            return True
        header = request.headers.get("Authorization", "")
        scheme, _, token = header.partition(" ")
        return scheme.lower() == "bearer" and compare_digest(
            token.encode(), key.get_secret_value().encode()
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models(request: Request) -> JSONResponse:
        if not authorized(request):
            return error(401, "Missing or invalid API key.")
        model = {
            "id": settings.llm_model,
            "object": "model",
            "created": 0,
            "owned_by": "upstream",
        }
        return JSONResponse({"object": "list", "data": [model]})

    @app.post("/v1/chat/completions")
    async def chat(request: Request, body: dict[str, Any]) -> JSONResponse:
        if not authorized(request):
            return error(401, "Missing or invalid API key.")

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return error(400, "Provide a non-empty messages array.")
        if not all(isinstance(message, dict) for message in messages):
            return error(400, "Each message must be a JSON object.")
        if body.get("stream"):
            return error(400, "Streaming is not available yet. Set stream to false.")

        client: BaseLLMClient = app.state.client
        try:
            answer, usage = await client.generate(body)
        except UnknownModelError as exc:
            return error(exc.status_code, str(exc))
        except httpx.HTTPStatusError as exc:
            return error(
                exc.response.status_code, "The model server rejected the request."
            )
        except httpx.TimeoutException:
            return error(504, "The model server timed out.")
        except httpx.RequestError:
            return error(502, "Could not get a valid response from the model server.")

        if settings.harness_enabled:
            # One generation and no evaluator calls at this stage.
            summary = summarize_usage([usage], [], selected_index=0)
            reported = answer.get("usage")
            if isinstance(reported, dict):
                summary["usage"] = {**reported, **usage.counts()}
            answer.update(summary)

        return JSONResponse(answer)

    @app.exception_handler(RequestValidationError)
    async def invalid_body(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return error(400, "Send a JSON object with model and messages.")

    return app


if __name__ == "__main__":
    settings = Settings()
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )
