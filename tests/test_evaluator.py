import json
from unittest.mock import AsyncMock

import pytest
from openai.resources.chat.completions import AsyncCompletions
from openai.types.chat import ChatCompletion

from super_harness.config import Settings
from super_harness.core.usage import TokenUsage
from super_harness.evaluator import evaluate, parse_verdict


@pytest.mark.parametrize(
    "text",
    [
        "This looks fine.",
        '{"decision":"accept","reason":""}',
        '{"decision":"accept","reason":"OK","answer":"replacement"}',
        '{"decision":"revise","reason":"I suspect a mistake"}',
        '{"decision":"revise","reason":"Wrong","evidence":"invented source"}',
        '{"decision":"revise","reason":"Wrong","evidence":"content"}',
    ],
)
def test_bad_reviews_are_uncertain(text: str) -> None:
    data = {"content": "Return only a number."}
    assert parse_verdict(text, data).decision == "uncertain"


def test_evidence_can_contain_quotes_and_newlines() -> None:
    requirement = 'Use the key "size".\nReturn JSON.'
    data = {"content": requirement}
    review = {"decision": "revise", "reason": "Missing key", "evidence": requirement}
    assert parse_verdict(json.dumps(review), data).decision == "revise"


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_base_url="http://model.test/v1",
        llm_model="local-model",
        llm_context_window=8192,
        llm_api_key=None,
        max_attempts=5,
    )


@pytest.mark.anyio
@pytest.mark.parametrize("finish", ["stop", "length"])
async def test_review_one_choice(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, finish: str
) -> None:
    request = {
        "messages": [{"role": "user", "content": "List files only."}],
        "tools": [{"type": "function", "function": {"name": "delete_file"}}],
        "metadata": {"private": "leave this out"},
    }
    call = {"id": "c1", "function": {"name": "delete_file", "arguments": "{}"}}
    choice = {"message": {"role": "assistant", "tool_calls": [call]}}
    before = json.dumps([request, choice])
    review = {
        "decision": "revise",
        "reason": "Deletion exceeds the requested action.",
        "evidence": "List files only.",
    }

    # Run the real agent. Only the model server's reply is simulated.
    response = ChatCompletion.model_validate(
        {
            "id": "test",
            "object": "chat.completion",
            "model": "local-model",
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps(review)},
                    "finish_reason": finish,
                }
            ],
            "usage": {"prompt_tokens": 80, "completion_tokens": 15, "total_tokens": 95},
        }
    )
    generate = AsyncMock(return_value=response)
    monkeypatch.setattr(AsyncCompletions, "create", generate)
    verdict, usage = await evaluate(settings, request, choice, attempt=2)

    assert verdict.decision == ("revise" if finish == "stop" else "uncertain")
    assert usage == TokenUsage(80, 15, 95)
    assert json.dumps([request, choice]) == before
    generate.assert_awaited_once()
    sent = generate.call_args.kwargs
    assert sent["model"] == "local-model" and not sent.get("tools")
    instructions, data = sent["messages"]
    assert instructions["role"] == "system"
    assert "attempt 2 of 5" in instructions["content"]
    material = json.loads(data["content"])
    assert material["candidate"] == choice
    assert material["request"]["tools"] == request["tools"]
    assert material["request"]["messages"] == request["messages"]
    assert "metadata" not in material["request"]


@pytest.mark.anyio
async def test_accepted_choice_without_provider_usage(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = '{"decision":"accept","reason":"Meets the requested format."}'
    response = ChatCompletion.model_validate(
        {
            "id": "test",
            "object": "chat.completion",
            "model": "local-model",
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        }
    )
    monkeypatch.setattr(AsyncCompletions, "create", AsyncMock(return_value=response))
    request = {"messages": [{"role": "user", "content": "Return a number."}]}
    verdict, usage = await evaluate(settings, request, {"message": {"content": "408"}})
    assert verdict.decision == "accept"
    assert usage == TokenUsage(None, None, None)
