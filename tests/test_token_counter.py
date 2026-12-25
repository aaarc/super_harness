from typing import Literal

import pytest

from super_harness.core.token_counter import (
    estimate_prompt,
    estimate_text,
    usage_for_call,
)


class FakeEncoding:
    """Count characters to keep the tests deterministic and offline."""

    def __init__(self) -> None:
        self.loaded = False
        self.texts: list[str] = []

    def load(self, name: str) -> "FakeEncoding":
        assert name == "o200k_base"
        self.loaded = True
        return self

    def encode_ordinary(self, text: str) -> list[int]:
        self.texts.append(text)
        return list(range(len(text)))


@pytest.fixture(autouse=True)
def encoder(monkeypatch: pytest.MonkeyPatch) -> FakeEncoding:
    fake = FakeEncoding()
    monkeypatch.setattr("tiktoken.get_encoding", fake.load)
    return fake


@pytest.mark.parametrize("role", ["base_llm", "evaluator"])
@pytest.mark.parametrize(
    "reported",
    [
        {"prompt_tokens": 7, "completion_tokens": 0, "total_tokens": 7},
        {"prompt_tokens": 7, "completion_tokens": 0},
        {"prompt_tokens": 7, "total_tokens": 7},
        {"completion_tokens": 0, "total_tokens": 7},
    ],
)
def test_provider_counts_bypass_encoding(
    encoder: FakeEncoding,
    role: Literal["base_llm", "evaluator"],
    reported: dict[str, int],
) -> None:
    usage = usage_for_call({}, {"usage": reported}, role=role)
    assert usage.prompt_tokens == usage.total_tokens == 7
    assert usage.completion_tokens == 0
    assert not usage.estimated
    assert not encoder.loaded


def test_unknown_evaluator_usage_is_not_zero(encoder: FakeEncoding) -> None:
    usage = usage_for_call({}, {"usage": None}, role="evaluator")
    assert usage.prompt_tokens is usage.completion_tokens is usage.total_tokens is None
    assert not usage.estimated
    assert not encoder.loaded


def test_untrusted_special_tokens_are_ordinary_text() -> None:
    text = "こんにちは <|endoftext|>"
    assert estimate_text(text) == len(text)
    assert estimate_text("") == 0


def test_missing_base_usage_counts_prompt_and_choices(encoder: FakeEncoding) -> None:
    request = {
        "model": "private-model-id",
        "metadata": {"trace": "trace-id"},
        "messages": [{"role": "user", "content": "Find my order"}],
        "tools": [{"type": "function", "function": {"name": "lookup_order"}}],
    }
    expected_prompt = estimate_prompt(request)
    prompt_text = "".join(encoder.texts)
    assert "Find my order" in prompt_text and "lookup_order" in prompt_text
    assert "trace-id" not in prompt_text and "private-model-id" not in prompt_text
    encoder.texts.clear()
    call = {"type": "function", "function": {"name": "lookup_order", "arguments": "42"}}
    response = {
        "choices": [
            {"message": {"content": "First choice"}},
            {"message": {"content": None, "tool_calls": [call]}},
        ]
    }
    usage = usage_for_call(request, response, role="base_llm")
    recorded = "".join(encoder.texts)
    assert "First choice" in recorded and "42" in recorded
    assert usage.estimated
    assert usage.prompt_tokens == expected_prompt
    assert usage.completion_tokens is not None and usage.completion_tokens > 0
    assert usage.total_tokens == expected_prompt + usage.completion_tokens


def test_partial_base_usage_preserves_known_counts(encoder: FakeEncoding) -> None:
    request = {"messages": [{"role": "user", "content": "already counted"}]}
    response = {
        "usage": {"prompt_tokens": 91},
        "choices": [{"message": {"content": "hello"}}],
    }
    usage = usage_for_call(request, response, role="base_llm")
    assert usage.estimated
    assert usage.prompt_tokens == 91
    assert usage.completion_tokens == len("hello")
    assert "already counted" not in "".join(encoder.texts)


def test_total_only_infers_prompt_without_recounting_it(encoder: FakeEncoding) -> None:
    usage = usage_for_call(
        {"messages": [{"role": "user", "content": "message"}]},
        {"usage": {"total_tokens": 14}, "choices": [{"message": {"content": "hi"}}]},
        role="base_llm",
    )
    assert usage.estimated
    assert (usage.prompt_tokens, usage.completion_tokens) == (12, 2)
    assert encoder.texts == ["hi"]


def test_estimate_cannot_override_the_reported_total() -> None:
    usage = usage_for_call(
        {"messages": [{"role": "user", "content": "message"}]},
        {"usage": {"total_tokens": 3}, "choices": [{"message": {"content": "hello"}}]},
        role="base_llm",
    )
    assert usage.total_tokens == 3
    assert usage.prompt_tokens is usage.completion_tokens is None
    assert not usage.estimated


def test_offline_cache_failure_preserves_known_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(name: str) -> None:
        raise OSError("Cannot load encoding")

    monkeypatch.setattr("tiktoken.get_encoding", unavailable)
    usage = usage_for_call(
        {},
        {"usage": {"prompt_tokens": 22}, "choices": [{"message": {"content": "hi"}}]},
        role="base_llm",
    )
    assert usage.prompt_tokens == 22
    assert usage.completion_tokens is usage.total_tokens is None
    assert not usage.estimated


@pytest.mark.parametrize(
    "usage", ["invalid", {"prompt_tokens": True, "total_tokens": -1}]
)
def test_invalid_counts_fall_back_to_visible_text(
    usage: object, encoder: FakeEncoding
) -> None:
    parts = [
        {"type": "text", "text": "hello"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
    ]
    result = usage_for_call(
        {"messages": [{"role": "user", "content": parts}]},
        {"usage": usage, "choices": [{"message": {"content": "hi"}}]},
        role="base_llm",
    )
    assert result.estimated and result.total_tokens is not None
    assert "hello" in encoder.texts
    assert "base64" not in "".join(encoder.texts)
