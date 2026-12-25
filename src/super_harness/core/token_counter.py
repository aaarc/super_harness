"""Provider-first accounting and on-demand estimates for Chat Completions."""

import json
import logging
from collections.abc import Mapping
from typing import Any, Literal

from .usage import TokenUsage

logger = logging.getLogger(__name__)
type Payload = Mapping[str, Any]


def estimate_text(text: str) -> int:
    """Count literal text, including strings resembling special tokens."""
    if not text:
        return 0

    import tiktoken

    # tiktoken caches the encoding after the first call.
    return len(tiktoken.get_encoding("o200k_base").encode_ordinary(text))


def _estimate_value(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return estimate_text(value)
    return estimate_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _message_tokens(message: Payload) -> int:
    content = message.get("content")
    if isinstance(content, list):
        # A data URL is not a text representation of an image's token cost.
        count = sum(
            _estimate_value(part.get("text"))
            for part in content
            if isinstance(part, Mapping)
        )
    else:
        count = _estimate_value(content)
    for field in ("tool_calls", "function_call", "refusal", "reasoning_content"):
        if message.get(field):
            count += _estimate_value(message[field])
    return count


def estimate_prompt(request: Payload) -> int:
    """Estimate the text and tool context without recording an inference call."""
    # Approximate message boundaries and the assistant prefix. Templates vary.
    framing = 3
    total = framing
    for message in request["messages"]:
        total += framing + _message_tokens(message)
        for field in ("role", "name", "tool_call_id"):
            total += _estimate_value(message.get(field))
    for field in ("tools", "functions", "response_format"):
        if request.get(field):
            total += _estimate_value(request[field])
    return total


def _reported_count(value: object) -> int | None:
    # JSON booleans are not integer token counts.
    return value if type(value) is int and value >= 0 else None


def _with_total(
    prompt: int | None, completion: int | None, total: int, *, estimated: bool
) -> TokenUsage:
    """Infer a missing split, keeping the provider total even on disagreement."""
    if prompt is None and completion is not None:
        prompt = total - completion
    if completion is None and prompt is not None:
        completion = total - prompt
    if prompt is not None and completion is not None:
        if min(prompt, completion) < 0 or prompt + completion != total:
            return TokenUsage(None, None, total)
    return TokenUsage(prompt, completion, total, estimated)


def usage_for_call(
    request: Payload,
    response: Payload,
    *,
    role: Literal["base_llm", "evaluator"],
) -> TokenUsage:
    """Read provider usage first. Only missing base-model counts use tiktoken."""
    usage = response.get("usage")
    if not isinstance(usage, Mapping):
        usage = {}
    prompt = _reported_count(usage.get("prompt_tokens"))
    completion = _reported_count(usage.get("completion_tokens"))
    total = _reported_count(usage.get("total_tokens"))

    # Any two provider counts determine the third without loading a tokenizer.
    reported = sum(count is not None for count in (prompt, completion, total))
    estimated = False
    if role == "base_llm" and reported < 2:
        try:
            if completion is None and response.get("choices"):
                completion = sum(
                    _message_tokens(choice["message"]) for choice in response["choices"]
                )
                estimated = True
            can_infer_prompt = total is not None and completion is not None
            if prompt is None and not can_infer_prompt and request.get("messages"):
                prompt = estimate_prompt(request)
                estimated = True
        except (OSError, ValueError):
            # A cold, offline tokenizer cache must not discard a valid answer.
            logger.warning("Token estimation failed. Check the o200k_base cache.")

    if total is not None:
        return _with_total(prompt, completion, total, estimated=estimated)
    if prompt is not None and completion is not None:
        total = prompt + completion
    return TokenUsage(prompt, completion, total, estimated)
