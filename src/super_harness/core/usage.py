"""Token accounting for completed calls. Context estimates never enter this ledger."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Counts for one inference call. None means the count is unavailable."""

    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    estimated: bool = False

    def counts(self) -> dict[str, int | None]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


def _sum_known(values: Iterable[int | None]) -> int | None:
    total = 0
    for value in values:
        if value is None:
            return None
        total += value
    return total


def _aggregate(calls: Sequence[TokenUsage]) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=_sum_known(call.prompt_tokens for call in calls),
        completion_tokens=_sum_known(call.completion_tokens for call in calls),
        total_tokens=_sum_known(call.total_tokens for call in calls),
        estimated=any(call.estimated for call in calls),
    )


def summarize_usage(
    base_calls: Sequence[TokenUsage],
    evaluator_calls: Sequence[TokenUsage],
    *,
    selected_index: int,
) -> dict[str, object]:
    """Return the selected generation and pipeline breakdown for a single request."""
    if not 0 <= selected_index < len(base_calls):
        raise ValueError("selected_index must identify a base model call")

    selected = base_calls[selected_index]
    base = _aggregate(base_calls)
    evaluator = _aggregate(evaluator_calls)
    total = _sum_known((base.total_tokens, evaluator.total_tokens))
    overhead = _sum_known(
        call.total_tokens for i, call in enumerate(base_calls) if i != selected_index
    )
    return {
        "usage": selected.counts(),
        "improvement_tokens_consumed": {
            "base_llm": base.counts(),
            "evaluator": evaluator.counts(),
            "total_tokens": total,
            "overhead_tokens": _sum_known((overhead, evaluator.total_tokens)),
            "estimated": base.estimated or evaluator.estimated,
        },
    }
