import pytest

from super_harness.core.usage import TokenUsage, summarize_usage


def test_only_the_selected_generation_is_excluded_from_overhead() -> None:
    summary = summarize_usage(
        [TokenUsage(300, 150, 450), TokenUsage(300, 200, 500, estimated=True)],
        [TokenUsage(200, 100, 300), TokenUsage(200, 50, 250)],
        selected_index=0,
    )
    assert summary == {
        "usage": {"prompt_tokens": 300, "completion_tokens": 150, "total_tokens": 450},
        "improvement_tokens_consumed": {
            "base_llm": {
                "prompt_tokens": 600,
                "completion_tokens": 350,
                "total_tokens": 950,
            },
            "evaluator": {
                "prompt_tokens": 400,
                "completion_tokens": 150,
                "total_tokens": 550,
            },
            "total_tokens": 1500,
            "overhead_tokens": 1050,
            "estimated": True,
        },
    }


@pytest.mark.parametrize(
    ("evaluations", "expected_overhead"),
    [
        ([], 0),
        ([TokenUsage(8, 2, 10)], 10),
        ([TokenUsage(8, 2, 10), TokenUsage(None, None, None)], None),
    ],
)
def test_first_answer_accepted(
    evaluations: list[TokenUsage], expected_overhead: int | None
) -> None:
    summary = summarize_usage([TokenUsage(12, 3, 15)], evaluations, selected_index=0)
    breakdown = summary["improvement_tokens_consumed"]
    assert isinstance(breakdown, dict)
    assert breakdown["overhead_tokens"] == expected_overhead
    expected_total = 15 + expected_overhead if expected_overhead is not None else None
    assert breakdown["total_tokens"] == expected_total
    assert not breakdown["estimated"]


@pytest.mark.parametrize("index", [-1, 1])
def test_unknown_candidate_is_rejected(index: int) -> None:
    with pytest.raises(ValueError, match="selected_index"):
        summarize_usage([TokenUsage(1, 1, 2)], [], selected_index=index)
