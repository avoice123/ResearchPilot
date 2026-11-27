from types import SimpleNamespace

from agent_usage import aggregate_usages, extract_usage, usage_details_for_langfuse


def test_extract_usage_missing_returns_none():
    assert extract_usage(None) is None
    assert extract_usage(SimpleNamespace()) is None
    assert extract_usage(SimpleNamespace(usage=None)) is None
    assert extract_usage(SimpleNamespace(usage=SimpleNamespace())) is None


def test_extract_usage_reads_openai_and_alias_fields():
    usage = extract_usage(SimpleNamespace(usage=SimpleNamespace(
        prompt_tokens=10, completion_tokens=4, total_tokens=14)))
    assert usage == {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
    aliased = extract_usage({"usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}})
    assert aliased == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


def test_aggregate_partial_rounds_does_not_fake_complete_totals():
    rounds = [
        {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        None,
    ]
    agg = aggregate_usages(rounds)
    assert agg["usage_complete"] is False
    assert agg["model_rounds"] == 2
    assert agg["usage_recorded_rounds"] == 1
    assert agg["prompt_tokens"] is None
    assert agg["completion_tokens"] is None
    assert agg["total_tokens"] is None
    assert agg["cost"] is None


def test_aggregate_incomplete_fields_are_null():
    rounds = [
        {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        {"prompt_tokens": 8, "completion_tokens": None, "total_tokens": None},
    ]
    agg = aggregate_usages(rounds)
    assert agg["usage_complete"] is False
    assert agg["prompt_tokens"] is None
    assert agg["cost"] is None


def test_aggregate_complete_sums():
    rounds = [
        {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        {"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8},
    ]
    agg = aggregate_usages(rounds)
    assert agg["usage_complete"] is True
    assert agg["prompt_tokens"] == 16
    assert agg["completion_tokens"] == 6
    assert agg["total_tokens"] == 22
    assert agg["cost"] is None


def test_langfuse_usage_details_omit_missing_fields():
    assert usage_details_for_langfuse(None) is None
    assert usage_details_for_langfuse({"prompt_tokens": 3, "completion_tokens": None, "total_tokens": None}) == {
        "prompt_tokens": 3
    }
    assert usage_details_for_langfuse({"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}) == {
        "prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16
    }
