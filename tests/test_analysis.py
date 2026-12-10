import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("matplotlib")

from modelstress.analysis import bootstrap_mean, load_run, paired_accuracy, summarize


def test_loader_preserves_observed_and_pending_outcomes(tmp_path):
    plan = tmp_path / "plan.json"
    results = tmp_path / "results.csv"
    ids = list("abcdef")
    pd.DataFrame({"case_id": ids, "original_id": ids, "severity": 4,
                  "category": "counting"}).to_json(plan, orient="records")
    pd.DataFrame({"case_id": ids[:5], "status": [
        "correct", "incorrect", "abstention", "empty_response", "api_error",
    ], "response_time_seconds": [1, 2, 3, 4, 99]}).to_csv(results, index=False)
    frame = load_run(plan, results, 512)
    row = summarize(frame, ["severity"]).iloc[0]
    assert row["planned"] == 6 and row["observed"] == 4
    assert row["pending"] == row["api_error"] == row["incorrect"] == 1
    assert row["accuracy"] == 0.25
    assert row["mean_response_time_seconds"] == 2.5
    assert pd.isna(row["mean_reasoning_tokens"])


def test_bootstrap_is_reproducible_and_source_weighted():
    assert bootstrap_mean([1, 1, 1]) == (1, 1)
    assert bootstrap_mean([0, 1, 0, 1], seed=24) == bootstrap_mean([0, 1, 0, 1], seed=24)
    frame = pd.DataFrame({"original_id": ["a", "a", "b"], "budget": [512] * 3,
                          "status": ["correct", "correct", "incorrect"], "observed": [True] * 3,
                          "correct": [1, 1, 0], "reasoning_tokens": [0] * 3,
                          "completion_tokens": [1] * 3, "response_time_seconds": [1] * 3})
    assert summarize(frame, ["budget"]).iloc[0]["accuracy"] == 0.5


def test_exact_paired_test_excludes_unmatched_sources():
    before = pd.DataFrame({"original_id": list("abcdef"), "correct": [0, 0, 0, 1, None, 1]})
    after = pd.DataFrame({"original_id": list("edcba"), "correct": [1, 1, 1, 1, 1]})
    result = paired_accuracy(before, after)
    assert result["pairs"] == 4
    assert (result["gains"], result["losses"]) == (3, 0)
    assert result["effect_pp"] == 75
    assert result["exact_mcnemar_p"] == 0.25
