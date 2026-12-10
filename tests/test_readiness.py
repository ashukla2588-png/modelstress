import pandas as pd
import pytest

from modelstress.features import FEATURE_COLUMNS
from modelstress.readiness import controlled_observations, development_split, predictor_matrix


def test_versioned_split_keeps_research_test_locked_and_is_reproducible():
    metadata = pd.DataFrame([
        {"original_id": f"{split}/{category}/{index}", "split": split, "category": str(category)}
        for split, count in (("dev", 10), ("test", 30))
        for category in range(5) for index in range(count)
    ])
    proposed = development_split(pd.concat([metadata, metadata]))
    assert proposed.proposed_split.value_counts().to_dict() == {
        "research_test_locked": 150, "train": 35, "validation": 8, "internal_test": 7,
    }
    assert proposed[proposed.split == "test"].proposed_split.eq("research_test_locked").all()
    assert proposed.reset_index(drop=True).equals(
        development_split(metadata.iloc[::-1]).reset_index(drop=True)
    )


def test_outcomes_keep_run_and_budget_and_exclude_cached_or_unobserved_rows():
    metadata = pd.DataFrame([
        {"image_id": str(i), "split": "dev", "category": "counting", "original_id": str(i),
         "transformation": "clean", "severity": 0}
        for i in range(3)
    ])
    evaluation = metadata.drop(columns="image_id").assign(
        status=["correct", "empty_response", "api_error"], model=["pinned", "pinned", None],
        max_output_tokens=[512, 512, 512], cached=[False, False, False], provider="openrouter",
    )
    runs = [
        ("low", "pinned", 512, evaluation),
        ("high", "pinned", 2048, evaluation.assign(max_output_tokens=2048)),
        ("repeat", "pinned", 512, evaluation.assign(cached=[True, False, False])),
    ]
    result = controlled_observations(metadata, runs)
    assert result.groupby("run_id").size().to_dict() == {"high": 2, "low": 2, "repeat": 1}
    assert result.groupby("max_output_tokens").size().to_dict() == {512: 3, 2048: 2}
    assert result["target_correct"].tolist() == [True, False, True, False, False]
    with pytest.raises(ValueError, match="token cap"):
        controlled_observations(metadata, [("incorrect-metadata", "pinned", 2048, evaluation)])
    with pytest.raises(ValueError, match="Duplicate run ID"):
        controlled_observations(metadata, [runs[0], runs[0]])


def test_predictor_allowlist_never_passes_context_or_outcomes():
    frame = pd.DataFrame([{**dict.fromkeys(FEATURE_COLUMNS, 1), "image_id": "1",
                           "failure": True, "response_time_seconds": 10, "severity": 4,
                           "max_output_tokens": 512, "completion_tokens": 500}])
    assert list(predictor_matrix(frame)) == list(FEATURE_COLUMNS)
