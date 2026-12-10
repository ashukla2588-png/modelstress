"""Audit grouped split assignments and controlled model outcome coverage."""

import random

import pandas as pd

from modelstress.features import FEATURE_COLUMNS, IDENTITY, OBSERVED, join_outcomes

SPLIT_VERSION = "dev-70-15-15-v1"
SPLIT_SEED = 7201


def development_split(metadata):
    """Assign 35/8/7 development groups while locking the research test split."""
    sources = (metadata[["original_id", "split", "category"]]
               .drop_duplicates().sort_values(["category", "original_id"]))
    if sources["original_id"].duplicated().any():
        raise ValueError("Each source must have one research split and category.")
    dev = sources[sources["split"] == "dev"]
    if sorted(dev.groupby("category").size()) != [10] * 5:
        raise ValueError("The v1 split expects five development categories of ten sources.")
    if set(sources["split"]) != {"dev", "test"}:
        raise ValueError("Expected the original development and research test splits.")
    rng = random.Random(SPLIT_SEED)
    assignments = {}
    for index, (_, group) in enumerate(dev.groupby("category", sort=True)):
        ids = sorted(group["original_id"])
        rng.shuffle(ids)
        validation_end = 9 if index < 3 else 8
        assignments.update(dict.fromkeys(ids[:7], "train"))
        assignments.update(dict.fromkeys(ids[7:validation_end], "validation"))
        assignments.update(dict.fromkeys(ids[validation_end:], "internal_test"))
    return sources.assign(
        split_version=SPLIT_VERSION,
        proposed_split=sources["original_id"].map(assignments).fillna("research_test_locked"),
    )


def controlled_observations(metadata, runs):
    """Stack independently measured outcomes with explicit run and configuration IDs.

    Each runs entry is (run_id, pinned model, token budget, CSV DataFrame).
    Cached observations are omitted because they replay earlier measurements.
    """
    rows = []
    run_ids = set()
    for run_id, model, budget, evaluation in runs:
        if run_id in run_ids:
            raise ValueError(f"Duplicate run ID: {run_id}")
        run_ids.add(run_id)
        observed = evaluation[evaluation["status"].isin(OBSERVED)]
        reported_models = observed["model"]
        if (not reported_models.eq(model).all() or
                ("max_output_tokens" in observed and
                 not observed["max_output_tokens"].eq(budget).all())):
            raise ValueError(f"Observed model or token cap does not match run {run_id}.")
        labels = join_outcomes(metadata, evaluation)
        cached = evaluation["cached"].astype(str).str.lower() if "cached" in evaluation else None
        if cached is None or not cached.isin({"true", "false"}).all():
            raise ValueError(f"Missing or invalid cache provenance in run {run_id}.")
        fresh = evaluation.loc[cached.eq("false"),
                               list(IDENTITY)]
        fresh_images = metadata.merge(fresh, on=list(IDENTITY), validate="one_to_one")["image_id"]
        labels = labels[labels["status"].isin(OBSERVED) & labels["image_id"].isin(fresh_images)]
        rows.append(labels.assign(run_id=run_id, max_output_tokens=budget,
                                  target_correct=~labels["failure"]))
    return pd.concat(rows, ignore_index=True)


def predictor_matrix(features):
    """Select only numeric pixel measurements available before inference."""
    return features.loc[:, list(FEATURE_COLUMNS)].apply(pd.to_numeric, errors="raise")
