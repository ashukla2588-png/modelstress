"""Build a development-only serving snapshot in a fresh staging directory."""

import argparse
import json
from pathlib import Path
from typing import get_args

import cv2
from sqlalchemy import select
from sqlalchemy.orm import Session

from modelstress.backend import (
    Category, Experiment, Transformation, accuracy_summary, database, import_snapshot,
    paired_budgets_summary, readiness_summary,
)
from modelstress.dataset import SPLITS, generate_dataset
from modelstress.features import extract_dataset
from modelstress.transform import transform_dataset


def export_analytics(engine, path):
    """Materialize the finite set of public comparisons using the research implementation."""
    with Session(engine) as db:
        accuracy = {
            experiment: {
                category or "all": {
                    kind: accuracy_summary(db, experiment, category, kind)
                    for kind in get_args(Transformation)
                }
                for category in (None, *get_args(Category))
            }
            for experiment in db.scalars(select(Experiment.id))
        }
        summaries = {"accuracy": accuracy, "paired_budgets": paired_budgets_summary(db),
                     "readiness": readiness_summary(db)}
    path.write_text(json.dumps(summaries, allow_nan=False, separators=(",", ":")), encoding="utf-8")


def build_snapshot(root: Path):
    root = root.resolve()
    data = root / "data"
    evaluation = data / "evaluation"
    if not (evaluation / "pilot.json").is_file():
        raise ValueError("Copy the published research artifacts into data/evaluation first.")
    generated, transformed = data / "generated", data / "transformed"
    if any(path.exists() for path in (generated, transformed, data / "features", data / "backend")):
        raise ValueError("Use a fresh staging directory to preserve your research files.")

    cv2.setNumThreads(1)
    generate_dataset(generated, dev_seed=SPLITS["dev"][1], test_seed=SPLITS["test"][1],
                     development_only=True)
    transform_dataset(generated, transformed, previews=False)
    features, metadata = extract_dataset(generated, transformed)
    feature_dir = data / "features"
    feature_dir.mkdir()
    features.to_csv(feature_dir / "features.csv", index=False)
    metadata.to_csv(feature_dir / "metadata.csv", index=False)
    index = data / "backend/index.sqlite"
    engine = database(index)
    try:
        counts = import_snapshot(engine, root, public=True)
        export_analytics(engine, index.with_suffix(".analytics.json"))
        return counts
    finally:
        engine.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_snapshot(args.root)))


if __name__ == "__main__":
    main()
