"""Build a development-only serving snapshot in a fresh staging directory."""

import argparse
import json
from pathlib import Path

import cv2

from modelstress.backend import database, import_snapshot
from modelstress.dataset import SPLITS, generate_dataset
from modelstress.features import extract_dataset
from modelstress.transform import transform_dataset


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
    engine = database(data / "backend/index.sqlite")
    try:
        return import_snapshot(engine, root, public=True)
    finally:
        engine.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_snapshot(args.root)))


if __name__ == "__main__":
    main()
