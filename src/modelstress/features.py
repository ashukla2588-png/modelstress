"""Extract image-only features and prepare source-grouped evaluation datasets."""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IDENTITY = ("split", "category", "original_id", "transformation", "severity")
SCALARS = ("laplacian_variance", "mean_brightness", "contrast_std", "noise_mad",
           "edge_density", "entropy_bits", "width", "height")
COLOR = tuple(f"{channel}_bin_{index}" for channel in ("red", "green", "blue")
              for index in range(8))
FEATURE_COLUMNS = SCALARS + COLOR
OBSERVED = {"correct", "incorrect", "abstention", "empty_response"}


def image_features(image):
    """Measure an OpenCV BGR uint8 image at its stored resolution."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    values = gray.astype(np.float64)
    counts = np.bincount(gray.ravel(), minlength=256)
    probabilities = counts[counts > 0] / gray.size
    # The diagonal Haar detail suppresses smooth gradients. Edges can still affect it.
    detail = (values[1:, 1:] - values[1:, :-1] - values[:-1, 1:] + values[:-1, :-1]) / 2
    noise = np.median(np.abs(detail - np.median(detail))) / 0.67448975 if detail.size else 0.0
    result = {
        "laplacian_variance": cv2.Laplacian(gray, cv2.CV_64F).var(),
        "mean_brightness": values.mean(),
        "contrast_std": values.std(),
        "noise_mad": noise,
        "edge_density": np.count_nonzero(cv2.Canny(gray, 50, 150)) / gray.size,
        "entropy_bits": -np.sum(probabilities * np.log2(probabilities)),
        "width": gray.shape[1],
        "height": gray.shape[0],
    }
    for name, index in (("red", 2), ("green", 1), ("blue", 0)):
        histogram = np.bincount((image[:, :, index] // 32).ravel(), minlength=8) / gray.size
        result.update({f"{name}_bin_{i}": fraction for i, fraction in enumerate(histogram)})
    return result


def assign_splits(sources, seed=7101):
    """Reserve the existing test split and stratify development sources by task."""
    assignments = {}
    rng = random.Random(seed)
    for (split, _), group in sources.groupby(["split", "category"], sort=True):
        ids = sorted(group["original_id"])
        if split == "test":
            assignments.update(dict.fromkeys(ids, "test"))
        elif split == "dev":
            validation = set(rng.sample(ids, max(1, round(len(ids) * 0.2)))) if len(ids) > 1 else set()
            assignments.update({source: "validation" if source in validation else "train"
                                for source in ids})
        else:
            raise ValueError(f"Unknown source split: {split}")
    return assignments


def extract_dataset(source, transformed, seed=7101):
    """Return one feature row and one metadata row per annotated image."""
    originals = []
    variants = []
    for root, is_original, rows in ((source, True, originals), (transformed, False, variants)):
        manifests = sorted(root.glob("*/*/annotations.json"))
        if not manifests:
            raise ValueError(f"No annotation manifests found under {root}.")
        for manifest in manifests:
            split, category = manifest.relative_to(root).parts[:2]
            for record in json.loads(manifest.read_text(encoding="utf-8")):
                rows.append({
                    "split": split, "category": category,
                    "original_id": record["id"] if is_original else record["original_id"],
                    "transformation": "clean" if is_original else record["transformation"],
                    "severity": 0 if is_original else record["severity"],
                    "image": (manifest.parent / record["image"]).as_posix(),
                })
    sources = pd.DataFrame(originals)
    if sources["original_id"].duplicated().any():
        raise ValueError("Source image IDs must be unique across categories and splits.")
    metadata = pd.DataFrame(originals + variants)
    if metadata.duplicated(list(IDENTITY)).any():
        raise ValueError("Image identities must be unique.")
    source_identity = list(IDENTITY[:3])
    if not pd.MultiIndex.from_frame(metadata[source_identity]).isin(
        pd.MultiIndex.from_frame(sources[source_identity])
    ).all():
        raise ValueError("Found a variant without a source in the same category and split.")
    assignments = assign_splits(sources, seed)
    metadata["ml_split"] = metadata["original_id"].map(assignments)
    metadata.insert(0, "image_id", metadata[list(IDENTITY)].astype(str).agg("/".join, axis=1))
    features = []
    for row in metadata.itertuples(index=False):
        image = cv2.imread(row.image, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {row.image}")
        features.append({"image_id": row.image_id, **image_features(image)})
    return pd.DataFrame(features, columns=("image_id", *FEATURE_COLUMNS)), metadata


def join_outcomes(metadata, evaluation):
    """Map one experiment's observed outcomes to images without fabricating labels."""
    keys = list(IDENTITY)
    if "provider" in evaluation and evaluation["provider"].eq("mock").any():
        raise ValueError("Mock evaluations cannot supply actual model outcomes.")
    if evaluation.duplicated(keys).any():
        raise ValueError("Use a single experiment CSV with one outcome per image.")
    columns = [*keys, "status", "model", "max_output_tokens", "response_time_seconds"]
    outcomes = evaluation.reindex(columns=columns)
    statuses = OBSERVED | {"pending", "api_error", "rate_limited"}
    if not outcomes["status"].isin(statuses).all():
        raise ValueError("Unexpected evaluation status.")
    joined = metadata[["image_id", *keys]].merge(
        outcomes, on=keys, how="outer", validate="one_to_one", indicator=True,
    )
    if joined["_merge"].eq("right_only").any():
        raise ValueError("Evaluation references an image outside the feature dataset.")
    joined["status"] = joined["status"].fillna("pending")
    joined["failure"] = (joined["status"].ne("correct")
                         .where(joined["status"].isin(OBSERVED), pd.NA).astype("boolean"))
    return joined[["image_id", *columns[len(keys):], "failure"]]


def plot_features(features, metadata, output):
    """Compare median training-image measurements across degradation levels."""
    import matplotlib.pyplot as plt

    data = metadata[metadata["ml_split"] == "train"].merge(
        features, on="image_id", validate="one_to_one",
    )
    transformations = sorted(set(data["transformation"]) - {"clean"})
    clean = data[data["transformation"] == "clean"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), layout="constrained")
    for axis, feature in zip(axes.flat, SCALARS):
        for transformation in transformations:
            variants = data[data["transformation"] == transformation]
            baseline = clean[clean["original_id"].isin(variants["original_id"])]
            medians = variants.groupby("severity")[feature].median()
            axis.plot([0, *medians.index], [baseline[feature].median(), *medians],
                      marker="o", markersize=3, label=transformation)
        axis.set(title=feature.replace("_", " "), xticks=range(5))
        axis.grid(axis="y", alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False)
    fig.suptitle("Training image feature medians by degradation severity (0 = original)")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract")
    extract.add_argument("--source", type=Path, default=Path("data/generated"))
    extract.add_argument("--transformed", type=Path, default=Path("data/transformed"))
    extract.add_argument("--output", type=Path, default=Path("data/features"))
    extract.add_argument("--seed", type=int, default=7101)
    extract.add_argument("--figure", type=Path)
    join = commands.add_parser("join")
    join.add_argument("--features", type=Path, default=Path("data/features/features.csv"))
    join.add_argument("--metadata", type=Path, default=Path("data/features/metadata.csv"))
    join.add_argument("--evaluation", type=Path, required=True)
    join.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "extract":
        features, metadata = extract_dataset(args.source, args.transformed, args.seed)
        args.output.mkdir(parents=True, exist_ok=True)
        features.to_csv(args.output / "features.csv", index=False)
        metadata.to_csv(args.output / "metadata.csv", index=False)
        if args.figure:
            plot_features(features, metadata, args.figure)
        print(f"Extracted features for {len(features)} images.")
    else:
        labels = join_outcomes(pd.read_csv(args.metadata), pd.read_csv(args.evaluation))
        features = pd.read_csv(args.features, usecols=["image_id", *FEATURE_COLUMNS])
        joined = features.merge(labels, on="image_id", how="outer", validate="one_to_one",
                                indicator=True)
        if not joined["_merge"].eq("both").all():
            raise ValueError("Feature and metadata tables have different image IDs.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="") as file:
            joined.drop(columns="_merge").to_csv(file, index=False)
        print(f"Joined {labels['failure'].notna().sum()} observed outcomes.")


if __name__ == "__main__":
    main()
