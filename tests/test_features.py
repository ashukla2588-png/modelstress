import json

import cv2
import numpy as np
import pandas as pd
import pytest

from modelstress.features import FEATURE_COLUMNS, extract_dataset, image_features, join_outcomes


def test_constant_image_features_and_color_channel_order():
    image = np.full((12, 20, 3), (0, 0, 255), dtype=np.uint8)
    features = image_features(image)
    assert set(features) == set(FEATURE_COLUMNS)
    for name in ("laplacian_variance", "contrast_std", "noise_mad", "edge_density", "entropy_bits"):
        assert features[name] == 0
    assert features["width"] == 20 and features["height"] == 12
    assert features["mean_brightness"] == 76
    assert features["red_bin_7"] == features["green_bin_0"] == features["blue_bin_0"] == 1
    for channel in ("red", "green", "blue"):
        assert sum(features[f"{channel}_bin_{index}"] for index in range(8)) == 1


def test_blur_lowers_sharpness_and_noise_proxy_responds_to_noise():
    clean = np.full((100, 120, 3), 110, dtype=np.uint8)
    grid = clean.copy()
    grid[::5] = 200
    blurred = cv2.GaussianBlur(grid, (7, 7), 2)
    rng = np.random.default_rng(7)
    noisy = (clean.astype(float) + rng.normal(0, 15, clean.shape)).astype(np.uint8)
    assert image_features(blurred)["laplacian_variance"] < image_features(grid)["laplacian_variance"]
    assert image_features(noisy)["noise_mad"] > image_features(clean)["noise_mad"]


def test_features_keep_variants_in_the_same_split_and_hold_out_test(tmp_path):
    source, transformed = tmp_path / "source", tmp_path / "variants"
    for root in (source, transformed):
        for split, count in (("dev", 5), ("test", 2)):
            folder = root / split / "spatial_reasoning"
            folder.mkdir(parents=True)
            records = []
            for index in range(count):
                image_id = f"{split}_{index}"
                filename = f"{image_id}.png"
                assert cv2.imwrite(str(folder / filename), np.zeros((16, 18, 3), dtype=np.uint8))
                row = {"image": filename}
                if root == source:
                    row["id"] = image_id
                else:
                    row.update(original_id=image_id, transformation="blur", severity=1)
                records.append(row)
            (folder / "annotations.json").write_text(json.dumps(records), encoding="utf-8")
    features, metadata = extract_dataset(source, transformed)
    assert len(features) == len(metadata) == 14
    assert set(features.columns) == {"image_id", *FEATURE_COLUMNS}
    assert metadata.groupby("original_id")["ml_split"].nunique().eq(1).all()
    assert metadata.groupby("ml_split")["original_id"].nunique().to_dict() == {
        "train": 4, "validation": 1, "test": 2,
    }
    assert metadata.equals(extract_dataset(source, transformed)[1])


def test_join_labels_only_observed_model_outcomes():
    keys = ("split", "category", "original_id", "transformation", "severity")
    metadata = pd.DataFrame([
        {"image_id": str(i), "split": "dev", "category": "counting", "original_id": str(i),
         "transformation": "clean", "severity": 0}
        for i in range(7)
    ])
    evaluation = metadata.loc[:5, list(keys)].copy()
    evaluation["status"] = ["correct", "incorrect", "abstention", "empty_response",
                            "api_error", "rate_limited"]
    evaluation["provider"] = "openrouter"
    labels = join_outcomes(metadata, evaluation).set_index("image_id")
    assert labels.loc[["0", "1", "2", "3"], "failure"].tolist() == [False, True, True, True]
    assert labels.loc[["4", "5", "6"], "failure"].isna().all()
    assert labels.loc["6", "status"] == "pending"
    with pytest.raises(ValueError, match="one outcome"):
        join_outcomes(metadata, pd.concat([evaluation, evaluation]))
    with pytest.raises(ValueError, match="Mock"):
        join_outcomes(metadata, evaluation.assign(provider="mock"))
