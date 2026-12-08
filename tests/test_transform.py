import json

import cv2
import numpy as np
import pytest

from modelstress.transform import degrade, transform_dataset


def decode(data):
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


@pytest.mark.parametrize("transformation", ["blur", "noise", "brightness", "resolution", "jpeg"])
def test_severity_progresses_and_input_is_unchanged(transformation):
    rng = np.random.default_rng(7)
    original = rng.integers(32, 224, (128, 160, 3), dtype=np.uint8)
    before = original.copy()
    measurements = []
    for severity in range(1, 5):
        encoded, extension = degrade(original, transformation, severity, seed=19)
        image = decode(encoded)
        assert extension == (".jpg" if transformation == "jpeg" else ".png")
        if transformation == "jpeg":
            assert encoded.startswith(b"\xff\xd8")
            measurements.append(len(encoded))
        elif transformation == "resolution":
            measurements.append(image.shape[:2])
        elif transformation == "brightness":
            measurements.append(image.mean())
        elif transformation == "blur":
            measurements.append(image.std())
        else:
            error = image.astype(float) - original
            measurements.append(-np.mean(error**2))
        if transformation != "resolution":
            assert image.shape == original.shape
    assert all(first > second for first, second in zip(measurements, measurements[1:]))
    if transformation == "resolution":
        assert measurements == [(96, 120), (64, 80), (32, 40), (16, 20)]
    np.testing.assert_array_equal(original, before)


def test_noise_repeats_for_the_same_seed():
    image = np.full((32, 32, 3), 128, dtype=np.uint8)
    assert degrade(image, "noise", 2, seed=7) == degrade(image, "noise", 2, seed=7)
    assert degrade(image, "noise", 2, seed=7) != degrade(image, "noise", 2, seed=8)


@pytest.mark.parametrize(("transformation", "severity"), [("unknown", 1), ("blur", 0), ("blur", 5)])
def test_rejects_invalid_transformation_or_severity(transformation, severity):
    with pytest.raises(ValueError, match="transformation and severity"):
        degrade(np.zeros((10, 10, 3), dtype=np.uint8), transformation, severity)


def test_dataset_preserves_sources_and_provenance(tmp_path):
    source = tmp_path / "originals"
    output = tmp_path / "variants"
    for split in ("dev", "test"):
        category = source / split / "object_counting"
        category.mkdir(parents=True)
        original_id = f"{split}_object_counting_001"
        assert cv2.imwrite(str(category / "original.png"), np.full((32, 48, 3), 110,
                                                                   dtype=np.uint8))
        (category / "annotations.json").write_text(json.dumps([{
            "id": original_id, "image": "original.png",
            "question": "How many circles are there?", "answer": "0",
        }]), encoding="utf-8")

    originals = {path: path.read_bytes() for path in source.rglob("*") if path.is_file()}
    assert transform_dataset(source, output) == 40
    assert originals == {path: path.read_bytes() for path in source.rglob("*") if path.is_file()}
    for split in ("dev", "test"):
        folder = output / split / "object_counting"
        records = json.loads((folder / "annotations.json").read_text(encoding="utf-8"))
        assert len(records) == 20
        assert len({(record["transformation"], record["severity"]) for record in records}) == 20
        for record in records:
            assert record["original_id"] == f"{split}_object_counting_001"
            assert record["original_image"] == f"{split}/object_counting/original.png"
            assert record["question"] == "How many circles are there?"
            assert record["answer"] == "0"
            assert record["image"].startswith(
                f'{record["original_id"]}__{record["transformation"]}_s{record["severity"]}.'
            )
            assert cv2.imread(str(folder / record["image"])) is not None
    preview = output / "comparisons" / "object_counting.png"
    assert cv2.imread(str(preview)) is not None
    with pytest.raises(ValueError, match="new output"):
        transform_dataset(source, output)
    with pytest.raises(ValueError, match="outside"):
        transform_dataset(source, source / "variants")


def test_failed_run_does_not_publish_partial_output(tmp_path):
    source = tmp_path / "originals"
    folder = source / "dev" / "object_counting"
    folder.mkdir(parents=True)
    (folder / "annotations.json").write_text(json.dumps([{
        "id": "missing", "image": "missing.png", "question": "Question?", "answer": "0",
    }]), encoding="utf-8")
    output = tmp_path / "variants"
    with pytest.raises(ValueError, match="Could not read original"):
        transform_dataset(source, output)
    assert not output.exists()
