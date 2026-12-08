import hashlib
import json

import cv2
import numpy as np
import pytest
from PIL import Image, ImageColor

from modelstress.dataset import BACKGROUND, COLORS, generate_dataset

CATEGORIES = (
    "object_counting",
    "spatial_reasoning",
    "chart_interpretation",
    "text_recognition",
    "pattern_recognition",
)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    output = tmp_path_factory.mktemp("dataset")
    generate_dataset(output, dev_seed=4101, test_seed=8209)
    return output


def read_manifest(folder):
    return json.loads((folder / "annotations.json").read_text(encoding="utf-8"))


def test_dataset_layout_and_unique_images(dataset):
    metadata = json.loads((dataset / "dataset.json").read_text(encoding="utf-8"))
    assert metadata["splits"] == {
        "dev": {"seed": 4101, "images_per_category": 10},
        "test": {"seed": 8209, "images_per_category": 30},
    }
    hashes = set()
    ids = set()
    for split, count in (("dev", 10), ("test", 30)):
        assert sorted(path.name for path in (dataset / split).iterdir()) == sorted(CATEGORIES)
        for category in CATEGORIES:
            folder = dataset / split / category
            records = read_manifest(folder)
            assert len(records) == count
            assert sorted(record["image"] for record in records) == sorted(
                path.name for path in folder.glob("*.png")
            )
            for record in records:
                assert record["id"] not in ids
                ids.add(record["id"])
                assert record["question"].endswith("?")
                assert record["answer"]
                with Image.open(folder / record["image"]) as image:
                    assert (image.format, image.mode, image.size) == ("PNG", "RGB", (640, 400))
                    fingerprint = hashlib.sha256(image.tobytes()).digest()
                assert fingerprint not in hashes
                hashes.add(fingerprint)
    assert len(ids) == 200


def snapshot(folder):
    return {
        path.relative_to(folder): hashlib.sha256(path.read_bytes()).digest()
        for path in folder.rglob("*")
        if path.is_file()
    }


def test_seed_reproducibility(dataset, tmp_path):
    repeat = tmp_path / "repeat"
    generate_dataset(repeat, dev_seed=4101, test_seed=8209)
    assert snapshot(dataset) == snapshot(repeat)

    changed = tmp_path / "changed"
    generate_dataset(changed, dev_seed=4101, test_seed=8210)
    assert snapshot(dataset / "dev") == snapshot(changed / "dev")
    assert snapshot(dataset / "test") != snapshot(changed / "test")


def test_rejects_equal_seeds_and_preserves_existing_output(dataset, tmp_path):
    empty = tmp_path / "empty"
    with pytest.raises(ValueError, match="seeds must differ"):
        generate_dataset(empty, dev_seed=1, test_seed=1)
    assert not empty.exists()

    before = snapshot(dataset)
    with pytest.raises(ValueError, match="new or empty"):
        generate_dataset(dataset, dev_seed=1, test_seed=2)
    assert snapshot(dataset) == before


def test_counting_answers_match_rendered_shapes(dataset):
    for split in ("dev", "test"):
        folder = dataset / split / "object_counting"
        for record in read_manifest(folder):
            with Image.open(folder / record["image"]) as image:
                pixels = np.array(image)
            foreground = np.any(pixels != ImageColor.getrgb(BACKGROUND), axis=2)
            contours, _ = cv2.findContours(
                foreground.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            shapes = []
            for contour in contours:
                perimeter = cv2.arcLength(contour, True)
                vertices = len(cv2.approxPolyDP(contour, 0.035 * perimeter, True))
                shapes.append({3: "triangles", 4: "squares"}.get(vertices, "circles"))
            target = record["question"].split()[2]
            assert shapes.count(target) == int(record["answer"])


def test_chart_answers_match_rendered_bar_heights(dataset):
    for split in ("dev", "test"):
        folder = dataset / split / "chart_interpretation"
        for record in read_manifest(folder):
            with Image.open(folder / record["image"]) as image:
                values = {}
                for label, x in zip("ABCD", (153, 278, 403, 528)):
                    top = next(y for y in range(330)
                               if image.getpixel((x, y)) == ImageColor.getrgb(COLORS["blue"]))
                    values[label] = (330 - top) // 26
            question = record["question"]
            if "highest" in question:
                assert record["answer"] == max(values, key=values.get)
            elif "lowest" in question:
                assert record["answer"] == min(values, key=values.get)
            else:
                assert record["answer"] == str(values[question[-7]])


def test_spatial_answers_match_rendered_positions(dataset):
    colors_by_pixel = {ImageColor.getrgb(value): name for name, value in COLORS.items()}
    offsets = {"left": (-280, 0), "right": (280, 0), "above": (0, -190), "below": (0, 190)}
    for split in ("dev", "test"):
        folder = dataset / split / "spatial_reasoning"
        for record in read_manifest(folder):
            words = record["question"].split()
            reference_color = words[-2]
            relation = next(word for word in words if word in offsets)
            with Image.open(folder / record["image"]) as image:
                positions = {
                    colors_by_pixel[image.getpixel((x, y))]: (x, y)
                    for x in (180, 460) for y in (105, 295)
                }
                x, y = positions[reference_color]
                dx, dy = offsets[relation]
                answer = colors_by_pixel[image.getpixel((x + dx, y + dy))]
            assert record["answer"] == answer


def test_pattern_answers_match_rendered_repeat(dataset):
    colors_by_pixel = {ImageColor.getrgb(value): name for name, value in COLORS.items()}
    for split in ("dev", "test"):
        folder = dataset / split / "pattern_recognition"
        for record in read_manifest(folder):
            with Image.open(folder / record["image"]) as image:
                sequence = [
                    colors_by_pixel[pixel]
                    for x in range(80, 561, 80)
                    if (pixel := image.getpixel((x, 200))) in colors_by_pixel
                ]
            midpoint = len(sequence) // 2
            assert midpoint in (2, 3)
            assert sequence[:midpoint] == sequence[midpoint:]
            assert record["answer"] == sequence[0]
