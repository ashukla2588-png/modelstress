"""Apply OpenCV degradations to a ModelStress dataset."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

# Each row lists the parameters for severity levels 1 through 4.
PARAMETERS = {
    "blur": ("sigma_pixels", (1.5, 3.0, 6.0, 12.0)),
    "noise": ("sigma_intensity", (8, 18, 35, 60)),
    "brightness": ("multiplier", (0.8, 0.6, 0.4, 0.2)),
    "resolution": ("scale", (0.75, 0.5, 0.25, 0.125)),
    "jpeg": ("quality", (70, 40, 20, 5)),
}


def degrade(image, transformation, severity, *, seed=0):
    """Return encoded image bytes and their file extension."""
    if transformation not in PARAMETERS or severity not in range(1, 5):
        raise ValueError("Choose a supported transformation and severity from 1 to 4.")
    _, levels = PARAMETERS[transformation]
    value = levels[severity - 1]
    extension = ".png"
    options = []
    if transformation == "blur":
        image = cv2.GaussianBlur(image, (0, 0), sigmaX=value)
    elif transformation == "noise":
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, value, image.shape)
        image = np.clip(np.rint(image + noise), 0, 255).astype(np.uint8)
    elif transformation == "brightness":
        image = cv2.convertScaleAbs(image, alpha=value)
    elif transformation == "resolution":
        height, width = image.shape[:2]
        size = (max(1, round(width * value)), max(1, round(height * value)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    else:
        extension = ".jpg"
        options = [cv2.IMWRITE_JPEG_QUALITY, value]
    success, encoded = cv2.imencode(extension, image, options)
    if not success:
        raise OSError(f"OpenCV could not encode {transformation} at severity {severity}.")
    return encoded.tobytes(), extension


def write_comparison(original, variants, path):
    """Place the original next to each transformed example in a labeled grid."""
    tile_width, tile_height = 210, 132
    row_height = tile_height + 30
    canvas = np.full((42 + len(PARAMETERS) * row_height, 5 * tile_width + 24, 3),
                     247, dtype=np.uint8)

    def label(text, x, y):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (45, 37, 28), 1, cv2.LINE_AA)

    for column, heading in enumerate(("Original", "Severity 1", "Severity 2",
                                      "Severity 3", "Severity 4")):
        label(heading, 12 + column * tile_width, 26)
    for row, transformation in enumerate(PARAMETERS):
        y = 42 + row * row_height
        label(transformation.capitalize(), 12, y + 18)
        for column, image in enumerate((original, *variants[transformation])):
            x = 12 + column * tile_width
            # Enlarge low-resolution thumbnails so pixel loss is visible.
            interpolation = (cv2.INTER_NEAREST if transformation == "resolution" and column
                             else cv2.INTER_AREA)
            tile = cv2.resize(image, (tile_width - 8, tile_height), interpolation=interpolation)
            canvas[y + 24:y + 24 + tile_height, x:x + tile_width - 8] = tile
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not save comparison: {path}")


def transform_dataset(source: Path, output: Path, *, seed: int = 2026, previews: bool = True) -> int:
    """Transform annotated images and publish the completed dataset."""
    source, output = source.resolve(), output.resolve()
    if output == source or source in output.parents:
        raise ValueError("Choose an output directory outside the original dataset.")
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")

    manifests = sorted(source.glob("*/*/annotations.json"))
    if not manifests:
        raise ValueError(f"No category annotations found in {source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with TemporaryDirectory(dir=output.parent, prefix=".modelstress-") as temporary:
        staging = Path(temporary) / "dataset"
        comparisons = staging / "comparisons"
        if previews:
            comparisons.mkdir(parents=True)
        for manifest in manifests:
            split, category = manifest.relative_to(source).parts[:2]
            folder = staging / split / category
            folder.mkdir(parents=True)
            annotations = json.loads(manifest.read_text(encoding="utf-8"))
            records = []
            for index, annotation in enumerate(annotations):
                original_path = manifest.parent / annotation["image"]
                original_id = annotation["id"]
                original = cv2.imread(str(original_path), cv2.IMREAD_COLOR)
                if original is None:
                    raise ValueError(f"Could not read original image: {original_path}")
                identity = f"{seed}/{split}/{category}/{original_id}"
                noise_seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8])
                preview = previews and split == "dev" and index == 0
                variants = {}
                for transformation, (parameter, levels) in PARAMETERS.items():
                    variants[transformation] = []
                    for severity, value in enumerate(levels, start=1):
                        encoded, extension = degrade(original, transformation, severity,
                                                     seed=noise_seed)
                        filename = f"{original_id}__{transformation}_s{severity}{extension}"
                        (folder / filename).write_bytes(encoded)
                        records.append({
                            "image": filename,
                            "original_id": original_id,
                            "original_image": original_path.relative_to(source).as_posix(),
                            "transformation": transformation,
                            "severity": severity,
                            "parameters": {parameter: value},
                            "question": annotation["question"],
                            "answer": annotation["answer"],
                        })
                        if preview:
                            decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8),
                                                   cv2.IMREAD_COLOR)
                            variants[transformation].append(decoded)
                if preview:
                    write_comparison(original, variants, comparisons / f"{category}.png")
            (folder / "annotations.json").write_text(
                json.dumps(records, indent=2) + "\n", encoding="utf-8"
            )
            total += len(records)
        metadata = {"noise_seed": seed, "image_count": total}
        (staging / "dataset.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(output)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/generated"))
    parser.add_argument("--output", type=Path, default=Path("data/transformed"))
    parser.add_argument("--seed", type=int, default=2026, help="Seed for visual noise")
    args = parser.parse_args()
    try:
        total = transform_dataset(args.source, args.output, seed=args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved {total} transformed images in {args.output.resolve()}")


if __name__ == "__main__":
    main()
