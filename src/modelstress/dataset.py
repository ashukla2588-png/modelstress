"""Generate labeled synthetic images for ModelStress."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from string import ascii_uppercase

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 640, 400
BACKGROUND = "#f8fafc"
INK = "#17233b"
COLORS = {
    "blue": "#245bbd",
    "orange": "#be510e",
    "green": "#127451",
    "purple": "#773db2",
    "red": "#b52d47",
}
SHAPES = ("circle", "square", "triangle")
SPLITS = {"dev": (10, 4101), "test": (30, 8209)}


def draw_shape(draw, shape, x, y, radius, color):
    box = (x - radius, y - radius, x + radius, y + radius)
    if shape == "circle":
        draw.ellipse(box, fill=color)
    elif shape == "square":
        draw.rectangle(box, fill=color)
    else:
        draw.polygon([(x, y - radius), (x - radius, y + radius),
                      (x + radius, y + radius)], fill=color)


def draw_text(draw, x, y, value, size):
    draw.text((x, y), value, fill=INK, font=ImageFont.load_default(size=size),
              anchor="mm")


def object_counting(draw, rng):
    target = rng.choice(SHAPES)
    count = rng.randint(1, 8)
    distractors = [shape for shape in SHAPES if shape != target]
    shapes = [target] * count + rng.choices(distractors, k=rng.randint(1, 12 - count))
    rng.shuffle(shapes)
    cells = [(80 + col * 160, 68 + row * 132)
             for row in range(3) for col in range(4)]
    for shape, (x, y) in zip(shapes, rng.sample(cells, len(shapes))):
        draw_shape(draw, shape, x + rng.randint(-18, 18), y + rng.randint(-18, 18),
                   rng.randint(24, 38), rng.choice(tuple(COLORS.values())))
    return f"How many {target}s are in the image?", str(count)


def spatial_reasoning(draw, rng):
    colors = rng.sample(list(COLORS), 4)
    coordinates = [(180, 105), (460, 105), (180, 295), (460, 295)]
    for (x, y), color in zip(coordinates, colors):
        draw_shape(draw, rng.choice(SHAPES), x, y, 49, COLORS[color])
    reference = rng.randrange(4)
    if rng.choice((True, False)):
        relation = "right" if reference % 2 == 0 else "left"
        answer = colors[reference ^ 1]
        question = f"What color is the shape directly to the {relation} of the {colors[reference]} shape?"
    else:
        relation = "below" if reference < 2 else "above"
        answer = colors[reference ^ 2]
        question = f"What color is the shape directly {relation} the {colors[reference]} shape?"
    return question, answer


def chart_interpretation(draw, rng):
    labels = ("A", "B", "C", "D")
    values = rng.sample(range(1, 11), len(labels))
    baseline = 330
    for tick in range(0, 11, 2):
        y = baseline - 26 * tick
        draw.line((88, y, 590, y), fill="#d9e1ec", width=2)
        draw_text(draw, 62, y, str(tick), 21)
    for index, (label, value) in enumerate(zip(labels, values)):
        x = 153 + 125 * index
        draw.rectangle((x - 31, baseline - 26 * value, x + 31, baseline),
                       fill=COLORS["blue"])
        draw_text(draw, x, 358, label, 25)
    draw.line((88, 70, 88, baseline, 590, baseline), fill=INK, width=3)
    query = rng.choice(("highest", "lowest", "value"))
    if query == "value":
        index = rng.randrange(len(labels))
        return f"What value does bar {labels[index]} show?", str(values[index])
    extreme = max(values) if query == "highest" else min(values)
    return f"Which bar has the {query} value?", labels[values.index(extreme)]


def text_recognition(draw, rng):
    alphabet = ascii_uppercase.replace("I", "").replace("O", "") + "23456789"
    code = "".join(rng.choices(alphabet, k=rng.randint(4, 7)))
    draw.rounded_rectangle((38, 117, 602, 283), radius=28, fill="#e5edf8")
    draw_text(draw, WIDTH // 2, HEIGHT // 2, code, 83)
    return "What code is printed in the image?", code


def pattern_recognition(draw, rng):
    # Show exactly two complete repeats before the missing item.
    cycle = rng.sample(list(COLORS), rng.choice((2, 3)))
    visible = cycle * 2
    step = 80
    start = (WIDTH - len(visible) * step) // 2
    for index, color in enumerate(visible):
        draw_shape(draw, "circle", start + index * step, HEIGHT // 2, 27, COLORS[color])
    x = start + len(visible) * step
    draw.rounded_rectangle((x - 32, 168, x + 32, 232), radius=9, outline=INK, width=2)
    draw_text(draw, x, HEIGHT // 2, "?", 38)
    return "What color comes next in the repeating pattern?", cycle[0]


RENDERERS = {
    "object_counting": object_counting,
    "spatial_reasoning": spatial_reasoning,
    "chart_interpretation": chart_interpretation,
    "text_recognition": text_recognition,
    "pattern_recognition": pattern_recognition,
}


def generate_dataset(output: Path, *, dev_seed: int, test_seed: int, development_only: bool = False) -> None:
    """Write category manifests and PNGs under a new or empty directory."""
    if dev_seed == test_seed:
        raise ValueError("Development and test seeds must differ.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Choose a new or empty output directory: {output}")

    fingerprints = set()
    seeds = {"dev": dev_seed, "test": test_seed}
    selected_splits = {"dev": SPLITS["dev"]} if development_only else SPLITS
    for split, (count, _) in selected_splits.items():
        rng = random.Random(seeds[split])
        for category, render in RENDERERS.items():
            folder = output / split / category
            folder.mkdir(parents=True)
            examples = []
            while len(examples) < count:
                image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
                question, answer = render(ImageDraw.Draw(image), rng)
                fingerprint = hashlib.sha256(image.tobytes()).digest()
                if fingerprint in fingerprints:
                    continue
                fingerprints.add(fingerprint)

                example_id = f"{split}_{category}_{len(examples) + 1:03d}"
                filename = f"{example_id}.png"
                image.save(folder / filename)
                examples.append({
                    "id": example_id,
                    "image": filename,
                    "question": question,
                    "answer": answer,
                })
            (folder / "annotations.json").write_text(
                json.dumps(examples, indent=2) + "\n", encoding="utf-8"
            )

    metadata = {
        "image_size": [WIDTH, HEIGHT],
        "splits": {
            split: {"seed": seeds[split], "images_per_category": count}
            for split, (count, _) in selected_splits.items()
        },
    }
    (output / "dataset.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                         encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/generated"),
                        help="New or empty output directory (default: data/generated)")
    parser.add_argument("--dev-seed", type=int, default=SPLITS["dev"][1])
    parser.add_argument("--test-seed", type=int, default=SPLITS["test"][1])
    args = parser.parse_args()
    try:
        generate_dataset(args.output, dev_seed=args.dev_seed, test_seed=args.test_seed)
    except ValueError as error:
        parser.error(str(error))
    total = sum(count for count, _ in SPLITS.values()) * len(RENDERERS)
    print(f"Generated {total} images in {args.output.resolve()}")


if __name__ == "__main__":
    main()
