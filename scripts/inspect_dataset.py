
from pathlib import Path
from collections import Counter
from PIL import Image, ImageOps, ImageDraw
import re
import json

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "GardensPointWalking"
RESULTS = ROOT / "results" / "figures"

SEQUENCES = ["day_left", "day_right", "night_right"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def natural_key(path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def get_images(folder):
    return sorted(
        [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        ],
        key=natural_key
    )


def inspect_sequence(name):
    folder = DATASET / name

    if not folder.exists():
        raise FileNotFoundError(f"Missing sequence: {folder}")

    images = get_images(folder)

    print(f"\n{'=' * 60}")
    print(f"SEQUENCE: {name}")
    print(f"{'=' * 60}")
    print(f"Total images: {len(images)}")

    print("\nFirst 10 filenames:")
    for image in images[:10]:
        print(" ", image.name)

    dimensions = Counter()
    formats = Counter()
    invalid = []

    for path in images:
        try:
            with Image.open(path) as img:
                dimensions[img.size] += 1
                formats[img.format] += 1
                img.verify()
        except Exception as exc:
            invalid.append((path.name, str(exc)))

    print("\nImage dimensions:")
    for dimension, count in dimensions.items():
        print(f"  {dimension}: {count}")

    print("\nImage formats:")
    for fmt, count in formats.items():
        print(f"  {fmt}: {count}")

    print(f"Invalid images: {len(invalid)}")

    for filename, error in invalid[:5]:
        print(f"  {filename}: {error}")

    return images


def create_contact_sheet(sequences):
    RESULTS.mkdir(parents=True, exist_ok=True)

    sample_positions = [0, 50, 100, 150, 199]
    cell_width = 240
    cell_height = 180
    label_height = 30

    sheet = Image.new(
        "RGB",
        (
            cell_width * len(sample_positions),
            (cell_height + label_height) * len(SEQUENCES)
        ),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for row, name in enumerate(SEQUENCES):
        images = sequences[name]

        for col, position in enumerate(sample_positions):
            if position >= len(images):
                continue

            path = images[position]

            with Image.open(path) as original:
                img = ImageOps.exif_transpose(original).convert("RGB")
                img.thumbnail((cell_width - 10, cell_height - 10))

                x = col * cell_width
                y = row * (cell_height + label_height)

                sheet.paste(img, (x, y))

                draw.text(
                    (x + 5, y + cell_height),
                    f"{name}: {path.name}",
                    fill="black"
                )

    output = RESULTS / "dataset_contact_sheet.png"
    sheet.save(output)

    print(f"\nContact sheet saved: {output}")


def compare_sequences(sequences):
    print(f"\n{'=' * 60}")
    print("CORRESPONDENCE CHECK")
    print(f"{'=' * 60}")

    stem_maps = {}

    for name, images in sequences.items():
        stem_maps[name] = {
            path.stem: path for path in images
        }

    reference = set(stem_maps["day_left"])

    for name in SEQUENCES[1:]:
        current = set(stem_maps[name])
        common = reference.intersection(current)

        print(f"\nday_left vs {name}")
        print(f"Shared filename stems: {len(common)}")
        print(f"Missing from {name}: {len(reference - current)}")
        print(f"Extra in {name}: {len(current - reference)}")

    print("\nFirst 10 shared filename stems:")
    common = sorted(
        reference.intersection(stem_maps["night_right"]),
        key=lambda x: natural_key(Path(x))
    )

    print(common[:10])

    print(
        "\nNOTE: Matching filename stems are evidence of "
        "correspondence. We will verify the actual naming "
        "and ordering before generating training pairs."
    )


def main():
    if not DATASET.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET}"
        )

    sequences = {}

    for name in SEQUENCES:
        sequences[name] = inspect_sequence(name)

    compare_sequences(sequences)
    create_contact_sheet(sequences)

    summary = {
        name: {
            "count": len(images),
            "first_image": images[0].name if images else None,
            "last_image": images[-1].name if images else None
        }
        for name, images in sequences.items()
    }

    output = ROOT / "results" / "dataset_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=4))

    print("\n" + "=" * 60)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 60)
    print(f"Total images: {sum(len(v) for v in sequences.values())}")
    print(f"Summary: {output}")


if __name__ == "__main__":
    main()
