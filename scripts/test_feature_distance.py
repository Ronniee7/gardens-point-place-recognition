
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.feature_extractor import ResNet18FeatureExtractor
from src.distance import (
    cosine_distance,
    euclidean_distance,
    normalized_euclidean_distance
)


DATASET = ROOT / "data" / "GardensPointWalking"

# Same physical location.
image_a = DATASET / "day_left" / "Image050.jpg"
image_b = DATASET / "night_right" / "Image050.jpg"

# Different indexed location.
image_c = DATASET / "night_right" / "Image100.jpg"


def main():

    for path in [image_a, image_b, image_c]:
        if not path.exists():
            raise FileNotFoundError(path)

    extractor = ResNet18FeatureExtractor()

    print("\nExtracting image features...")

    features_a = extractor.extract(image_a)
    features_b = extractor.extract(image_b)
    features_c = extractor.extract(image_c)

    print("\nFEATURE EXTRACTION")
    print("-" * 45)

    print("Image A feature shape:", features_a.shape)
    print("Image B feature shape:", features_b.shape)
    print("Image C feature shape:", features_c.shape)

    print("\nSAME LOCATION: Image050 vs Image050")
    print("-" * 45)

    print(
        "Cosine distance:",
        cosine_distance(features_a, features_b)
    )

    print(
        "Euclidean distance:",
        euclidean_distance(features_a, features_b)
    )

    print(
        "Normalized Euclidean distance:",
        normalized_euclidean_distance(features_a, features_b)
    )

    print("\nDIFFERENT INDEX: Image050 vs Image100")
    print("-" * 45)

    print(
        "Cosine distance:",
        cosine_distance(features_a, features_c)
    )

    print(
        "Euclidean distance:",
        euclidean_distance(features_a, features_c)
    )

    print(
        "Normalized Euclidean distance:",
        normalized_euclidean_distance(features_a, features_c)
    )

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
