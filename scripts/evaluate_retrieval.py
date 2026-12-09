
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.feature_extractor import ResNet18FeatureExtractor
from src.retrieval import load_image_paths, extract_features


DATASET = ROOT / "data" / "GardensPointWalking"
TOLERANCE = 3


def image_index(path):
    return int(path.stem.replace("Image", ""))


def main():

    reference_paths = load_image_paths(DATASET / "day_left")
    query_paths = load_image_paths(DATASET / "night_right")

    extractor = ResNet18FeatureExtractor()

    print("\nExtracting reference features...")
    reference_features = extract_features(
        extractor, reference_paths
    )

    print("\nExtracting query features...")
    query_features = extract_features(
        extractor, query_paths
    )

    reference_features = F.normalize(
        reference_features, p=2, dim=1
    )

    query_features = F.normalize(
        query_features, p=2, dim=1
    )

    # Compare every query against every reference image.
    distance_matrix = 1 - torch.matmul(
        query_features,
        reference_features.T
    )

    exact_top1 = 0
    exact_top5 = 0
    nearby_top1 = 0
    nearby_top5 = 0

    for query_position, query_path in enumerate(query_paths):

        correct_index = image_index(query_path)

        ranked_indices = torch.argsort(
            distance_matrix[query_position]
        ).tolist()

        top1_indices = ranked_indices[:1]
        top5_indices = ranked_indices[:5]

        top1_image_indices = [
            image_index(reference_paths[i])
            for i in top1_indices
        ]

        top5_image_indices = [
            image_index(reference_paths[i])
            for i in top5_indices
        ]

        if correct_index in top1_image_indices:
            exact_top1 += 1

        if correct_index in top5_image_indices:
            exact_top5 += 1

        if any(
            abs(index - correct_index) <= TOLERANCE
            for index in top1_image_indices
        ):
            nearby_top1 += 1

        if any(
            abs(index - correct_index) <= TOLERANCE
            for index in top5_image_indices
        ):
            nearby_top5 += 1

    total = len(query_paths)

    print("\nPLACE RECOGNITION EVALUATION")
    print("=" * 45)

    print(f"Total queries: {total}")

    print("\nEXACT MATCH")
    print(f"Recall@1: {exact_top1 / total:.4f}")
    print(f"Recall@5: {exact_top5 / total:.4f}")

    print(f"\nNEIGHBOURHOOD MATCH (±{TOLERANCE} frames)")
    print(f"Recall@1: {nearby_top1 / total:.4f}")
    print(f"Recall@5: {nearby_top5 / total:.4f}")

    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":
    main()
