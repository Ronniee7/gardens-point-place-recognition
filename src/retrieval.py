
from pathlib import Path

import torch
import torch.nn.functional as F

from src.feature_extractor import ResNet18FeatureExtractor


ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "GardensPointWalking"


def load_image_paths(folder):
    return sorted(
        folder.glob("*.jpg"),
        key=lambda p: int(p.stem.replace("Image", ""))
    )


def extract_features(extractor, image_paths):
    features = []

    for i, path in enumerate(image_paths):
        feature = extractor.extract(path)
        features.append(feature)

        if (i + 1) % 25 == 0:
            print(f"Processed {i + 1}/{len(image_paths)} images")

    return torch.stack(features)


def retrieve(query_features, reference_features, reference_paths, top_k=5):

    query_features = F.normalize(query_features, p=2, dim=0)

    reference_features = F.normalize(
        reference_features,
        p=2,
        dim=1
    )

    distances = 1 - torch.matmul(
        reference_features,
        query_features
    )

    top_distances, top_indices = torch.topk(
        distances,
        k=top_k,
        largest=False
    )

    results = []

    for distance, index in zip(top_distances, top_indices):

        results.append({
            "image": reference_paths[index.item()].name,
            "distance": distance.item()
        })

    return results


def main():

    reference_paths = load_image_paths(DATASET / "day_left")
    query_paths = load_image_paths(DATASET / "night_right")

    print("Reference images:", len(reference_paths))
    print("Query images:", len(query_paths))

    extractor = ResNet18FeatureExtractor()

    print("\nExtracting reference features...")
    reference_features = extract_features(
        extractor,
        reference_paths
    )

    print("\nExtracting query features...")
    query_features = extract_features(
        extractor,
        query_paths
    )

    print("\nTesting query Image050.jpg")

    query_index = 50

    results = retrieve(
        query_features[query_index],
        reference_features,
        reference_paths,
        top_k=5
    )

    print("\nTOP 5 MATCHES")
    print("-" * 45)

    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. {result['image']} "
            f"| Distance: {result['distance']:.5f}"
        )


if __name__ == "__main__":
    main()
