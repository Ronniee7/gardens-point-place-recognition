
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.siamese_model import SiameseResNet18

DATASET = ROOT / "data" / "GardensPointWalking"
CHECKPOINT = ROOT / "experiments" / "siamese" / "siamese_resnet18.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEST_INDICES = list(range(170, 200))
TOP_K_VALUES = (1, 5)
TOLERANCES = (0, 3, 10)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def load_image(path):
    image = Image.open(path).convert("RGB")
    return transform(image).unsqueeze(0).to(DEVICE)


def extract_embedding(model, path, siamese=False):
    image = load_image(path)

    with torch.inference_mode():
        if siamese:
            embedding = model.forward_once(image)
        else:
            embedding = model(image)

    return F.normalize(embedding.squeeze(0), p=2, dim=0).cpu()


def evaluate_model(model, siamese=False):
    reference_paths = [
        DATASET / "day_left" / f"Image{i:03d}.jpg"
        for i in TEST_INDICES
    ]

    query_paths = [
        DATASET / "night_right" / f"Image{i:03d}.jpg"
        for i in TEST_INDICES
    ]

    print("Extracting reference embeddings...")
    reference_embeddings = torch.stack([
        extract_embedding(model, path, siamese)
        for path in reference_paths
    ])

    print("Extracting query embeddings...")
    query_embeddings = torch.stack([
        extract_embedding(model, path, siamese)
        for path in query_paths
    ])

    # Cosine distance: smaller values indicate greater similarity.
    distances = 1 - query_embeddings @ reference_embeddings.T

    results = {}

    for tolerance in TOLERANCES:
        for k in TOP_K_VALUES:
            correct = 0

            for query_position, query_index in enumerate(TEST_INDICES):
                ranked_positions = torch.argsort(
                    distances[query_position]
                )[:k]

                retrieved_indices = [
                    TEST_INDICES[position.item()]
                    for position in ranked_positions
                ]

                if any(
                    abs(retrieved_index - query_index) <= tolerance
                    for retrieved_index in retrieved_indices
                ):
                    correct += 1

            recall = correct / len(TEST_INDICES)
            results[(tolerance, k)] = recall

    return results


def print_results(name, results):
    print(f"\n{name}")
    print("-" * 65)

    for tolerance in TOLERANCES:
        label = "Exact match" if tolerance == 0 else f"Within ±{tolerance} frames"

        r1 = results[(tolerance, 1)] * 100
        r5 = results[(tolerance, 5)] * 100

        print(
            f"{label:<24} | Recall@1: {r1:6.2f}% "
            f"| Recall@5: {r5:6.2f}%"
        )


def main():
    print(f"Running evaluation on: {DEVICE}")
    print(f"Test queries: {len(TEST_INDICES)}")

    print("\nLoading pretrained ResNet18...")
    weights = models.ResNet18_Weights.DEFAULT
    pretrained_model = models.resnet18(weights=weights)
    pretrained_model.fc = torch.nn.Identity()
    pretrained_model = pretrained_model.to(DEVICE).eval()

    pretrained_results = evaluate_model(pretrained_model)

    print("\nLoading trained Siamese ResNet18...")
    siamese_model = SiameseResNet18(pretrained=False).to(DEVICE)

    state = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )
    siamese_model.load_state_dict(state)
    siamese_model.eval()

    siamese_results = evaluate_model(siamese_model, siamese=True)

    print("\n" + "=" * 65)
    print("CROSS-CONDITION PLACE RECOGNITION EVALUATION")
    print("=" * 65)

    print_results("PRETRAINED RESNET18", pretrained_results)
    print_results("SIAMESE RESNET18", siamese_results)

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
