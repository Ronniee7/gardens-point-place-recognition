
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.siamese_model import SiameseResNet18


DATASET = ROOT / "data" / "GardensPointWalking"
CHECKPOINT = ROOT / "experiments" / "siamese" / "siamese_resnet18.pth"

OUTPUT = ROOT / "results" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

QUERY_INDEX = 180
TOP_K = 5
TOLERANCE = 3


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def extract_embedding(model, image_path):

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        embedding = model.forward_once(tensor)

    return embedding.squeeze(0).cpu()


def main():

    print("Loading trained Siamese ResNet18...")

    model = SiameseResNet18(pretrained=False).to(DEVICE)

    state = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    reference_paths = sorted(
        (DATASET / "day_left").glob("*.jpg"),
        key=lambda p: int(p.stem.replace("Image", ""))
    )

    query_path = (
        DATASET / "night_right" /
        f"Image{QUERY_INDEX:03d}.jpg"
    )

    if not query_path.exists():
        raise FileNotFoundError(query_path)

    print("Extracting query feature...")

    query_embedding = extract_embedding(
        model, query_path
    )

    print("Extracting reference features...")

    reference_embeddings = torch.stack([
        extract_embedding(model, path)
        for path in reference_paths
    ])

    reference_embeddings = F.normalize(
        reference_embeddings, p=2, dim=1
    )

    query_embedding = F.normalize(
        query_embedding, p=2, dim=0
    )

    distances = 1 - (
        reference_embeddings @ query_embedding
    )

    best_distances, best_indices = torch.topk(
        distances,
        k=TOP_K,
        largest=False
    )

    print("\nTOP FIVE RETRIEVAL RESULTS")
    print("-" * 55)

    results = []

    for rank, (distance, index) in enumerate(
        zip(best_distances, best_indices), start=1
    ):

        path = reference_paths[index.item()]

        retrieved_index = int(
            path.stem.replace("Image", "")
        )

        exact = retrieved_index == QUERY_INDEX

        nearby = (
            abs(retrieved_index - QUERY_INDEX)
            <= TOLERANCE
        )

        status = (
            "EXACT MATCH" if exact
            else "NEARBY" if nearby
            else "OTHER"
        )

        print(
            f"{rank}. {path.name} | "
            f"Distance: {distance.item():.5f} | "
            f"{status}"
        )

        results.append((path, distance.item(), status))

    # Create visual comparison.
    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 9)
    )

    axes = axes.flatten()

    query_image = Image.open(query_path).convert("RGB")

    axes[0].imshow(query_image)
    axes[0].set_title(
        f"QUERY\n{query_path.name}",
        fontsize=12,
        fontweight="bold"
    )
    axes[0].axis("off")

    for i, (path, distance, status) in enumerate(
        results, start=1
    ):

        image = Image.open(path).convert("RGB")

        axes[i].imshow(image)

        axes[i].set_title(
            f"Rank {i}: {path.name}\n"
            f"Distance: {distance:.4f}\n"
            f"{status}",
            fontsize=10
        )

        axes[i].axis("off")

    fig.suptitle(
        "Siamese ResNet18 - Visual Place Recognition",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    output_path = OUTPUT / "siamese_retrieval_example.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("\nVisualization saved to:")
    print(output_path)


if __name__ == "__main__":
    main()
