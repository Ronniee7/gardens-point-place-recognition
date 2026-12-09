
from pathlib import Path
import sys
import csv

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

from PIL import Image
from torchvision import transforms

# Ensure Python can find the src package when this file is run directly.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.siamese_model import SiameseResNet18


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_ROOT = ROOT / "data" / "GardensPointWalking"
CHECKPOINT = ROOT / "experiments" / "siamese" / "siamese_resnet18_full.pth"

OUTPUT_DIR = ROOT / "results"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

NUM_LOCATIONS = 200
QUERY_INDEX_FOR_FIGURE = 180
TOP_K = 5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# Load model
# --------------------------------------------------

print("=" * 65)
print("FULL-DATA SIAMESE RESNET18 — RETRIEVAL DEMONSTRATION")
print("=" * 65)

if not CHECKPOINT.exists():
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

model = SiameseResNet18(pretrained=False).to(device)
state = torch.load(CHECKPOINT, map_location=device)
model.load_state_dict(state)
model.eval()

print(f"Checkpoint: {CHECKPOINT.name}")
print(f"Device: {device}")


# --------------------------------------------------
# Extract embeddings
# --------------------------------------------------

def load_and_embed(folder_name):
    folder = DATA_ROOT / folder_name
    embeddings = []
    image_paths = []

    with torch.no_grad():
        for index in range(NUM_LOCATIONS):
            image_path = folder / f"Image{index:03d}.jpg"

            if not image_path.exists():
                raise FileNotFoundError(image_path)

            image = Image.open(image_path).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(device)

            embedding = model.forward_once(tensor)
            embeddings.append(embedding.cpu())
            image_paths.append(image_path)

    return torch.cat(embeddings, dim=0), image_paths


print("\nExtracting reference embeddings...")
reference_embeddings, reference_paths = load_and_embed("day_left")

print("Extracting query embeddings...")
query_embeddings, query_paths = load_and_embed("night_right")


# --------------------------------------------------
# Compute cosine distances and rankings
# --------------------------------------------------

reference_embeddings = F.normalize(reference_embeddings, p=2, dim=1)
query_embeddings = F.normalize(query_embeddings, p=2, dim=1)

similarity = query_embeddings @ reference_embeddings.T
distances = 1.0 - similarity

rankings = torch.argsort(distances, dim=1)

rows = []

for query_index in range(NUM_LOCATIONS):
    ranked_indices = rankings[query_index].tolist()

    top1 = ranked_indices[0]
    top5 = ranked_indices[:5]

    exact_rank = ranked_indices.index(query_index) + 1
    nearest_offset = abs(top1 - query_index)

    rows.append({
        "query_index": query_index,
        "top1_match": top1,
        "top1_distance": float(distances[query_index, top1]),
        "exact_match_rank": exact_rank,
        "top1_frame_offset": nearest_offset,
        "exact_match_top5": int(query_index in top5),
        "within_3_top1": int(abs(top1 - query_index) <= 3),
        "within_3_top5": int(any(abs(i - query_index) <= 3 for i in top5)),
        "within_10_top1": int(abs(top1 - query_index) <= 10),
        "within_10_top5": int(any(abs(i - query_index) <= 10 for i in top5)),
    })


# --------------------------------------------------
# Save per-query retrieval results
# --------------------------------------------------

csv_path = TABLE_DIR / "full_model_retrieval_results.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


# --------------------------------------------------
# Calculate training-set demonstration metrics
# --------------------------------------------------

def mean_metric(key):
    return np.mean([row[key] for row in rows]) * 100


metrics = {
    "Exact Recall@1": mean_metric("exact_match_top5")
        if False else np.mean([
            row["exact_match_rank"] == 1 for row in rows
        ]) * 100,
    "Exact Recall@5": mean_metric("exact_match_top5"),
    "Within ±3 Recall@1": mean_metric("within_3_top1"),
    "Within ±3 Recall@5": mean_metric("within_3_top5"),
    "Within ±10 Recall@1": mean_metric("within_10_top1"),
    "Within ±10 Recall@5": mean_metric("within_10_top5"),
}

print("\nTRAINING-SET RETRIEVAL DEMONSTRATION")
print("-" * 65)

for name, value in metrics.items():
    print(f"{name:<25}: {value:6.2f}%")

print("\nThese results are not independent test-set performance.")


# --------------------------------------------------
# Visualize one query and its top five matches
# --------------------------------------------------

query_index = QUERY_INDEX_FOR_FIGURE
ranked_indices = rankings[query_index][:TOP_K].tolist()

fig, axes = plt.subplots(1, TOP_K + 1, figsize=(18, 4.5))

query_image = Image.open(query_paths[query_index]).convert("RGB")
axes[0].imshow(query_image)
axes[0].set_title(f"Query\nNight Right #{query_index}")
axes[0].axis("off")

for rank, reference_index in enumerate(ranked_indices, start=1):
    image = Image.open(reference_paths[reference_index]).convert("RGB")
    distance = float(distances[query_index, reference_index])
    offset = abs(reference_index - query_index)

    axes[rank].imshow(image)
    axes[rank].set_title(
        f"Rank {rank}\nDay Left #{reference_index}\n"
        f"Distance: {distance:.3f}\n"
        f"Frame offset: {offset}"
    )
    axes[rank].axis("off")

fig.suptitle(
    "Full-Data Siamese ResNet18: Visual Place Retrieval",
    fontsize=14
)
plt.tight_layout()

figure_path = FIGURE_DIR / "full_model_retrieval_example.png"
plt.savefig(figure_path, dpi=300, bbox_inches="tight")
plt.close()

print("\nSaved files:")
print(f"Retrieval figure: {figure_path}")
print(f"Retrieval results: {csv_path}")
print("\nDemonstration completed successfully.")
