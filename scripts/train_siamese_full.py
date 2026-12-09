
from pathlib import Path
import csv
import torch
from torch.utils.data import DataLoader

from src.siamese_model import SiameseResNet18, ContrastiveLoss
from src.siamese_dataset import PlacePairDataset


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_ROOT = Path("data/GardensPointWalking")
OUTPUT_DIR = Path("experiments/siamese")
RESULTS_DIR = Path("results/tables")

CHECKPOINT_PATH = OUTPUT_DIR / "siamese_resnet18_full.pth"
HISTORY_PATH = RESULTS_DIR / "full_training_history.csv"

BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 1e-4
SEED = 42

torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load all 200 corresponding locations
# --------------------------------------------------

print("=" * 60)
print("FULL-DATA SIAMESE RESNET18 TRAINING")
print("=" * 60)

dataset = PlacePairDataset(
    root=DATASET_ROOT,
    indices=range(200),
    pairs_per_location=4,
    seed=SEED
)

print(f"Locations used: 200")
print(f"Training pairs generated: {len(dataset)}")
print(f"Device: {device}")

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)


# --------------------------------------------------
# Initialize model and optimization
# --------------------------------------------------

model = SiameseResNet18(pretrained=True).to(device)

criterion = ContrastiveLoss(margin=1.0)

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# Training
# --------------------------------------------------

history = []

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for image_a, image_b, labels in loader:
        image_a = image_a.to(device)
        image_b = image_b.to(device)
        labels = labels.float().to(device)

        optimizer.zero_grad()

        embedding_a, embedding_b = model(image_a, image_b)
        loss = criterion(embedding_a, embedding_b, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(loader)

    history.append({
        "epoch": epoch + 1,
        "training_loss": average_loss
    })

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Training Loss: {average_loss:.5f}"
    )


# --------------------------------------------------
# Save final model and training history
# --------------------------------------------------

torch.save(model.state_dict(), CHECKPOINT_PATH)

with open(HISTORY_PATH, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["epoch", "training_loss"]
    )
    writer.writeheader()
    writer.writerows(history)

print("\nTraining completed.")
print(f"Model saved to: {CHECKPOINT_PATH}")
print(f"Training history saved to: {HISTORY_PATH}")
