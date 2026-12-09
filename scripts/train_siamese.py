
from pathlib import Path
import random
import sys

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.siamese_model import SiameseResNet18, ContrastiveLoss
from src.siamese_dataset import PlacePairDataset


DATASET = ROOT / "data" / "GardensPointWalking"
OUTPUT = ROOT / "experiments" / "siamese"
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Training device:", device)


def evaluate(model, loader, criterion):

    model.eval()
    total_loss = 0.0

    with torch.inference_mode():
        for image_a, image_b, labels in loader:

            image_a = image_a.to(device)
            image_b = image_b.to(device)
            labels = labels.to(device)

            embedding_a, embedding_b = model(
                image_a, image_b
            )

            loss = criterion(
                embedding_a, embedding_b, labels
            )

            total_loss += loss.item()

    return total_loss / len(loader)


def main():

    train_indices = list(range(0, 140))
    validation_indices = list(range(140, 170))

    train_dataset = PlacePairDataset(
        DATASET, train_indices
    )

    validation_dataset = PlacePairDataset(
        DATASET, validation_indices
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0
    )

    print("Training pairs:", len(train_dataset))
    print("Validation pairs:", len(validation_dataset))

    model = SiameseResNet18(pretrained=True).to(device)

    criterion = ContrastiveLoss(margin=1.0)

    optimizer = torch.optim.Adam(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=0.0001
    )

    epochs = 5
    best_validation_loss = float("inf")

    for epoch in range(epochs):

        model.train()
        total_loss = 0.0

        for image_a, image_b, labels in train_loader:

            image_a = image_a.to(device)
            image_b = image_b.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            embedding_a, embedding_b = model(
                image_a, image_b
            )

            loss = criterion(
                embedding_a, embedding_b, labels
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        validation_loss = evaluate(
            model, validation_loader, criterion
        )

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.5f} | "
            f"Validation Loss: {validation_loss:.5f}"
        )

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            torch.save(
                model.state_dict(),
                OUTPUT / "siamese_resnet18.pth"
            )

            print("Saved best model.")

    print("\nTRAINING COMPLETED")


if __name__ == "__main__":
    main()
