
from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

FIGURES = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

# Recorded training history from the completed five-epoch run.
training_history = [
    {"epoch": 1, "train_loss": 0.13199, "validation_loss": 0.13699},
    {"epoch": 2, "train_loss": 0.06810, "validation_loss": 0.12965},
    {"epoch": 3, "train_loss": 0.04932, "validation_loss": 0.13629},
    {"epoch": 4, "train_loss": 0.03956, "validation_loss": 0.13861},
    {"epoch": 5, "train_loss": 0.03834, "validation_loss": 0.14790},
]

# Evaluation results from the 30 held-out test queries.
evaluation = [
    {
        "criterion": "Exact",
        "tolerance_frames": 0,
        "pretrained_recall_at_1": 10.00,
        "pretrained_recall_at_5": 30.00,
        "siamese_recall_at_1": 10.00,
        "siamese_recall_at_5": 36.67,
    },
    {
        "criterion": "Within ±3 frames",
        "tolerance_frames": 3,
        "pretrained_recall_at_1": 40.00,
        "pretrained_recall_at_5": 70.00,
        "siamese_recall_at_1": 50.00,
        "siamese_recall_at_5": 83.33,
    },
    {
        "criterion": "Within ±10 frames",
        "tolerance_frames": 10,
        "pretrained_recall_at_1": 66.67,
        "pretrained_recall_at_5": 100.00,
        "siamese_recall_at_1": 76.67,
        "siamese_recall_at_5": 96.67,
    },
]


def save_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_training_history():
    epochs = [item["epoch"] for item in training_history]
    train = [item["train_loss"] for item in training_history]
    validation = [item["validation_loss"] for item in training_history]

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, train, marker="o", label="Training loss")
    plt.plot(epochs, validation, marker="s", label="Validation loss")

    plt.xlabel("Epoch")
    plt.ylabel("Contrastive loss")
    plt.title("Siamese ResNet18 Training and Validation Loss")
    plt.xticks(epochs)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    path = FIGURES / "training_validation_loss.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_model_comparison():
    labels = ["Exact", "±3 frames", "±10 frames"]

    pretrained = [
        item["pretrained_recall_at_5"] for item in evaluation
    ]
    siamese = [
        item["siamese_recall_at_5"] for item in evaluation
    ]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar(x - width / 2, pretrained, width, label="Pretrained ResNet18")
    plt.bar(x + width / 2, siamese, width, label="Siamese ResNet18")

    plt.ylabel("Recall@5 (%)")
    plt.xlabel("Matching criterion")
    plt.title("Place Recognition: Model Comparison")
    plt.xticks(x, labels)
    plt.ylim(0, 110)
    plt.grid(axis="y", alpha=0.3)
    plt.legend()

    plt.tight_layout()

    path = FIGURES / "model_comparison.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def main():
    save_csv(TABLES / "training_history.csv", training_history)
    save_csv(TABLES / "evaluation_metrics.csv", evaluation)

    print("Saved training and evaluation CSV files.")

    plot_training_history()
    plot_model_comparison()

    print("\nFINAL ARTIFACT GENERATION COMPLETED")
    print(f"Figures: {FIGURES}")
    print(f"Tables: {TABLES}")


if __name__ == "__main__":
    main()
