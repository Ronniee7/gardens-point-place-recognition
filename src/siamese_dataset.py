
from pathlib import Path
import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class PlacePairDataset(Dataset):

    def __init__(
        self,
        root,
        indices,
        pairs_per_location=4,
        seed=42
    ):
        self.root = Path(root)
        self.pairs = []

        rng = random.Random(seed)
        indices = list(indices)

        for index in indices:

            # Positive pair: same physical location.
            self.pairs.append((index, index, 1.0))

            # Negative candidates: sufficiently distant
            # locations within the same data split.
            candidates = [
                candidate
                for candidate in indices
                if abs(candidate - index) >= 10
            ]

            # Sample only as many negatives as needed.
            number_of_negatives = min(
                pairs_per_location - 1,
                len(candidates)
            )

            selected = rng.sample(
                candidates,
                number_of_negatives
            )

            for negative_index in selected:
                self.pairs.append(
                    (index, negative_index, 0.0)
                )

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        print(f"Created {len(self.pairs)} image pairs.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, position):

        index_a, index_b, label = self.pairs[position]

        path_a = (
            self.root / "day_left" /
            f"Image{index_a:03d}.jpg"
        )

        path_b = (
            self.root / "night_right" /
            f"Image{index_b:03d}.jpg"
        )

        image_a = Image.open(path_a).convert("RGB")
        image_b = Image.open(path_b).convert("RGB")

        image_a = self.transform(image_a)
        image_b = self.transform(image_b)

        return image_a, image_b, label
