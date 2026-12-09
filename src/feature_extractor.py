
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms


class ResNet18FeatureExtractor:
    """
    Extract 512-dimensional image features using
    pretrained ResNet18.
    """

    def __init__(self, device=None):

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Loading ResNet18 on: {self.device}")

        weights = models.ResNet18_Weights.DEFAULT

        self.model = models.resnet18(weights=weights)

        # Remove the final classification layer.
        self.model.fc = nn.Identity()

        self.model = self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def extract(self, image_path):

        image = Image.open(image_path).convert("RGB")

        image_tensor = self.transform(image)
        image_tensor = image_tensor.unsqueeze(0)
        image_tensor = image_tensor.to(self.device)

        with torch.inference_mode():
            features = self.model(image_tensor)

        # Return a one-dimensional 512-element vector.
        features = features.squeeze(0)

        return features.cpu()
