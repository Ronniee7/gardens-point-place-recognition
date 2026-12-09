
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class SiameseResNet18(nn.Module):

    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        self.backbone = models.resnet18(weights=weights)

        # ResNet18 produces 512 features before classification.
        self.backbone.fc = nn.Identity()

        # Learn a compact 128-dimensional representation.
        self.projection = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )

        # Fine-tune layer4 and the projection head.
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        for parameter in self.backbone.layer4.parameters():
            parameter.requires_grad = True

    def forward_once(self, image):
        features = self.backbone(image)
        embedding = self.projection(features)

        return F.normalize(embedding, p=2, dim=1)

    def forward(self, image_a, image_b):
        embedding_a = self.forward_once(image_a)
        embedding_b = self.forward_once(image_b)

        return embedding_a, embedding_b


class ContrastiveLoss(nn.Module):

    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, embedding_a, embedding_b, label):

        distance = F.pairwise_distance(
            embedding_a, embedding_b
        )

        positive_loss = label * distance.pow(2)

        negative_loss = (1 - label) * torch.clamp(
            self.margin - distance,
            min=0
        ).pow(2)

        return (positive_loss + negative_loss).mean()
