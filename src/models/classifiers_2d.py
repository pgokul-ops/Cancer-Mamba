"""2D downstream classifiers: TinyCNN2D (port of TinyCNN3D) and ImageNet-pretrained ResNet-18."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class TinyCNN2D(nn.Module):
    """Native 2D port of TinyCNN3D (Conv2d-BN-ReLU-MaxPool2d x4 + GAP + Dropout + Linear)."""

    def __init__(self, in_channels: int = 1, num_classes: int = 5, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ResNet18Classifier(nn.Module):
    """ImageNet-pretrained ResNet-18 adapted consistently for 1-channel [0, 1] ultrasound inputs."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        return self.backbone(x)


def build_classifier(name: str, num_classes: int = 5, pretrained: bool = True) -> nn.Module:
    if name == "tiny_cnn_2d":
        return TinyCNN2D(in_channels=1, num_classes=num_classes)
    if name == "resnet18":
        return ResNet18Classifier(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown classifier: {name}")


def get_param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

