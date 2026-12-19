"""MLP (tabular), small CNN (Colored MNIST) and CIFAR ResNet-18.

Image models accept uint8 (N, 3, H, W) or float in [0, 1]; they normalise
internally so Integrated Gradients can operate directly on [0, 1] inputs.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_float_image(x: torch.Tensor) -> torch.Tensor:
    return x.float().div(255.0) if x.dtype == torch.uint8 else x.float()


class MLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: tuple[int, ...] = (128, 128), dropout: float = 0.0):
        super().__init__()
        self.layers = nn.ModuleList()
        prev = in_dim
        for h in hidden:
            self.layers.append(nn.Sequential(nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)))
            prev = h
        self.head = nn.Linear(prev, n_classes)

    def forward_with_features(self, x):
        feats = {}
        h = x.float()
        for i, layer in enumerate(self.layers):
            h = layer(h)
            feats[f"hidden{i + 1}"] = h
        feats["penultimate"] = feats.pop(f"hidden{len(self.layers)}")
        return self.head(h), feats

    def forward(self, x):
        return self.forward_with_features(x)[0]


class SmallCNN(nn.Module):
    """~0.4M parameters; for 28x28 Colored MNIST."""

    def __init__(self, n_classes: int = 10, in_ch: int = 3, width: int = 32):
        super().__init__()
        self.register_buffer("mean", torch.full((1, in_ch, 1, 1), 0.1))
        self.register_buffer("std", torch.full((1, in_ch, 1, 1), 0.25))
        self.conv1 = nn.Sequential(nn.Conv2d(in_ch, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
                                   nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
                                   nn.MaxPool2d(2))
        self.conv2 = nn.Sequential(nn.Conv2d(width, 2 * width, 3, padding=1), nn.BatchNorm2d(2 * width), nn.ReLU(),
                                   nn.Conv2d(2 * width, 2 * width, 3, padding=1), nn.BatchNorm2d(2 * width), nn.ReLU(),
                                   nn.MaxPool2d(2))
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(2 * width * 7 * 7, 128), nn.ReLU())
        self.head = nn.Linear(128, n_classes)

    def forward_with_features(self, x):
        x = (_to_float_image(x) - self.mean) / self.std
        c1 = self.conv1(x)
        c2 = self.conv2(c1)
        pen = self.fc(c2)
        feats = {"conv1": c1.mean(dim=(2, 3)), "conv2": c2.mean(dim=(2, 3)), "penultimate": pen}
        return self.head(pen), feats

    def forward(self, x):
        return self.forward_with_features(x)[0]


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(nn.Conv2d(in_planes, planes, 1, stride, bias=False), nn.BatchNorm2d(planes))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18CIFAR(nn.Module):
    """Standard CIFAR ResNet-18 (3x3 stem, no max-pool), ~11.2M parameters."""

    CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
    CIFAR_STD = (0.2470, 0.2435, 0.2616)

    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.register_buffer("mean", torch.tensor(self.CIFAR_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(self.CIFAR_STD).view(1, 3, 1, 1))
        self.in_planes = 64
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
        self.layer1 = self._make(64, 2, 1)
        self.layer2 = self._make(128, 2, 2)
        self.layer3 = self._make(256, 2, 2)
        self.layer4 = self._make(512, 2, 2)
        self.head = nn.Linear(512, n_classes)

    def _make(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        layers = []
        for s in [stride] + [1] * (blocks - 1):
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward_with_features(self, x):
        x = (_to_float_image(x) - self.mean) / self.std
        h = self.stem(x)
        l1 = self.layer1(h)
        l2 = self.layer2(l1)
        l3 = self.layer3(l2)
        l4 = self.layer4(l3)
        pen = l4.mean(dim=(2, 3))
        feats = {"layer1": l1.mean(dim=(2, 3)), "layer2": l2.mean(dim=(2, 3)),
                 "layer3": l3.mean(dim=(2, 3)), "penultimate": pen}
        return self.head(pen), feats

    def forward(self, x):
        return self.forward_with_features(x)[0]
