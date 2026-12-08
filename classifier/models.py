"""Model zoo: a baseline CNN, a residual CNN with SE attention, and ResNet-18 transfer learning."""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class ConvBNAct(nn.Sequential):
    """Conv2d -> BatchNorm2d -> ReLU, the basic unit of every CNN in this file."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class SqueezeExcitation(nn.Module):
    """Channel attention (Hu et al., 2018): re-weights feature maps by global context."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class ResidualBlock(nn.Module):
    """Basic residual block (He et al., 2016) with optional SE attention.

    x -> Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> [SE] -> (+ shortcut) -> ReLU
    A 1x1 projection is used on the shortcut whenever shape changes.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, use_se: bool = True) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(in_ch, out_ch, stride=stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.se = SqueezeExcitation(out_ch) if use_se else nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.se(self.conv2(self.conv1(x)))
        return self.act(out + self.shortcut(x))


def _init_weights(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.zeros_(m.bias)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class SimpleCNN(nn.Module):
    """Baseline: 3 x (Conv-BN-ReLU-MaxPool) + MLP head.

    [B,3,H,W] -> [B,32,H/2] -> [B,64,H/4] -> [B,128,H/8] -> AdaptiveAvgPool(4x4) -> FC
    """

    def __init__(self, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBNAct(3, 32), nn.MaxPool2d(2),
            ConvBNAct(32, 64), nn.MaxPool2d(2),
            ConvBNAct(64, 128), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),  # logits (no softmax: CrossEntropyLoss applies it)
        )
        _init_weights(self)

    @property
    def cam_layer(self) -> nn.Module:
        """Last convolutional block, used as the Grad-CAM target."""
        return self.features[-2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


class ResSECNN(nn.Module):
    """Residual CNN with Squeeze-and-Excitation attention, trained from scratch.

    Stem: Conv3x3/2 -> Conv3x3 -> MaxPool  [B, 32,  H/4,  W/4]
    Stage 1: 2 x ResidualBlock(32)          [B, 32,  H/4,  W/4]
    Stage 2: 2 x ResidualBlock(64,  /2)     [B, 64,  H/8,  W/8]
    Stage 3: 2 x ResidualBlock(128, /2)     [B, 128, H/16, W/16]
    Stage 4: 2 x ResidualBlock(256, /2)     [B, 256, H/32, W/32]
    Global average pool -> Dropout -> Linear(256 -> num_classes)

    ~2.8 M parameters: about 4x smaller than ResNet-18, small enough to train on a laptop CPU.
    """

    def __init__(
        self,
        num_classes: int,
        widths: tuple[int, ...] = (32, 64, 128, 256),
        blocks_per_stage: int = 2,
        dropout: float = 0.3,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(3, 32, stride=2),
            ConvBNAct(32, 32),
            nn.MaxPool2d(2),
        )
        stages = []
        in_ch = 32
        for i, width in enumerate(widths):
            blocks = []
            for j in range(blocks_per_stage):
                stride = 2 if (j == 0 and i > 0) else 1
                blocks.append(ResidualBlock(in_ch, width, stride=stride, use_se=use_se))
                in_ch = width
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.Sequential(*stages)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_ch, num_classes),
        )
        _init_weights(self)
        # Zero-init the last BN of each residual branch: every block starts as identity,
        # which stabilises early training (Goyal et al., 2017).
        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.zeros_(m.conv2[1].weight)

    @property
    def cam_layer(self) -> nn.Module:
        return self.stages[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.stages(self.stem(x)))


class ResNet18Transfer(nn.Module):
    """ImageNet-pretrained ResNet-18 with a new classification head (transfer learning)."""

    def __init__(self, num_classes: int, pretrained: bool = True, dropout: float = 0.2,
                 freeze_backbone: bool = False) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
        if freeze_backbone:
            for name, param in self.backbone.named_parameters():
                if not name.startswith("fc."):
                    param.requires_grad = False

    @property
    def cam_layer(self) -> nn.Module:
        return self.backbone.layer4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


MODEL_REGISTRY: dict[str, Callable[..., nn.Module]] = {
    "simple_cnn": SimpleCNN,
    "res_se_cnn": ResSECNN,
    "resnet18": ResNet18Transfer,
}


def build_model(name: str, num_classes: int, **kwargs) -> nn.Module:
    """Instantiate a model from `MODEL_REGISTRY` by name."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from {sorted(MODEL_REGISTRY)}")
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")
    return MODEL_REGISTRY[name](num_classes=num_classes, **kwargs)
