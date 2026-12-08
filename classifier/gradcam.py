"""Grad-CAM (Selvaraju et al., 2017): which image regions drove a prediction."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inputs, output):
        self._activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out):
        self._gradients = grad_out[0].detach()

    def __call__(self, image: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        """Return a [H, W] heat-map in [0, 1] for a single image tensor [1, 3, H, W]."""
        self.model.eval()
        image = image.clone().requires_grad_(True)
        logits = self.model(image)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1))
        self.model.zero_grad(set_to_none=True)
        logits[0, class_idx].backward()

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)            # [1, C, 1, 1]
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))  # [1, 1, h, w]
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), class_idx

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()


def overlay_heatmap(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [H, W] heat-map onto an RGB uint8 image."""
    import matplotlib

    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    blended = (1 - alpha) * image.astype(np.float32) / 255.0 + alpha * heat
    return (np.clip(blended, 0, 1) * 255).astype(np.uint8)
