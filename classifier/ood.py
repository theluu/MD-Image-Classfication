"""Out-of-distribution (OOD) detection: reject inputs that do not look like the training data.

A softmax classifier always answers with one of its classes, even for a photo of a cat or a whiteboard
sketch, often with >95 % "confidence". We therefore gate predictions with the Mahalanobis distance of the
penultimate-layer features to the training distribution (Lee et al., NeurIPS 2018):

    score(x) = (f(x) - mu)^T  Sigma^-1  (f(x) - mu)

mu / Sigma are estimated on the training set (Ledoit-Wolf shrinkage keeps Sigma well conditioned) and the
rejection threshold is a high percentile (default 99.5) of the scores of the *validation* images, so about
0.5 % of genuine chest X-rays are expected to be flagged.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def head_layer(model: nn.Module) -> nn.Linear:
    """The final Linear layer; its input is the feature vector used for OOD scoring."""
    from .models import ResNet18Transfer, ResSECNN, SimpleCNN

    if isinstance(model, ResNet18Transfer):
        return model.backbone.fc[-1]
    if isinstance(model, ResSECNN):
        return model.head[-1]
    if isinstance(model, SimpleCNN):
        return model.classifier[-1]
    raise TypeError(f"Unsupported model for OOD scoring: {type(model).__name__}")


@torch.no_grad()
def features_and_logits(model: nn.Module, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    store: dict[str, torch.Tensor] = {}
    handle = head_layer(model).register_forward_pre_hook(lambda _m, inp: store.__setitem__("f", inp[0]))
    try:
        logits = model(images)
    finally:
        handle.remove()
    return store["f"].float(), logits


@torch.no_grad()
def extract_features(model: nn.Module, loader, device: torch.device) -> np.ndarray:
    model.eval()
    feats = []
    for images, _ in loader:
        f, _ = features_and_logits(model, images.to(device))
        feats.append(f.cpu().numpy())
    return np.concatenate(feats).astype(np.float64)


def ledoit_wolf(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Ledoit-Wolf shrunk covariance (same estimator as sklearn.covariance.LedoitWolf).

    Returns (mean, covariance, shrinkage)."""
    x = np.asarray(x, dtype=np.float64)
    n, p = x.shape
    mean = x.mean(axis=0)
    xc = x - mean
    emp_cov = xc.T @ xc / n
    mu = np.trace(emp_cov) / p
    x2 = xc**2
    delta_sum = np.sum((xc.T @ xc) ** 2) / n**2
    beta = (np.sum(x2.T @ x2) / n - delta_sum) / (p * n)
    delta = (delta_sum - 2.0 * mu * np.trace(emp_cov) + p * mu**2) / p
    beta = min(beta, delta)
    shrinkage = 0.0 if beta == 0 else beta / delta
    cov = (1.0 - shrinkage) * emp_cov
    cov.flat[:: p + 1] += shrinkage * mu
    return mean, cov, float(shrinkage)


class MahalanobisOOD:
    def __init__(self, mean: np.ndarray, precision: np.ndarray, threshold: float | None = None,
                 percentile: float | None = None) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.precision = np.asarray(precision, dtype=np.float64)
        self.threshold = threshold
        self.percentile = percentile

    @classmethod
    def fit(cls, train_features: np.ndarray, val_features: np.ndarray | None = None,
            percentile: float = 99.5) -> MahalanobisOOD:
        mean, cov, _ = ledoit_wolf(train_features)
        detector = cls(mean, np.linalg.inv(cov))
        calib = val_features if val_features is not None else train_features
        detector.threshold = float(np.percentile(detector.score(calib), percentile))
        detector.percentile = percentile
        return detector

    def score(self, features) -> np.ndarray:
        f = np.asarray(features.cpu() if torch.is_tensor(features) else features, dtype=np.float64)
        d = f.reshape(len(f), -1) - self.mean
        return np.einsum("ij,jk,ik->i", d, self.precision, d)

    def is_ood(self, features) -> np.ndarray:
        if self.threshold is None:
            raise ValueError("Threshold not calibrated: call fit() with validation features")
        return self.score(features) > self.threshold

    def state_dict(self) -> dict:
        # float32 tensors: float64 cannot be mapped onto Apple MPS devices when the checkpoint is loaded
        return {"mean": torch.from_numpy(self.mean).float(), "precision": torch.from_numpy(self.precision).float(),
                "threshold": self.threshold, "percentile": self.percentile}

    @classmethod
    def from_state_dict(cls, state: dict) -> MahalanobisOOD:
        to_np = lambda t: t.detach().cpu().double().numpy()  # noqa: E731
        return cls(to_np(state["mean"]), to_np(state["precision"]), state["threshold"], state["percentile"])


def fit_for_model(model: nn.Module, train_loader, val_loader, device: torch.device,
                  percentile: float = 99.5) -> MahalanobisOOD:
    """Fit the detector on training features (use loaders *without* augmentation)."""
    return MahalanobisOOD.fit(extract_features(model, train_loader, device),
                              extract_features(model, val_loader, device), percentile)
