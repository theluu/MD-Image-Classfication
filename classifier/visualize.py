"""Plots: learning curves, confusion matrix, ROC curve, Grad-CAM overlays."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .metrics import roc_curve  # noqa: E402


def plot_history(history: list[dict], path: str | Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    panels = [
        ("loss", "Loss"),
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1"),
    ]
    for ax, (key, title) in zip(axes, panels):
        ax.plot(epochs, [h[f"train_{key}"] for h in history], "o-", label="train", markersize=3)
        ax.plot(epochs, [h[f"val_{key}"] for h in history], "o-", label="val", markersize=3)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_confusion_matrix(cm, class_names: list[str], path: str | Path, title: str = "Confusion matrix") -> None:
    cm = np.asarray(cm)
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    size = max(4.5, 0.8 * len(class_names) + 2.5)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.1%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_roc(probs: np.ndarray, targets: np.ndarray, class_names: list[str], path: str | Path) -> None:
    from .metrics import binary_roc_auc

    fig, ax = plt.subplots(figsize=(5.5, 5))
    classes = [1] if len(class_names) == 2 else range(len(class_names))
    for c in classes:
        labels = targets == c
        fpr, tpr = roc_curve(probs[:, c], labels)
        auc = binary_roc_auc(probs[:, c], labels)
        ax.plot(fpr, tpr, label=f"{class_names[c]} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
