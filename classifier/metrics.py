"""Classification metrics computed from accumulated predictions.

`MetricTracker` accumulates logits/targets batch by batch (on CPU) and reports:

* accuracy, balanced accuracy, top-k accuracy
* per-class precision / recall (sensitivity) / specificity / F1 / support
* macro and weighted precision / recall / F1
* confusion matrix
* ROC-AUC (binary, or one-vs-rest macro average for multi-class)
"""

from __future__ import annotations

import numpy as np
import torch


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    return np.divide(num, den, out=np.zeros_like(num), where=den != 0)


def confusion_matrix(targets: np.ndarray, preds: np.ndarray, num_classes: int) -> np.ndarray:
    """cm[i, j] = number of samples with true class i predicted as class j."""
    idx = targets.astype(np.int64) * num_classes + preds.astype(np.int64)
    return np.bincount(idx, minlength=num_classes**2).reshape(num_classes, num_classes)


def binary_roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney U statistic (ties get average rank)."""
    labels = labels.astype(bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):  # average ranks for ties
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_curve(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (false-positive rate, true-positive rate) arrays for plotting."""
    labels = labels.astype(bool)
    order = np.argsort(-scores, kind="mergesort")
    scores, labels = scores[order], labels[order]
    distinct = np.where(np.diff(scores))[0]
    thresholds = np.r_[distinct, len(labels) - 1]
    tps = np.cumsum(labels)[thresholds]
    fps = (thresholds + 1) - tps
    tpr = np.r_[0.0, tps / max(labels.sum(), 1)]
    fpr = np.r_[0.0, fps / max((~labels).sum(), 1)]
    return fpr, tpr


def compute_metrics(probs: np.ndarray, targets: np.ndarray, class_names: list[str],
                    top_k: int = 5) -> dict:
    """Compute every metric from class probabilities `probs` [N, C] and labels [N]."""
    num_classes = len(class_names)
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(targets, preds, num_classes)

    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    total = cm.sum()
    fp = predicted - tp
    fn = support - tp
    tn = total - tp - fp - fn

    precision = _safe_div(tp, predicted)
    recall = _safe_div(tp, support)
    specificity = _safe_div(tn, tn + fp)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    present = support > 0
    weights = _safe_div(support, np.full_like(support, total))

    metrics = {
        "num_samples": int(total),
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "balanced_accuracy": float(recall[present].mean()) if present.any() else 0.0,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * weights).sum()),
    }

    k = min(top_k, num_classes)
    if 1 < k < num_classes:
        topk = np.argsort(-probs, axis=1)[:, :k]
        metrics[f"top{k}_accuracy"] = float((topk == targets[:, None]).any(axis=1).mean())

    if num_classes == 2:
        metrics["roc_auc"] = binary_roc_auc(probs[:, 1], targets == 1)
    else:
        aucs = [binary_roc_auc(probs[:, c], targets == c) for c in range(num_classes)]
        valid = [a for a in aucs if not np.isnan(a)]
        metrics["roc_auc"] = float(np.mean(valid)) if valid else float("nan")

    metrics["per_class"] = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "specificity": float(specificity[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(class_names)
    }
    metrics["confusion_matrix"] = cm.tolist()
    return metrics


class MetricTracker:
    """Accumulate predictions over an epoch, then call `compute()`."""

    def __init__(self, class_names: list[str]) -> None:
        self.class_names = list(class_names)
        self.reset()

    def reset(self) -> None:
        self._probs: list[torch.Tensor] = []
        self._targets: list[torch.Tensor] = []
        self._loss_sum = 0.0
        self._count = 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor, loss: float | None = None) -> None:
        self._probs.append(torch.softmax(logits.detach().float(), dim=1).cpu())
        self._targets.append(targets.detach().cpu())
        if loss is not None:
            self._loss_sum += float(loss) * targets.size(0)
        self._count += targets.size(0)

    @property
    def probs(self) -> np.ndarray:
        return torch.cat(self._probs).numpy() if self._probs else np.empty((0, len(self.class_names)))

    @property
    def targets(self) -> np.ndarray:
        return torch.cat(self._targets).numpy() if self._targets else np.empty(0, dtype=np.int64)

    def compute(self) -> dict:
        if self._count == 0:
            raise ValueError("MetricTracker has no samples; is the DataLoader empty?")
        metrics = compute_metrics(self.probs, self.targets, self.class_names)
        metrics["loss"] = self._loss_sum / self._count
        return metrics


def format_report(metrics: dict) -> str:
    """Human-readable table similar to sklearn's classification_report."""
    names = list(metrics["per_class"])
    width = max(12, *(len(n) for n in names))
    lines = [f"{'class':<{width}} {'precision':>9} {'recall':>9} {'specif.':>9} {'f1':>9} {'support':>8}"]
    for name, m in metrics["per_class"].items():
        lines.append(
            f"{name:<{width}} {m['precision']:>9.4f} {m['recall']:>9.4f} "
            f"{m['specificity']:>9.4f} {m['f1']:>9.4f} {m['support']:>8d}"
        )
    lines.append("")
    for key in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
                "macro_f1", "weighted_f1", "roc_auc"):
        if key in metrics:
            lines.append(f"{key:<{width + 10}} {metrics[key]:.4f}")
    for key in metrics:
        if key.startswith("top") and key.endswith("_accuracy"):
            lines.append(f"{key:<{width + 10}} {metrics[key]:.4f}")
    return "\n".join(lines)
