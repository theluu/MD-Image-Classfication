import numpy as np
import pytest
import torch

from classifier.metrics import MetricTracker, binary_roc_auc, compute_metrics, confusion_matrix


def test_confusion_matrix_layout():
    cm = confusion_matrix(np.array([0, 0, 1, 1, 2]), np.array([0, 1, 1, 1, 0]), 3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]


def test_perfect_predictions():
    probs = np.eye(3)[[0, 1, 2, 2]]
    m = compute_metrics(probs, np.array([0, 1, 2, 2]), ["a", "b", "c"])
    assert m["accuracy"] == m["macro_f1"] == m["balanced_accuracy"] == 1.0
    assert m["roc_auc"] == 1.0


def test_binary_known_values():
    # targets: 3 positives, 2 negatives; preds: TP=2, FN=1, FP=1, TN=1
    targets = np.array([1, 1, 1, 0, 0])
    p1 = np.array([0.9, 0.8, 0.3, 0.6, 0.1])
    m = compute_metrics(np.stack([1 - p1, p1], 1), targets, ["neg", "pos"])
    assert m["accuracy"] == pytest.approx(3 / 5)
    assert m["per_class"]["pos"]["precision"] == pytest.approx(2 / 3)
    assert m["per_class"]["pos"]["recall"] == pytest.approx(2 / 3)
    assert m["per_class"]["pos"]["specificity"] == pytest.approx(1 / 2)
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 1 / 2) / 2)
    assert m["roc_auc"] == pytest.approx(5 / 6)


def test_auc_handles_ties_and_single_class():
    assert binary_roc_auc(np.array([0.5, 0.5]), np.array([True, False])) == pytest.approx(0.5)
    assert np.isnan(binary_roc_auc(np.array([0.1, 0.2]), np.array([True, True])))


def test_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    targets = rng.integers(0, 4, 300)
    logits = rng.normal(size=(300, 4)) + np.eye(4)[targets] * 1.5
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    preds = probs.argmax(1)
    m = compute_metrics(probs, targets, list("abcd"), top_k=2)
    assert m["accuracy"] == pytest.approx(sk.accuracy_score(targets, preds))
    assert m["balanced_accuracy"] == pytest.approx(sk.balanced_accuracy_score(targets, preds))
    assert m["macro_f1"] == pytest.approx(sk.f1_score(targets, preds, average="macro"))
    assert m["weighted_f1"] == pytest.approx(sk.f1_score(targets, preds, average="weighted"))
    assert m["roc_auc"] == pytest.approx(sk.roc_auc_score(targets, probs, multi_class="ovr"))
    assert m["top2_accuracy"] == pytest.approx(sk.top_k_accuracy_score(targets, probs, k=2))
    assert m["confusion_matrix"] == sk.confusion_matrix(targets, preds).tolist()


def test_tracker_accumulates_batches_and_loss():
    tracker = MetricTracker(["a", "b"])
    tracker.update(torch.tensor([[2.0, 0.0], [0.0, 2.0]]), torch.tensor([0, 1]), loss=1.0)
    tracker.update(torch.tensor([[2.0, 0.0]]), torch.tensor([1]), loss=4.0)
    m = tracker.compute()
    assert m["num_samples"] == 3
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["loss"] == pytest.approx((1.0 * 2 + 4.0) / 3)


def test_empty_tracker_raises():
    with pytest.raises(ValueError):
        MetricTracker(["a", "b"]).compute()
