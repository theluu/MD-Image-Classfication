"""End-to-end smoke test: train -> evaluate -> predict on a tiny synthetic dataset."""

import json

import numpy as np
import torch
from PIL import Image

import evaluate
import predict
import train


def make_dataset(root, n=6):
    rng = np.random.default_rng(0)
    for split in ("train", "valid", "test"):
        for cls, base in (("cat", 40), ("dog", 200)):
            folder = root / split / cls
            folder.mkdir(parents=True)
            for i in range(n):
                pixels = np.clip(base + rng.normal(0, 20, (40, 40, 3)), 0, 255).astype(np.uint8)
                Image.fromarray(pixels).save(folder / f"{i}.png")


def test_train_evaluate_predict(tmp_path):
    make_dataset(tmp_path / "data")
    summary = train.main([
        "--data-dir", str(tmp_path / "data"), "--model", "simple_cnn", "--epochs", "2",
        "--image-size", "32", "--batch-size", "4", "--num-workers", "0", "--device", "cpu",
        "--output-dir", str(tmp_path / "runs"), "--run-name", "smoke",
    ])
    run = tmp_path / "runs" / "smoke"
    for name in ("best.pt", "last.pt", "history.csv", "curves.png", "metrics.json",
                 "confusion_matrix_test.png", "roc_test.png"):
        assert (run / name).exists(), name
    assert {"val", "test"} <= set(summary)
    assert json.loads((run / "metrics.json").read_text())["test"]["num_samples"] == 12

    metrics = evaluate.main(["--checkpoint", str(run / "best.pt"), "--data-dir", str(tmp_path / "data"),
                             "--split", "test", "--num-workers", "0", "--device", "cpu"])
    assert 0.0 <= metrics["accuracy"] <= 1.0

    results = predict.main(["--checkpoint", str(run / "best.pt"), "--device", "cpu",
                            "--images", str(tmp_path / "data" / "test" / "dog"),
                            "--gradcam", str(tmp_path / "cam")])
    assert len(results) == 6
    assert len(list((tmp_path / "cam").glob("*_cam.jpg"))) == 6

    # train.py stores an OOD detector in best.pt; an image unlike the training data is rejected
    assert "ood" in torch.load(run / "best.pt", weights_only=False)
    odd = tmp_path / "odd.png"
    checker = (np.indices((40, 40)).sum(axis=0) % 2 * 255).astype(np.uint8)
    Image.fromarray(np.stack([checker, 255 - checker, checker], axis=-1)).save(odd)
    [rejected] = predict.main(["--checkpoint", str(run / "best.pt"), "--device", "cpu", "--images", str(odd)])
    assert rejected["in_distribution"] is False and rejected["prediction"] is None
    [forced] = predict.main(["--checkpoint", str(run / "best.pt"), "--device", "cpu", "--images", str(odd),
                             "--no-ood"])
    assert forced["prediction"] in {"cat", "dog"}


def test_resume(tmp_path):
    make_dataset(tmp_path / "data", n=4)
    common = ["--data-dir", str(tmp_path / "data"), "--model", "simple_cnn", "--image-size", "32",
              "--batch-size", "4", "--num-workers", "0", "--device", "cpu",
              "--output-dir", str(tmp_path / "runs"), "--run-name", "r"]
    train.main(common + ["--epochs", "1", "--ema"])
    train.main(common + ["--epochs", "2", "--ema", "--resume", str(tmp_path / "runs" / "r" / "last.pt")])
    rows = (tmp_path / "runs" / "r" / "history.csv").read_text().strip().splitlines()
    assert len(rows) == 3  # header + 2 epochs
    # "auto" picks up runs/<run-name>/last.pt and continues from epoch 3
    train.main(common + ["--epochs", "3", "--ema", "--resume", "auto"])
    state = torch.load(tmp_path / "runs" / "r" / "last.pt", weights_only=False)
    assert state["epoch"] == 3 and len(state["history"]) == 3 and state["ema_state"]["updates"] == 3 * 2


def test_resume_auto_without_checkpoint_starts_fresh(tmp_path):
    make_dataset(tmp_path / "data", n=2)
    train.main(["--data-dir", str(tmp_path / "data"), "--model", "simple_cnn", "--image-size", "32",
                "--batch-size", "4", "--num-workers", "0", "--device", "cpu", "--epochs", "1",
                "--output-dir", str(tmp_path / "runs"), "--run-name", "fresh", "--resume", "auto"])
    assert (tmp_path / "runs" / "fresh" / "last.pt").exists()
