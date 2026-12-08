"""Web demo logic (runs without starting a server)."""

import pytest
from PIL import Image
from test_pipeline import make_dataset

import train

gr = pytest.importorskip("gradio")
import app  # noqa: E402


@pytest.fixture()
def tiny_checkpoint(tmp_path, monkeypatch):
    make_dataset(tmp_path / "data", n=2)
    train.main(["--data-dir", str(tmp_path / "data"), "--model", "simple_cnn", "--epochs", "1",
                "--image-size", "32", "--batch-size", "4", "--num-workers", "0", "--device", "cpu",
                "--output-dir", str(tmp_path / "runs"), "--run-name", "demo"])
    ckpt = tmp_path / "runs" / "demo" / "best.pt"
    monkeypatch.setattr(app, "MODELS", {"tiny": (str(ckpt), "unused.pt", "tiny test model")})
    app.get_model.cache_clear()
    yield "tiny"
    app.get_model.cache_clear()


def test_analyze_returns_prediction_and_gradcam(tiny_checkpoint, tmp_path):
    image = Image.open(next((tmp_path / "data" / "test" / "dog").iterdir()))
    verdict, probs, heatmap, details = app.analyze(image, tiny_checkpoint, show_cam=True)
    assert set(probs) == {"cat", "dog"} and abs(sum(probs.values()) - 1) < 1e-5
    assert heatmap.size == (app.CAM_DISPLAY_SIZE, app.CAM_DISPLAY_SIZE)
    assert "verdict" in verdict and "Inference time" in details


def test_analyze_rejects_out_of_distribution(tiny_checkpoint, tmp_path):
    import numpy as np

    checker = (np.indices((40, 40)).sum(axis=0) % 2 * 255).astype(np.uint8)
    odd = Image.fromarray(np.stack([checker, 255 - checker, checker], axis=-1))
    verdict, probs, heatmap, details = app.analyze(odd, tiny_checkpoint, show_cam=True, ood_check=True)
    assert "Not a chest X-ray" in verdict and probs is None
    _, probs, _, _ = app.analyze(odd, tiny_checkpoint, show_cam=False, ood_check=False)
    assert probs is not None


def test_analyze_without_image():
    verdict, probs, heatmap, details = app.analyze(None, app.DEFAULT_MODEL)
    assert probs is None and heatmap is None and "Upload" in verdict


def test_build_demo():
    demo, _ = app.build_demo()
    assert demo is not None
