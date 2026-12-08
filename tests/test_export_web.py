"""Browser export: ONNX logits match PyTorch and the exported CAM equals Grad-CAM."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

import export_web  # noqa: E402

from classifier.gradcam import GradCAM  # noqa: E402
from classifier.models import build_model  # noqa: E402


@pytest.mark.parametrize("name", ["res_se_cnn", "resnet18"])
def test_cam_equals_gradcam(name):
    torch.manual_seed(0)
    kwargs = {"pretrained": False} if name == "resnet18" else {}
    model = build_model(name, 2, **kwargs).eval()
    # randomise BN statistics so the check is not trivial
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.1, 0.1)
            m.running_var.uniform_(0.5, 1.5)
            torch.nn.init.uniform_(m.weight, 0.5, 1.5)
    x = torch.randn(1, 3, 96, 96)
    wrapper = export_web.LogitsAndCAM(model)
    with torch.no_grad():
        logits, cam, _ = wrapper(x)
        assert torch.allclose(logits, model(x), atol=1e-5)
    cls = int(logits.argmax())
    cam_c = cam[0, cls]
    cam_c = (cam_c - cam_c.min()) / (cam_c.max() - cam_c.min() + 1e-8)

    gradcam = GradCAM(model, model.cam_layer)
    heat, _ = gradcam(x, cls)  # upsampled to 96x96
    gradcam.remove()
    up = torch.nn.functional.interpolate(cam_c[None, None], size=(96, 96), mode="bilinear", align_corners=False)[0, 0]
    up = (up - up.min()) / (up.max() - up.min() + 1e-8)
    assert np.abs(up.numpy() - heat).max() < 1e-3


def test_export_cli(tmp_path):
    from classifier.ood import MahalanobisOOD, features_and_logits

    torch.manual_seed(0)
    model = build_model("res_se_cnn", 2).eval()
    feats, _ = features_and_logits(model, torch.randn(300, 3, 64, 64))
    detector = MahalanobisOOD.fit(feats.numpy(), percentile=99)
    ckpt = {"model_name": "res_se_cnn", "model_kwargs": {}, "model_state_dict": model.state_dict(),
            "class_names": ["a", "b"], "image_size": 64, "ood": detector.state_dict()}
    torch.save(ckpt, tmp_path / "best.pt")
    export_web.main(["--checkpoint", str(tmp_path / "best.pt"), "--name", "t", "--out", str(tmp_path / "out"),
                     "--data-dir", str(tmp_path / "no-data")])
    for f in ("web_t.onnx", "web_t_int8.onnx", "web_t.json"):
        assert (tmp_path / "out" / f).exists()
    x = np.random.randn(2, 3, 64, 64).astype(np.float32)
    sess = ort.InferenceSession(str(tmp_path / "out" / "web_t_int8.onnx"), providers=["CPUExecutionProvider"])
    logits, cam, ood = sess.run(["logits", "cam", "ood_score"], {"image": x})
    assert logits.shape == (2, 2) and cam.shape == (2, 2, 2, 2) and ood.shape == (2,)

    # the FP32 graph reproduces the PyTorch Mahalanobis score
    fp32 = ort.InferenceSession(str(tmp_path / "out" / "web_t.onnx"), providers=["CPUExecutionProvider"])
    ref = detector.score(features_and_logits(model, torch.from_numpy(x))[0].numpy())
    assert np.allclose(fp32.run(["ood_score"], {"image": x})[0], ref, rtol=1e-3)
