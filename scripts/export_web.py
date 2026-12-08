"""Export checkpoints to ONNX for the in-browser demo (GitHub Pages + ONNX Runtime Web).

Each exported graph returns two outputs:

* ``logits`` [B, num_classes]
* ``cam``    [B, num_classes, h, w]  class activation maps
* ``ood_score`` [B]  Mahalanobis out-of-distribution score (compare with ood_threshold in the .json)

For networks that end in global-average-pooling -> (dropout) -> linear, Grad-CAM of a class equals the
CAM  ReLU(sum_k w_ck * A_k): the gradient of the logit w.r.t. every spatial position of A_k is w_ck / (h*w).
So the browser can draw the same heat-map as ``predict.py --gradcam`` without autograd.

Example:
    python scripts/export_web.py --checkpoint runs/resnet18/best.pt --name resnet18 --out web/models
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classifier.data import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from classifier.models import ResNet18Transfer, ResSECNN, SimpleCNN, build_model  # noqa: E402
from classifier.utils import load_checkpoint  # noqa: E402


class LogitsAndCAM(nn.Module):
    def __init__(self, model: nn.Module, ood_state: dict | None = None) -> None:
        super().__init__()
        self.model = model.eval()
        # Mahalanobis OOD score in-graph: d = ||(f - mu) L||^2 with precision P = L L^T (Cholesky)
        if ood_state is not None:
            precision = ood_state["precision"].double()
            self.register_buffer("ood_mean", ood_state["mean"].float())
            self.register_buffer("ood_whiten", torch.linalg.cholesky(precision).float())
        else:
            self.ood_mean = None
        if isinstance(model, ResNet18Transfer):
            b = model.backbone
            self.features = nn.Sequential(b.conv1, b.bn1, b.relu, b.maxpool, b.layer1, b.layer2, b.layer3, b.layer4)
            self.fc = b.fc[-1]
        elif isinstance(model, ResSECNN):
            self.features = nn.Sequential(model.stem, model.stages)
            self.fc = model.head[-1]
        else:
            raise TypeError(f"CAM export needs a GAP + linear head, got {type(model).__name__}")

    def forward(self, x: torch.Tensor):
        feats = self.features(x)                                           # [B, K, h, w]
        pooled = feats.mean(dim=(2, 3))                                    # [B, K] penultimate features
        logits = self.fc(pooled)                                           # [B, C]
        # CAM as a 1x1 convolution with the classifier weights: [B, C, h, w]
        cam = torch.relu(nn.functional.conv2d(feats, self.fc.weight[:, :, None, None]))
        if self.ood_mean is None:
            ood = torch.full((x.shape[0],), -1.0)
        else:
            ood = ((pooled - self.ood_mean) @ self.ood_whiten).pow(2).sum(dim=1)  # [B]
        return logits, cam, ood


def quantize_onnx(src: Path, dst: Path) -> Path:
    """INT8 weights + dynamically quantized activations (ONNX Runtime), about 4x smaller for the web."""
    import tempfile

    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    with tempfile.TemporaryDirectory() as tmp:
        pre = Path(tmp) / "pre.onnx"
        quant_pre_process(str(src), str(pre))
        # Keep the OOD whitening MatMul in FP32: quantizing it would distort the distances.
        graph = onnx.load(str(pre)).graph
        square = {i.name for i in graph.initializer if len(i.dims) == 2 and i.dims[0] == i.dims[1]}
        exclude = [n.name for n in graph.node if n.op_type == "MatMul" and any(x in square for x in n.input)]
        quantize_dynamic(str(pre), str(dst), weight_type=QuantType.QUInt8, nodes_to_exclude=exclude)
    return dst


def calibrate_threshold(onnx_path: Path, data_dir: str, image_size: int, percentile: float) -> float:
    """Quantization shifts the features slightly, so the INT8 graph gets its own validation percentile."""
    import onnxruntime as ort

    from classifier.data import load_split, make_loader

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    loader = make_loader(load_split(data_dir, "val", image_size), 64, False, 0, torch.device("cpu"))
    scores = np.concatenate([session.run(["ood_score"], {"image": x.numpy()})[0] for x, _ in loader])
    return float(np.percentile(scores, percentile))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--name", required=True, help="output file: web_<name>.onnx")
    p.add_argument("--out", default="web/models")
    p.add_argument("--no-int8", action="store_true", help="skip the INT8 (dynamic quantized) copy")
    p.add_argument("--data-dir", default="data",
                   help="used to re-calibrate the OOD threshold of the INT8 graph on the validation split")
    args = p.parse_args(argv)

    ckpt = load_checkpoint(args.checkpoint)
    model = build_model(ckpt["model_name"], len(ckpt["class_names"]), **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state_dict"])
    if isinstance(model, SimpleCNN):
        raise SystemExit("simple_cnn has a 4x4 pooled MLP head; export resnet18 or res_se_cnn instead")
    if "ood" not in ckpt:
        print("[warn] checkpoint has no OOD detector (run scripts/calibrate_ood.py): ood_score will be -1")
    wrapper = LogitsAndCAM(model, ckpt.get("ood")).eval()
    size = ckpt["image_size"]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / f"web_{args.name}.onnx"
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(wrapper, dummy, str(onnx_path), input_names=["image"],
                      output_names=["logits", "cam", "ood_score"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "cam": {0: "batch"},
                                    "ood_score": {0: "batch"}},
                      opset_version=17)

    # Check: ONNX logits == PyTorch logits.
    with torch.no_grad():
        ref = model.eval()(dummy).numpy()
    try:
        import onnxruntime as ort
        got = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(
            ["logits"], {"image": dummy.numpy()})[0]
        print(f"max |onnx - torch| logits = {np.abs(got - ref).max():.2e}")
    except ImportError:
        print("onnxruntime not installed: skipped numerical check")

    files = [onnx_path]
    if not args.no_int8:
        files.append(quantize_onnx(onnx_path, out / f"web_{args.name}_int8.onnx"))

    int8_threshold = None
    from classifier.data import resolve_split_dir

    if not args.no_int8 and "ood" in ckpt and resolve_split_dir(args.data_dir, "val") is not None:
        int8_threshold = calibrate_threshold(files[-1], args.data_dir, size, ckpt["ood"]["percentile"])
        print(f"OOD threshold: FP32 {ckpt['ood']['threshold']:.1f}, INT8 graph {int8_threshold:.1f}")

    meta = {
        "name": args.name,
        "model_name": ckpt["model_name"],
        "class_names": ckpt["class_names"],
        "image_size": size,
        "ood_threshold": ckpt["ood"]["threshold"] if "ood" in ckpt else None,
        "ood_threshold_int8": int8_threshold,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "files": {f.name: round(f.stat().st_size / 1e6, 1) for f in files},
    }
    (out / f"web_{args.name}.json").write_text(json.dumps(meta, indent=2))
    for name, size_mb in meta["files"].items():
        print(f"exported {out / name} ({size_mb} MB)")


if __name__ == "__main__":
    main()
