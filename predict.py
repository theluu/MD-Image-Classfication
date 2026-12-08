"""Run inference on images (optionally with Grad-CAM explanations).

Examples:
    python predict.py --checkpoint runs/best.pt --images path/to/xray.jpg
    python predict.py --checkpoint runs/best.pt --images data/test/PNEUMONIA --gradcam out/cam
    python predict.py --checkpoint runs/res_se_cnn/optimized/int8_static.ts --images img.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from classifier.data import build_transforms
from classifier.models import build_model
from classifier.ood import MahalanobisOOD, features_and_logits
from classifier.utils import load_checkpoint, save_json, select_device

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def collect_images(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            paths += sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(path)
    return paths


def load_model(checkpoint: str, device: torch.device):
    """Load a training checkpoint (.pt) or an optimised TorchScript export (.ts)."""
    if checkpoint.endswith(".ts"):
        extra = {"meta.json": ""}
        model = torch.jit.load(checkpoint, map_location="cpu", _extra_files=extra)
        meta = json.loads(extra["meta.json"])
        return model.eval(), meta["class_names"], meta["image_size"]
    ckpt = load_checkpoint(checkpoint, device)
    model = build_model(ckpt["model_name"], len(ckpt["class_names"]), **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), ckpt["class_names"], ckpt["image_size"]


def load_ood(checkpoint: str | None) -> MahalanobisOOD | None:
    """The out-of-distribution detector stored in a .pt checkpoint (None if absent)."""
    if not checkpoint or not checkpoint.endswith(".pt"):
        return None
    state = load_checkpoint(checkpoint).get("ood")
    return MahalanobisOOD.from_state_dict(state) if state else None


def ood_score(gate_model, detector: MahalanobisOOD, tensor: torch.Tensor) -> float:
    feats, _ = features_and_logits(gate_model, tensor)
    return float(detector.score(feats)[0])


def main(argv=None) -> list[dict]:
    p = argparse.ArgumentParser(description="Predict classes for images")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--images", nargs="+", required=True, help="image files and/or folders")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--device", default="auto")
    p.add_argument("--gradcam", default=None, metavar="DIR", help="save Grad-CAM overlays here")
    p.add_argument("--output-json", default=None)
    p.add_argument("--no-ood", action="store_true", help="disable the out-of-distribution input check")
    p.add_argument("--ood-checkpoint", default=None,
                   help="a .pt checkpoint whose OOD detector gates a TorchScript model (default: --checkpoint)")
    args = p.parse_args(argv)

    device = select_device(args.device)
    if args.checkpoint.endswith(".ts"):
        device = torch.device("cpu")  # TorchScript exports (incl. INT8) target CPU
        if args.gradcam:
            p.error("--gradcam needs a training checkpoint (.pt), not a TorchScript export")
    model, class_names, image_size = load_model(args.checkpoint, device)
    transform = build_transforms(image_size, train=False)
    top_k = min(args.top_k, len(class_names))

    detector, gate_model = None, None
    if not args.no_ood:
        gate_ckpt = args.ood_checkpoint or args.checkpoint
        detector = load_ood(gate_ckpt)
        if detector is not None:
            gate_model = model if gate_ckpt == args.checkpoint else load_model(gate_ckpt, device)[0]
        else:
            print("[info] no OOD detector available: every input will be classified "
                  "(run scripts/calibrate_ood.py, or pass --ood-checkpoint for .ts models)")

    cam = None
    if args.gradcam:
        from classifier.gradcam import GradCAM, overlay_heatmap
        cam = GradCAM(model, model.cam_layer)
        Path(args.gradcam).mkdir(parents=True, exist_ok=True)

    results = []
    for path in collect_images(args.images):
        image = Image.open(path).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0].cpu()
        conf, idx = probs.topk(top_k)
        preds = [{"class": class_names[i], "prob": round(float(c), 4)} for c, i in zip(conf, idx)]
        result = {"image": str(path), "prediction": preds[0]["class"], "top_k": preds}
        if detector is not None:
            score = ood_score(gate_model, detector, tensor.to(next(gate_model.parameters()).device))
            result.update(ood_score=round(score, 1), ood_threshold=round(detector.threshold, 1),
                          in_distribution=score <= detector.threshold)
            if not result["in_distribution"]:
                result["prediction"] = None
                print(f"{path}: REJECTED, out-of-distribution: does not resemble the training images "
                      f"(OOD score {score:.0f} > threshold {detector.threshold:.0f})")
                results.append(result)
                continue
        results.append(result)
        print(f"{path}: " + ", ".join(f"{q['class']} {q['prob']:.2%}" for q in preds))

        if cam is not None:
            heatmap, _ = cam(tensor, int(idx[0]))
            resized = np.array(image.resize((image_size, image_size)))
            overlay = overlay_heatmap(resized, heatmap)
            side_by_side = np.concatenate([resized, overlay], axis=1)
            Image.fromarray(side_by_side).save(Path(args.gradcam) / f"{path.stem}_cam.jpg")

    if cam is not None:
        cam.remove()
    if args.output_json:
        save_json(results, args.output_json)
    return results


if __name__ == "__main__":
    main()
