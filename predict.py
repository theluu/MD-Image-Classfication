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


def main(argv=None) -> list[dict]:
    p = argparse.ArgumentParser(description="Predict classes for images")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--images", nargs="+", required=True, help="image files and/or folders")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--device", default="auto")
    p.add_argument("--gradcam", default=None, metavar="DIR", help="save Grad-CAM overlays here")
    p.add_argument("--output-json", default=None)
    args = p.parse_args(argv)

    device = select_device(args.device)
    if args.checkpoint.endswith(".ts"):
        device = torch.device("cpu")  # TorchScript exports (incl. INT8) target CPU
        if args.gradcam:
            p.error("--gradcam needs a training checkpoint (.pt), not a TorchScript export")
    model, class_names, image_size = load_model(args.checkpoint, device)
    transform = build_transforms(image_size, train=False)
    top_k = min(args.top_k, len(class_names))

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
        results.append({"image": str(path), "prediction": preds[0]["class"], "top_k": preds})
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
