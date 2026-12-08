"""Collect figures and a results table from finished runs into assets/ (used by the README).

Example:
    python scripts/make_assets.py --main runs/res_se_cnn_ema --compare runs/simple_cnn runs/resnet18 \\
        runs/res_se_cnn_ema
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classifier.data import build_transforms, resolve_split_dir  # noqa: E402
from classifier.gradcam import GradCAM, overlay_heatmap  # noqa: E402
from predict import load_model  # noqa: E402


def results_table(runs: list[Path], split: str = "test") -> str:
    lines = ["| Model | Params | Accuracy | Balanced acc. | Macro-F1 | ROC-AUC | "
             "Sensitivity (PNEUMONIA) | Specificity (PNEUMONIA) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for run in runs:
        cfg = json.loads((run / "config.json").read_text())
        m = json.loads((run / "metrics.json").read_text())[split]
        positive = m["per_class"][cfg["class_names"][-1]]
        lines.append(
            f"| `{run.name}` | {cfg['params_total'] / 1e6:.2f} M | {m['accuracy']:.2%} | "
            f"{m['balanced_accuracy']:.2%} | {m['macro_f1']:.4f} | {m['roc_auc']:.4f} | "
            f"{positive['recall']:.2%} | {positive['specificity']:.2%} |"
        )
    return "\n".join(lines)


def gradcam_grid(checkpoint: Path, data_dir: str, out: Path, per_class: int = 3) -> None:
    model, class_names, image_size = load_model(str(checkpoint), torch.device("cpu"))
    transform = build_transforms(image_size, train=False)
    cam = GradCAM(model, model.cam_layer)
    test_dir = resolve_split_dir(data_dir, "test")
    samples = []
    rng = np.random.default_rng(7)
    for cls in class_names:
        files = sorted((test_dir / cls).iterdir())
        samples += [(f, cls) for f in rng.choice(files, per_class, replace=False)]

    fig, axes = plt.subplots(2, len(samples), figsize=(2.6 * len(samples), 5.6))
    for col, (path, true_cls) in enumerate(samples):
        image = Image.open(path).convert("RGB")
        tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), 1)[0]
        pred = int(probs.argmax())
        heat, _ = cam(tensor, pred)
        resized = np.array(image.resize((image_size, image_size)))
        axes[0, col].imshow(resized)
        axes[0, col].set_title(f"true: {true_cls}", fontsize=9)
        axes[1, col].imshow(overlay_heatmap(resized, heat))
        color = "green" if class_names[pred] == true_cls else "red"
        axes[1, col].set_title(f"pred: {class_names[pred]} ({probs[pred]:.0%})", fontsize=9, color=color)
        for ax in axes[:, col]:
            ax.axis("off")
    cam.remove()
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--main", required=True, help="run directory whose figures go into the README")
    p.add_argument("--compare", nargs="+", default=[], help="run directories for the results table")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--assets", default="assets")
    args = p.parse_args()

    main_run, assets = Path(args.main), Path(args.assets)
    assets.mkdir(exist_ok=True)
    for name in ("curves.png", "confusion_matrix_test.png", "roc_test.png"):
        shutil.copy(main_run / name, assets / name)
    gradcam_grid(main_run / "best.pt", args.data_dir, assets / "gradcam.jpg")
    report = main_run / "optimized" / "report.md"
    if report.exists():
        shutil.copy(report, assets / "quantization_report.md")
    if args.compare:
        table = results_table([Path(r) for r in args.compare])
        (assets / "results.md").write_text(table + "\n", encoding="utf-8")
        print(table)
    print(f"assets written to {assets}/")


if __name__ == "__main__":
    main()
