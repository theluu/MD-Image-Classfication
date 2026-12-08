"""Evaluate a trained checkpoint on a dataset split and write a full report.

Example:
    python evaluate.py --checkpoint runs/res_se_cnn/best.pt --split test
"""

from __future__ import annotations

import argparse
from pathlib import Path

from torch import nn

from classifier.data import load_split, make_loader
from classifier.engine import evaluate
from classifier.metrics import format_report
from classifier.models import build_model
from classifier.utils import describe_device, load_checkpoint, save_json, select_device
from classifier.visualize import plot_confusion_matrix, plot_roc


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Evaluate a trained classifier")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N | mps")
    p.add_argument("--output-dir", default=None, help="default: <checkpoint dir>/eval_<split>")
    args = p.parse_args(argv)

    device = select_device(args.device)
    ckpt = load_checkpoint(args.checkpoint, device)
    class_names = ckpt["class_names"]
    model = build_model(ckpt["model_name"], len(class_names), **ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    dataset = load_split(args.data_dir, args.split, ckpt["image_size"], train=False)
    if dataset.classes != class_names:
        raise ValueError(f"Dataset classes {dataset.classes} != checkpoint classes {class_names}")
    loader = make_loader(dataset, args.batch_size, False, args.num_workers, device)

    print(f"Device: {describe_device(device)} | {args.split}: {len(dataset)} images")
    metrics, tracker = evaluate(model, loader, nn.CrossEntropyLoss(), device, class_names,
                                desc=args.split, return_tracker=True)
    print(format_report(metrics))

    out = Path(args.output_dir or Path(args.checkpoint).parent / f"eval_{args.split}")
    out.mkdir(parents=True, exist_ok=True)
    save_json(metrics, out / "metrics.json")
    plot_confusion_matrix(metrics["confusion_matrix"], class_names, out / "confusion_matrix.png",
                          f"Confusion matrix ({args.split})")
    plot_roc(tracker.probs, tracker.targets, class_names, out / "roc.png")
    print(f"Report saved to {out}")
    return metrics


if __name__ == "__main__":
    main()
