"""Fit / evaluate the out-of-distribution (OOD) detector for a checkpoint.

1. Fits the Mahalanobis detector on the training split and calibrates the threshold on the validation split.
2. Stores it inside the checkpoint (key ``ood``), so predict.py / app.py / the web export pick it up.
3. Optionally evaluates it: --eval-dir points to a folder of OOD images grouped in sub-folders
   (python scripts/download_data.py --ood creates data/ood/{natural,hand_xray,synthetic}).

Example:
    python scripts/calibrate_ood.py --checkpoint runs/resnet18/best.pt --eval-dir data/ood
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classifier.data import build_transforms, load_split, make_loader  # noqa: E402
from classifier.models import build_model  # noqa: E402
from classifier.ood import extract_features, features_and_logits, fit_for_model  # noqa: E402
from classifier.utils import load_checkpoint, save_json, select_device  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    from classifier.metrics import binary_roc_auc

    return binary_roc_auc(np.r_[neg, pos], np.r_[np.zeros(len(neg)), np.ones(len(pos))].astype(bool))


@torch.no_grad()
def score_folder(model, detector, folder: Path, image_size: int, device) -> tuple[np.ndarray, np.ndarray]:
    t = build_transforms(image_size, train=False)
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    maha, msp = [], []
    for i in range(0, len(files), 64):
        x = torch.stack([t(Image.open(f).convert("RGB")) for f in files[i:i + 64]]).to(device)
        f, logits = features_and_logits(model, x)
        maha.append(detector.score(f))
        msp.append(torch.softmax(logits, 1).max(1).values.cpu().numpy())
    return np.concatenate(maha), np.concatenate(msp)


def plot_scores(in_scores: np.ndarray, groups: dict[str, np.ndarray], threshold: float, path: Path, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2))
    upper = np.percentile(np.concatenate([in_scores, *groups.values()]), 99)
    bins = np.logspace(np.log10(max(in_scores.min(), 1e-3)), np.log10(upper * 1.5), 60)
    ax.hist(in_scores, bins=bins, alpha=0.75, label="chest X-ray (test)", color="#1d4ed8", density=True)
    for (name, s), c in zip(groups.items(), ["#dc6803", "#b42318", "#6941c6", "#067647"]):
        ax.hist(np.clip(s, None, bins[-1]), bins=bins, alpha=0.55, label=name, color=c, density=True)
    ax.axvline(threshold, color="black", ls="--", lw=1.4, label=f"threshold = {threshold:.0f}")
    ax.set_xscale("log")
    ax.set_xlabel("Mahalanobis distance of penultimate features (log scale)")
    ax.set_ylabel("density")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--percentile", type=float, default=99.5, help="val percentile used as rejection threshold")
    p.add_argument("--eval-dir", default=None, help="folder with OOD images in sub-folders (one per group)")
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-save", action="store_true", help="do not write the detector into the checkpoint")
    args = p.parse_args(argv)

    device = select_device(args.device)
    ckpt = load_checkpoint(args.checkpoint, device)
    model = build_model(ckpt["model_name"], len(ckpt["class_names"]), **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    size = ckpt["image_size"]
    loader = lambda split: make_loader(load_split(args.data_dir, split, size), 64, False,  # noqa: E731
                                       args.num_workers, device)

    detector = fit_for_model(model, loader("train"), loader("val"), device, args.percentile)
    print(f"threshold (val p{args.percentile}) = {detector.threshold:.1f}")
    if not args.no_save:
        ckpt["ood"] = detector.state_dict()
        torch.save(ckpt, args.checkpoint)
        print(f"detector saved into {args.checkpoint}")

    report = {"threshold": detector.threshold, "percentile": args.percentile}
    if args.eval_dir:
        test_feats = extract_features(model, loader("test"), device)
        test_scores = detector.score(test_feats)
        report["test_xray_accepted"] = float(np.mean(test_scores <= detector.threshold))
        groups, rows = {}, []
        test_msp = None
        for folder in sorted(p for p in Path(args.eval_dir).iterdir() if p.is_dir()):
            maha, msp = score_folder(model, detector, folder, size, device)
            if len(maha) == 0:
                continue
            if test_msp is None:
                t = torch.stack([x for x, _ in load_split(args.data_dir, "test", size)])
                test_msp = np.concatenate([torch.softmax(features_and_logits(model, t[i:i + 64].to(device))[1], 1)
                                           .max(1).values.cpu().numpy() for i in range(0, len(t), 64)])
            groups[folder.name] = maha
            rows.append({"group": folder.name, "n": len(maha),
                         "rejected": float(np.mean(maha > detector.threshold)),
                         "auroc_mahalanobis": auroc(test_scores, maha),
                         "auroc_max_softmax": auroc(-test_msp, -msp)})
        report["groups"] = rows
        print(f"test chest X-rays accepted: {report['test_xray_accepted']:.2%}")
        print(f"{'group':12s} {'n':>5s} {'rejected':>9s} {'AUROC maha':>11s} {'AUROC MSP':>10s}")
        for r in rows:
            print(f"{r['group']:12s} {r['n']:5d} {r['rejected']:9.2%} {r['auroc_mahalanobis']:11.4f} "
                  f"{r['auroc_max_softmax']:10.4f}")
        out = Path(args.checkpoint).parent
        save_json(report, out / "ood_report.json")
        plot_scores(test_scores, groups, detector.threshold, out / "ood_scores.png",
                    f"OOD detection: {ckpt['model_name']}")
        print(f"report: {out / 'ood_report.json'}, plot: {out / 'ood_scores.png'}")
    return report


if __name__ == "__main__":
    main()
