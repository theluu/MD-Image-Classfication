"""Train an image classifier.

Examples:
    python train.py --model res_se_cnn --epochs 30            # auto: CUDA > MPS > CPU
    python train.py --model resnet18 --device cuda:1 --amp     # pick the 2nd NVIDIA GPU
    python train.py --list-devices
"""

from __future__ import annotations

import argparse
import csv
import time
import warnings
from pathlib import Path

import torch
from torch import nn

from classifier.data import create_dataloaders, inverse_frequency_weights, load_split, make_loader
from classifier.ema import ModelEMA
from classifier.engine import evaluate, train_one_epoch
from classifier.metrics import format_report
from classifier.models import MODEL_REGISTRY, build_model
from classifier.ood import fit_for_model
from classifier.utils import available_devices, count_parameters, describe_device, save_json, select_device, set_seed
from classifier.visualize import plot_confusion_matrix, plot_history, plot_roc

# SequentialLR in some torch versions triggers a spurious deprecation warning internally.
warnings.filterwarnings("ignore", message="The epoch parameter in")

MONITOR_CHOICES = ("macro_f1", "accuracy", "balanced_accuracy", "roc_auc", "loss")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a CNN image classifier",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--data-dir", default="data", help="folder with train/ val|valid/ [test/]")
    g.add_argument("--image-size", type=int, default=224)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--num-workers", type=int, default=2)
    g.add_argument("--hflip", action="store_true", help="enable random horizontal flips")
    g.add_argument("--balance", choices=("none", "weights", "sampler"), default="weights",
                   help="class-imbalance handling: weighted loss or oversampling sampler")

    g = p.add_argument_group("model")
    g.add_argument("--model", choices=sorted(MODEL_REGISTRY), default="res_se_cnn")
    g.add_argument("--dropout", type=float, default=0.3)
    g.add_argument("--no-pretrained", action="store_true", help="resnet18: random init")
    g.add_argument("--freeze-backbone", action="store_true", help="resnet18: train the head only")

    g = p.add_argument_group("optimisation")
    g.add_argument("--epochs", type=int, default=30)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--label-smoothing", type=float, default=0.0)
    g.add_argument("--warmup-epochs", type=int, default=1)
    g.add_argument("--grad-clip", type=float, default=None)
    g.add_argument("--ema", action="store_true", help="evaluate/save an exponential moving average of the weights")
    g.add_argument("--ema-decay", type=float, default=0.998)
    g.add_argument("--patience", type=int, default=8, help="early stopping patience (0 = off)")
    g.add_argument("--monitor", choices=MONITOR_CHOICES, default="macro_f1",
                   help="validation metric used for checkpointing and early stopping")

    g = p.add_argument_group("hardware / run")
    g.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N | mps")
    g.add_argument("--list-devices", action="store_true", help="print available devices and exit")
    g.add_argument("--amp", action="store_true", help="mixed precision (CUDA only)")
    g.add_argument("--channels-last", action="store_true", help="NHWC memory format (faster convs on GPU/CPU)")
    g.add_argument("--compile", action="store_true", help="torch.compile the model (PyTorch >= 2.0)")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--deterministic", action="store_true")
    g.add_argument("--output-dir", default="runs")
    g.add_argument("--run-name", default=None, help="default: <model>_<timestamp>")
    g.add_argument("--no-ood", action="store_true",
                   help="skip fitting the out-of-distribution detector stored in best.pt")
    g.add_argument("--resume", default=None, metavar="PATH|auto",
                   help="continue an interrupted run: path to last.pt, or 'auto' to use "
                        "<output-dir>/<run-name>/last.pt (requires --run-name)")
    args = p.parse_args(argv)

    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32:
        p.error("epochs and batch-size must be >= 1, image-size >= 32")
    return args


def model_kwargs(args) -> dict:
    kwargs = {"dropout": args.dropout}
    if args.model == "resnet18":
        kwargs.update(pretrained=not args.no_pretrained, freeze_backbone=args.freeze_backbone)
    return kwargs


def build_scheduler(optimizer, epochs: int, warmup_epochs: int):
    """Linear warm-up followed by cosine decay, stepped once per epoch."""
    warmup_epochs = min(warmup_epochs, epochs - 1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - warmup_epochs, 1))
    if warmup_epochs <= 0:
        return cosine
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_epochs])


def is_better(value: float, best: float | None, monitor: str) -> bool:
    if best is None:
        return True
    return value < best if monitor == "loss" else value > best


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.list_devices:
        for name in available_devices():
            print(describe_device(torch.device(name)))
        return {}

    set_seed(args.seed, args.deterministic)
    device = select_device(args.device)
    amp = args.amp and device.type == "cuda"
    if args.amp and not amp:
        print("[warn] --amp ignored: mixed precision is only enabled on CUDA")

    data = create_dataloaders(
        args.data_dir, args.image_size, args.batch_size, args.num_workers, device,
        balanced_sampler=args.balance == "sampler", hflip=args.hflip,
    )
    model = build_model(args.model, data.num_classes, **model_kwargs(args)).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    # `model` keeps the original parameters (used for checkpoints); `net` is what runs.
    net = torch.compile(model) if args.compile else model
    total_params, trainable_params = count_parameters(model)

    class_weights = None
    if args.balance == "weights":
        class_weights = inverse_frequency_weights(data.train_counts).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    eval_loss_fn = nn.CrossEntropyLoss()  # unweighted, comparable across runs
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_scheduler(optimizer, args.epochs, args.warmup_epochs)
    if hasattr(torch.amp, "GradScaler"):  # torch >= 2.3
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp)

    if args.resume == "auto" and not args.run_name:
        raise SystemExit("--resume auto needs --run-name to locate the run directory")
    run_name = args.run_name or f"{args.model}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema else None
    eval_net = ema.module if ema else net  # the weights that are validated and exported

    start_epoch, best_value, history, stale = 1, None, [], 0
    resume_path = run_dir / "last.pt" if args.resume == "auto" else args.resume
    if resume_path and not Path(resume_path).is_file():
        if args.resume == "auto":
            print(f"No checkpoint at {resume_path}: starting a fresh run")
            resume_path = None
        else:
            raise FileNotFoundError(f"--resume checkpoint not found: {resume_path}")
    if resume_path:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state["model_name"] != args.model:
            raise SystemExit(f"Checkpoint is a '{state['model_name']}' model, not '{args.model}'")
        model.load_state_dict(state.get("train_state_dict", state["model_state_dict"]))
        if ema and state.get("ema_state"):
            ema.load_state_dict(state["ema_state"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start_epoch = state["epoch"] + 1
        stale = state.get("stale", 0)
        if state.get("rng_state"):
            torch.set_rng_state(state["rng_state"]["torch"])
        # Rebuild the LR schedule for the (possibly new) --epochs and fast-forward it.
        for _ in range(start_epoch - 1):
            scheduler.step()
        best_value, history = state.get("best_value"), state.get("history", [])
        print(f"Resumed from {resume_path} at epoch {start_epoch} "
              f"(best {args.monitor}={best_value}, {stale} epoch(s) without improvement)")

    config = {**vars(args), "run_dir": str(run_dir), "device_resolved": str(device),
              "class_names": data.class_names, "train_counts": data.train_counts,
              "params_total": total_params, "params_trainable": trainable_params}
    save_json(config, run_dir / "config.json")

    print(f"Device      : {describe_device(device)}{'  [AMP]' if amp else ''}")
    print(f"Classes     : {data.class_names}  train counts={data.train_counts}")
    print(f"Images      : train={len(data.train_loader.dataset)} val={len(data.val_loader.dataset)}"
          + (f" test={len(data.test_loader.dataset)}" if data.test_loader else ""))
    print(f"Model       : {args.model}  params={total_params:,} (trainable {trainable_params:,})")
    print(f"Run dir     : {run_dir}")

    def checkpoint(epoch: int, metrics: dict) -> dict:
        return {
            "epoch": epoch,
            "model_name": args.model,
            "model_kwargs": {**model_kwargs(args), **({"pretrained": False} if args.model == "resnet18" else {})},
            # model_state_dict = weights used for inference (EMA weights when --ema)
            "model_state_dict": (ema.module if ema else model).state_dict(),
            "train_state_dict": model.state_dict() if ema else None,
            "ema_state": ema.state_dict() if ema else None,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "class_names": data.class_names,
            "image_size": args.image_size,
            "val_metrics": {k: v for k, v in metrics.items() if k != "per_class"},
            "monitor": args.monitor,
            "best_value": best_value,
            "stale": stale,
            "history": history,
            "rng_state": {"torch": torch.get_rng_state()},
        }

    if start_epoch > args.epochs:
        print(f"Run already finished {start_epoch - 1} epochs; raise --epochs to train longer.")
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_m = train_one_epoch(net, data.train_loader, loss_fn, optimizer, device,
                                  data.class_names, scaler, args.grad_clip, desc=f"epoch {epoch} train",
                                  channels_last=args.channels_last, ema=ema)
        val_m = evaluate(eval_net, data.val_loader, eval_loss_fn, device, data.class_names, amp,
                         desc=f"epoch {epoch} val", channels_last=args.channels_last)
        scheduler.step()
        elapsed = time.time() - t0

        row = {"epoch": epoch, "lr": lr, "time_s": round(elapsed, 1)}
        for prefix, m in (("train", train_m), ("val", val_m)):
            for key in ("loss", "accuracy", "balanced_accuracy", "macro_f1", "roc_auc"):
                row[f"{prefix}_{key}"] = m[key]
        history.append(row)

        value = val_m[args.monitor]
        improved = is_better(value, best_value, args.monitor)
        if improved:
            best_value, stale = value, 0
            torch.save(checkpoint(epoch, val_m), run_dir / "best.pt")
        else:
            stale += 1
        torch.save(checkpoint(epoch, val_m), run_dir / "last.pt")

        print(f"Epoch {epoch:03d}/{args.epochs} | lr {lr:.2e} | "
              f"train loss {train_m['loss']:.4f} acc {train_m['accuracy']:.2%} | "
              f"val loss {val_m['loss']:.4f} acc {val_m['accuracy']:.2%} "
              f"F1 {val_m['macro_f1']:.4f} AUC {val_m['roc_auc']:.4f} | {elapsed:.0f}s"
              + ("  * best" if improved else ""))

        with (run_dir / "history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        plot_history(history, run_dir / "curves.png")

        if args.patience and stale >= args.patience:
            print(f"Early stopping: no {args.monitor} improvement for {args.patience} epochs")
            break

    # Final report with the best checkpoint on val (and test if present).
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    final_model = ema.module if ema else model
    final_model.load_state_dict(best["model_state_dict"])
    summary = {"best_epoch": best["epoch"], "monitor": args.monitor, "best_value": best_value}
    splits = [("val", data.val_loader)] + ([("test", data.test_loader)] if data.test_loader else [])
    for split, loader in splits:
        metrics, tracker = evaluate(final_model, loader, eval_loss_fn, device, data.class_names, amp,
                                    desc=split, return_tracker=True)
        summary[split] = metrics
        plot_confusion_matrix(metrics["confusion_matrix"], data.class_names,
                              run_dir / f"confusion_matrix_{split}.png", f"Confusion matrix ({split})")
        plot_roc(tracker.probs, tracker.targets, data.class_names, run_dir / f"roc_{split}.png")
        print(f"\n== {split} (best epoch {best['epoch']}) ==\n{format_report(metrics)}")
    if not args.no_ood:
        # Out-of-distribution gate: Mahalanobis distance of penultimate features, fitted on
        # un-augmented training images and calibrated on validation (see classifier/ood.py).
        plain = lambda ds: make_loader(load_split(args.data_dir, ds, args.image_size), args.batch_size,  # noqa: E731
                                       False, args.num_workers, device)
        detector = fit_for_model(final_model, plain("train"), plain("val"), device)
        best["ood"] = detector.state_dict()
        torch.save(best, run_dir / "best.pt")
        summary["ood_threshold"] = detector.threshold
        print(f"OOD detector fitted (threshold {detector.threshold:.1f}) and saved into best.pt")
    save_json(summary, run_dir / "metrics.json")
    print(f"\nArtifacts saved to {run_dir}")
    return summary


if __name__ == "__main__":
    main()
