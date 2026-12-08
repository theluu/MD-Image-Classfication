"""Optimise a trained model for CPU deployment and benchmark every variant.

Variants produced (all exported as self-contained TorchScript files):

* fp32          - the trained model, traced + frozen TorchScript
* fp32_fused    - Conv+BatchNorm folded into a single Conv (no accuracy change)
* int8_dynamic  - dynamic quantisation (Linear layers -> INT8 weights)
* int8_static   - post-training static quantisation (FX graph mode): weights *and*
                  activations in INT8, calibrated on training images
* model.onnx    - optional FP32 ONNX export (--onnx) for ONNX Runtime / TensorRT / OpenVINO

For each variant the script reports file size, single-image latency, batch throughput and
accuracy / macro-F1 / ROC-AUC on a labelled split, so the speed-vs-accuracy trade-off is explicit.

Example:
    python optimize.py --checkpoint runs/res_se_cnn/best.pt --split test --onnx
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from classifier.data import load_split, make_loader
from classifier.engine import evaluate
from classifier.models import build_model
from classifier.utils import load_checkpoint, save_json


def quant_backend() -> str:
    engines = torch.backends.quantized.supported_engines
    for name in ("x86", "fbgemm", "qnnpack"):
        if name in engines:
            return name
    raise RuntimeError(f"No quantized engine available (supported: {engines})")


def fuse_conv_bn(model: nn.Module) -> nn.Module:
    """Fold every Conv2d -> BatchNorm2d pair into one Conv2d (inference only)."""
    from torch.fx.experimental.optimization import fuse

    return fuse(copy.deepcopy(model).eval())


def quantize_dynamic(model: nn.Module) -> nn.Module:
    from torch.ao.quantization import quantize_dynamic as qd

    return qd(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


@torch.no_grad()
def quantize_static(model: nn.Module, calib_loader, num_batches: int, image_size: int,
                    backend: str) -> nn.Module:
    """Post-training static quantisation with FX graph mode.

    1. prepare_fx: fuse Conv-BN-ReLU and insert observers that record activation ranges
    2. calibrate: run a few hundred representative images through the observed model
    3. convert_fx: replace float ops with INT8 kernels using the observed scales/zero-points
    """
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    torch.backends.quantized.engine = backend
    example = (torch.randn(1, 3, image_size, image_size),)
    prepared = prepare_fx(copy.deepcopy(model).eval(), get_default_qconfig_mapping(backend), example)
    for i, (images, _) in enumerate(calib_loader):
        if i >= num_batches:
            break
        prepared(images)
    return convert_fx(prepared)


def to_torchscript(model: nn.Module, image_size: int, path: Path, meta: dict) -> torch.jit.ScriptModule:
    example = torch.randn(1, 3, image_size, image_size)
    with torch.no_grad():
        scripted = torch.jit.freeze(torch.jit.trace(model.eval(), example))
    torch.jit.save(scripted, str(path), _extra_files={"meta.json": json.dumps(meta)})
    return scripted


@torch.no_grad()
def benchmark(model, image_size: int, batch_size: int, runs: int, warmup: int = 10) -> dict:
    single = torch.randn(1, 3, image_size, image_size)
    batch = torch.randn(batch_size, 3, image_size, image_size)
    for _ in range(warmup):
        model(single)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(single)
        times.append((time.perf_counter() - t0) * 1000)
    model(batch)
    t0 = time.perf_counter()
    reps = max(runs // 10, 3)
    for _ in range(reps):
        model(batch)
    throughput = reps * batch_size / (time.perf_counter() - t0)
    return {"latency_ms_p50": statistics.median(times),
            "latency_ms_p90": sorted(times)[int(0.9 * len(times)) - 1],
            "throughput_img_s": throughput}


def export_onnx(model: nn.Module, image_size: int, path: Path) -> Path:
    try:
        import onnx  # noqa: F401  (torch.onnx needs it to serialise the graph)
    except ImportError as exc:
        raise SystemExit("ONNX export needs: pip install onnx onnxruntime") from exc
    torch.onnx.export(model, torch.randn(1, 3, image_size, image_size), str(path),
                      input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    return path


class OrtModel:
    """Minimal ONNX Runtime wrapper exposing the torch-module calls used by `evaluate`."""

    def __init__(self, path: Path) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def eval(self):
        return self

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        logits = self.session.run(["logits"], {"image": images.numpy()})[0]
        return torch.from_numpy(logits)


def markdown_table(rows: list[dict]) -> str:
    base = rows[0]
    lines = ["| Variant | Size (MB) | Latency p50 (ms) | Speed-up | Throughput (img/s) "
             "| Accuracy | Macro-F1 | ROC-AUC |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['size_mb']:.2f} | {r['latency_ms_p50']:.2f} | "
            f"{base['latency_ms_p50'] / r['latency_ms_p50']:.2f}x | {r['throughput_img_s']:.0f} | "
            f"{r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['roc_auc']:.4f} |"
        )
    return "\n".join(lines)


def main(argv=None) -> list[dict]:
    p = argparse.ArgumentParser(description="Quantise / optimise a checkpoint and benchmark it on CPU")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--split", choices=("val", "test"), default="test", help="split used to measure accuracy")
    p.add_argument("--calib-batches", type=int, default=16, help="training batches used for INT8 calibration")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch default)")
    p.add_argument("--runs", type=int, default=100, help="timed single-image runs per variant")
    p.add_argument("--onnx", action="store_true", help="also export FP32 ONNX")
    p.add_argument("--output-dir", default=None, help="default: <checkpoint dir>/optimized")
    args = p.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cpu")  # quantised kernels run on CPU
    ckpt = load_checkpoint(args.checkpoint, device)
    class_names, image_size = ckpt["class_names"], ckpt["image_size"]
    model = build_model(ckpt["model_name"], len(class_names), **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    out = Path(args.output_dir or Path(args.checkpoint).parent / "optimized")
    out.mkdir(parents=True, exist_ok=True)
    backend = quant_backend()
    print(f"Quantisation backend: {backend} | threads: {torch.get_num_threads()}")

    eval_ds = load_split(args.data_dir, args.split, image_size)
    calib_ds = load_split(args.data_dir, "train", image_size)  # eval transforms, no augmentation
    eval_loader = make_loader(eval_ds, args.batch_size, False, args.num_workers, device)
    calib_loader = make_loader(calib_ds, args.batch_size, True, args.num_workers, device)

    variants = {
        "fp32": lambda: model,
        "fp32_fused": lambda: fuse_conv_bn(model),
        "int8_dynamic": lambda: quantize_dynamic(model),
        "int8_static": lambda: quantize_static(model, calib_loader, args.calib_batches, image_size, backend),
    }
    rows = []
    for name, make in variants.items():
        print(f"\n[{name}] building ...")
        meta = {"model_name": ckpt["model_name"], "variant": name,
                "class_names": class_names, "image_size": image_size}
        path = out / f"{name}.ts"
        scripted = to_torchscript(make(), image_size, path, meta)
        metrics = evaluate(scripted, eval_loader, None, device, class_names, desc=f"{name} {args.split}")
        row = {"variant": name, "file": str(path), "size_mb": path.stat().st_size / 1e6,
               **benchmark(scripted, image_size, args.batch_size, args.runs),
               "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
               "roc_auc": metrics["roc_auc"]}
        rows.append(row)
        print(f"  size {row['size_mb']:.2f} MB | p50 {row['latency_ms_p50']:.2f} ms | "
              f"{row['throughput_img_s']:.0f} img/s | acc {row['accuracy']:.4f} | F1 {row['macro_f1']:.4f}")

    if args.onnx:
        onnx_path = export_onnx(model, image_size, out / "model.onnx")
        print(f"\nONNX exported: {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")
        try:
            session = OrtModel(onnx_path)
        except ImportError:
            print("  (pip install onnxruntime to benchmark the ONNX model)")
        else:
            metrics = evaluate(session, eval_loader, None, device, class_names, desc=f"onnxruntime {args.split}")
            row = {"variant": "onnxruntime_fp32", "file": str(onnx_path),
                   "size_mb": onnx_path.stat().st_size / 1e6,
                   **benchmark(session, image_size, args.batch_size, args.runs),
                   "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                   "roc_auc": metrics["roc_auc"]}
            rows.append(row)
            print(f"  onnxruntime p50 {row['latency_ms_p50']:.2f} ms | acc {row['accuracy']:.4f}")

    table = markdown_table(rows)
    save_json({"backend": backend, "threads": torch.get_num_threads(), "split": args.split,
               "results": rows}, out / "report.json")
    (out / "report.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)
    return rows


if __name__ == "__main__":
    main()
