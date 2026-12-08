"""Quantisation / optimisation pipeline on a tiny synthetic dataset."""

import pytest
from test_pipeline import make_dataset

import optimize
import predict
import train


def test_optimize_variants(tmp_path):
    make_dataset(tmp_path / "data", n=4)
    pytest.importorskip("onnx")
    train.main(["--data-dir", str(tmp_path / "data"), "--model", "res_se_cnn", "--epochs", "1",
                "--image-size", "64", "--batch-size", "4", "--num-workers", "0", "--device", "cpu",
                "--output-dir", str(tmp_path / "runs"), "--run-name", "q"])
    rows = optimize.main(["--checkpoint", str(tmp_path / "runs" / "q" / "best.pt"),
                          "--data-dir", str(tmp_path / "data"), "--num-workers", "0",
                          "--batch-size", "4", "--calib-batches", "2", "--runs", "5", "--onnx"])
    names = [r["variant"] for r in rows]
    assert names[:4] == ["fp32", "fp32_fused", "int8_dynamic", "int8_static"]
    sizes = {r["variant"]: r["size_mb"] for r in rows}
    assert sizes["int8_static"] < sizes["fp32"] / 2  # INT8 weights are ~4x smaller
    out = tmp_path / "runs" / "q" / "optimized"
    assert (out / "report.md").exists() and (out / "model.onnx").exists()

    results = predict.main(["--checkpoint", str(out / "int8_static.ts"),
                            "--images", str(tmp_path / "data" / "test" / "cat")])
    assert len(results) == 4 and results[0]["prediction"] in {"cat", "dog"}
