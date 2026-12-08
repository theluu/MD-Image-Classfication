# MD Image Classification: Chest X-Ray Pneumonia Detection with CNNs

🇻🇳 [Bản tiếng Việt](README.vi.md)

[![CI](https://github.com/theluu/MD-Image-Classfication/actions/workflows/ci.yml/badge.svg)](https://github.com/theluu/MD-Image-Classfication/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
[![Live demo](https://img.shields.io/badge/demo-live%20in%20browser-1d4ed8)](https://theluu.github.io/MD-Image-Classfication/)

A complete, tested **PyTorch** pipeline for medical image classification: it detects
**pneumonia in pediatric chest X-rays** (`NORMAL` vs `PNEUMONIA`). It covers the full
lifecycle: dataset download → training on CPU / CUDA / Apple GPU → clinical metrics →
Grad-CAM explainability → **INT8 quantization and ONNX export** for deployment.

![Grad-CAM](assets/gradcam.jpg)
*Top: test images. Bottom: Grad-CAM heat-maps showing the regions that drove each prediction
(a green title means correct, red means wrong).*

## Live demo

**▶ Try it in your browser: [theluu.github.io/MD-Image-Classfication](https://theluu.github.io/MD-Image-Classfication/)**. There is nothing to install,
and the X-ray never leaves your device. The page runs the INT8-quantized ONNX models with
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) (WebAssembly). It downloads 3 MB for
Res-SE-CNN or 12 MB for ResNet-18, then computes the prediction and the Grad-CAM heat-map locally in
about 20–60 ms.

How it works (`web/` + `scripts/export_web.py`):
* The PyTorch model is exported to ONNX with **three outputs: logits, class activation maps and an
  out-of-distribution score**, so images that are not chest X-rays are rejected in the browser too. For a
  GAP → linear head, Grad-CAM equals `ReLU(Σ_k w_ck · A_k)`, so the browser can draw the heat-map without
  autograd. A unit test checks that this matches the PyTorch Grad-CAM.
* ONNX Runtime dynamic quantization cuts the download **4×** (ResNet-18: 44.7 → 11.2 MB, test accuracy
  96.6% → 96.2%). Browser predictions match Python on the bundled examples (same class, probabilities
  within 1.3 points).
* A GitHub Actions workflow (`pages.yml`) fetches the models from the release and deploys `web/` to GitHub Pages.

## Local web demo (Gradio)

![Web demo](assets/demo.png)

```bash
pip install gradio
python app.py            # open http://127.0.0.1:7860   (--share for a temporary public link)
```

Upload any frontal chest X-ray, or click one of the bundled test examples. The demo shows the
verdict, class probabilities, a Grad-CAM heat-map and the CPU inference time. You can switch
between ResNet-18 and Res-SE-CNN, in FP32 or **INT8 quantized** form (about 7 ms vs 16 ms per image
for ResNet-18). If no local training run exists, the weights are downloaded automatically from
the GitHub release.

## Highlights

| Area | What is implemented |
|---|---|
| **Models** | `simple_cnn` baseline · `res_se_cnn` (residual CNN + Squeeze-and-Excitation attention, trained from scratch) · `resnet18` (ImageNet transfer learning) |
| **Training** | AdamW, warm-up + cosine LR, class-imbalance handling (weighted loss / oversampling), label smoothing, gradient clipping, EMA weights, early stopping, **resume after interruption** (`--resume auto`), AMP, `channels_last`, `torch.compile` |
| **Hardware** | `--device auto | cpu | cuda | cuda:N | mps`: picks an NVIDIA GPU, then an Apple Metal GPU, then the CPU, and reports clear errors for unavailable devices |
| **Metrics** | Accuracy, balanced accuracy, precision / recall (sensitivity) / specificity / F1 per class, macro & weighted F1, top-k, ROC-AUC, confusion matrix. Unit-tested against scikit-learn |
| **Explainability** | Grad-CAM for every model (`predict.py --gradcam`) |
| **Safety: OOD detection** | Mahalanobis out-of-distribution gate rejects inputs that are not chest X-rays (AUROC 0.999–1.000 vs 0.72–0.86 for softmax confidence) |
| **Deployment** | Conv-BN fusion, dynamic & **static INT8 post-training quantization** (FX graph mode), TorchScript, ONNX + ONNX Runtime, with a benchmark of size, latency and accuracy |
| **Demo** | [Live in-browser demo](https://theluu.github.io/MD-Image-Classfication/) (ONNX Runtime Web, INT8, Grad-CAM) on GitHub Pages, plus a local Gradio app |
| **Engineering** | Modular package, CLI scripts, 42 pytest tests (unit + end-to-end), Ruff lint, GitHub Actions CI |

## Results

The models were trained on a 2019 MacBook Pro (Intel i7, AMD GPU via `--device auto` → MPS) at **160×160**.
`simple_cnn`: 11 epochs. `res_se_cnn`: 16 epochs (lr 2e-3). `res_se_cnn_ema`: same settings plus `--ema`. `resnet18`: 8 epochs of fine-tuning (lr 3e-4). All runs except ResNet-18 were early-stopped on validation macro-F1.
Scores are on the **held-out test split (582 images)**, using the checkpoint with the best
validation macro-F1.

<!-- RESULTS_TABLE -->
| Model | Params | Accuracy | Balanced acc. | Macro-F1 | ROC-AUC | Sensitivity (PNEUMONIA) | Specificity (PNEUMONIA) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `simple_cnn` | 0.62 M | 93.30% | 92.69% | 0.9205 | 0.9743 | 94.16% | 91.23% |
| `res_se_cnn` | 2.83 M | 95.19% | 94.03% | 0.9418 | 0.9871 | 96.84% | 91.23% |
| `res_se_cnn_ema` | 2.83 M | 93.64% | 93.79% | 0.9255 | 0.9816 | 93.43% | 94.15% |
| `resnet18` | 11.18 M | 96.56% | 96.88% | 0.9594 | 0.9936 | 96.11% | 97.66% |
<!-- /RESULTS_TABLE -->

What the comparison shows:
* **Architecture matters:** residual connections and SE attention lift the from-scratch model from 93.3% (`simple_cnn`)
  to 95.2% accuracy (AUC 0.974 → 0.987). That puts it within about 1.4 points of ImageNet-pretrained ResNet-18 with **4× fewer parameters**.
* **Transfer learning** gives the best overall model (96.6% accuracy, 0.994 AUC, 97.7% specificity) after only 8 epochs.
* **EMA ablation (`res_se_cnn_ema`):** EMA weights make validation much more stable. The lowest validation accuracy after
  warm-up rises from 55% to 89% (compare the two curves below). However, validation macro-F1 plateaued early, so
  early stopping kept epoch 6, while validation AUC kept improving to 0.994. That run therefore scores lower on test.
  A smoother curve does not by itself mean a better checkpoint. Monitoring AUC, or tuning the decision threshold,
  would be the next step.

The learning curves, confusion matrix and ROC below are for `res_se_cnn`:

| Learning curves | Confusion matrix (test) | ROC (test) |
|---|---|---|
| ![curves](assets/curves.png) | ![cm](assets/confusion_matrix_test.png) | ![roc](assets/roc_test.png) |

<details>
<summary>Learning curves with EMA weights (<code>res_se_cnn_ema</code>)</summary>

![curves EMA](assets/curves_ema.png)
</details>

### Out-of-distribution detection: "is this even a chest X-ray?"

A softmax classifier always answers with one of its classes. Fed a whiteboard sketch, the first
version of the demo answered **"PNEUMONIA, 98.5% confidence"**. Softmax confidence is a poor guard
against this: on hand X-rays, `res_se_cnn` is *more* confident than on real chest X-rays (AUROC 0.15).

Each checkpoint therefore carries an **out-of-distribution (OOD) detector** (`classifier/ood.py`,
following Lee et al., NeurIPS 2018):

* Penultimate-layer features of the training images → mean and **Ledoit-Wolf shrunk covariance**
  (the implementation is tested against scikit-learn).
* Score = **Mahalanobis distance** of an input's features to that distribution.
* Threshold = **99.5th percentile of the validation scores**, so about 0.5% of genuine X-rays are flagged by design.
* `train.py` fits it automatically. `predict.py`, the Gradio app and the browser demo refuse to diagnose
  inputs above the threshold. In the web demo the score is computed **inside the ONNX graph**, with the
  INT8 graph's threshold re-calibrated on the validation split.

Evaluated on 570 OOD images that were never used for fitting (`python scripts/download_data.py --ood`;
`python scripts/calibrate_ood.py --checkpoint runs/<model>/best.pt --eval-dir data/ood`):

| OOD group | n | ResNet-18 rejected | AUROC Mahalanobis | AUROC softmax | Res-SE-CNN rejected | AUROC Mahalanobis | AUROC softmax |
|---|---:|---:|---:|---:|---:|---:|---:|
| Natural photos (Tiny-ImageNet) | 400 | 100% | 1.000 | 0.819 | 98.8% | 0.999 | 0.721 |
| Hand X-rays (Roboflow 100) | 150 | 100% | 1.000 | 0.864 | 100% | 1.000 | 0.149 |
| Noise / flat images | 20 | 100% | 1.000 | 0.847 | 100% | 1.000 | 0.204 |
| *Chest X-rays (test) accepted* | 582 | *99.7%* | | | *99.5%* | | |

![OOD scores](assets/ood_scores.png)

The whiteboard sketch scores 4021 for ResNet-18 (threshold 1164) and is rejected. Hand X-rays are
the hardest case, since they share the modality, but they still separate cleanly.

### Optimization and quantization (CPU inference)

<!-- QUANT_TABLE -->
Measured with `python optimize.py --checkpoint runs/<model>/best.pt --split test --onnx --threads 4`
(Intel i7-9750H, 4 threads, batch-1 latency, 160×160 input; accuracy is on the 582 test images).

**ResNet-18 (11.2 M params)**

| Variant | Size (MB) | Latency p50 (ms) | Speed-up | Throughput (img/s) | Accuracy | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 44.71 | 20.53 | 1.00x | 62 | 0.9656 | 0.9594 | 0.9936 |
| fp32_fused | 44.71 | 20.41 | 1.01x | 43 | 0.9656 | 0.9594 | 0.9936 |
| int8_dynamic | 44.70 | 21.82 | 0.94x | 55 | 0.9656 | 0.9594 | 0.9936 |
| int8_static | 11.30 | 6.53 | 3.14x | 136 | 0.9622 | 0.9555 | 0.9932 |
| onnxruntime_fp32 | 44.70 | 11.59 | 1.77x | 103 | 0.9656 | 0.9594 | 0.9936 |

**res_se_cnn (2.8 M params)**

| Variant | Size (MB) | Latency p50 (ms) | Speed-up | Throughput (img/s) | Accuracy | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 11.33 | 6.14 | 1.00x | 167 | 0.9519 | 0.9418 | 0.9871 |
| fp32_fused | 11.34 | 8.08 | 0.76x | 121 | 0.9519 | 0.9418 | 0.9871 |
| int8_dynamic | 11.33 | 10.58 | 0.58x | 109 | 0.9519 | 0.9418 | 0.9871 |
| int8_static | 2.95 | 5.01 | 1.23x | 213 | 0.9519 | 0.9418 | 0.9869 |
| onnxruntime_fp32 | 11.33 | 4.41 | 1.39x | 277 | 0.9519 | 0.9418 | 0.9871 |

Takeaways:
* **Static INT8 quantization** cuts model size **4×** (44.7 → 11.3 MB) and makes ResNet-18 **3.1× faster**
  on CPU. Accuracy drops by only 0.3 points and AUC is essentially unchanged.
* **Dynamic quantization** only converts `Linear` layers. In a CNN almost all compute and weights are in
  convolutions, so it gives no benefit here. This shows why static quantization is the right tool for CNNs.
* **ONNX Runtime** is a strong FP32 option (1.4–1.8× faster than TorchScript) when INT8 is not wanted.
* For the small `res_se_cnn` the gains are smaller: at a few milliseconds per image, the
  quantize/dequantize overhead and the SE blocks (global pooling + multiplication) take a larger share of the time.
  Timings were measured on a laptop running on battery, so differences of a few milliseconds are within noise.
<!-- /QUANT_TABLE -->

**Why these metrics?** The dataset is imbalanced (73% `PNEUMONIA`), so a model that always
predicts "pneumonia" would already reach 73% accuracy. **Balanced accuracy** and **macro-F1**
give both classes equal weight. **Sensitivity** (missed pneumonia cases) and **specificity**
(false alarms) are the numbers a clinician would ask for. **ROC-AUC** measures how well the
model ranks cases regardless of the decision threshold.

## Dataset

[Chest X-Rays (Roboflow Universe)](https://universe.roboflow.com/mohamed-traore-2ekkp/chest-x-rays-qjmia/dataset/2),
CC BY 4.0, derived from the Guangzhou Women and Children's Medical Center pediatric chest
X-ray dataset (Kermany et al., *Cell* 2018). The ground-truth label of each image is its
folder name.

| Split | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| train | 1,104 | 2,973 | 4,077 |
| val | 304 | 861 | 1,165 |
| test | 171 | 411 | 582 |

```bash
python scripts/download_data.py                       # Roboflow export mirrored on Hugging Face, no account needed
# or straight from the Roboflow API (any Universe classification project works):
export ROBOFLOW_API_KEY=xxxx
python scripts/download_data.py --source roboflow --workspace mohamed-traore-2ekkp \
    --project chest-x-rays-qjmia --version 2 --force
```

The loader works with any dataset in the `ImageFolder` layout, and Roboflow's `valid/`
folder name is accepted:

```text
data/
├── train/<class>/*.jpg
├── val/<class>/*.jpg      (or valid/)
└── test/<class>/*.jpg     (optional)
```

## Model architecture: `res_se_cnn`

```text
Input [B, 3, H, W]
 └─ Stem: Conv3x3/2-BN-ReLU → Conv3x3-BN-ReLU → MaxPool          [B,  32, H/4,  W/4]
 └─ Stage 1: 2 × ResidualBlock(32)                                [B,  32, H/4,  W/4]
 └─ Stage 2: 2 × ResidualBlock(64,  stride 2)                     [B,  64, H/8,  W/8]
 └─ Stage 3: 2 × ResidualBlock(128, stride 2)                     [B, 128, H/16, W/16]
 └─ Stage 4: 2 × ResidualBlock(256, stride 2)  ← Grad-CAM layer   [B, 256, H/32, W/32]
 └─ GlobalAvgPool → Dropout → Linear(256 → classes)               [B, classes]  (logits)

ResidualBlock: x → Conv-BN-ReLU → Conv-BN → SE(channel attention) → (+ shortcut) → ReLU
```

* **Residual connections** (He et al., 2016) make deeper networks easier to optimize. A 1×1
  projection on the shortcut handles changes in shape.
* **Squeeze-and-Excitation** (Hu et al., 2018) re-weights channels using global context.
* **Zero-initialized last BN** in each block, so every block starts as an identity mapping.
* **Kaiming initialization**, **global average pooling** (any input size works) and
  **dropout** before the classifier.

## Installation

```bash
git clone https://github.com/theluu/MD-Image-Classfication.git
cd MD-Image-Classfication
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # add requirements-dev.txt for tests / ONNX
```

> **Intel Macs:** the last PyTorch release for macOS x86-64 is 2.2.2. Use Python 3.11 and
> `pip install "torch==2.2.2" "torchvision==0.17.2" "numpy<2"`.
> **NVIDIA GPUs:** install the CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/).

## Usage

### Train

```bash
python train.py --list-devices                                   # what can this machine use?
python train.py --model res_se_cnn --epochs 30 --run-name res_se_cnn       # device auto-detected
python train.py --model resnet18 --device cuda:1 --amp --channels-last     # 2nd NVIDIA GPU, mixed precision
python train.py --model res_se_cnn --device cpu --image-size 160 --ema
```

Each run writes the following to `runs/<run-name>/`: `best.pt`, `last.pt`, `config.json`,
`history.csv`, `curves.png`, `metrics.json`, confusion matrices and ROC curves for val and test.

**Resume after an interruption** (power loss, Ctrl-C, closed laptop). `last.pt` is saved after
every epoch. Resuming restores the weights, optimizer, LR schedule, EMA, history, best score,
early-stopping counter and RNG state:

```bash
python train.py --model res_se_cnn --run-name res_se_cnn --resume auto    # continue runs/res_se_cnn/last.pt
python train.py --model res_se_cnn --run-name res_se_cnn --resume auto --epochs 50   # train for longer
```

<details>
<summary>All training options</summary>

| Flag | Default | Description |
|---|---|---|
| `--model` | `res_se_cnn` | `simple_cnn`, `res_se_cnn` or `resnet18` |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, `cuda:N`, `mps` |
| `--image-size` / `--batch-size` | 224 / 32 | input resolution and batch size |
| `--epochs` / `--patience` | 30 / 8 | max epochs, early stopping (0 = off) |
| `--lr` / `--weight-decay` / `--warmup-epochs` | 1e-3 / 1e-4 / 1 | AdamW and warm-up + cosine schedule |
| `--balance` | `weights` | `none`, `weights` (class-weighted loss) or `sampler` (oversampling) |
| `--monitor` | `macro_f1` | metric used for the best checkpoint / early stopping |
| `--label-smoothing`, `--grad-clip`, `--dropout` | | regularization |
| `--ema`, `--ema-decay` | off, 0.998 | evaluate and save an exponential moving average of the weights |
| `--amp`, `--channels-last`, `--compile` | off | speed optimizations (AMP on CUDA only) |
| `--hflip` | off | horizontal flips (off by default: X-ray anatomy is not symmetric) |
| `--no-pretrained`, `--freeze-backbone` | | ResNet-18 transfer learning options |
| `--resume` | | path to `last.pt`, or `auto` |
| `--no-ood` | | skip fitting the out-of-distribution detector stored in `best.pt` |
| `--seed`, `--deterministic` | 42 | reproducibility |
</details>

### Evaluate

```bash
python evaluate.py --checkpoint runs/res_se_cnn/best.pt --split test
```
```text
class        precision    recall   specif.        f1  support
NORMAL          0.9231    0.9123    0.9684    0.9176      171
PNEUMONIA       0.9637    0.9684    0.9123    0.9660      411

accuracy               0.9519
balanced_accuracy      0.9403
macro_f1               0.9418
roc_auc                0.9871
```

### Pre-trained weights

The checkpoints (`.pt`) and the quantized INT8 TorchScript models (`.ts`) are attached to the
[latest release](https://github.com/theluu/MD-Image-Classfication/releases/latest):

```bash
gh release download -R theluu/MD-Image-Classfication -p "res_se_cnn_best.pt" -D weights
python predict.py --checkpoint weights/res_se_cnn_best.pt --images xray.jpg --gradcam cam/
```

### Out-of-distribution check

```bash
python scripts/download_data.py --ood                    # natural photos, hand X-rays, noise (needs pyarrow)
python scripts/calibrate_ood.py --checkpoint runs/resnet18/best.pt --eval-dir data/ood
python predict.py --checkpoint runs/resnet18/best.pt --images whiteboard_sketch.png
# whiteboard_sketch.png: REJECTED, out-of-distribution: does not resemble the training images (OOD score 4021 > threshold 1164)
```
`--no-ood` disables the check. For INT8 TorchScript models, pass `--ood-checkpoint runs/<model>/best.pt`.

### Predict and explain

```bash
python predict.py --checkpoint runs/res_se_cnn/best.pt --images path/to/xray.jpg --gradcam cam_out/
python predict.py --checkpoint runs/res_se_cnn/optimized/int8_static.ts --images data/test/NORMAL
```

### Optimize and quantize for deployment

```bash
pip install onnx onnxruntime            # optional, for --onnx
python optimize.py --checkpoint runs/res_se_cnn/best.pt --split test --onnx
```

| Variant | Technique |
|---|---|
| `fp32` | traced and frozen TorchScript |
| `fp32_fused` | Conv + BatchNorm folded into one convolution (mathematically identical) |
| `int8_dynamic` | dynamic quantization of `Linear` layers (INT8 weights) |
| `int8_static` | **post-training static quantization**: Conv-BN-ReLU fusion, observers calibrated on training images, then INT8 weights *and* activations (`x86`/`fbgemm` backend; `qnnpack` on ARM) |
| `onnxruntime_fp32` | ONNX export (dynamic batch axis), run with ONNX Runtime |

Every variant is saved as a self-contained file (class names and image size are embedded) and
benchmarked on size, p50/p90 latency, throughput, accuracy, macro-F1 and AUC. This makes the
speed-versus-accuracy trade-off visible.

## Project structure

```text
├── classifier/            # reusable library
│   ├── data.py            # ImageFolder datasets, augmentation, class weights, samplers
│   ├── models.py          # SimpleCNN, ResSECNN (residual + SE), ResNet-18 transfer, registry
│   ├── metrics.py         # MetricTracker: accuracy, F1, sensitivity/specificity, AUC, confusion matrix
│   ├── engine.py          # train / eval loops (AMP, grad clipping, EMA, channels_last)
│   ├── ema.py             # exponential moving average of weights
│   ├── gradcam.py         # Grad-CAM explanations
│   ├── ood.py             # Mahalanobis out-of-distribution detector (Ledoit-Wolf covariance)
│   ├── visualize.py       # learning curves, confusion matrix, ROC plots
│   └── utils.py           # device selection, seeding, checkpoints
├── train.py               # training CLI
├── evaluate.py            # evaluation CLI
├── predict.py             # inference + Grad-CAM CLI (.pt or quantized .ts)
├── optimize.py            # fusion, INT8 quantization, TorchScript/ONNX, benchmark
├── app.py                 # Gradio web demo (upload → prediction + Grad-CAM)
├── web/                   # static in-browser demo (GitHub Pages, ONNX Runtime Web)
├── scripts/
│   ├── download_data.py   # dataset download (Hugging Face mirror or Roboflow API)
│   ├── export_web.py      # ONNX export with CAM + OOD outputs, INT8 quantization for the browser
│   ├── calibrate_ood.py   # fit / evaluate the OOD detector, AUROC report and histogram
│   └── make_assets.py     # README figures and tables
├── tests/                 # pytest: models, metrics (vs sklearn), devices, end-to-end, quantization
└── .github/workflows/ci.yml
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest            # 42 tests, about 3 minutes on CPU
ruff check .
```

## Limitations and next steps

* **This is not a medical device.** The project is for research and education only.
* The test images come from the same hospital as the training images, so these scores do not
  show generalization to other scanners or populations.
* Without EMA the validation curve fluctuates between epochs, which is typical for small medical
  datasets with BatchNorm. `--ema` smooths it out (see the ablation above).
* Grad-CAM sometimes highlights areas outside the lungs (labels, diaphragm). This is a known
  shortcut-learning risk. Lung segmentation or cropping would reduce it.
* The OOD gate catches inputs that are clearly not pediatric chest X-rays. It does **not** guarantee
  reliability on chest X-rays from other hospitals or of adults (a subtle distribution shift), and
  about 0.5% of valid images are rejected by design.
* Ideas for future work: quantization-aware training, k-fold cross-validation, threshold
  tuning for a target sensitivity, and test-time augmentation.

## References

* Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell 2018.
* He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
* Hu et al., *Squeeze-and-Excitation Networks*, CVPR 2018.
* Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks*, ICCV 2017.
* Lee et al., *A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks*, NeurIPS 2018.
* Ledoit & Wolf, *A well-conditioned estimator for large-dimensional covariance matrices*, J. Multivariate Analysis 2004.
* Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018.

## License

Code: [MIT](LICENSE). Dataset and the example images in `assets/examples/`: CC BY 4.0 (Roboflow Universe / Kermany et al.).
