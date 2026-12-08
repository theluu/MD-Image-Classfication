"""Web demo: upload a chest X-ray, get a prediction, class probabilities and a Grad-CAM heat-map.

    pip install gradio
    python app.py                 # http://127.0.0.1:7860
    python app.py --share         # temporary public link

Weights are taken from local training runs (runs/...) when they exist, otherwise they are
downloaded once from the GitHub release into weights/.
"""

from __future__ import annotations

import argparse
import inspect
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from classifier.data import build_transforms
from predict import load_model, load_ood, ood_score

ROOT = Path(__file__).resolve().parent
RELEASE_URL = "https://github.com/theluu/MD-Image-Classfication/releases/download/v1.0.0"
WEIGHTS_DIR = ROOT / "weights"
EXAMPLES_DIR = ROOT / "assets" / "examples"

# label -> (local training output, release asset, short description)
MODELS: dict[str, tuple[str, str, str]] = {
    "ResNet-18 · transfer learning": (
        "runs/resnet18/best.pt", "resnet18_best.pt",
        "ImageNet-pretrained ResNet-18 fine-tuned 8 epochs · 11.2 M params · "
        "test acc 96.6 %, ROC-AUC 0.994"),
    "ResNet-18 · INT8 quantized": (
        "runs/resnet18/optimized/int8_static.ts", "resnet18_int8.ts",
        "Static post-training INT8 quantization · 4x smaller, ~3x faster on CPU · "
        "test acc 96.2 %, ROC-AUC 0.993 · no Grad-CAM"),
    "Res-SE-CNN · trained from scratch": (
        "runs/res_se_cnn/best.pt", "res_se_cnn_best.pt",
        "Residual CNN + Squeeze-and-Excitation attention · 2.8 M params · "
        "test acc 95.2 %, ROC-AUC 0.987"),
    "Res-SE-CNN · INT8 quantized": (
        "runs/res_se_cnn/optimized/int8_static.ts", "res_se_cnn_int8.ts",
        "Static INT8 version of Res-SE-CNN · 2.9 MB · test acc 95.2 % · no Grad-CAM"),
}
DEFAULT_MODEL = "ResNet-18 · transfer learning"
# INT8 TorchScript models carry no OOD statistics: their FP32 sibling gates the input instead.
OOD_GATE = {
    "ResNet-18 · INT8 quantized": "ResNet-18 · transfer learning",
    "Res-SE-CNN · INT8 quantized": "Res-SE-CNN · trained from scratch",
}
POSITIVE_CLASS = "PNEUMONIA"
CAM_DISPLAY_SIZE = 448


def resolve_weights(model_label: str) -> Path:
    """Local run output if present, else weights/<asset>, downloading it on first use."""
    local, asset, _ = MODELS[model_label]
    if (ROOT / local).is_file():
        return ROOT / local
    target = WEIGHTS_DIR / asset
    if not target.is_file():
        WEIGHTS_DIR.mkdir(exist_ok=True)
        print(f"Downloading {asset} from the GitHub release ...")
        tmp = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(f"{RELEASE_URL}/{asset}", tmp)
        tmp.rename(target)
    return target


@lru_cache(maxsize=4)
def get_model(model_label: str):
    path = resolve_weights(model_label)
    model, class_names, image_size = load_model(str(path), torch.device("cpu"))
    cam = None
    if path.suffix == ".pt":
        from classifier.gradcam import GradCAM
        cam = GradCAM(model, model.cam_layer)
    params = sum(p.numel() for p in model.parameters())
    detector = load_ood(str(path))
    with torch.no_grad():  # warm-up so the first timed request is representative
        for _ in range(3):
            model(torch.zeros(1, 3, image_size, image_size))
    return model, class_names, image_size, cam, path, params, detector


def check_ood(model_label: str, tensor: torch.Tensor) -> tuple[float, float] | None:
    """(score, threshold) from the Mahalanobis detector of this model (or its FP32 sibling)."""
    gate_model, *_, detector = get_model(OOD_GATE.get(model_label, model_label))
    if detector is None:
        return None
    return ood_score(gate_model, detector, tensor), detector.threshold


def rejected_html(score: float, threshold: float) -> str:
    return (
        '<div class="verdict" style="border-color:#b54708;background:#fffaeb">'
        '<div class="verdict-label" style="color:#b54708">Not a chest X-ray?</div>'
        '<div class="verdict-text">This image is far from everything the model was trained on '
        f'(out-of-distribution score <b>{score:.0f}</b> &gt; threshold {threshold:.0f}), so no diagnosis is shown. '
        "Upload a frontal chest X-ray, or untick the input check to see the raw prediction.</div></div>"
    )


def verdict_html(pred: str, prob: float) -> str:
    positive = pred == POSITIVE_CLASS
    color = "#b42318" if positive else "#067647"
    bg = "#fef3f2" if positive else "#ecfdf3"
    text = "Signs of pneumonia detected" if positive else "No signs of pneumonia detected"
    shown = ">99.9%" if prob > 0.999 else f"{prob:.1%}"
    return (
        f'<div class="verdict" style="border-color:{color};background:{bg}">'
        f'<div class="verdict-label" style="color:{color}">{pred}</div>'
        f'<div class="verdict-text">{text} · confidence <b>{shown}</b></div></div>'
    )


def analyze(image: Image.Image | None, model_label: str, show_cam: bool = True, ood_check: bool = True):
    """Return (verdict html, probabilities dict, Grad-CAM image or None, details markdown)."""
    if image is None:
        return ('<div class="verdict empty">Upload a chest X-ray or pick an example.</div>',
                None, None, "")
    model, class_names, image_size, cam, path, params, _ = get_model(model_label)
    image = image.convert("RGB")
    tensor = build_transforms(image_size, train=False)(image).unsqueeze(0)

    ood = check_ood(model_label, tensor) if ood_check else None
    if ood is not None and ood[0] > ood[1]:
        details = (f"**Out-of-distribution score:** {ood[0]:.0f} (threshold {ood[1]:.0f}, the 99.5th percentile "
                   "of validation X-rays). Mahalanobis distance of the CNN features to the training set.")
        return rejected_html(*ood), None, None, details

    start = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    latency_ms = (time.perf_counter() - start) * 1000
    idx = int(probs.argmax())
    pred = class_names[idx]

    heatmap = None
    if show_cam and cam is not None:
        from classifier.gradcam import overlay_heatmap
        cam_map, _ = cam(tensor, idx)
        # Upsample the low-resolution CAM to a display size so the overlay stays sharp.
        display = np.array(image.resize((CAM_DISPLAY_SIZE, CAM_DISPLAY_SIZE)))
        cam_big = np.array(Image.fromarray((cam_map * 255).astype(np.uint8)).resize(
            (CAM_DISPLAY_SIZE, CAM_DISPLAY_SIZE), Image.BILINEAR)) / 255.0
        heatmap = Image.fromarray(overlay_heatmap(display, cam_big))

    note = ""
    if show_cam and cam is None:
        note = "\n\n*Grad-CAM needs gradients, so it is unavailable for INT8 TorchScript models.*"
    weights = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    details = (
        f"**Inference time (CPU):** {latency_ms:.1f} ms · **Input:** {image_size}×{image_size} · "
        + (f"**OOD score:** {ood[0]:.0f} / {ood[1]:.0f} ✓ · " if ood is not None else "")
        + (f"**Parameters:** {params / 1e6:.2f} M" if path.suffix == ".pt"
           else f"**Model file:** {path.stat().st_size / 1e6:.1f} MB (INT8)")
        + f"  \n**Weights:** `{weights}`{note}"
    )
    return (verdict_html(pred, float(probs[idx])),
            {c: float(p) for c, p in zip(class_names, probs)}, heatmap, details)


CSS = """
.gradio-container {max-width: 1180px !important; margin: auto;}
#title h1 {font-size: 1.9rem; margin-bottom: 0.2rem;}
#title p {color: #475467; margin-top: 0;}
.verdict {border: 2px solid; border-radius: 12px; padding: 16px 20px;}
.verdict.empty {border: 2px dashed #d0d5dd; color: #667085; text-align: center;}
.verdict-label {font-size: 1.8rem; font-weight: 700; letter-spacing: 0.04em;}
.verdict-text {color: #344054; margin-top: 4px;}
.disclaimer {font-size: 0.85rem; color: #667085;}
"""


def build_demo():
    import gradio as gr

    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")
    blocks_kwargs = {"title": "Chest X-Ray Pneumonia Classifier"}
    # Gradio <= 5 takes theme/css on Blocks, Gradio 6 on launch().
    style_on_blocks = "theme" in inspect.signature(gr.Blocks.__init__).parameters
    if style_on_blocks:
        blocks_kwargs.update(theme=theme, css=CSS)

    examples = sorted(str(p) for p in EXAMPLES_DIR.glob("*.jpg"))
    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            "# 🫁 Chest X-Ray Pneumonia Classifier\n"
            "Upload a frontal chest X-ray. The CNN predicts **NORMAL** or **PNEUMONIA** and "
            "Grad-CAM highlights the regions behind the decision. "
            "[Source code](https://github.com/theluu/MD-Image-Classfication)",
            elem_id="title",
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                image = gr.Image(type="pil", label="Chest X-ray", height=380,
                                 sources=["upload", "clipboard"])
                model_label = gr.Dropdown(list(MODELS), value=DEFAULT_MODEL, label="Model")
                model_info = gr.Markdown(MODELS[DEFAULT_MODEL][2])
                show_cam = gr.Checkbox(value=True, label="Show Grad-CAM heat-map")
                ood_check = gr.Checkbox(value=True, label="Reject images that are not chest X-rays "
                                        "(out-of-distribution check)")
                with gr.Row():
                    clear = gr.Button("Clear")
                    run = gr.Button("Analyze", variant="primary")
                if examples:
                    gr.Examples(examples, inputs=image, label="Examples from the test set "
                                "(first two NORMAL, last two PNEUMONIA)")
            with gr.Column(scale=6):
                verdict = gr.HTML(analyze(None, DEFAULT_MODEL)[0])
                probs = gr.Label(label="Class probabilities", num_top_classes=2)
                heatmap = gr.Image(label="Grad-CAM (red = most influential regions)", height=380,
                                   interactive=False)
                details = gr.Markdown()

        gr.Markdown(
            "⚠️ Research and education demo only. This is **not a medical device** and must not "
            "be used for diagnosis. The model was trained on pediatric X-rays from a single "
            "hospital (Kermany et al., 2018; Roboflow Universe, CC BY 4.0).",
            elem_classes="disclaimer",
        )

        outputs = [verdict, probs, heatmap, details]
        inputs = [image, model_label, show_cam, ood_check]
        run.click(analyze, inputs, outputs)
        image.change(analyze, inputs, outputs)
        model_label.change(lambda m: MODELS[m][2], model_label, model_info)
        for control in (model_label, show_cam, ood_check):
            control.change(analyze, inputs, outputs)
        clear.click(lambda: (None, *analyze(None, DEFAULT_MODEL)), None, [image, *outputs])

    launch_kwargs = {} if style_on_blocks else {"theme": theme, "css": CSS}
    return demo, launch_kwargs


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Gradio demo for the chest X-ray classifier")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    args = p.parse_args(argv)
    demo, launch_kwargs = build_demo()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share, **launch_kwargs)


if __name__ == "__main__":
    main()
