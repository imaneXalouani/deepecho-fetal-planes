"""Web demo: upload an ultrasound image and see the predicted standard plane.

Runs the exported ONNX model (no PyTorch needed) with exactly the same
preprocessing as training and evaluation (src/common.py). Shows:
    - the 6 class probabilities
    - a verdict, or "Uncertain" when confidence is below the threshold
    - an occlusion map: where hiding part of the image lowers the confidence most

Research demo only, not a medical device.

Usage:
    python app/demo.py --model plane_classifier.onnx
    python app/demo.py --model plane_classifier.onnx --examples data/demo_examples --share
"""

import argparse
import sys
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import CACHE_SIZE, CLASSES, letterbox, preprocess_batch  # noqa: E402
from metrics import softmax  # noqa: E402


class PlaneClassifier:
    """ONNX model + shared preprocessing + occlusion map."""

    def __init__(self, model_path: Path):
        wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        providers = [p for p in wanted if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.device = self.session.get_providers()[0].replace("ExecutionProvider", "")

    def probabilities(self, gray_256: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """N x 256 x 256 uint8 letterboxed images -> N x 6 probabilities."""
        out = []
        for i in range(0, len(gray_256), batch_size):
            x = preprocess_batch(gray_256[i:i + batch_size])
            out.append(softmax(self.session.run(["logits"], {"image": x})[0]))
        return np.concatenate(out)

    def occlusion_map(self, gray_256: np.ndarray, class_idx: int, patch: int = 48, stride: int = 24) -> np.ndarray:
        """Confidence drop when each patch is blacked out, averaged per pixel, scaled to [0, 1].

        A large drop means the model relied on that region. It only needs
        forward passes, so it works with any deployed model (ONNX, TensorRT).
        """
        base = self.probabilities(gray_256[None])[0, class_idx]
        starts = range(0, CACHE_SIZE - patch + 1, stride)
        boxes = [(y, x) for y in starts for x in starts]
        batch = np.repeat(gray_256[None], len(boxes), axis=0)
        for k, (y, x) in enumerate(boxes):
            batch[k, y:y + patch, x:x + patch] = 0
        drops = np.clip(base - self.probabilities(batch)[:, class_idx], 0, None)

        heat = np.zeros((CACHE_SIZE, CACHE_SIZE), dtype=np.float32)
        count = np.zeros_like(heat)
        for drop, (y, x) in zip(drops, boxes):
            heat[y:y + patch, x:x + patch] += drop
            count[y:y + patch, x:x + patch] += 1
        heat /= np.maximum(count, 1)
        return heat / heat.max() if heat.max() > 0 else heat


def overlay(gray_256: np.ndarray, heat: np.ndarray) -> Image.Image:
    """Heat map in color over the grayscale image."""
    rgb = np.repeat(gray_256[..., None], 3, axis=2).astype(np.float32) / 255.0
    colored = matplotlib.colormaps["jet"](heat)[..., :3]
    alpha = 0.45 * heat[..., None]
    return Image.fromarray(np.uint8(255 * ((1 - alpha) * rgb + alpha * colored)))


def build_ui(model: PlaneClassifier, examples: list[str]) -> gr.Blocks:
    def analyze(image: Image.Image, threshold: float):
        if image is None:
            return None, "Upload an image first.", None
        gray = np.asarray(letterbox(image, CACHE_SIZE), dtype=np.uint8)
        probs = model.probabilities(gray[None])[0]
        best = int(np.argmax(probs))
        scores = {name: float(p) for name, p in zip(CLASSES, probs)}
        if probs[best] >= threshold:
            verdict = f"### {CLASSES[best]}\nConfidence {probs[best]:.1%}"
            if CLASSES[best] == "Other":
                verdict += "\n\nNot a standard plane: no measurement."
        else:
            verdict = (f"### Uncertain (treat as Other)\nBest guess {CLASSES[best]} at {probs[best]:.1%}, "
                       f"below the {threshold:.0%} threshold: no measurement.")
        heat = model.occlusion_map(gray, best)
        return scores, verdict, overlay(gray, heat)

    with gr.Blocks(title="Fetal ultrasound plane classifier") as demo:
        gr.Markdown(
            "# Fetal ultrasound standard-plane classifier\n"
            "ConvNeXt-Tiny exported to ONNX, trained on FETAL_PLANES_DB (6 classes). "
            f"Running on: **{model.device}**. Research demo, not a medical device."
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Ultrasound image", height=320)
                threshold = gr.Slider(0.3, 0.95, value=0.5, step=0.05, label="Confidence threshold")
                button = gr.Button("Classify", variant="primary")
            with gr.Column():
                verdict = gr.Markdown()
                scores = gr.Label(num_top_classes=6, label="Class probabilities")
                heat = gr.Image(label="Occlusion map: regions the decision depends on", height=320)
        if examples:
            gr.Examples(examples=[[e] for e in examples], inputs=[image], label="Test-set examples")
        button.click(analyze, inputs=[image, threshold], outputs=[scores, verdict, heat])
        image.upload(analyze, inputs=[image, threshold], outputs=[scores, verdict, heat])
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description="Web demo of the plane classifier")
    p.add_argument("--model", type=Path, default=Path("plane_classifier.onnx"))
    p.add_argument("--examples", type=Path, default=None, help="folder of example .png images")
    p.add_argument("--share", action="store_true", help="create a public link (72 h)")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    model = PlaneClassifier(args.model)
    examples = sorted(str(f) for f in args.examples.glob("*.png")) if args.examples else []
    build_ui(model, examples).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
