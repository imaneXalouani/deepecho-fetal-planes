"""Plane finder: a scanner-style web demo of the fetal plane classifier.

Runs the exported ONNX model (no PyTorch needed) with exactly the same
preprocessing as training and evaluation (src/common.py).

Single image: upload or pick an image; the console shows the plane, the
clinical action it allows, the six probabilities, and amber outlines where
hiding part of the image lowers the confidence most (occlusion map).

Cine sweep: plays the example images as a short simulated scan (small probe
movements between frames), smooths the probabilities over time and locks a
plane only when it stays confident for several frames, as described in the
report for live video.

Research demo only, not a medical device.

Usage:
    python app/demo.py --model plane_classifier.onnx
    python app/demo.py --model plane_classifier.onnx --examples data/demo_examples --share
"""

import argparse
import html
import inspect
import sys
import time
from pathlib import Path

import gradio as gr
import matplotlib.font_manager as font_manager
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import CACHE_SIZE, CLASSES, letterbox, preprocess_batch  # noqa: E402
from metrics import softmax  # noqa: E402

# Palette taken from scanner screens: slate console, caliper amber, teal "ready".
INK, PANEL, READOUT, DIM = "#0E1A24", "#15263A", "#C9D6DF", "#6B7C8C"
AMBER, TEAL = "#F2A541", "#3CC6B4"

ACTIONS = {
    "Fetal abdomen": "Measure the abdominal circumference",
    "Fetal brain": "Measure head circumference and biparietal diameter",
    "Fetal femur": "Measure the femur length",
    "Fetal thorax": "Check the four-chamber heart view",
    "Maternal cervix": "Measure the cervical length",
    "Other": "Not a standard plane. Keep scanning",
}
VIEW = 448            # scan window size in pixels
BEZEL = 28            # frame around the scan window
FONT = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 13)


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

        Needs only forward passes, so it works with any deployed model (ONNX, TensorRT).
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


# ------------------------------------------------------------------ drawing

def _outline(mask: Image.Image) -> Image.Image:
    """One-pixel-wide edge of a binary mask (dilation minus the mask)."""
    grown = mask.filter(ImageFilter.MaxFilter(3))
    return Image.fromarray(((np.asarray(grown) > 0) & ~(np.asarray(mask) > 0)).astype(np.uint8) * 255)


def scan_view(gray_256: np.ndarray, heat: np.ndarray | None = None, corner: str = "", status: str = "") -> Image.Image:
    """The scan window: image in a console bezel, depth ticks, caliper-amber attention outlines."""
    img = Image.fromarray(gray_256).resize((VIEW, VIEW), Image.BICUBIC).convert("RGB")
    if heat is not None:
        h = Image.fromarray(np.uint8(255 * heat)).resize((VIEW, VIEW), Image.BILINEAR)
        h_arr = np.asarray(h, dtype=np.float32) / 255.0
        amber = np.array([0xF2, 0xA5, 0x41], dtype=np.float32)
        base = np.asarray(img, dtype=np.float32)
        tint = np.where(h_arr[..., None] > 0.35, 0.22 * h_arr[..., None], 0.0)
        img = Image.fromarray(np.uint8((1 - tint) * base + tint * amber))
        draw = ImageDraw.Draw(img)
        for level, alpha in [(0.35, 120), (0.65, 255)]:
            edge = _outline(Image.fromarray(np.uint8(h_arr > level) * 255)).filter(ImageFilter.MaxFilter(3))
            layer = Image.new("RGBA", img.size, (0xF2, 0xA5, 0x41, 0))
            layer.putalpha(Image.fromarray((np.asarray(edge) > 0).astype(np.uint8) * alpha))
            img.paste(layer, (0, 0), layer)

    canvas = Image.new("RGB", (VIEW + 2 * BEZEL, VIEW + 2 * BEZEL), PANEL)
    canvas.paste(img, (BEZEL, BEZEL))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([BEZEL - 1, BEZEL - 1, BEZEL + VIEW, BEZEL + VIEW], outline=DIM)
    # Depth ticks on the right edge, as on a scanner display (no units: the scale is not calibrated).
    x0 = BEZEL + VIEW + 6
    for k, y in enumerate(range(BEZEL, BEZEL + VIEW + 1, VIEW // 16)):
        draw.line([x0, y, x0 + (10 if k % 4 == 0 else 5), y], fill=DIM, width=1)
    if corner:
        draw.text((BEZEL, 7), corner, fill=READOUT, font=FONT)
    if status:
        w = draw.textlength(status, font=FONT)
        draw.text((BEZEL + VIEW - w, 7), status, fill=AMBER, font=FONT)
    return canvas


def lamp(state: str, plane: str, action: str, confidence: float | None) -> str:
    """Status light: ready (teal), other (slate), unsure (amber), idle."""
    conf = "" if confidence is None else f'<div class="lamp-conf">{confidence * 100:.0f}<small>%</small></div>'
    return (f'<div class="lamp lamp-{state}"><div class="lamp-dot"></div>'
            f'<div class="lamp-text"><div class="lamp-plane">{html.escape(plane)}</div>'
            f'<div class="lamp-action">{html.escape(action)}</div></div>{conf}</div>')


def verdict(probs: np.ndarray, threshold: float) -> tuple[str, str, str]:
    best = int(np.argmax(probs))
    name = CLASSES[best]
    if probs[best] < threshold:
        return "unsure", "Not sure", f"Best guess {name.lower()}. Hold the probe steady"
    if name == "Other":
        return "other", "Other view", ACTIONS[name]
    return "ready", name, ACTIONS[name]


def bars(probs: np.ndarray) -> str:
    best = int(np.argmax(probs))
    rows = []
    for i in np.argsort(-probs):
        top = " bar-top" if i == best else ""
        rows.append(f'<div class="bar{top}"><span class="bar-name">{CLASSES[i]}</span>'
                    f'<span class="bar-track"><span class="bar-fill" style="width:{probs[i] * 100:.1f}%"></span></span>'
                    f'<span class="bar-val">{probs[i] * 100:.1f}%</span></div>')
    return '<div class="bars">' + "".join(rows) + "</div>"


def timeline(history: list[dict], threshold: float, total: int) -> str:
    """SVG trace of the smoothed confidence over the sweep, colored by state."""
    w, h, pad = 640, 150, 18
    xs = lambda i: pad + i * (w - 2 * pad) / max(1, total - 1)
    ys = lambda v: h - pad - v * (h - 2 * pad)
    colors = {"ready": TEAL, "other": DIM, "unsure": AMBER}
    parts = [f'<svg viewBox="0 0 {w} {h}" class="trace" role="img" aria-label="Smoothed confidence over the sweep">',
             f'<line x1="{pad}" x2="{w - pad}" y1="{ys(threshold):.1f}" y2="{ys(threshold):.1f}" stroke="{AMBER}" '
             f'stroke-dasharray="4 4" stroke-width="1"/>',
             f'<text x="{w - pad}" y="{ys(threshold) - 5:.1f}" text-anchor="end" fill="{AMBER}" font-size="11">threshold</text>']
    for i, f in enumerate(history):
        parts.append(f'<circle cx="{xs(i):.1f}" cy="{ys(f["raw"]):.1f}" r="1.6" fill="{DIM}"/>')
        if i:
            p = history[i - 1]
            parts.append(f'<line x1="{xs(i - 1):.1f}" y1="{ys(p["smooth"]):.1f}" x2="{xs(i):.1f}" '
                         f'y2="{ys(f["smooth"]):.1f}" stroke="{colors[f["state"]]}" stroke-width="2.2"/>')
    parts.append("</svg>")
    legend = ('<div class="trace-legend"><span class="k k-ready">locked plane</span>'
              '<span class="k k-other">other view</span><span class="k k-unsure">searching</span>'
              '<span class="k k-raw">single-frame confidence</span></div>')
    return "".join(parts) + legend


# ------------------------------------------------------------------ app

CSS = f"""
.gradio-container {{ background: {INK} !important; max-width: 1180px !important; }}
#masthead h1 {{ font-family: 'Barlow Condensed', sans-serif; font-weight: 600; font-size: 2.6rem;
  letter-spacing: 0.01em; color: {READOUT}; margin: 0.2rem 0 0; }}
#masthead p {{ color: {DIM}; margin: 0.2rem 0 0.6rem; font-size: 0.95rem; }}
#masthead p b {{ color: {READOUT}; font-weight: 500; }}
.lamp {{ display: flex; align-items: center; gap: 1rem; padding: 1.1rem 1.2rem; border-radius: 6px;
  background: {PANEL}; border-left: 6px solid {DIM}; }}
.lamp-dot {{ width: 22px; height: 22px; border-radius: 50%; background: {DIM}; flex: none; }}
.lamp-ready {{ border-left-color: {TEAL}; }} .lamp-ready .lamp-dot {{ background: {TEAL}; box-shadow: 0 0 18px {TEAL}; }}
.lamp-unsure {{ border-left-color: {AMBER}; }} .lamp-unsure .lamp-dot {{ background: {AMBER}; box-shadow: 0 0 18px {AMBER}; }}
.lamp-text {{ flex: 1; min-width: 0; }}
.lamp-plane {{ font-family: 'Barlow Condensed', sans-serif; font-size: 2.1rem; font-weight: 600; line-height: 1.05; color: {READOUT}; }}
.lamp-action {{ color: {READOUT}; opacity: 0.8; font-size: 1rem; margin-top: 0.15rem; }}
.lamp-conf {{ font-family: 'Barlow Condensed', sans-serif; font-size: 2.6rem; color: {READOUT};
  font-variant-numeric: tabular-nums; }}
.lamp-conf small {{ font-size: 1.1rem; color: {DIM}; }}
.bars {{ display: grid; gap: 0.45rem; padding: 0.4rem 0.2rem; }}
.bar {{ display: grid; grid-template-columns: 9.5rem 1fr 3.6rem; align-items: center; gap: 0.7rem; color: {DIM}; }}
.bar-track {{ height: 8px; background: {INK}; border-radius: 4px; overflow: hidden; }}
.bar-fill {{ display: block; height: 100%; background: {DIM}; }}
.bar-val {{ text-align: right; font-variant-numeric: tabular-nums; }}
.bar-top {{ color: {READOUT}; }} .bar-top .bar-fill {{ background: {AMBER}; }}
.note {{ color: {DIM}; font-size: 0.88rem; line-height: 1.45; max-width: 62ch; }}
.note b {{ color: {AMBER}; font-weight: 500; }}
.trace {{ width: 100%; height: auto; background: {PANEL}; border-radius: 6px; }}
.trace-legend {{ display: flex; flex-wrap: wrap; gap: 1.1rem; color: {DIM}; font-size: 0.85rem; margin-top: 0.4rem; }}
.k::before {{ content: ''; display: inline-block; width: 14px; height: 3px; margin-right: 0.4rem; vertical-align: middle; }}
.k-ready::before {{ background: {TEAL}; }} .k-other::before {{ background: {DIM}; }}
.k-unsure::before {{ background: {AMBER}; }} .k-raw::before {{ width: 4px; height: 4px; border-radius: 50%; background: {DIM}; }}
#scan img {{ image-rendering: auto; }}
@media (prefers-reduced-motion: reduce) {{ .lamp-dot {{ box-shadow: none !important; }} }}
"""


def make_theme():
    font = [gr.themes.GoogleFont("Barlow"), "system-ui", "sans-serif"]
    t = gr.themes.Base(primary_hue=gr.themes.colors.amber, neutral_hue=gr.themes.colors.slate, font=font)
    values = dict(body_background_fill=INK, body_text_color=READOUT, block_background_fill=PANEL,
                  block_border_color="#22384F", block_label_text_color=DIM, block_title_text_color=READOUT,
                  input_background_fill=INK, border_color_primary="#22384F", button_primary_background_fill=AMBER,
                  button_primary_text_color=INK, button_primary_background_fill_hover="#F7B862",
                  button_secondary_background_fill="#22384F", button_secondary_text_color=READOUT,
                  slider_color=AMBER, color_accent_soft="#22384F", background_fill_primary=PANEL,
                  background_fill_secondary=INK)
    return t.set(**values, **{k + "_dark": v for k, v in values.items()})


def build_ui(model: PlaneClassifier, examples: list[str]) -> gr.Blocks:
    idle_lamp = lamp("idle", "Waiting for an image", "Upload one, or pick an example below", None)

    def analyze(image: Image.Image, threshold: float):
        if image is None:
            return None, idle_lamp, "", ""
        gray = np.asarray(letterbox(image, CACHE_SIZE), dtype=np.uint8)
        t0 = time.perf_counter()
        probs = model.probabilities(gray[None])[0]
        ms = (time.perf_counter() - t0) * 1000
        state, plane, action = verdict(probs, threshold)
        heat = model.occlusion_map(gray, int(np.argmax(probs)))
        view = scan_view(gray, heat, corner=f"ONNX on {model.device}  {ms:.0f} ms", status=f"{probs.max() * 100:.0f}%")
        note = ('<p class="note"><b>Amber outlines</b> mark where the decision depends most: hiding that area '
                'lowers the confidence the most. Thin line: some effect, thick line: strongest effect.</p>')
        return view, lamp(state, plane, action, float(probs.max())), bars(probs), note

    def sweep(threshold: float, frames_per_view: int, smoothing: float):
        if not examples:
            yield None, lamp("idle", "No example images", "Start the demo with --examples", None), ""
            return
        rng = np.random.default_rng(0)
        grays = [np.asarray(letterbox(Image.open(e), CACHE_SIZE), dtype=np.uint8) for e in examples]
        total = len(grays) * frames_per_view
        smooth, history, streak, last_top = None, [], 0, None
        for v, gray in enumerate(grays):
            for _ in range(frames_per_view):
                # Small probe movement between frames: shift and gain change.
                dy, dx = rng.integers(-8, 9, size=2)
                frame = np.roll(gray, (dy, dx), axis=(0, 1)).astype(np.float32) * rng.uniform(0.9, 1.1)
                frame = np.clip(frame, 0, 255).astype(np.uint8)
                p = model.probabilities(frame[None])[0]
                smooth = p if smooth is None else smoothing * smooth + (1 - smoothing) * p
                top = int(np.argmax(smooth))
                confident = smooth[top] >= threshold
                streak = streak + 1 if confident and top == last_top else (1 if confident else 0)
                last_top = top
                if confident and streak >= 4 and CLASSES[top] != "Other":
                    state, plane, action = "ready", CLASSES[top], "Locked. " + ACTIONS[CLASSES[top]]
                elif confident and CLASSES[top] == "Other":
                    state, plane, action = "other", "Other view", ACTIONS["Other"]
                else:
                    state, plane, action = "unsure", "Searching", "Holding until one plane stays confident"
                history.append({"raw": float(p.max()), "smooth": float(smooth[top]), "state": state})
                view = scan_view(frame, None, corner=f"Frame {len(history)} of {total}",
                                 status="Locked" if state == "ready" else "")
                yield view, lamp(state, plane, action, float(smooth[top])), timeline(history, threshold, total)
                time.sleep(0.12)

    with gr.Blocks(title="Plane finder") as demo:
        gr.HTML('<div id="masthead"><h1>Plane finder</h1><p>Recognizes the six fetal ultrasound views in '
                'FETAL_PLANES_DB. <b>ConvNeXt-Tiny exported to ONNX</b>, running on '
                f'<b>{model.device}</b>. Research demo, not a medical device.</p></div>')
        with gr.Tab("Single image"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=11):
                    scan = gr.Image(type="pil", show_label=False, interactive=False, elem_id="scan", height=520)
                with gr.Column(scale=9):
                    status = gr.HTML(idle_lamp)
                    probs_html = gr.HTML()
                    note = gr.HTML()
            with gr.Row():
                upload = gr.Image(type="pil", label="Upload an ultrasound image", height=170, scale=3)
                with gr.Column(scale=4):
                    threshold = gr.Slider(0.3, 0.95, value=0.5, step=0.05, label="Confidence needed to name a plane")
                    run = gr.Button("Read this image", variant="primary")
            if examples:
                gr.Examples(examples=[[e] for e in examples], inputs=[upload], label="Test-set images, including "
                            "the three most confident mistakes (named error_...)", examples_per_page=15)
            outs = [scan, status, probs_html, note]
            run.click(analyze, [upload, threshold], outs)
            upload.change(analyze, [upload, threshold], outs)
            threshold.release(analyze, [upload, threshold], outs)

        with gr.Tab("Cine sweep"):
            gr.HTML('<p class="note">Plays the example images as a short simulated scan, with small probe '
                    'movements between frames. Probabilities are smoothed over time, and a plane locks only after '
                    'four confident frames in a row, so a single noisy frame never triggers a measurement.</p>')
            with gr.Row(equal_height=False):
                with gr.Column(scale=11):
                    cine = gr.Image(show_label=False, interactive=False, height=520)
                with gr.Column(scale=9):
                    cine_lamp = gr.HTML(lamp("idle", "Ready to sweep", "Press start sweep", None))
                    trace = gr.HTML()
                    c_threshold = gr.Slider(0.3, 0.95, value=0.6, step=0.05, label="Confidence needed to lock")
                    frames = gr.Slider(3, 10, value=6, step=1, label="Frames per view")
                    smoothing = gr.Slider(0.0, 0.9, value=0.6, step=0.1, label="Smoothing (0 = none)")
                    start = gr.Button("Start sweep", variant="primary")
            start.click(sweep, [c_threshold, frames, smoothing], [cine, cine_lamp, trace])
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description="Plane finder web demo")
    p.add_argument("--model", type=Path, default=Path("plane_classifier.onnx"))
    p.add_argument("--examples", type=Path, default=None, help="folder of example .png images")
    p.add_argument("--share", action="store_true", help="create a public link")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    model = PlaneClassifier(args.model)
    examples = sorted(str(f) for f in args.examples.glob("*.png")) if args.examples else []
    demo = build_ui(model, examples)
    style = dict(css=CSS, theme=make_theme(),
                 head='<link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600'
                      '&family=Barlow:wght@400;500&display=swap" rel="stylesheet">')
    accepted = inspect.signature(demo.launch).parameters
    demo.launch(share=args.share, server_port=args.port, **{k: v for k, v in style.items() if k in accepted})


if __name__ == "__main__":
    main()
