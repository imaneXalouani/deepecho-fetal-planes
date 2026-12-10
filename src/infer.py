"""Run the exported ONNX model on new ultrasound images.

A prediction below --threshold is reported as "Uncertain (treat as Other)":
in a clinical pipeline it is safer to take no measurement than to measure
on the wrong plane.

Usage:
    python src/infer.py path/to/image.png [more images or folders ...]
    python src/infer.py data/Images --threshold 0.6 --csv results/inference.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import CLASSES, preprocess_file
from metrics import softmax


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Classify ultrasound images with the ONNX model")
    p.add_argument("inputs", nargs="+", type=Path, help="image files or folders of .png images")
    p.add_argument("--model", type=Path, default=Path("plane_classifier.onnx"))
    p.add_argument("--threshold", type=float, default=0.5, help="minimum confidence to report a plane")
    p.add_argument("--csv", type=Path, default=None, help="optional output CSV")
    return p.parse_args()


def collect_images(inputs: list[Path]) -> list[Path]:
    files = []
    for item in inputs:
        files.extend(sorted(item.glob("*.png")) if item.is_dir() else [item])
    return files


def main() -> None:
    args = parse_args()
    import onnxruntime as ort

    providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in ort.get_available_providers()]
    session = ort.InferenceSession(str(args.model), providers=providers)

    rows = []
    for path in collect_images(args.inputs):
        logits = session.run(["logits"], {"image": preprocess_file(path)})[0]
        probs = softmax(logits)[0]
        best = int(np.argmax(probs))
        label = CLASSES[best] if probs[best] >= args.threshold else "Uncertain (treat as Other)"
        rows.append({"image": str(path), "prediction": label, "class": CLASSES[best], "confidence": round(float(probs[best]), 4)})
        print(f"{path.name:45s} {label:28s} {probs[best]:.3f}")

    if args.csv and rows:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.csv, index=False)
        print(f"Saved {args.csv}")


if __name__ == "__main__":
    main()
