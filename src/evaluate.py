"""Step 3: evaluate a trained model on held-out data and analyse its failures.

Outputs in --out (file names start with the subset name, e.g. test_):
    metrics.json              headline metrics, per-class table, bootstrap 95% CI
    classification_report.txt per-class precision / recall / F1
    confusion_matrix.png      counts and row-normalized confusion matrix
    slices.txt                metrics by ultrasound machine, operator, brain sub-plane
    predictions.csv           one row per image: true class, prediction, probabilities
    errors.csv                wrong predictions, most confident first
    worst_errors.png          grid of the most confident wrong predictions
    gradcam_errors.png        Grad-CAM heatmaps on those errors (optional)

Usage:
    python src/evaluate.py --checkpoint checkpoints/effb0/best.pt --subset test
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score

from common import CLASSES, load_checkpoint, preprocess_batch
from dataset import build_cache, encode_labels
from metrics import compute_metrics, softmax

SHORT = ["Abdomen", "Brain", "Femur", "Thorax", "Cervix", "Other"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate the fetal plane classifier")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--subset", choices=["train", "val", "test"], default="test")
    p.add_argument("--split", type=Path, default=None, help="defaults to the split used in training")
    p.add_argument("--images", type=Path, default=None)
    p.add_argument("--cache", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--bootstrap", type=int, default=1000, help="patient-level resamples, 0 to skip")
    p.add_argument("--gradcam", type=int, default=8, help="number of errors to explain, 0 to skip")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def predict_logits(model, cache: np.ndarray, rows: np.ndarray, device, batch_size: int) -> np.ndarray:
    """Run the model in FP32 on cached images, using the shared preprocessing."""
    out = []
    for start in range(0, len(rows), batch_size):
        x = torch.from_numpy(preprocess_batch(cache[rows[start:start + batch_size]])).to(device)
        out.append(model(x).float().cpu().numpy())
    return np.concatenate(out)


def bootstrap_ci(y_true, y_pred, patients, n_boot: int, seed: int) -> dict:
    """95% confidence intervals by resampling patients (not images) with replacement.

    Images of one patient are correlated, so resampling whole patients gives
    honest intervals.
    """
    rng = np.random.default_rng(seed)
    groups = pd.Series(np.arange(len(patients))).groupby(np.asarray(patients)).apply(np.array).tolist()
    f1s, baccs = [], []
    for _ in range(n_boot):
        picked = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[g] for g in picked])
        f1s.append(f1_score(y_true[idx], y_pred[idx], labels=range(len(CLASSES)), average="macro", zero_division=0))
        baccs.append(balanced_accuracy_score(y_true[idx], y_pred[idx]))
    pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"n_resamples": n_boot, "macro_f1_95ci": pct(f1s), "balanced_accuracy_95ci": pct(baccs)}


def slice_report(df: pd.DataFrame) -> str:
    """Accuracy and macro-F1 per machine, per operator, and brain recall per sub-plane."""
    lines = []
    for col in ["US_Machine", "Operator"]:
        if col not in df.columns:
            continue
        lines.append(f"By {col}")
        for value, part in df.groupby(col):
            f1 = f1_score(part["y_true"], part["y_pred"], labels=range(len(CLASSES)), average="macro", zero_division=0)
            lines.append(f"  {str(value):20s} n={len(part):5d}  accuracy={(part['y_true'] == part['y_pred']).mean():.3f}"
                         f"  macro-F1={f1:.3f}")
    if "Brain_plane" in df.columns:
        brain = df[df["y_true"] == CLASSES.index("Fetal brain")]
        lines.append("Fetal brain recall by sub-plane")
        for value, part in brain.groupby("Brain_plane"):
            lines.append(f"  {str(value):20s} n={len(part):5d}  recall={(part['y_pred'] == part['y_true']).mean():.3f}")
    return "\n".join(lines)


def plot_confusion(cm: np.ndarray, path: Path) -> None:
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mat, title, fmt in [(axes[0], cm, "Counts", "d"), (axes[1], norm, "Row-normalized (recall)", ".2f")]:
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(len(SHORT)), SHORT, rotation=45, ha="right")
        ax.set_yticks(range(len(SHORT)), SHORT)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        for i in range(len(SHORT)):
            for j in range(len(SHORT)):
                color = "white" if mat[i, j] > mat.max() * 0.6 else "black"
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center", color=color, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_errors(cache, errors: pd.DataFrame, path: Path, heatmaps=None) -> None:
    n = len(errors)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for k, (_, e) in enumerate(errors.iterrows()):
        ax = axes.flat[k]
        ax.imshow(cache[int(e["row"])], cmap="gray")
        if heatmaps is not None:
            ax.imshow(heatmaps[k], cmap="jet", alpha=0.35, extent=(0, 256, 256, 0))
        ax.set_title(f"true {SHORT[e['y_true']]}\npred {SHORT[e['y_pred']]} ({e['confidence']:.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def gradcam_maps(model, cache, errors: pd.DataFrame, device) -> np.ndarray:
    """Grad-CAM for the predicted class on each error, at 256 x 256."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    # Last convolution layer: the deepest feature map that still has spatial layout.
    target_layer = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)][-1]
    x = torch.from_numpy(preprocess_batch(cache[errors["row"].to_numpy()])).to(device)
    targets = [ClassifierOutputTarget(int(c)) for c in errors["y_pred"]]
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        maps = cam(input_tensor=x, targets=targets)          # N x 224 x 224 in [0, 1]
    return torch.nn.functional.interpolate(torch.from_numpy(maps)[:, None], size=(256, 256), mode="bilinear")[:, 0].numpy()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.checkpoint, device)
    train_args = ckpt["args"]
    split_path = args.split or Path(train_args["split"])
    images = args.images or Path(train_args["images"])
    cache_path = args.cache or Path(train_args["cache"])

    df = pd.read_csv(split_path)
    labels = encode_labels(df)
    cache = build_cache(df, images, cache_path)
    rows = np.flatnonzero(df["split"] == args.subset)
    print(f"Evaluating {args.checkpoint} ({train_args['arch']}, epoch {ckpt['epoch']}) on {len(rows)} {args.subset} images")

    logits = predict_logits(model, cache, rows, device, args.batch_size)
    probs = softmax(logits)
    y_true, y_pred = labels[rows], probs.argmax(axis=1)

    metrics = compute_metrics(y_true, probs)
    metrics["checkpoint"] = str(args.checkpoint)
    metrics["arch"] = train_args["arch"]
    metrics["subset"] = args.subset
    metrics["n_images"] = int(len(rows))
    if args.bootstrap:
        metrics["bootstrap"] = bootstrap_ci(y_true, y_pred, df["Patient_num"].to_numpy()[rows], args.bootstrap, args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.subset}_"
    (args.out / f"{prefix}metrics.json").write_text(json.dumps(metrics, indent=2))
    report = classification_report(y_true, y_pred, labels=range(len(CLASSES)), target_names=CLASSES, digits=3, zero_division=0)
    (args.out / f"{prefix}classification_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    plot_confusion(cm, args.out / f"{prefix}confusion_matrix.png")

    pred_df = df.iloc[rows].copy()
    pred_df["row"] = rows
    pred_df["y_true"], pred_df["y_pred"] = y_true, y_pred
    pred_df["true_class"] = [CLASSES[i] for i in y_true]
    pred_df["pred_class"] = [CLASSES[i] for i in y_pred]
    pred_df["confidence"] = probs.max(axis=1)
    for i, name in enumerate(SHORT):
        pred_df[f"p_{name}"] = probs[:, i]
    pred_df.to_csv(args.out / f"{prefix}predictions.csv", index=False)
    (args.out / f"{prefix}slices.txt").write_text(slice_report(pred_df) + "\n")

    errors = pred_df[pred_df["y_true"] != pred_df["y_pred"]].sort_values("confidence", ascending=False)
    errors.to_csv(args.out / f"{prefix}errors.csv", index=False)

    # Most frequent confusions, e.g. "Other -> Fetal brain: 31"
    off = [(cm[i, j], CLASSES[i], CLASSES[j]) for i in range(len(CLASSES)) for j in range(len(CLASSES)) if i != j]
    top_pairs = sorted(off, reverse=True)[:6]

    worst = errors.head(16)
    if len(worst):
        plot_errors(cache, worst, args.out / f"{prefix}worst_errors.png")
    if args.gradcam and len(worst):
        try:
            explain = worst.head(args.gradcam)
            plot_errors(cache, explain, args.out / f"{prefix}gradcam_errors.png", gradcam_maps(model, cache, explain, device))
        except Exception as exc:   # Grad-CAM is optional; never block the evaluation
            print(f"Grad-CAM skipped: {exc}")

    print(report)
    print(f"Accuracy {metrics['accuracy']:.4f} | balanced accuracy {metrics['balanced_accuracy']:.4f} | "
          f"macro-F1 {metrics['macro_f1']:.4f} | ECE {metrics['ece']:.4f}")
    if "bootstrap" in metrics:
        lo, hi = metrics["bootstrap"]["macro_f1_95ci"]
        print(f"Macro-F1 95% CI over patients: [{lo:.4f}, {hi:.4f}]")
    print("Most frequent confusions (true -> predicted):")
    for count, t, p in top_pairs:
        print(f"  {t} -> {p}: {count}")
    print(f"Errors: {len(errors)} of {len(rows)}. Outputs saved in {args.out}/")


if __name__ == "__main__":
    main()
