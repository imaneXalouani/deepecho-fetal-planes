"""Step 2: fine-tune an ImageNet-pretrained CNN on the 6 plane classes.

The model is selected on validation macro-F1; the test set is never used here.

Outputs in --out:
    best.pt            weights of the epoch with the best validation macro-F1
    last.pt            latest state (weights, optimizer, scheduler) for --resume
    history.csv        loss and validation metrics per epoch
    curves.png         training and validation curves
    run_summary.json   architecture, best epoch and its validation metrics

Usage:
    python src/train.py --split data/split.csv --images data/Images --out checkpoints/effb0
"""

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from common import CLASSES, build_model, normalize_batch, set_seed
from dataset import PlanesDataset, build_cache, build_train_augment, encode_labels
from metrics import compute_metrics, softmax


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the fetal plane classifier")
    p.add_argument("--split", type=Path, default=Path("data/split.csv"))
    p.add_argument("--images", type=Path, default=Path("data/Images"))
    p.add_argument("--cache", type=Path, default=Path("data/cache_256.npy"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arch", default="efficientnet_b0", help="any timm model name")
    p.add_argument("--no-pretrained", action="store_true", help="train from scratch")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--imbalance", choices=["none", "weights", "sampler"], default="weights")
    p.add_argument("--hflip", action="store_true", help="add random horizontal flips")
    p.add_argument("--patience", type=int, default=6, help="early stopping, in epochs")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="continue from --out/last.pt")
    p.add_argument("--limit", type=int, default=0, help="debug: use only N train and N val images")
    return p.parse_args()


def class_weights(labels: np.ndarray) -> torch.Tensor:
    """Square-root inverse-frequency weights, scaled to average 1.

    Plain inverse frequency gives abdomen about 6x the weight of Other; the
    square root softens that to about 2.4x, which is usually more stable.
    """
    counts = np.bincount(labels, minlength=len(CLASSES)).astype(float)
    w = 1.0 / np.sqrt(np.maximum(counts, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def lr_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup, then cosine decay towards zero (multiplies the base lr)."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Return (logits, labels) for every batch of a loader."""
    model.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        x = normalize_batch(x.to(device, non_blocking=True))
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def plot_history(history: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(history["epoch"], history["train_loss"], label="train loss")
    axes[0].plot(history["epoch"], history["val_loss"], label="val loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["val_macro_f1"], label="val macro-F1")
    axes[1].plot(history["epoch"], history["val_balanced_accuracy"], label="val balanced acc")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True   # pick the fastest conv kernels for a fixed input size
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    # Data
    df = pd.read_csv(args.split)
    labels = encode_labels(df)
    cache = build_cache(df, args.images, args.cache)
    train_idx = np.flatnonzero(df["split"] == "train")
    val_idx = np.flatnonzero(df["split"] == "val")
    if args.limit:
        train_idx, val_idx = train_idx[: args.limit], val_idx[: args.limit]
    print(f"Train images: {len(train_idx)}, val images: {len(val_idx)}")

    train_ds = PlanesDataset(cache, labels, train_idx, augment=build_train_augment(args.hflip))
    val_ds = PlanesDataset(cache, labels, val_idx, augment=None)

    train_labels = labels[train_idx]
    sampler = None
    if args.imbalance == "sampler":
        # Each image is drawn with probability 1 / (size of its class).
        per_class = 1.0 / np.bincount(train_labels, minlength=len(CLASSES))
        sampler = WeightedRandomSampler(per_class[train_labels], num_samples=len(train_idx), replacement=True)

    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda",
                         persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, shuffle=sampler is None, sampler=sampler, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    # Model, loss, optimizer, schedule
    model = build_model(args.arch, pretrained=not args.no_pretrained).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model {args.arch}: {n_params / 1e6:.1f}M parameters, pretrained={not args.no_pretrained}")

    weight = class_weights(train_labels).to(device) if args.imbalance == "weights" else None
    criterion = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(args.warmup_epochs * steps_per_epoch))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_lambda(s, warmup_steps, total_steps))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    start_epoch, best_f1, epochs_without_gain, history = 1, -1.0, 0, []
    if args.resume and (args.out / "last.pt").exists():
        state = torch.load(args.out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_f1 = state["epoch"] + 1, state["best_f1"]
        epochs_without_gain, history = state["epochs_without_gain"], state["history"]
        print(f"Resumed from epoch {state['epoch']}")

    t0 = time.time() - (history[-1]["minutes"] * 60 if history else 0.0)   # keep counting after a resume
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for x, y in train_loader:
            x = normalize_batch(x.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = criterion(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * len(y)
            seen += len(y)

        val_logits, val_labels = predict(model, val_loader, device)
        val_loss = torch.nn.functional.cross_entropy(torch.from_numpy(val_logits), torch.from_numpy(val_labels)).item()
        m = compute_metrics(val_labels, softmax(val_logits))
        row = {
            "epoch": epoch,
            "lr": scheduler.get_last_lr()[0],
            "train_loss": running / max(1, seen),
            "val_loss": val_loss,
            "val_accuracy": m["accuracy"],
            "val_balanced_accuracy": m["balanced_accuracy"],
            "val_macro_f1": m["macro_f1"],
            "minutes": (time.time() - t0) / 60,
        }
        history.append(row)

        improved = m["macro_f1"] > best_f1
        if improved:
            best_f1, epochs_without_gain = m["macro_f1"], 0
            torch.save({"model": model.state_dict(), "args": vars(args) | {"out": str(args.out), "split": str(args.split),
                        "images": str(args.images), "cache": str(args.cache)},
                        "classes": CLASSES, "epoch": epoch, "val_metrics": m}, args.out / "best.pt")
        else:
            epochs_without_gain += 1

        print(f"epoch {epoch:2d} | train loss {row['train_loss']:.4f} | val loss {val_loss:.4f} | "
              f"val acc {m['accuracy']:.4f} | val bal acc {m['balanced_accuracy']:.4f} | "
              f"val macro-F1 {m['macro_f1']:.4f}{' *' if improved else ''} | {row['minutes']:.1f} min", flush=True)

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "best_f1": best_f1, "epochs_without_gain": epochs_without_gain, "history": history},
                   args.out / "last.pt")

        if epochs_without_gain >= args.patience:
            print(f"Early stopping: no validation gain for {args.patience} epochs")
            break

    hist = pd.DataFrame(history)
    hist.to_csv(args.out / "history.csv", index=False)
    plot_history(hist, args.out / "curves.png")

    best = torch.load(args.out / "best.pt", map_location="cpu", weights_only=False)
    summary = {
        "run": args.out.name,
        "arch": args.arch,
        "pretrained": not args.no_pretrained,
        "imbalance": args.imbalance,
        "hflip": args.hflip,
        "params_millions": round(n_params / 1e6, 2),
        "best_epoch": best["epoch"],
        "epochs_run": int(hist["epoch"].max()),
        "train_minutes": round(float(hist["minutes"].max()), 1),
        "val_macro_f1": best["val_metrics"]["macro_f1"],
        "val_balanced_accuracy": best["val_metrics"]["balanced_accuracy"],
        "val_accuracy": best["val_metrics"]["accuracy"],
        "val_recall_per_class": {k: v["recall"] for k, v in best["val_metrics"]["per_class"].items()},
    }
    (args.out / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
