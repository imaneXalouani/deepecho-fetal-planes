"""Collect every training run into one table, ranked by validation macro-F1.

The best run is chosen on validation data only; the test set plays no part.

Usage:
    python src/summarize_runs.py --runs checkpoints --out results
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, default=Path("checkpoints"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    rows = []
    for f in sorted(args.runs.glob("*/run_summary.json")):
        s = json.loads(f.read_text())
        recalls = s.pop("val_recall_per_class")
        s["val_recall_abdomen"] = recalls["Fetal abdomen"]
        s["val_recall_other"] = recalls["Other"]
        s["val_min_class_recall"] = min(recalls.values())
        rows.append(s)
    if not rows:
        raise SystemExit(f"No run_summary.json found under {args.runs}")

    df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "experiments.csv", index=False)
    cols = ["run", "arch", "pretrained", "imbalance", "hflip", "params_millions", "best_epoch", "train_minutes",
            "val_macro_f1", "val_balanced_accuracy", "val_accuracy", "val_recall_abdomen", "val_min_class_recall"]
    (args.out / "experiments.md").write_text(
        "Validation results per run (test set not used for selection)\n\n"
        + df[cols].to_markdown(index=False, floatfmt=".4f") + "\n")
    print(df[cols].to_string(index=False))
    best = df.iloc[0]["run"]
    print(f"\nBEST_RUN={best}")
    (args.out / "best_run.txt").write_text(f"{best}\n")


if __name__ == "__main__":
    main()
