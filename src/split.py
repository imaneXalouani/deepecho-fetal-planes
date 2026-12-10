"""Step 1: patient-grouped train / validation / test split of FETAL_PLANES_DB.

The CSV provided with the test (FETAL_PLANES_DB_data_no_train.csv) has the
official train/test column removed, so the split is built here, always by
patient and stratified by class, with StratifiedGroupKFold:

Test set       = 1/5 of all patients (about 20% of images).
Validation set = 1/6 of the remaining patients (about 13% of images).
Train set      = the rest (about 67% of images).

If a CSV still has the official "Train" column, --official-test uses it for
the test set instead.

Outputs:
    data/split.csv             one row per image with a "split" column
    results/split_summary.txt  class counts, patients and machines per split

Usage:
    python src/split.py --csv data/FETAL_PLANES_DB_data.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REQUIRED_COLUMNS = ["Image_name", "Patient_num", "Plane"]
SPLIT_ORDER = ["train", "val", "test"]


def load_metadata(csv_path: Path) -> pd.DataFrame:
    """Read the dataset CSV and check that the expected columns exist."""
    # sep=None lets pandas detect the separator (the file may use ";" not ",").
    df = pd.read_csv(csv_path, sep=None, engine="python")
    df.columns = df.columns.str.strip()

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns {missing}. Columns found: {list(df.columns)}"
        )

    df["Plane"] = df["Plane"].astype(str).str.strip()
    if "Train" in df.columns:
        df["Train"] = pd.to_numeric(df["Train"], errors="raise").astype(int)
    return df


def grouped_holdout(df: pd.DataFrame, n_folds: int, seed: int) -> np.ndarray:
    """Boolean mask of about 1/n_folds of the patients, stratified by class.

    StratifiedGroupKFold keeps every patient in a single fold (grouped) while
    keeping class shares similar across folds (stratified). Only the first
    fold is used as the held-out part.
    """
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    _, held_idx = next(splitter.split(df, y=df["Plane"], groups=df["Patient_num"]))
    mask = np.zeros(len(df), dtype=bool)
    mask[held_idx] = True
    return mask


def make_split(df: pd.DataFrame, test_folds: int, val_folds: int, seed: int,
               official_test: bool) -> pd.DataFrame:
    """Add a "split" column with values train / val / test."""
    df = df.copy().reset_index(drop=True)
    if official_test:
        if "Train" not in df.columns:
            raise ValueError("--official-test needs a 'Train' column in the CSV")
        is_test = (df["Train"] == 0).to_numpy()
    else:
        is_test = grouped_holdout(df, test_folds, seed)

    df["split"] = np.where(is_test, "test", "train")
    trainval = df[~is_test]
    # A different seed for the second split keeps the two draws independent.
    is_val = grouped_holdout(trainval.reset_index(drop=True), val_folds, seed + 1)
    df.loc[trainval.index[is_val], "split"] = "val"
    return df


def check_no_patient_leak(df: pd.DataFrame) -> None:
    """Stop if any patient has images in more than one split."""
    splits_per_patient = df.groupby("Patient_num")["split"].nunique()
    leaked = splits_per_patient[splits_per_patient > 1]
    if not leaked.empty:
        raise AssertionError(
            f"{len(leaked)} patients appear in more than one split, "
            f"for example {list(leaked.index[:5])}"
        )


def check_images_exist(df: pd.DataFrame, image_dir: Path) -> None:
    """Report how many listed images are missing from the image folder."""
    names = df["Image_name"].astype(str)
    names = names.where(names.str.lower().str.endswith(".png"), names + ".png")
    missing = [name for name in names if not (image_dir / name).exists()]
    print(f"Images found: {len(names) - len(missing)} / {len(names)}")
    if missing:
        print(f"First missing files: {missing[:5]}")


def summarize(df: pd.DataFrame) -> str:
    """Build a text report of the split for results/ and the report."""
    lines = []

    counts = pd.crosstab(df["Plane"], df["split"])[SPLIT_ORDER]
    shares = (counts / counts.sum() * 100).round(1)
    lines.append("Images per class and split")
    lines.append(counts.to_string())
    lines.append("\nShare of each class within a split (%)")
    lines.append(shares.to_string())

    lines.append("\nImages and patients per split")
    for name in SPLIT_ORDER:
        part = df[df["split"] == name]
        lines.append(
            f"{name:5s}: {len(part):6d} images, "
            f"{part['Patient_num'].nunique():5d} patients"
        )

    per_patient = df.groupby("Patient_num").size()
    lines.append(
        f"\nImages per patient: min {per_patient.min()}, "
        f"median {per_patient.median():.0f}, max {per_patient.max()}"
    )

    if "US_Machine" in df.columns:
        lines.append("\nImages per ultrasound machine and split")
        lines.append(pd.crosstab(df["US_Machine"], df["split"])[SPLIT_ORDER].to_string())

    if "Operator" in df.columns:
        lines.append("\nImages per operator and split")
        lines.append(pd.crosstab(df["Operator"], df["split"])[SPLIT_ORDER].to_string())

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, required=True, help="dataset CSV file")
    parser.add_argument("--images", type=Path, default=None, help="image folder (optional check)")
    parser.add_argument("--out", type=Path, default=Path("data/split.csv"))
    parser.add_argument("--summary", type=Path, default=Path("results/split_summary.txt"))
    parser.add_argument("--test-folds", type=int, default=5, help="1/test_folds of all patients go to test")
    parser.add_argument("--val-folds", type=int, default=6, help="1/val_folds of remaining patients go to val")
    parser.add_argument("--official-test", action="store_true", help="use the CSV's Train column for test")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = load_metadata(args.csv)
    print(f"Loaded {len(df)} images, columns: {list(df.columns)}")
    if "Train" not in df.columns:
        print("No official 'Train' column: building a patient-grouped, stratified test split.")

    df = make_split(df, args.test_folds, args.val_folds, args.seed, args.official_test)
    check_no_patient_leak(df)
    print("Check passed: no patient appears in two splits.")

    if args.images is not None:
        check_images_exist(df, args.images)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    summary = summarize(df)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(summary + "\n")
    print("\n" + summary)
    print(f"\nSaved {args.out} and {args.summary}")


if __name__ == "__main__":
    main()
