"""Step 1: patient-grouped train / validation / test split of FETAL_PLANES_DB.

Test set       = the official test split shipped with the dataset (Train == 0).
Validation set = about 1/6 of the training patients, chosen with
                 StratifiedGroupKFold (grouped by patient, stratified by class).
Train set      = the remaining training patients.

Outputs:
    data/split.csv             one row per image with a "split" column
    results/split_summary.txt  class counts, patients and machines per split

Usage:
    python src/split.py --csv data/FETAL_PLANES_DB_data.csv
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REQUIRED_COLUMNS = ["Image_name", "Patient_num", "Plane", "Train"]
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
    df["Train"] = pd.to_numeric(df["Train"], errors="raise").astype(int)
    return df


def make_split(df: pd.DataFrame, val_folds: int, seed: int) -> pd.DataFrame:
    """Add a "split" column: official test set, plus a grouped validation set."""
    test = df[df["Train"] == 0].copy()
    trainval = df[df["Train"] == 1].copy().reset_index(drop=True)

    splitter = StratifiedGroupKFold(
        n_splits=val_folds, shuffle=True, random_state=seed
    )
    # Only the first of the val_folds folds is needed: it becomes validation.
    _, val_idx = next(
        splitter.split(
            trainval, y=trainval["Plane"], groups=trainval["Patient_num"]
        )
    )

    trainval["split"] = "train"
    trainval.loc[val_idx, "split"] = "val"
    test["split"] = "test"
    return pd.concat([trainval, test], ignore_index=True)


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
    parser.add_argument("--val-folds", type=int, default=6, help="1/val_folds of train patients go to val")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = load_metadata(args.csv)
    print(f"Loaded {len(df)} images, columns: {list(df.columns)}")

    df = make_split(df, args.val_folds, args.seed)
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
