"""Build report.pdf (at most 2 pages) from the files in results/.

Every number in the report is read from results/, so the report always
matches the committed metrics.

Usage:
    python report/make_report.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "report" / "figures"
SHORT = ["Abdomen", "Brain", "Femur", "Thorax", "Cervix", "Other"]
CLASSES = ["Fetal abdomen", "Fetal brain", "Fetal femur", "Fetal thorax", "Maternal cervix", "Other"]

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
pdfmetrics.registerFont(TTFont("Body", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("Body-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("Body-Oblique", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Oblique", boldItalic="Body-Bold")

INK = colors.HexColor("#1f2933")
ACCENT = colors.HexColor("#1d4e89")
RULE = colors.HexColor("#c8d1dc")

H1 = ParagraphStyle("h1", fontName="Body-Bold", fontSize=14, leading=17, textColor=INK, spaceAfter=1)
SUB = ParagraphStyle("sub", fontName="Body", fontSize=8.5, leading=11, textColor=colors.HexColor("#52606d"), spaceAfter=4)
H2 = ParagraphStyle("h2", fontName="Body-Bold", fontSize=11, leading=13.5, textColor=ACCENT, spaceBefore=5, spaceAfter=1.5, keepWithNext=1)
BODY = ParagraphStyle("body", fontName="Body", fontSize=10, leading=12.6, textColor=INK, alignment=TA_LEFT, spaceAfter=2)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=9, leading=11.2, spaceAfter=0)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.3, leading=10, spaceAfter=0)
CELL_B = ParagraphStyle("cellb", parent=CELL, fontName="Body-Bold")


def load():
    d = {
        "split": pd.read_csv(RES / "split.csv"),
        "experiments": pd.read_csv(RES / "experiments.csv"),
        "test": json.loads((RES / "test_metrics.json").read_text()),
        "val": json.loads((RES / "val_metrics.json").read_text()),
        "pred": pd.read_csv(RES / "test_predictions.csv"),
        "runtime": pd.read_csv(RES / "runtime_comparison.csv"),
        "export": json.loads((RES / "export_info.json").read_text()),
        "versions": (RES / "versions.txt").read_text(),
        "slices": (RES / "test_slices.txt").read_text(),
    }
    dis = RES / "runtime_disagreements.csv"
    d["disagree"] = pd.read_csv(dis) if dis.exists() and dis.stat().st_size > 5 else pd.DataFrame()
    return d


def confusion_figure(pred: pd.DataFrame, path: Path) -> None:
    cm_ = pd.crosstab(pred["y_true"], pred["y_pred"]).reindex(index=range(6), columns=range(6), fill_value=0).to_numpy()
    norm = cm_ / cm_.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.3, 2.9))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(6), SHORT, rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(6), SHORT, fontsize=7)
    ax.set_xlabel("Predicted", fontsize=7.5)
    ax.set_ylabel("True", fontsize=7.5)
    for i in range(6):
        for j in range(6):
            if cm_[i, j]:
                ax.text(j, i, f"{norm[i, j]:.2f}\n({cm_[i, j]})", ha="center", va="center", fontsize=5.6,
                        color="white" if norm[i, j] > 0.6 else "black")
    ax.set_title("Test confusion matrix (row-normalized, counts)", fontsize=7.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def table(rows, widths, header_rows=1, bold_col0=False, highlight_row=None):
    data = [[Paragraph(str(c), CELL_B if r < header_rows or (bold_col0 and j == 0) else CELL) for j, c in enumerate(row)]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    style = [
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK),
        ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.5, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
    ]
    if highlight_row is not None:
        style.append(("BACKGROUND", (0, highlight_row), (-1, highlight_row), colors.HexColor("#e8eef6")))
    t.setStyle(TableStyle(style))
    return t


def p(text, style=BODY):
    return Paragraph(text, style)


def build(narrative: dict) -> None:
    d = load()
    FIG.mkdir(parents=True, exist_ok=True)
    confusion_figure(d["pred"], FIG / "confusion.png")

    split = d["split"]
    counts = split.groupby("split").agg(images=("Image_name", "size"), patients=("Patient_num", "nunique"))
    test, val = d["test"], d["val"]
    ci = test["bootstrap"]["macro_f1_95ci"]
    ci_b = test["bootstrap"]["balanced_accuracy_95ci"]
    best_run = (RES / "best_run.txt").read_text().strip()

    story = [
        p("Fetal ultrasound standard-plane recognition", H1),
        p(narrative["subtitle"], SUB),
    ]

    # 1. Data and split
    story += [p("1. Data and split", H2), p(narrative["split"].format(
        tr=counts.loc["train", "images"], trp=counts.loc["train", "patients"],
        va=counts.loc["val", "images"], vap=counts.loc["val", "patients"],
        te=counts.loc["test", "images"], tep=counts.loc["test", "patients"]))]

    # 2. Model and training, with the experiment table
    exp = d["experiments"].copy()
    names = narrative["run_names"]
    rows = [["Run (validation set, 241 patients)", "Params", "Best ep.", "Macro-F1", "Bal. acc.", "Abdomen rec.", "Min class rec."]]
    best_idx = None
    for k, r in enumerate(exp.itertuples()):
        rows.append([names.get(r.run, r.run), f"{r.params_millions:.1f}M", r.best_epoch, f"{r.val_macro_f1:.4f}",
                     f"{r.val_balanced_accuracy:.4f}", f"{r.val_recall_abdomen:.3f}", f"{r.val_min_class_recall:.3f}"])
        if r.run == best_run:
            best_idx = k + 1
    story += [p("2. Model and training", H2), p(narrative["model"]),
              table(rows, [6.0 * cm, 1.6 * cm, 1.5 * cm, 1.9 * cm, 1.8 * cm, 2.1 * cm, 2.4 * cm], highlight_row=best_idx),
              Spacer(1, 3), p(narrative["experiments"])]

    # 3. Test results: per-class table next to the confusion matrix
    pc = test["per_class"]
    rows = [["Class", "Prec.", "Recall", "F1", "n"]]
    for c, s in zip(CLASSES, SHORT):
        rows.append([s, f"{pc[c]['precision']:.3f}", f"{pc[c]['recall']:.3f}", f"{pc[c]['f1']:.3f}", pc[c]["support"]])
    left = [table(rows, [1.8 * cm, 1.2 * cm, 1.2 * cm, 1.2 * cm, 1.0 * cm], bold_col0=True), Spacer(1, 4),
            p(narrative["test_numbers"].format(
                f1=test["macro_f1"], f1lo=ci[0], f1hi=ci[1], bacc=test["balanced_accuracy"], blo=ci_b[0], bhi=ci_b[1],
                acc=test["accuracy"], auc=test.get("macro_auc_ovr", float("nan")), ece=test["ece"], n=test["n_images"],
                vf1=val["macro_f1"]), SMALL)]
    right = [Image(str(FIG / "confusion.png"), width=8.4 * cm, height=7.4 * cm)]
    side = Table([[left, right]], colWidths=[9.0 * cm, 8.6 * cm])
    side.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    story += [p("3. Evaluation on unseen patients", H2), p(narrative["eval_intro"]), side]

    # 4. Failure analysis
    story += [p("4. Failure analysis", H2)] + [p(t) for t in narrative["failures"]]

    # 5. Export
    rt = d["runtime"]
    rows = [["Runtime", "Prec.", "Top-1 agree", "Flips", "Max |&#916;p|", "Mean |&#916;p|", "Macro-F1", "Latency b=1"]]
    for r in rt.itertuples():
        rows.append([r.runtime, r.precision, f"{r._3:.2f}%", r.n_disagreements, f"{r.max_abs_diff_probs:.1e}",
                     f"{r.mean_abs_diff_probs:.1e}", f"{r.macro_f1:.4f}", f"{r.latency_ms_batch1:.2f} ms"])
    story += [p("5. Export: PyTorch vs ONNX Runtime vs TensorRT", H2), p(narrative["export"].format(n=len(d["pred"]))),
              table(rows, [3.9 * cm, 1.3 * cm, 2.1 * cm, 1.2 * cm, 2.1 * cm, 2.2 * cm, 2.0 * cm, 2.3 * cm]),
              Spacer(1, 3), p(narrative["export_comment"])]

    # 6. Next steps
    story += [p("6. Next steps and live video", H2)] + [p(t) for t in narrative["next"]]
    story += [Spacer(1, 2), p(narrative["credits"], SMALL)]

    doc = SimpleDocTemplate(str(ROOT / "report.pdf"), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                            topMargin=1.3 * cm, bottomMargin=1.2 * cm, title="Fetal ultrasound standard-plane recognition",
                            author="Imane Alouani")
    doc.build(story)
    print("Wrote", ROOT / "report.pdf")


if __name__ == "__main__":
    from narrative import NARRATIVE
    build(NARRATIVE)
