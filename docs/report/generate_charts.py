#!/usr/bin/env python3
"""
Generate publication-quality vector SVG charts for the Heart Disease Prediction
project report directly from the Java pipeline CSV outputs and raw dataset

Zero external dependencies (Python 3 standard library only).
Usage:
    python3 docs/report/generate_charts.py
Outputs:
    docs/report/figures/fig1_row_order_audit.svg
    docs/report/figures/fig2_feature_target_association.svg
    docs/report/figures/fig3_correlation_heatmap.svg
    docs/report/figures/fig4_cv_auc_mcc_across_seeds.svg
    docs/report/figures/fig5_accuracy_recall_f1_tradeoff.svg
    docs/report/figures/fig6_confusion_matrices.svg
    docs/report/figures/fig7_runtime_comparison.svg
"""

from __future__ import annotations

import csv
import html
import math
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "heart_disease.csv"
JAVA_DIR = ROOT / "results" / "java"
OUT_DIR = Path(__file__).resolve().parent / "figures"

FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"

# Cohesive academic palette
NAVY = "#1e3a8a"
BLUE = "#2563eb"
TEAL = "#0d9488"
AMBER = "#d97706"
RED = "#dc2626"
SLATE = "#475569"
DARK = "#0f172a"
LIGHT_BG = "#f8fafc"
GRID = "#e2e8f0"
BORDER = "#cbd5e1"
PURPLE = "#7c3aed"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def svg_wrap(width: int, height: int, body: list[str]) -> str:
    header = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="{FONT}">\n'
        f'  <rect width="{width}" height="{height}" fill="#ffffff" rx="4"/>\n'
    )
    return header + "\n".join(body) + "\n</svg>\n"


def save_svg(filename: str, content: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / filename
    path.write_text(content, encoding="utf-8")
    print(f"Generated: {path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Figure 1: Row-order audit before vs. after shuffle
# ---------------------------------------------------------------------------
def make_fig1_row_order() -> None:
    raw_rows = read_csv_rows(JAVA_DIR / "seed_42" / "01_row_order_audit.csv")
    shuf_rows = read_csv_rows(JAVA_DIR / "seed_42" / "06_row_order_after_shuffle_train.csv")

    w, h = 860, 320
    body: list[str] = []
    body.append(
        f'  <text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="14" '
        f'font-weight="700" fill="{DARK}">Row-Order Target Audit: Raw Kaggle CSV vs. Shuffled Stratified Train Set (Seed 42)</text>'
    )

    panels = [
        ("A. Raw CSV (10 blocks × 1,000 rows)", raw_rows, 58, 355, RED),
        ("B. Shuffled Train Split (10 blocks × 800 rows)", shuf_rows, 470, 355, TEAL),
    ]

    top, plot_h = 62, 195
    for title, rows, x0, pw, color in panels:
        body.append(
            f'  <text x="{x0 + pw/2:.1f}" y="48" text-anchor="middle" font-size="11.5" '
            f'font-weight="600" fill="{NAVY}">{esc(title)}</text>'
        )
        body.append(f'  <rect x="{x0}" y="{top}" width="{pw}" height="{plot_h}" fill="{LIGHT_BG}" stroke="{BORDER}"/>')

        # Y gridlines (0.0 to 1.0)
        for tick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            y = top + plot_h - tick * plot_h
            stroke = AMBER if abs(tick - 0.2) < 1e-6 else GRID
            dash = ' stroke-dasharray="4,3"' if abs(tick - 0.2) < 1e-6 else ""
            sw = "1.4" if abs(tick - 0.2) < 1e-6 else "0.9"
            body.append(f'  <line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
            body.append(
                f'  <text x="{x0-7}" y="{y+3.5:.1f}" text-anchor="end" font-size="9.5" fill="{SLATE}">{tick:.1f}</text>'
            )

        # Bars
        n = len(rows)
        step = pw / n
        bw = step * 0.68
        for i, r in enumerate(rows):
            rate = float(r["Yes_Rate"])
            bx = x0 + i * step + (step - bw) / 2
            bh = rate * plot_h
            by = top + plot_h - bh
            bar_color = color if rate > 0 else "#94a3b8"
            body.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(bh, 1.5):.1f}" '
                f'fill="{bar_color}" opacity="0.88" rx="2"/>'
            )
            lbl = f"{rate:.2f}" if rate > 0 else "0.00"
            ty = by - 5 if rate < 0.92 else by + 13
            tfill = DARK if rate < 0.92 else "#ffffff"
            body.append(
                f'  <text x="{bx + bw/2:.1f}" y="{ty:.1f}" text-anchor="middle" font-size="8.2" '
                f'font-weight="600" fill="{tfill}">{lbl}</text>'
            )
            body.append(
                f'  <text x="{bx + bw/2:.1f}" y="{top + plot_h + 15}" text-anchor="middle" '
                f'font-size="9" fill="{SLATE}">B{i}</text>'
            )

        # Axis labels
        body.append(
            f'  <text x="{x0 + pw/2:.1f}" y="{top + plot_h + 33}" text-anchor="middle" '
            f'font-size="10" fill="{SLATE}">Consecutive Row Block Index</text>'
        )
        body.append(
            f'  <text x="{x0 - 38}" y="{top + plot_h/2:.1f}" text-anchor="middle" font-size="10" '
            f'fill="{SLATE}" transform="rotate(-90 {x0 - 38} {top + plot_h/2:.1f})">Positive (Yes) Rate</text>'
        )

    # Legend note
    body.append(
        f'  <line x1="250" y1="306" x2="275" y2="306" stroke="{AMBER}" stroke-width="1.6" stroke-dasharray="4,3"/>'
        f'  <text x="281" y="309.5" font-size="9.5" fill="{SLATE}">Expected overall positive class prevalence (0.200 = 20.0% Yes)</text>'
    )

    save_svg("fig1_row_order_audit.svg", svg_wrap(w, h, body))


# ---------------------------------------------------------------------------
# Figure 2: Feature-target association (Cohen's d and Cramér's V)
# ---------------------------------------------------------------------------
def make_fig2_target_association() -> None:
    rows = read_csv_rows(JAVA_DIR / "seed_42" / "04_target_association.csv")
    items = []
    for r in rows:
        val = float(r["Effect_Size"])
        items.append((r["Attribute"], r["Type"], abs(val), val, r["Measure"]))
    items.sort(key=lambda t: t[2], reverse=True)

    w, h = 840, 480
    left, right, top, bottom = 185, 75, 58, 52
    pw = w - left - right
    ph = h - top - bottom
    max_x = 0.12

    body: list[str] = []
    body.append(
        f'  <text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="14" font-weight="700" '
        f'fill="{DARK}">Feature-Target Association Across All 20 Predictors (|Cohen\'s d| &amp; Cramér\'s V)</text>'
    )
    body.append(f'  <rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="{LIGHT_BG}" stroke="{BORDER}"/>')

    # Vertical gridlines
    for tick in [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]:
        x = left + (tick / max_x) * pw
        is_thresh = abs(tick - 0.10) < 1e-6
        stroke = RED if is_thresh else GRID
        dash = ' stroke-dasharray="5,3"' if is_thresh else ""
        sw = "1.5" if is_thresh else "0.9"
        body.append(f'  <line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+ph}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        body.append(
            f'  <text x="{x:.1f}" y="{top+ph+16}" text-anchor="middle" font-size="9.5" fill="{SLATE}">{tick:.2f}</text>'
        )

    tx = left + (0.10 / max_x) * pw
    body.append(
        f'  <text x="{tx - 6:.1f}" y="{top + 16}" text-anchor="end" font-size="9" font-weight="600" '
        f'fill="{RED}">Small-effect threshold (0.10)</text>'
    )

    row_h = ph / len(items)
    bh = row_h * 0.64
    for i, (attr, ftype, abs_v, raw_v, measure) in enumerate(items):
        cy = top + i * row_h + row_h / 2
        by = cy - bh / 2
        bw = (abs_v / max_x) * pw
        color = BLUE if ftype == "numeric" else TEAL
        body.append(
            f'  <text x="{left-8}" y="{cy+3.5:.1f}" text-anchor="end" font-size="9.5" fill="{DARK}">{esc(attr)}</text>'
        )
        body.append(f'  <rect x="{left}" y="{by:.1f}" width="{max(bw, 1.5):.1f}" height="{bh:.1f}" fill="{color}" rx="2" opacity="0.88"/>')
        sign_note = f"{raw_v:+.4f}" if ftype == "numeric" else f"{abs_v:.4f}"
        body.append(
            f'  <text x="{left + bw + 6:.1f}" y="{cy+3.2:.1f}" font-size="8.8" fill="{SLATE}">{sign_note}</text>'
        )

    # Legend
    body.append(
        f'  <rect x="{left}" y="38" width="11" height="11" fill="{BLUE}" rx="2"/>'
        f'  <text x="{left+16}" y="47" font-size="9.8" fill="{DARK}">Numeric: |Cohen\'s d| (signed value shown)</text>'
        f'  <rect x="{left+260}" y="38" width="11" height="11" fill="{TEAL}" rx="2"/>'
        f'  <text x="{left+276}" y="47" font-size="9.8" fill="{DARK}">Nominal: Cramér\'s V</text>'
    )
    body.append(
        f'  <text x="{left + pw/2:.1f}" y="{h - 14}" text-anchor="middle" font-size="10" fill="{SLATE}">'
        f'Effect Size Magnitude (all 20 predictors &lt; 0.05 = negligible univariate separation)</text>'
    )

    save_svg("fig2_feature_target_association.svg", svg_wrap(w, h, body))


# ---------------------------------------------------------------------------
# Figure 3: 9x9 Numeric Pearson Correlation Heatmap (computed directly from raw CSV)
# ---------------------------------------------------------------------------
def make_fig3_correlation_heatmap() -> None:
    num_cols = [
        "Age",
        "Blood Pressure",
        "Cholesterol Level",
        "BMI",
        "Sleep Hours",
        "Triglyceride Level",
        "Fasting Blood Sugar",
        "CRP Level",
        "Homocysteine Level",
    ]
    short_labels = [
        "Age",
        "Blood Press.",
        "Cholesterol",
        "BMI",
        "Sleep Hours",
        "Triglyceride",
        "Fasting Sugar",
        "CRP Level",
        "Homocysteine",
    ]

    data: dict[str, list[float | None]] = {c: [] for c in num_cols}
    with RAW_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            for c in num_cols:
                v = row[c].strip()
                data[c].append(float(v) if v != "" else None)

    n_cols = len(num_cols)
    corr = [[0.0] * n_cols for _ in range(n_cols)]
    for i in range(n_cols):
        for j in range(n_cols):
            if i == j:
                corr[i][j] = 1.0
                continue
            xs, ys = [], []
            for a, b in zip(data[num_cols[i]], data[num_cols[j]]):
                if a is not None and b is not None:
                    xs.append(a)
                    ys.append(b)
            mx, my = mean(xs), mean(ys)
            num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
            den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
            corr[i][j] = num / den if den > 0 else 0.0

    def color_for_r(r: float) -> str:
        # Diverging palette centered at 0 (#f8fafc) -> blue (+1) / red (-1)
        if r >= 0:
            t = min(1.0, r)
            # Amplify visual tint slightly only for exact 1.0 vs near-0
            rv = int(248 + (30 - 248) * t)
            gv = int(250 + (58 - 250) * t)
            bv = int(252 + (138 - 252) * t)
        else:
            t = min(1.0, -r)
            rv = int(248 + (185 - 248) * t)
            gv = int(250 + (28 - 250) * t)
            bv = int(252 + (28 - 252) * t)
        return f"rgb({rv},{gv},{bv})"

    w, h = 680, 490
    left, top, cell = 128, 48, 42
    body: list[str] = []
    body.append(
        f'  <text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="14" font-weight="700" '
        f'fill="{DARK}">Pearson Correlation Matrix of the 9 Numerical Features (All Off-Diagonal |r| ≤ 0.022)</text>'
    )

    for i in range(n_cols):
        body.append(
            f'  <text x="{left-8}" y="{top + i*cell + cell/2 + 3.5:.1f}" text-anchor="end" '
            f'font-size="9.8" fill="{DARK}">{esc(short_labels[i])}</text>'
        )
        lx = left + i * cell + cell / 2
        ly = top + n_cols * cell + 14
        body.append(
            f'  <text x="{lx:.1f}" y="{ly:.1f}" text-anchor="end" font-size="9.5" fill="{DARK}" '
            f'transform="rotate(-35 {lx:.1f} {ly:.1f})">{esc(short_labels[i])}</text>'
        )
        for j in range(n_cols):
            r = corr[i][j]
            x = left + j * cell
            y = top + i * cell
            fill = color_for_r(r)
            txt_fill = "#ffffff" if abs(r) > 0.5 else DARK
            body.append(f'  <rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{fill}" stroke="#ffffff" stroke-width="1.2"/>')
            body.append(
                f'  <text x="{x + cell/2:.1f}" y="{y + cell/2 + 3.5:.1f}" text-anchor="middle" '
                f'font-size="8.6" font-weight="{"700" if i == j else "500"}" fill="{txt_fill}">{r:.3f}</text>'
            )

    # Colorbar on the right
    cb_x = left + n_cols * cell + 34
    cb_y = top + 20
    cb_h = n_cols * cell - 40
    steps = 40
    for k in range(steps):
        val = 1.0 - 2.0 * k / (steps - 1)
        sy = cb_y + k * (cb_h / steps)
        body.append(f'  <rect x="{cb_x}" y="{sy:.1f}" width="16" height="{cb_h/steps + 0.8:.1f}" fill="{color_for_r(val)}"/>')
    body.append(f'  <rect x="{cb_x}" y="{cb_y}" width="16" height="{cb_h}" fill="none" stroke="{BORDER}"/>')
    for lbl, frac in [("+1.0", 0.0), ("0.0", 0.5), ("-1.0", 1.0)]:
        ty = cb_y + frac * cb_h + 3.5
        body.append(f'  <text x="{cb_x + 22}" y="{ty:.1f}" font-size="9.5" fill="{SLATE}">{lbl}</text>')
    body.append(
        f'  <text x="{cb_x + 8}" y="{cb_y - 8}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{SLATE}">Pearson r</text>'
    )

    save_svg("fig3_correlation_heatmap.svg", svg_wrap(w, h, body))


# ---------------------------------------------------------------------------
# Figure 4: 3-Seed CV ROC-AUC and CV MCC across all 20 rows
# ---------------------------------------------------------------------------
def classify_group(name: str) -> tuple[str, str]:
    if "(reference)" in name:
        return ("Reference", SLATE)
    step2_names = {
        "Decision Tree (J48)",
        "Random Forest",
        "Logistic Regression",
        "Naive Bayes",
        "XGBoost",
        "LightGBM",
    }
    if name in step2_names:
        return ("Step 2 Baseline", BLUE)
    if "ClassBalancer" in name or "SpreadSubsample" in name:
        return ("Step 3: Resampling", AMBER)
    if "K-Means" in name or "InfoGain" in name or "PCA" in name:
        return ("Step 3: Cluster/FS/PCA", PURPLE)
    if "Voting" in name:
        return ("Step 3: Ensemble", RED)
    return ("Step 3: Cost-Sens / Tuned", TEAL)


def make_fig4_auc_mcc() -> None:
    rows = read_csv_rows(JAVA_DIR / "summary_across_seeds.csv")

    w, h = 900, 620
    left = 250
    top, bottom = 70, 56
    ph = h - top - bottom
    p1_x, p1_w = left, 290
    p2_x, p2_w = left + p1_w + 48, 285

    body: list[str] = []
    body.append(
        f'  <text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="14" font-weight="700" '
        f'fill="{DARK}">Multi-Seed 10-Fold CV Discrimination: ROC-AUC &amp; MCC (Mean ± SD over Seeds 42, 7, 123)</text>'
    )

    # Legend
    legend_items = [
        ("Trivial Reference", SLATE),
        ("Step 2 Baseline", BLUE),
        ("Step 3: Cost-Sens / Tuned", TEAL),
        ("Step 3: Resampling", AMBER),
        ("Step 3: K-Means/FS/PCA", PURPLE),
        ("Step 3: Voting", RED),
    ]
    lx = 55
    for lbl, col in legend_items:
        body.append(f'  <circle cx="{lx}" cy="44" r="4.5" fill="{col}"/>')
        body.append(f'  <text x="{lx+9}" y="47.5" font-size="9.2" fill="{DARK}">{esc(lbl)}</text>')
        lx += len(lbl) * 5.7 + 26

    # Panel headers
    body.append(f'  <text x="{p1_x + p1_w/2:.1f}" y="63" text-anchor="middle" font-size="11" font-weight="600" fill="{NAVY}">A. 3-Seed CV ROC-AUC (0.50 = Random)</text>')
    body.append(f'  <text x="{p2_x + p2_w/2:.1f}" y="63" text-anchor="middle" font-size="11" font-weight="600" fill="{NAVY}">B. 3-Seed CV MCC (0.00 = Random)</text>')

    body.append(f'  <rect x="{p1_x}" y="{top}" width="{p1_w}" height="{ph}" fill="{LIGHT_BG}" stroke="{BORDER}"/>')
    body.append(f'  <rect x="{p2_x}" y="{top}" width="{p2_w}" height="{ph}" fill="{LIGHT_BG}" stroke="{BORDER}"/>')

    auc_min, auc_max = 0.46, 0.54
    for tick in [0.46, 0.48, 0.50, 0.52, 0.54]:
        x = p1_x + (tick - auc_min) / (auc_max - auc_min) * p1_w
        is_ref = abs(tick - 0.50) < 1e-6
        body.append(
            f'  <line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+ph}" '
            f'stroke="{RED if is_ref else GRID}" stroke-width="{"1.6" if is_ref else "0.9"}"'
            f'{" stroke-dasharray=\"5,3\"" if is_ref else ""}/>'
        )
        body.append(f'  <text x="{x:.1f}" y="{top+ph+16}" text-anchor="middle" font-size="9" fill="{SLATE}">{tick:.2f}</text>')

    mcc_min, mcc_max = -0.04, 0.04
    for tick in [-0.04, -0.02, 0.00, 0.02, 0.04]:
        x = p2_x + (tick - mcc_min) / (mcc_max - mcc_min) * p2_w
        is_ref = abs(tick) < 1e-6
        body.append(
            f'  <line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+ph}" '
            f'stroke="{RED if is_ref else GRID}" stroke-width="{"1.6" if is_ref else "0.9"}"'
            f'{" stroke-dasharray=\"5,3\"" if is_ref else ""}/>'
        )
        body.append(f'  <text x="{x:.1f}" y="{top+ph+16}" text-anchor="middle" font-size="9" fill="{SLATE}">{tick:+.2f}</text>')

    row_h = ph / len(rows)
    for i, r in enumerate(rows):
        name = r["Model"]
        _, col = classify_group(name)
        cy = top + i * row_h + row_h / 2
        if i in (2, 8):
            sy = top + i * row_h
            body.append(f'  <line x1="16" y1="{sy:.1f}" x2="{w-20}" y2="{sy:.1f}" stroke="{BORDER}" stroke-dasharray="2,2"/>')
        body.append(
            f'  <text x="{left-8}" y="{cy+3.2:.1f}" text-anchor="end" font-size="9.2" '
            f'font-weight="{"600" if "(reference)" in name else "400"}" fill="{DARK}">{esc(name)}</text>'
        )

        # AUC point + error bar
        am, asd = float(r["CV_AUC_mean"]), float(r["CV_AUC_std"])
        ax = p1_x + (am - auc_min) / (auc_max - auc_min) * p1_w
        ax_lo = p1_x + (max(auc_min, am - asd) - auc_min) / (auc_max - auc_min) * p1_w
        ax_hi = p1_x + (min(auc_max, am + asd) - auc_min) / (auc_max - auc_min) * p1_w
        if asd > 0:
            body.append(f'  <line x1="{ax_lo:.1f}" y1="{cy:.1f}" x2="{ax_hi:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2"/>')
            body.append(f'  <line x1="{ax_lo:.1f}" y1="{cy-3.5:.1f}" x2="{ax_lo:.1f}" y2="{cy+3.5:.1f}" stroke="{col}" stroke-width="1.4"/>')
            body.append(f'  <line x1="{ax_hi:.1f}" y1="{cy-3.5:.1f}" x2="{ax_hi:.1f}" y2="{cy+3.5:.1f}" stroke="{col}" stroke-width="1.4"/>')
        body.append(f'  <circle cx="{ax:.1f}" cy="{cy:.1f}" r="4.2" fill="{col}" stroke="#ffffff" stroke-width="0.9"/>')
        if am < 0.495:
            body.append(f'  <text x="{ax_lo - 5:.1f}" y="{cy+3:.1f}" text-anchor="end" font-size="8" fill="{SLATE}">{am:.3f}</text>')
        else:
            body.append(f'  <text x="{ax_hi + 5:.1f}" y="{cy+3:.1f}" font-size="8" fill="{SLATE}">{am:.3f}</text>')

        # MCC point + error bar
        mm, msd = float(r["CV_MCC_mean"]), float(r["CV_MCC_std"])
        mx = p2_x + (mm - mcc_min) / (mcc_max - mcc_min) * p2_w
        mx_lo = p2_x + (max(mcc_min, mm - msd) - mcc_min) / (mcc_max - mcc_min) * p2_w
        mx_hi = p2_x + (min(mcc_max, mm + msd) - mcc_min) / (mcc_max - mcc_min) * p2_w
        if msd > 0:
            body.append(f'  <line x1="{mx_lo:.1f}" y1="{cy:.1f}" x2="{mx_hi:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2"/>')
            body.append(f'  <line x1="{mx_lo:.1f}" y1="{cy-3.5:.1f}" x2="{mx_lo:.1f}" y2="{cy+3.5:.1f}" stroke="{col}" stroke-width="1.4"/>')
            body.append(f'  <line x1="{mx_hi:.1f}" y1="{cy-3.5:.1f}" x2="{mx_hi:.1f}" y2="{cy+3.5:.1f}" stroke="{col}" stroke-width="1.4"/>')
        body.append(f'  <circle cx="{mx:.1f}" cy="{cy:.1f}" r="4.2" fill="{col}" stroke="#ffffff" stroke-width="0.9"/>')
        if mm < -0.002:
            body.append(f'  <text x="{mx_lo - 5:.1f}" y="{cy+3:.1f}" text-anchor="end" font-size="8" fill="{SLATE}">{mm:+.3f}</text>')
        else:
            body.append(f'  <text x="{mx_hi + 5:.1f}" y="{cy+3:.1f}" font-size="8" fill="{SLATE}">{mm:+.3f}</text>')

    body.append(
        f'  <text x="{w/2:.1f}" y="{h-14}" text-anchor="middle" font-size="9.8" fill="{SLATE}">'
        f'All 18 trained pipelines remain within random-chance noise (CV AUC 0.488–0.508; CV MCC −0.009 to +0.013)</text>'
    )

    save_svg("fig4_cv_auc_mcc_across_seeds.svg", svg_wrap(w, h, body))


# ---------------------------------------------------------------------------
# Figure 5: Accuracy Paradox & Precision-Recall-F1 Trade-off
# ---------------------------------------------------------------------------
def make_fig5_tradeoff() -> None:
    rows = {r["Model"]: r for r in read_csv_rows(JAVA_DIR / "summary_across_seeds.csv")}
    selected = [
        "ZeroR = always No (reference)",
        "Always Yes (reference)",
        "Random Forest",
        "XGBoost",
        "LightGBM",
        "J48 (Cost-Sens 4:1 + Nested CV Tuned)",
        "Random Forest (Cost-Sens 4:1 + Tuned)",
        "Logistic Regression (Cost-Sens 4:1)",
        "XGBoost (scale_pos_weight=4.0)",
        "LightGBM (is_unbalance=true)",
        "ClassBalancer + Random Forest",
        "K-Means (k=4) + Cost-Sens RF",
        "Voting Ensemble (Cost-Sens RF+LR+NB)",
    ]

    w, h = 880, 490
    left, right, top, bottom = 248, 36, 62, 54
    pw = w - left - right
    ph = h - top - bottom

    body: list[str] = []
    body.append(
        f'  <text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="14" font-weight="700" '
        f'fill="{DARK}">Accuracy Paradox &amp; Positive-Class Recall / F1 Trade-Off (3-Seed CV Mean)</text>'
    )
    # Legend
    body.append(
        f'  <rect x="{left}" y="38" width="12" height="10" fill="{BLUE}" rx="2"/>'
        f'  <text x="{left+17}" y="46.5" font-size="9.8" fill="{DARK}">CV Accuracy</text>'
        f'  <rect x="{left+125}" y="38" width="12" height="10" fill="{TEAL}" rx="2"/>'
        f'  <text x="{left+142}" y="46.5" font-size="9.8" fill="{DARK}">CV Recall (Yes)</text>'
        f'  <rect x="{left+265}" y="38" width="12" height="10" fill="{AMBER}" rx="2"/>'
        f'  <text x="{left+282}" y="46.5" font-size="9.8" fill="{DARK}">CV F1 (Yes)</text>'
        f'  <line x1="{left+385}" y1="43" x2="{left+408}" y2="43" stroke="{RED}" stroke-width="1.6" stroke-dasharray="4,3"/>'
        f'  <text x="{left+414}" y="46.5" font-size="9.5" fill="{RED}">Always Yes F1 (0.333)</text>'
    )

    body.append(f'  <rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="{LIGHT_BG}" stroke="{BORDER}"/>')
    for tick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        x = left + tick * pw
        body.append(f'  <line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+ph}" stroke="{GRID}" stroke-width="0.9"/>')
        body.append(f'  <text x="{x:.1f}" y="{top+ph+16}" text-anchor="middle" font-size="9.2" fill="{SLATE}">{tick:.1f}</text>')

    # Reference vertical line at Always Yes F1 = 1/3
    fx = left + (1.0 / 3.0) * pw
    body.append(f'  <line x1="{fx:.1f}" y1="{top}" x2="{fx:.1f}" y2="{top+ph}" stroke="{RED}" stroke-width="1.5" stroke-dasharray="4,3"/>')

    row_h = ph / len(selected)
    bh = row_h * 0.24
    for i, name in enumerate(selected):
        r = rows[name]
        acc = float(r["CV_Accuracy_mean"])
        rec = float(r["CV_Recall_mean"])
        f1 = float(r["CV_F1_mean"])
        y0 = top + i * row_h + row_h * 0.12
        cy = top + i * row_h + row_h / 2
        if i in (2, 5):
            sy = top + i * row_h
            body.append(f'  <line x1="16" y1="{sy:.1f}" x2="{w-20}" y2="{sy:.1f}" stroke="{BORDER}" stroke-dasharray="2,2"/>')
        body.append(
            f'  <text x="{left-8}" y="{cy+3.5:.1f}" text-anchor="end" font-size="9.2" '
            f'font-weight="{"600" if "(reference)" in name else "400"}" fill="{DARK}">{esc(name)}</text>'
        )
        for k, (val, col) in enumerate([(acc, BLUE), (rec, TEAL), (f1, AMBER)]):
            by = y0 + k * (bh + 1.2)
            bw = val * pw
            body.append(f'  <rect x="{left}" y="{by:.1f}" width="{max(bw, 1.2):.1f}" height="{bh:.1f}" fill="{col}" rx="1.5" opacity="0.9"/>')
            if val >= 0.05:
                body.append(f'  <text x="{left + bw + 4:.1f}" y="{by + bh - 0.8:.1f}" font-size="7.6" fill="{SLATE}">{val:.3f}</text>')

    body.append(
        f'  <text x="{left + pw/2:.1f}" y="{h-14}" text-anchor="middle" font-size="9.8" fill="{SLATE}">'
        f'Score (0.0 – 1.0). Cost-sensitive &amp; resampling models raise Recall from 0% to 28–50%, yet no model beats Always Yes F1 = 0.333.</text>'
    )

    save_svg("fig5_accuracy_recall_f1_tradeoff.svg", svg_wrap(w, h, body))


# ---------------------------------------------------------------------------
# Figure 6: Holdout Test Confusion Matrices (Seed 42, N = 2,000)
# ---------------------------------------------------------------------------
def make_fig6_confusion_matrices() -> None:
    rows = {r["Model"]: r for r in read_csv_rows(JAVA_DIR / "seed_42" / "09_model_results.csv")}
    chosen = [
        ("ZeroR & Step 2 Baselines (All No)", "ZeroR = always No (reference)"),
        ("Always Yes (Trivial Reference)", "Always Yes (reference)"),
        ("Random Forest (Cost-Sens 4:1 + Tuned)", "Random Forest (Cost-Sens 4:1 + Tuned)"),
        ("XGBoost (scale_pos_weight=4.0)", "XGBoost (scale_pos_weight=4.0)"),
        ("LightGBM (is_unbalance=true)", "LightGBM (is_unbalance=true)"),
        ("K-Means (k=4) + Cost-Sens RF", "K-Means (k=4) + Cost-Sens RF"),
    ]

    w, h = 880, 455
    body: list[str] = []
    body.append(
        f'  <text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="14" font-weight="700" '
        f'fill="{DARK}">Holdout Test Confusion Matrices (Seed 42, N = 2,000: 1,600 No / 400 Yes)</text>'
    )

    cols_grid, rows_grid = 3, 2
    card_w, card_h = 266, 188
    gap_x, gap_y = 20, 22
    start_x, start_y = 22, 44

    for idx, (title, model_key) in enumerate(chosen):
        r = rows[model_key]
        tn, fp, fn, tp = int(r["Test_TN"]), int(r["Test_FP"]), int(r["Test_FN"]), int(r["Test_TP"])
        acc, rec, f1, auc = float(r["Test_Accuracy"]), float(r["Test_Recall"]), float(r["Test_F1"]), float(r["Test_AUC"])

        gx = start_x + (idx % cols_grid) * (card_w + gap_x)
        gy = start_y + (idx // cols_grid) * (card_h + gap_y)

        body.append(f'  <rect x="{gx}" y="{gy}" width="{card_w}" height="{card_h}" fill="{LIGHT_BG}" stroke="{BORDER}" rx="6"/>')
        body.append(
            f'  <text x="{gx + card_w/2:.1f}" y="{gy + 19}" text-anchor="middle" font-size="10.2" '
            f'font-weight="700" fill="{NAVY}">{esc(title)}</text>'
        )

        # 2x2 matrix inside card
        mx, my = gx + 66, gy + 44
        cw, ch = 88, 48
        body.append(f'  <text x="{mx + cw/2:.1f}" y="{my - 6}" text-anchor="middle" font-size="8.8" font-weight="600" fill="{SLATE}">Pred: No</text>')
        body.append(f'  <text x="{mx + 1.5*cw:.1f}" y="{my - 6}" text-anchor="middle" font-size="8.8" font-weight="600" fill="{SLATE}">Pred: Yes</text>')
        body.append(f'  <text x="{mx - 8}" y="{my + ch/2 + 3:.1f}" text-anchor="end" font-size="8.8" font-weight="600" fill="{SLATE}">Act: No</text>')
        body.append(f'  <text x="{mx - 8}" y="{my + 1.5*ch + 3:.1f}" text-anchor="end" font-size="8.8" font-weight="600" fill="{SLATE}">Act: Yes</text>')

        cells = [
            (0, 0, tn, "TN", True),
            (1, 0, fp, "FP", False),
            (0, 1, fn, "FN", False),
            (1, 1, tp, "TP", True),
        ]
        for ci, ri, val, tag, is_good in cells:
            cx = mx + ci * cw
            cy = my + ri * ch
            frac = val / (1600.0 if ri == 0 else 400.0)
            if is_good:
                rv = int(241 + (13 - 241) * frac * 0.75)
                gv = int(245 + (148 - 245) * frac * 0.75)
                bv = int(249 + (136 - 249) * frac * 0.75)
            else:
                rv = int(241 + (220 - 241) * frac * 0.72)
                gv = int(245 + (38 - 245) * frac * 0.72)
                bv = int(249 + (38 - 249) * frac * 0.72)
            tcol = "#ffffff" if frac > 0.55 else DARK
            body.append(f'  <rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" fill="rgb({rv},{gv},{bv})" stroke="#ffffff" stroke-width="1.5" rx="3"/>')
            body.append(f'  <text x="{cx + cw/2:.1f}" y="{cy + 21}" text-anchor="middle" font-size="12.5" font-weight="700" fill="{tcol}">{val}</text>')
            body.append(f'  <text x="{cx + cw/2:.1f}" y="{cy + 36}" text-anchor="middle" font-size="8.4" fill="{tcol}" opacity="0.92">{tag} ({100*frac:.1f}%)</text>')

        body.append(
            f'  <text x="{gx + card_w/2:.1f}" y="{gy + card_h - 14}" text-anchor="middle" font-size="8.7" fill="{SLATE}">'
            f'Acc {acc:.3f} | Rec {rec:.3f} | F1 {f1:.3f} | AUC {auc:.3f}</text>'
        )

    save_svg("fig6_confusion_matrices.svg", svg_wrap(w, h, body))


# ---------------------------------------------------------------------------
# Figure 7: Runtime Comparison (Train & Predict ms per CV fold, averaged over 3 seeds)
# ---------------------------------------------------------------------------
def make_fig7_runtime() -> None:
    seeds = [42, 7, 123]
    train_map: dict[str, list[float]] = {}
    pred_map: dict[str, list[float]] = {}
    order: list[str] = []

    for s in seeds:
        for r in read_csv_rows(JAVA_DIR / f"seed_{s}" / "09_model_results.csv"):
            name = r["Model"]
            if "(reference)" in name:
                continue
            if name not in train_map:
                order.append(name)
                train_map[name] = []
                pred_map[name] = []
            train_map[name].append(float(r["CV_Train_ms_per_fold"]))
            pred_map[name].append(float(r["CV_Predict_ms_per_fold"]))

    stats = [(n, mean(train_map[n]), mean(pred_map[n])) for n in order]

    w, h = 900, 560
    left = 248
    top, bottom = 64, 50
    ph = h - top - bottom
    p1_x, p1_w = left, 320
    p2_x, p2_w = left + p1_w + 52, 255

    body: list[str] = []
    body.append(
        f'  <text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="14" font-weight="700" '
        f'fill="{DARK}">Computational Runtime per 10-Fold CV Split (Mean Across 3 Seeds, Log Scale)</text>'
    )
    body.append(f'  <text x="{p1_x + p1_w/2:.1f}" y="52" text-anchor="middle" font-size="11" font-weight="600" fill="{NAVY}">A. Training Time per Fold (ms, log10)</text>')
    body.append(f'  <text x="{p2_x + p2_w/2:.1f}" y="52" text-anchor="middle" font-size="11" font-weight="600" fill="{NAVY}">B. Prediction Time per Fold (ms, log10)</text>')

    body.append(f'  <rect x="{p1_x}" y="{top}" width="{p1_w}" height="{ph}" fill="{LIGHT_BG}" stroke="{BORDER}"/>')
    body.append(f'  <rect x="{p2_x}" y="{top}" width="{p2_w}" height="{ph}" fill="{LIGHT_BG}" stroke="{BORDER}"/>')

    # Panel A log axis: 1 to 2000 ms
    t_lo, t_hi = math.log10(1.0), math.log10(2500.0)
    for tv in [1, 10, 100, 1000]:
        x = p1_x + (math.log10(tv) - t_lo) / (t_hi - t_lo) * p1_w
        body.append(f'  <line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+ph}" stroke="{GRID}" stroke-width="0.9"/>')
        body.append(f'  <text x="{x:.1f}" y="{top+ph+16}" text-anchor="middle" font-size="9" fill="{SLATE}">{tv}</text>')

    # Panel B log axis: 0.1 to 100 ms
    p_lo, p_hi = math.log10(0.1), math.log10(100.0)
    for pv in [0.1, 1, 10, 100]:
        x = p2_x + (math.log10(pv) - p_lo) / (p_hi - p_lo) * p2_w
        body.append(f'  <line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+ph}" stroke="{GRID}" stroke-width="0.9"/>')
        body.append(f'  <text x="{x:.1f}" y="{top+ph+16}" text-anchor="middle" font-size="9" fill="{SLATE}">{pv}</text>')

    row_h = ph / len(stats)
    bh = row_h * 0.62
    for i, (name, tm, pm) in enumerate(stats):
        cy = top + i * row_h + row_h / 2
        by = cy - bh / 2
        if i == 6:
            sy = top + i * row_h
            body.append(f'  <line x1="16" y1="{sy:.1f}" x2="{w-20}" y2="{sy:.1f}" stroke="{BORDER}" stroke-dasharray="2,2"/>')
        body.append(f'  <text x="{left-8}" y="{cy+3.2:.1f}" text-anchor="end" font-size="9.1" fill="{DARK}">{esc(name)}</text>')

        tw = max(2.0, (math.log10(max(1.0, tm)) - t_lo) / (t_hi - t_lo) * p1_w)
        tcol = AMBER if "Nested CV" in name else (BLUE if i < 6 else TEAL)
        body.append(f'  <rect x="{p1_x}" y="{by:.1f}" width="{tw:.1f}" height="{bh:.1f}" fill="{tcol}" rx="2" opacity="0.88"/>')
        body.append(f'  <text x="{p1_x + tw + 5:.1f}" y="{cy+3:.1f}" font-size="8.2" fill="{SLATE}">{tm:.1f} ms</text>')

        pw_bar = max(2.0, (math.log10(max(0.1, pm)) - p_lo) / (p_hi - p_lo) * p2_w)
        pcol = PURPLE if ("XGBoost" in name or "LightGBM" in name) else (BLUE if i < 6 else TEAL)
        body.append(f'  <rect x="{p2_x}" y="{by:.1f}" width="{pw_bar:.1f}" height="{bh:.1f}" fill="{pcol}" rx="2" opacity="0.88"/>')
        body.append(f'  <text x="{p2_x + pw_bar + 5:.1f}" y="{cy+3:.1f}" font-size="8.2" fill="{SLATE}">{pm:.2f} ms</text>')

    body.append(
        f'  <text x="{w/2:.1f}" y="{h-14}" text-anchor="middle" font-size="9.5" fill="{SLATE}">'
        f'Purple bars in Panel B highlight batch-optimized native GBDT scoring (XGBoost ~0.8 ms/fold, LightGBM ~1.2 ms/fold).</text>'
    )

    save_svg("fig7_runtime_comparison.svg", svg_wrap(w, h, body))


def main() -> None:
    make_fig1_row_order()
    make_fig2_target_association()
    make_fig3_correlation_heatmap()
    make_fig4_auc_mcc()
    make_fig5_tradeoff()
    make_fig6_confusion_matrices()
    make_fig7_runtime()
    print(f"\nAll 7 vector SVG figures generated successfully in {OUT_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
