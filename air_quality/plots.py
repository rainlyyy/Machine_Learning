"""Biểu đồ cho notebook và báo cáo. Các giờ vắng dữ liệu được để trống."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from .data import THRESHOLD
from .experiment import FOREST, TEST_START

INK = "#17324A"
TEAL = "#00786F"
AMBER = "#C15B23"
MUTED = "#486175"
PALE = "#DDEBEF"


def save(fig, path):
    fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)


def describe_data(raw, y, path):
    fig, ax = plt.subplots(figsize=(10, 3.45), layout="constrained")
    shares = (y > THRESHOLD).resample("MS").mean() * 100
    pos = np.arange(len(shares))
    colors = np.where(shares.index < TEST_START, TEAL, AMBER)
    bars = ax.bar(pos, shares, width=0.72, color=colors)
    ax.bar_label(bars, fmt="%.0f%%", padding=4, fontsize=10)
    ax.set_xticks(pos, shares.index.strftime("%m/%y"))
    ax.set_ylim(0, 105)
    ax.set_ylabel("Tỷ lệ giờ vượt 50 điểm (%)")
    ax.set_title("Tỷ lệ vượt ngưỡng theo tháng", loc="left")
    split = (shares.index < TEST_START).sum() - 0.5
    ax.axvline(split, color=MUTED, linestyle="--", linewidth=1)
    ax.text(split - 0.25, 99, "Huấn luyện", color=TEAL, ha="right", va="center", weight="bold")
    ax.text(split + 0.25, 99, "Kiểm thử", color=AMBER, va="center", weight="bold")
    save(fig, path / "monthly.png")

    missing = raw.isna().mean().mul(100).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.1), layout="constrained")
    bars = ax.barh(missing.index, missing, color=[AMBER if "(GT)" in k else TEAL for k in missing.index])
    ax.bar_label(bars, fmt="%.1f%%", padding=5, fontsize=9)
    ax.set_xlim(0, 101)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_title("Tỷ lệ thiếu trên toàn bộ các giờ đo", loc="left")
    save(fig, path / "missing.png")


def regression_plot(predictions, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[1, 1.6], layout="constrained")
    ax, run = axes
    ax.scatter(predictions.actual, predictions[FOREST], s=11, alpha=0.3, color=TEAL, edgecolors="none")
    ax.plot([0, 120], [0, 120], "--", color=AMBER, lw=1.4)
    ax.set(xlabel="Điểm tham chiếu", ylabel="Điểm dự đoán", xlim=(0, 120), ylim=(0, 120))
    ax.set_title("Toàn bộ tập kiểm thử", loc="left")
    first_week = predictions.asfreq("h").iloc[:168]
    run.plot(first_week.index, first_week.actual, color=INK, label="Tham chiếu", lw=1.7)
    run.plot(first_week.index, first_week[FOREST], color=TEAL, label=FOREST, lw=1.7)
    run.axhline(THRESHOLD, color=AMBER, ls="--", lw=1.2, label="Ngưỡng 50")
    run.xaxis.set_major_locator(mdates.DayLocator())
    run.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    run.set(xlabel="Ngày trong tháng 02/2005", ylabel="Điểm", ylim=(0, 132))
    run.margins(x=0.01)
    run.legend(frameon=False, ncol=3, fontsize=9, loc="upper left")
    run.set_title("Bảy ngày đầu kiểm thử", loc="left")
    save(fig, path / "regression.png")


def diagnostics(predictions, ranks, winner, path):
    fig, (ax, matrix) = plt.subplots(1, 2, figsize=(10.4, 4.25), layout="constrained")
    imp = ranks.head(7).iloc[::-1]
    bars = ax.barh(imp.index, imp.delta_mae, color=TEAL, height=0.65)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_xlim(0, imp.delta_mae.max() * 1.23)
    ax.set_xlabel("Mức tăng MAE trung bình (điểm)")
    ax.set_title("Hoán vị từng biến của rừng", loc="left")
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", color=PALE)
    counts = np.zeros((2, 2), dtype=int)
    np.add.at(counts, (predictions["class"], predictions[winner]), 1)
    fractions = counts / counts.sum(axis=1, keepdims=True)
    matrix.grid(False)
    matrix.imshow(fractions, cmap="BuGn", vmin=0, vmax=1)
    for i, j in np.ndindex(2, 2):
        matrix.text(j, i, f"{counts[i,j]}\n{fractions[i,j]:.1%}", ha="center", va="center",
                    color="white" if fractions[i,j] > 0.62 else INK, weight="bold", size=14)
    labels = ["≤ 50", "> 50"]
    matrix.set_xticks([0, 1], labels)
    matrix.set_yticks([0, 1], labels)
    matrix.set_xlabel("Dự đoán")
    matrix.set_ylabel("Tham chiếu")
    matrix.set_title(f"Ma trận nhầm lẫn · {winner}", loc="left")
    save(fig, path / "diagnostics.png")


def make_plots(raw, y, predictions, ranks, winner, path):
    path.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
        "axes.titleweight": "bold", "axes.titlesize": 14, "axes.titlepad": 13,
        "axes.labelcolor": MUTED, "axes.edgecolor": PALE, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True,
        "axes.grid.axis": "y", "grid.color": PALE, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    }):
        describe_data(raw, y, path)
        regression_plot(predictions, path)
        diagnostics(predictions, ranks, winner, path)
