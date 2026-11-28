"""Render fold performance, calibration and threshold sensitivity figures."""

from io import BytesIO

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from expanded_feature_selection import OUTPUT as EXPANDED
from outer_fold_diagnostics import OUTPUT


BLUE = "#1f64a4"
ORANGE = "#ac4a1b"
GREEN = "#087960"
GRAY = "#555555"


FIGURE_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "legend.fontsize": 9,
}


def save_tiff(fig, path):
    with BytesIO() as buffer:
        fig.savefig(buffer, format="png", dpi=300, facecolor="white", transparent=False)
        buffer.seek(0)
        with Image.open(buffer) as raster:
            raster.convert("RGB").save(path, format="TIFF", dpi=(300, 300), compression="tiff_lzw")
    plt.close(fig)


def grid(axis):
    axis.grid(axis="y", alpha=0.23)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def plot_size():
    data = pd.read_csv(EXPANDED / "performance_by_size.csv")
    fig, axis = plt.subplots(figsize=(7.4, 4.45), layout="constrained")
    for method, color, marker, offset in (("SHAP", BLUE, "o", -0.24), ("Permutation", ORANGE, "s", 0.24)):
        rows = data[data["method"] == method].sort_values("size")
        axis.errorbar(
            rows["size"] + offset, rows["f1_mean"], yerr=rows["f1_sd"], color=color, marker=marker,
            capsize=2.6, elinewidth=0.8, markersize=4.7, linewidth=1.5, label=method,
        )
    full = data[data["method"] == "Full"].iloc[0]
    axis.axhline(full["f1_mean"], color=GRAY, linestyle="--", label="Mean with all 78 predictors")
    axis.set(
        xlabel="Number of original predictors", ylabel="Outer-fold F1 (mean ± SD)",
        xticks=[5, 10, 15, 20, 30, 40, 50, 60],
    )
    axis.legend(frameon=False, loc="lower right")
    grid(axis)
    save_tiff(fig, OUTPUT / "Fig1.tif")


def plot_diagnostics():
    bins = pd.read_csv(OUTPUT / "selected_calibration_pooled.csv")
    trials = pd.read_csv(OUTPUT / "selected_threshold_sweep_folds.csv")
    curves = trials.groupby("threshold", as_index=False)[["f1", "precision", "recall"]].mean()
    fig, (calibration, thresholds) = plt.subplots(1, 2, figsize=(7.4, 3.65), layout="constrained")
    calibration.plot([0, 1], [0, 1], linestyle="--", color=GRAY, linewidth=1, label="Perfect calibration")
    calibration.plot(bins["mean_probability"], bins["observed_rate"], color=BLUE, marker="o",
                     markersize=4.8, linewidth=1.6, label="Observed")
    calibration.set(xlabel="Mean predicted probability", ylabel="Observed positive proportion",
                    xlim=(0, 1), ylim=(0, 1), title="A. Calibration")
    calibration.set_aspect("equal", adjustable="box")
    calibration.legend(loc="upper left", frameon=False, fontsize=8)

    for metric, label, color, style in (
        ("f1", "F1", BLUE, "-"), ("precision", "Precision", ORANGE, "--"), ("recall", "Recall", GREEN, "-."),
    ):
        thresholds.plot(curves["threshold"], curves[metric], color=color, linestyle=style, label=label, linewidth=1.7)
    thresholds.axvline(0.50, color=GRAY, linestyle=":", linewidth=1.1)
    thresholds.set(xlabel="Fixed decision threshold", ylabel="Mean outer-fold score",
                   xlim=(0.10, 0.90), ylim=(0, 1.04), title="B. Threshold sensitivity")
    thresholds.legend(loc="lower right", frameon=False, fontsize=8)
    grid(calibration)
    grid(thresholds)
    save_tiff(fig, OUTPUT / "Fig4.tif")


if __name__ == "__main__":
    with plt.rc_context(FIGURE_STYLE):
        plot_size()
        plot_diagnostics()
