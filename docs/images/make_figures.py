"""Redraw the README figures from the pipeline outputs and the saved Test leaderboard.

Run the data pipeline first, then: python docs/images/make_figures.py
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


def report(name):
    return json.loads((ROOT / "outputs" / "reports" / name).read_text(encoding="utf-8"))


def save(figure, name):
    figure.savefig(HERE / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def volatility_timeline():
    data = pd.read_csv(ROOT / "data/interim/qqq_regression_target.csv", parse_dates=["Date"])
    data = data.dropna(subset=["target_volatility_5d"])
    split = report("data_split_report.json")
    threshold = report("classification_threshold.json")["threshold_percent"]
    volatility = data["target_volatility_5d"] * 100

    figure, axis = plt.subplots(figsize=(11, 4.4))
    for name, color in (("train", BLUE), ("validation", AQUA), ("test", ORANGE)):
        start, end = (pd.Timestamp(split["date_ranges"][name][key]) for key in ("start", "end"))
        axis.axvspan(start, end, color=color, alpha=0.10, linewidth=0)
        axis.text(start + (end - start) / 2, 163, f"{name.capitalize()}\n{split['split_rows'][name]:,} days",
                  ha="center", va="bottom", color=INK, fontsize=10.5)
    axis.plot(data["Date"], volatility, color=INK, linewidth=0.9)
    axis.axhline(threshold, color=MUTED, linewidth=1.2, linestyle="--")
    axis.text(1.01, threshold, f"{threshold:.1f}%\nabove = high\nvolatility", color=MUTED, fontsize=9.5,
              va="center", transform=axis.get_yaxis_transform())
    for start, end, text in (("2020-01-01", "2020-12-31", "Mar 2020"),
                             ("2025-01-01", "2025-12-31", "Apr 2025")):
        window = data[data["Date"].between(start, end)]
        peak = window.loc[window["target_volatility_5d"].idxmax()]
        axis.annotate(f"{text}: {peak['target_volatility_5d']:.0%}", (peak["Date"], peak["target_volatility_5d"] * 100),
                      xytext=(8, -4), textcoords="offset points", ha="left", fontsize=10)
    axis.set(ylim=(0, 160), xlim=(data["Date"].min(), data["Date"].max()))
    axis.set_ylabel("Volatility of the next 5 days\n(annualised, %)")
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    save(figure, "volatility-timeline.png")


def row_anatomy():
    figure, axes = plt.subplots(2, 1, figsize=(11, 4.6), gridspec_kw={"hspace": 0.55})

    def cells(axis, first, last, color, y=0):
        for day in range(first, last + 1):
            axis.add_patch(plt.Rectangle((day + 0.06, y), 0.88, 0.8, color=color, linewidth=0))

    def label(axis, first, last, text, y=-0.25):
        axis.text((first + last + 1) / 2, y, text, ha="center", va="top", fontsize=10)

    top, bottom = axes
    top.set_title("One row: features look back, the target looks ahead", loc="left", fontsize=11.5, color=INK)
    cells(top, -20, -1, BLUE)
    cells(top, 0, 0, INK)
    cells(top, 1, 5, ORANGE)
    label(top, -20, -1, "Past trading days\n8 features use only day t and earlier")
    label(top, 0, 0, "Day t")
    label(top, 1, 5, "Next 5 trading days\ntarget")

    bottom.set_title("Between two sets: 5 days are dropped, so no training target reaches into the next set",
                     loc="left", fontsize=11.5, color=INK)
    cells(bottom, -20, -6, BLUE)
    cells(bottom, -5, -1, "#d4d4d4")
    cells(bottom, 0, 5, AQUA)
    label(bottom, -20, -6, "Train (last rows)")
    label(bottom, -5, -1, "5-day gap, not used\nthe last Train row's target ends here")
    label(bottom, 0, 5, "Validation (first rows)")
    for axis in axes:
        axis.set(xlim=(-20.2, 6.2), ylim=(-1.0, 0.9))
        axis.axis("off")
    save(figure, "row-and-gap.png")


def test_scores():
    board = pd.read_csv(ROOT / "outputs/modeling/final/with_spike/leaderboard_classification.csv")
    markdown = (ROOT / "outputs/modeling/final/with_spike/leaderboard_classification.md").read_text(encoding="utf-8")
    found = re.findall(r"^\| (\w+) \| (model|baseline) \| (yes|no) \| [^|]+ \| ([\d.]+) \[([\d.]+), ([\d.]+)\]",
                       markdown, re.MULTILINE)
    assert len(found) == len(board) == 15, "leaderboard format changed"
    names = {"mlp": "MLP (chosen before the test)", "svm": "SVM", "slp": "Single-layer network", "knn": "KNN",
             "gaussian_nb": "Gaussian naive Bayes", "logistic": "Logistic regression", "xgboost": "XGBoost",
             "adaboost": "AdaBoost", "baseline_persistence": "Baseline: same as last 5 days",
             "baseline_majority": "Baseline: always the majority class"}
    figure, axis = plt.subplots(figsize=(11, 5.6))
    for position, (name, kind, headline, score, low, high) in enumerate(reversed(found)):
        score, low, high = float(score), float(low), float(high)
        color = ORANGE if kind == "baseline" else BLUE if headline == "yes" else GRAY
        axis.plot([low, high], [position, position], color=color, linewidth=2, solid_capstyle="round")
        axis.plot(score, position, "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
        axis.text(0.815, position, f"{score:.2f}", va="center", fontsize=10,
                  fontweight="bold" if headline == "yes" else "normal")
        if name == "baseline_persistence":
            axis.axvline(score, color=ORANGE, linewidth=1, linestyle="--", zorder=0)
    axis.set_yticks(range(len(found)), [names.get(row[0], row[0].replace("_", " ").capitalize())
                                       for row in reversed(found)], color=INK)
    axis.tick_params(length=0)
    axis.set(xlim=(0, 0.86), xticks=[tick / 10 for tick in range(9)], xlabel="Average precision on the test set (higher is better). Line = 95% interval")
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    save(figure, "test-scores.png")


if __name__ == "__main__":
    volatility_timeline()
    row_anatomy()
    test_scores()
