
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "figures" / "07_overall_evaluation"
OUTPUT = RESULTS / "overall_evaluation_dashboard.png"

csv_path = RESULTS / "overall_module_results.csv"

df = pd.read_csv(csv_path)

required = {
    "module",
    "evaluation",
    "model_or_method",
    "primary_metric",
    "value",
}

missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns in results CSV: {missing}")

df["value"] = pd.to_numeric(df["value"], errors="raise")

metric_groups = [
    ("PR-AUC", ["Seller risk", "Product anomaly", "Review analysis"]),
    ("ROC-AUC", ["Review transfer", "Trust engine"]),
    ("F1-score", ["Reviewer graph"]),
]

fig, axes = plt.subplots(
    1, 3,
    figsize=(17, 7),
    gridspec_kw={"width_ratios": [1.4, 1.2, 1]},
)

for ax, (metric, modules) in zip(axes, metric_groups):
    subset = df[
        (df["primary_metric"] == metric)
        & (df["module"].isin(modules))
    ].copy()

    subset = subset.sort_values("value")

    if subset.empty:
        ax.set_title(f"{metric}\nNo results available")
        ax.axis("off")
        continue

    labels = subset["module"].tolist()
    values = subset["value"].tolist()

    bars = ax.barh(labels, values)

    ax.set_xlim(0, 1.05)
    ax.set_xlabel(metric)
    ax.set_title(metric, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    for bar, value in zip(bars, values):
        ax.text(
            value + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=10,
        )

fig.suptitle(
    "Daraz Trust Assistant – Overall Evaluation",
    fontsize=17,
    fontweight="bold",
)

fig.text(
    0.5,
    0.015,
    "Results use different datasets and evaluation settings. "
    "Compare values only within their metric and evaluation context.",
    ha="center",
    fontsize=9,
)

plt.tight_layout(rect=[0, 0.06, 1, 0.92])

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT, dpi=300, bbox_inches="tight")
plt.close()

print("Overall evaluation dashboard generated:")
print(OUTPUT)
print("\nSource results:")
print(df.to_string(index=False))
