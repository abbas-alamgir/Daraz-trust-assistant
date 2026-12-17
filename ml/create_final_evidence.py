
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "docs" / "figures"

dataset_dir = OUT / "01_dataset_analysis"
overall_dir = OUT / "07_overall_evaluation"

dataset_dir.mkdir(parents=True, exist_ok=True)
overall_dir.mkdir(parents=True, exist_ok=True)

# Dataset overview: count records in each available dataset
files = {
    "Synthetic sellers": DATA / "synthetic" / "sellers_synthetic.csv",
    "Synthetic products": DATA / "synthetic" / "products_synthetic.csv",
    "Daraz labelled reviews": DATA / "raw" / "daraz_reviews_final_merged_labeled.csv",
    "Public fake reviews": DATA / "raw" / "fake_reviews_dataset.csv",
}

records = []

for name, path in files.items():
    if path.exists():
        count = sum(1 for _ in open(path, encoding="utf-8", errors="replace")) - 1
        records.append({"Dataset": name, "Records": count})
    else:
        print(f"Not found: {path}")

df = pd.DataFrame(records)
df.to_csv(dataset_dir / "dataset_inventory.csv", index=False)

if not df.empty:
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(df["Dataset"], df["Records"])
    ax.set_xlabel("Number of records")
    ax.set_title("Daraz Trust Assistant – Dataset Inventory")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)

    for bar, value in zip(bars, df["Records"]):
        ax.text(value, bar.get_y() + bar.get_height()/2,
                f" {value:,}", va="center")

    plt.tight_layout()
    plt.savefig(dataset_dir / "dataset_inventory.png",
                dpi=300, bbox_inches="tight")
    plt.close()

# Master figure index
lines = [
    "# Daraz Trust Assistant – Figure Index",
    "",
    "Figures are grouped by project module.",
    "Synthetic and simulated results must not be interpreted as verified",
    "real-world Daraz fraud detection performance.",
    "",
]

for folder in sorted(OUT.iterdir()):
    if not folder.is_dir():
        continue

    lines += [f"## {folder.name}", ""]

    for image in sorted(folder.glob("*.png")):
        lines.append(f"- **{image.stem}** — `{image.relative_to(ROOT)}`")

    lines.append("")

(OUT / "FIGURE_INDEX.md").write_text(
    "\n".join(lines), encoding="utf-8"
)

print("\nFinal evidence files generated.")
print("Dataset inventory:")
print(df.to_string(index=False))
print(f"\nFigure index: {OUT / 'FIGURE_INDEX.md'}")
