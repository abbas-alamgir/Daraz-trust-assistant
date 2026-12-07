"""Load and standardize the public fake-review dataset."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "fake_reviews_dataset.csv"
OUT = ROOT / "data" / "processed" / "public_reviews.csv"


def load_public_reviews() -> pd.DataFrame:
    if not RAW.exists():
        raise SystemExit(
            f"Dataset not found at {RAW}\n"
            "Download 'Fake Reviews Dataset' (by mexwell) from Kaggle and save the CSV as "
            "data/raw/fake_reviews_dataset.csv  (see README.md, Step 4)."
        )
    df = pd.read_csv(RAW)
    print("Columns found:", list(df.columns))

    text_col = next((c for c in df.columns if c.lower().startswith("text")), None)
    label_col = next((c for c in df.columns if "label" in c.lower()), None)
    rating_col = next((c for c in df.columns if "rating" in c.lower()), None)
    if not (text_col and label_col):
        raise SystemExit("Could not find text/label columns. Check the CSV header.")

    out = pd.DataFrame(
        {
            "text": df[text_col].astype(str),
            "rating": df[rating_col] if rating_col else None,
            "label_raw": df[label_col],
        }
    )
    # CG = computer-generated (suspicious), OR = original (genuine) in the Kaggle set
    out["label"] = out["label_raw"].astype(str).str.upper().map({"CG": 1, "OR": 0})
    out = out.dropna(subset=["label"]).drop_duplicates(subset=["text"])
    out["label"] = out["label"].astype(int)
    return out


if __name__ == "__main__":
    data = load_public_reviews()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT, index=False)
    print(f"Saved {len(data)} reviews to {OUT}")
    print("Class balance:\n", data["label"].value_counts(normalize=True))
    print("\nExamples:\n", data.sample(3, random_state=1)[["text", "label"]])
