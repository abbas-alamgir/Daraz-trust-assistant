
from pathlib import Path
import sys
for _stream in (sys.stdout, sys.stderr):  # Windows consoles use cp1252: never crash on emoji in printed review text
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

import pandas as pd


# ---------- 1. Set up project paths and imports ----------

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services.seller_predictor import (
    FEATURE_NAMES,
    predict_seller_risk,
)


# ---------- 2. Load the test dataset ----------

DATA_PATH = ROOT / "data" / "processed" / "sellers_test.csv"

test_data = pd.read_csv(DATA_PATH)

# Count how many model features are available in each row.
available_counts = test_data[FEATURE_NAMES].notna().sum(axis=1)


# ---------- 3. Find a genuinely complete seller ----------

complete_rows = test_data.loc[
    available_counts == len(FEATURE_NAMES)
]

if complete_rows.empty:
    raise RuntimeError(
        "No seller with all 12 features was found in the test dataset."
    )

complete_seller = complete_rows.iloc[0]

complete_features = complete_seller[
    FEATURE_NAMES
].to_dict()


# ---------- 4. Find a partially missing seller ----------

partial_rows = test_data.loc[
    available_counts.between(1, len(FEATURE_NAMES) - 1)
]

if partial_rows.empty:
    raise RuntimeError(
        "No partially missing seller was found in the test dataset."
    )

partial_seller = partial_rows.iloc[0]

partial_features = partial_seller[
    FEATURE_NAMES
].to_dict()


# ---------- 5. Create a seller with no available features ----------

empty_features = {
    feature: None
    for feature in FEATURE_NAMES
}


# ---------- 6. Helper function to display predictions ----------

def display_prediction(title: str, seller_features: dict):
    print(f"\n===== {title} =====")

    result = predict_seller_risk(seller_features)

    for key, value in result.items():
        print(f"{key}: {value}")


# ---------- 7. Run all three test cases ----------

display_prediction(
    "COMPLETE INPUT: ALL 12 FEATURES",
    complete_features
)

display_prediction(
    "PARTIAL INPUT: SOME FEATURES MISSING",
    partial_features
)

display_prediction(
    "EMPTY INPUT: NO FEATURES AVAILABLE",
    empty_features
)
