
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Project paths
ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "synthetic" / "sellers_synthetic.csv"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load original dataset
df = pd.read_csv(INPUT_PATH)

# Separate target from records
X = df.drop(columns=["label"])
y = df["label"]

# First split: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Second split: 15% validation, 15% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Reattach labels
train_df = X_train.assign(label=y_train)
val_df = X_val.assign(label=y_val)
test_df = X_test.assign(label=y_test)

# Save datasets
train_df.to_csv(OUTPUT_DIR / "sellers_train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "sellers_val.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "sellers_test.csv", index=False)

# Report
for name, split in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df),
]:
    print(f"\n========== {name.upper()} SET ==========")
    print("Records:", len(split))
    print("Class distribution:")
    print(split["label"].value_counts())
    print("Class percentages:")
    print((split["label"].value_counts(normalize=True) * 100).round(2))

print("\nSeller splitting completed successfully.")
