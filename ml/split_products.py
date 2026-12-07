
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Project paths
ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "synthetic" / "products_synthetic.csv"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load original dataset
df = pd.read_csv(INPUT_PATH)

# Group-aware split: reserve 15% of groups for testing
splitter_test = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=42
)

train_val_idx, test_idx = next(
    splitter_test.split(df, groups=df["group_id"])
)

train_val = df.iloc[train_val_idx].copy()
test = df.iloc[test_idx].copy()

# Split remaining data into training and validation
# 17.647% of the remaining 85% gives approximately 15% overall
splitter_val = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15 / 0.85,
    random_state=42
)

train_idx, val_idx = next(
    splitter_val.split(train_val, groups=train_val["group_id"])
)

train = train_val.iloc[train_idx].copy()
val = train_val.iloc[val_idx].copy()

# Save datasets
train.to_csv(OUTPUT_DIR / "products_train.csv", index=False)
val.to_csv(OUTPUT_DIR / "products_val.csv", index=False)
test.to_csv(OUTPUT_DIR / "products_test.csv", index=False)

# Verify group separation
train_groups = set(train["group_id"])
val_groups = set(val["group_id"])
test_groups = set(test["group_id"])

assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

# Report
for name, split in [
    ("Training", train),
    ("Validation", val),
    ("Testing", test),
]:
    print(f"\n========== {name.upper()} SET ==========")
    print("Records:", len(split))
    print("Groups:", split["group_id"].nunique())
    print("Class distribution:")
    print(split["label"].value_counts())
    print("Class percentages:")
    print((split["label"].value_counts(normalize=True) * 100).round(2))

print("\nGroup overlap verification: PASSED")
print("Product splitting completed successfully.")
