
from pathlib import Path

import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

train = pd.read_csv(DATA_DIR / "sellers_train.csv")
val = pd.read_csv(DATA_DIR / "sellers_val.csv")

# --------------------------------------------------
# 3. Separate features and target
# --------------------------------------------------

excluded = ["seller_id", "label"]

X_train = train.drop(columns=excluded)
y_train = train["label"]

X_val = val.drop(columns=excluded)
y_val = val["label"]

# --------------------------------------------------
# 4. Build Random Forest pipeline
# --------------------------------------------------

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("classifier", RandomForestClassifier(
        n_estimators=400,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

# --------------------------------------------------
# 5. Train model
# --------------------------------------------------

model.fit(X_train, y_train)

# --------------------------------------------------
# 6. Make validation predictions
# --------------------------------------------------

predictions = model.predict(X_val)

probabilities = model.predict_proba(X_val)[:, 1]

# --------------------------------------------------
# 7. Evaluate model
# --------------------------------------------------

print("\n===== RANDOM FOREST RESULTS =====")

print("\nClassification Report:")
print(
    classification_report(
        y_val,
        predictions,
        target_names=["Legitimate", "Suspicious"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))

print("\nROC-AUC:", round(
    roc_auc_score(y_val, probabilities), 4
))

print("PR-AUC:", round(
    average_precision_score(y_val, probabilities), 4
))

# --------------------------------------------------
# 8. Feature importance
# --------------------------------------------------

classifier = model.named_steps["classifier"]

importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": classifier.feature_importances_
})

importance = importance.sort_values(
    by="importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(importance.to_string(index=False))
