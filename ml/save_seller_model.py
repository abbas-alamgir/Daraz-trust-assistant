
from pathlib import Path

import joblib
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

# Keep trained model artifacts inside the backend.
MODEL_DIR = ROOT / "backend" / "app" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "seller_model.joblib"

# --------------------------------------------------
# 2. Load the training dataset
# --------------------------------------------------

train = pd.read_csv(DATA_DIR / "sellers_train.csv")

# Separate input features from the target label.
# seller_id is an identifier, so it must not be used.
X_train = train.drop(columns=["seller_id", "label"])
y_train = train["label"]

# Preserve the feature names and their exact order.
feature_names = X_train.columns.tolist()

# --------------------------------------------------
# 3. Calculate balanced sample weights
# --------------------------------------------------

# Give suspicious sellers more influence during training.
sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# --------------------------------------------------
# 4. Build the selected model pipeline
# --------------------------------------------------

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("classifier", GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=10,
        subsample=0.8,
        random_state=42
    ))
])

# Train using the same training data and configuration
# used in our final test evaluation.
model.fit(
    X_train,
    y_train,
    classifier__sample_weight=sample_weights
)

# --------------------------------------------------
# 5. Package model and prediction metadata
# --------------------------------------------------

# Store everything needed by the future prediction module.
artifact = {
    "model": model,
    "feature_names": feature_names,
    "threshold": 0.80,
    "model_name": "Gradient Boosting",
    "model_version": "1.0",
    "target_classes": {
        0: "legitimate",
        1: "suspicious"
    }
}

# --------------------------------------------------
# 6. Save the artifact
# --------------------------------------------------

joblib.dump(artifact, MODEL_PATH)

print("\n===== SELLER MODEL SAVED =====")
print("Model path:", MODEL_PATH)
print("Model:", artifact["model_name"])
print("Threshold:", artifact["threshold"])
print("Number of features:", len(feature_names))
print("\nFeatures:")
for feature in feature_names:
    print("-", feature)
