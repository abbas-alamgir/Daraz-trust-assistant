
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "figures"

FOLDERS = {
    "dataset": OUT / "01_dataset_analysis",
    "seller": OUT / "02_seller_risk",
    "product": OUT / "03_product_anomaly",
    "review": OUT / "04_review_analysis",
    "graph": OUT / "05_reviewer_graph",
    "trust": OUT / "06_trust_engine",
    "overall": OUT / "07_overall_evaluation",
}

for folder in FOLDERS.values():
    folder.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (9, 5.5),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.titlesize": 13,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})


def load(name):
    path = DOCS / name
    if not path.exists():
        raise FileNotFoundError(f"Required evidence file not found: {path}")
    return pd.read_csv(path)


def save_plot(folder, filename):
    plt.tight_layout()
    plt.savefig(folder / filename, bbox_inches="tight")
    plt.close()


def save_table(df, folder, filename):
    df.to_csv(folder / filename, index=False)


def save_markdown_table(df, folder, filename, title):
    text = f"# {title}\n\n"
    text += df.to_markdown(index=False, floatfmt=".3f")
    text += "\n"
    (folder / filename).write_text(text, encoding="utf-8")


def bar_comparison(df, label_col, metric, title, ylabel, folder, filename):
    data = df.copy()
    data[metric] = pd.to_numeric(data[metric], errors="coerce")
    data = data.dropna(subset=[metric]).sort_values(metric)

    plt.figure()
    plt.barh(data[label_col].astype(str), data[metric])
    plt.xlabel(ylabel)
    plt.title(title)
    save_plot(folder, filename)


# ============================================================
# 1. SELLER RISK
# ============================================================

seller_test = load("seller_models_test.csv")
seller_val = load("seller_models_val.csv")

# Use only deployable features for the deployed-model comparison.
seller_test_deploy = seller_test[
    seller_test["features"] == "deployable (10)"
].copy()

seller_val_deploy = seller_val[
    seller_val["features"] == "deployable (10)"
].copy()

bar_comparison(
    seller_test_deploy, "model", "pr_auc",
    "Seller Models: Test PR-AUC (Deployable Features)",
    "PR-AUC", FOLDERS["seller"], "seller_model_comparison_test.png"
)

bar_comparison(
    seller_val_deploy, "model", "pr_auc",
    "Seller Models: Validation PR-AUC (Deployable Features)",
    "PR-AUC", FOLDERS["seller"], "seller_model_comparison_validation.png"
)

seller_test_deploy.to_csv(
    FOLDERS["seller"] / "seller_test_results.csv", index=False
)
seller_val_deploy.to_csv(
    FOLDERS["seller"] / "seller_validation_results.csv", index=False
)

save_markdown_table(
    seller_test_deploy,
    FOLDERS["seller"],
    "seller_test_results.md",
    "Seller Risk Model Test Results"
)

save_markdown_table(
    seller_val_deploy,
    FOLDERS["seller"],
    "seller_validation_results.md",
    "Seller Risk Model Validation Results"
)


# ============================================================
# 2. PRODUCT LISTING ANOMALY
# ============================================================

product_test = load("product_models_test.csv")
product_val = load("product_models_val.csv")
product_ablation = load("product_ablation.csv")
product_kind = load("product_per_kind.csv")

# Keep supervised references visible but distinguish them in labels.
bar_comparison(
    product_val, "model", "pr_auc",
    "Product Anomaly Models: Validation PR-AUC",
    "PR-AUC", FOLDERS["product"], "product_model_comparison_validation.png"
)

bar_comparison(
    product_test, "model", "pr_auc",
    "Product Anomaly Models: Test PR-AUC",
    "PR-AUC", FOLDERS["product"], "product_model_comparison_test.png"
)

# Ablation study
ab = product_ablation.copy()
ab["val_pr_auc"] = pd.to_numeric(ab["val_pr_auc"])

plt.figure()
plt.barh(ab["removed"], ab["val_pr_auc"])
plt.xlabel("Validation PR-AUC")
plt.title("Product Anomaly Detection: Feature Ablation")
save_plot(FOLDERS["product"], "product_feature_ablation.png")

# Flag rate by listing category
pk = product_kind.copy()
pk["flag_rate"] = pd.to_numeric(pk["flag_rate"])

plt.figure()
plt.bar(pk["kind"], pk["flag_rate"])
plt.ylabel("Flag rate")
plt.title("Isolation Forest: Flag Rate by Listing Category")
plt.xticks(rotation=20, ha="right")
save_plot(FOLDERS["product"], "product_flag_rate_by_category.png")

for df, name in [
    (product_test, "product_test_results"),
    (product_val, "product_validation_results"),
    (product_ablation, "product_ablation_results"),
    (product_kind, "product_category_results"),
]:
    save_table(df, FOLDERS["product"], name + ".csv")

save_markdown_table(
    product_test,
    FOLDERS["product"],
    "product_test_results.md",
    "Product Anomaly Model Test Results"
)

save_markdown_table(
    product_ablation,
    FOLDERS["product"],
    "product_ablation_results.md",
    "Product Feature Ablation Results"
)

save_markdown_table(
    product_kind,
    FOLDERS["product"],
    "product_category_results.md",
    "Product Detection by Category"
)


# ============================================================
# 3. REVIEW ANALYSIS
# ============================================================

review_test = load("review_models_test.csv")
review_daraz = load("review_daraz_results.csv")

bar_comparison(
    review_test, "model", "pr_auc",
    "Review Models: Public Dataset Test PR-AUC",
    "PR-AUC", FOLDERS["review"], "review_model_comparison_test.png"
)

bar_comparison(
    review_daraz, "approach", "roc_auc",
    "Review Approaches: Hand-Labelled Daraz Sample ROC-AUC",
    "ROC-AUC", FOLDERS["review"], "review_daraz_transfer_comparison.png"
)

save_table(review_test, FOLDERS["review"], "review_test_results.csv")
save_table(review_daraz, FOLDERS["review"], "review_daraz_results.csv")

save_markdown_table(
    review_test,
    FOLDERS["review"],
    "review_test_results.md",
    "Review Model Test Results"
)

save_markdown_table(
    review_daraz,
    FOLDERS["review"],
    "review_daraz_results.md",
    "Review Model Transfer Results on Daraz Sample"
)


# ============================================================
# 4. REVIEWER GRAPH ANALYSIS
# ============================================================

graph_test = load("graph_benchmark_test.csv")
graph_settings = load("graph_benchmark_by_setting.csv")

bar_comparison(
    graph_test, "method", "f1",
    "Reviewer Graph Methods: Benchmark F1-score",
    "F1-score", FOLDERS["graph"], "graph_method_comparison_f1.png"
)

bar_comparison(
    graph_test, "method", "pr_auc",
    "Reviewer Graph Methods: Benchmark PR-AUC",
    "PR-AUC", FOLDERS["graph"], "graph_method_comparison_pr_auc.png"
)

# Setting-specific results: average F1 by ring size and camouflage.
gs = graph_settings.copy()
gs["f1"] = pd.to_numeric(gs["f1"], errors="coerce")
gs["camouflage"] = pd.to_numeric(gs["camouflage"], errors="coerce")

for method in gs["method"].dropna().unique():
    subset = gs[gs["method"] == method]
    pivot = subset.pivot_table(
        index="ring_size",
        columns="camouflage",
        values="f1",
        aggfunc="mean"
    )

    plt.figure(figsize=(8, 4))
    plt.imshow(pivot, aspect="auto", vmin=0, vmax=1)
    plt.colorbar(label="Mean F1-score")
    plt.xticks(range(len(pivot.columns)), pivot.columns)
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xlabel("Camouflage level")
    plt.ylabel("Ring size")
    plt.title(f"{method}: F1 by Benchmark Setting")
    safe_name = (
        str(method).lower().replace(" ", "_")
        .replace("(", "").replace(")", "")
        .replace("/", "_")
    )
    save_plot(FOLDERS["graph"], f"graph_settings_{safe_name}.png")

save_table(graph_test, FOLDERS["graph"], "graph_test_results.csv")
save_table(graph_settings, FOLDERS["graph"], "graph_setting_results.csv")

save_markdown_table(
    graph_test,
    FOLDERS["graph"],
    "graph_test_results.md",
    "Reviewer Graph Benchmark Test Results"
)


# ============================================================
# 5. TRUST ENGINE
# ============================================================

trust_rules = load("trust_engine_rules.csv")
trust_scenarios = load("trust_engine_scenarios.csv")
trust_sensitivity = load("trust_engine_weight_sensitivity.csv")
trust_operating = load("trust_engine_operating_points.csv")
trust_availability = load("trust_engine_by_modules_available.csv")
trust_involvement = load("trust_engine_involvement.csv")

# CSVs saved with index=True have an unnamed first column.
def first_column_as_label(df, label):
    df = df.copy()
    df = df.rename(columns={df.columns[0]: label})
    return df


trust_rules = first_column_as_label(trust_rules, "method")
trust_operating = first_column_as_label(trust_operating, "operating_point")
trust_availability = first_column_as_label(trust_availability, "method")
trust_involvement = first_column_as_label(trust_involvement, "method")

# Comparison of combination methods
trust_rules["AUC"] = pd.to_numeric(trust_rules["AUC"])

plt.figure()
plt.barh(trust_rules["method"], trust_rules["AUC"])
plt.xlabel("ROC-AUC")
plt.title("Trust Engine Simulation: Combination Rule Comparison")
save_plot(FOLDERS["trust"], "trust_combination_rule_comparison.png")

# Scenario overall scores
ts = trust_scenarios.copy()
ts["score"] = pd.to_numeric(ts["score"])

plt.figure()
plt.bar(ts["case"], ts["score"])
plt.ylabel("Overall risk score")
plt.title("Trust Engine: Scenario Evaluation")
plt.xticks(rotation=20, ha="right")
save_plot(FOLDERS["trust"], "trust_scenario_scores.png")

# Module availability comparison
ta = trust_availability.set_index("method")
ta = ta.apply(pd.to_numeric, errors="coerce")

plt.figure()
for method in ta.index:
    plt.plot(ta.columns, ta.loc[method], marker="o", label=method)
plt.ylabel("ROC-AUC")
plt.xlabel("Number of available modules")
plt.title("Trust Engine: Performance by Module Availability")
plt.legend(fontsize=8)
save_plot(FOLDERS["trust"], "trust_module_availability.png")

# Involvement sensitivity
ti = trust_involvement.set_index("method")
ti = ti.apply(pd.to_numeric, errors="coerce")

plt.figure()
for method in ti.index:
    plt.plot(ti.columns, ti.loc[method], marker="o", label=method)
plt.ylabel("ROC-AUC")
plt.xlabel("Module involvement assumption")
plt.title("Trust Engine: Sensitivity to Module Involvement")
plt.legend(fontsize=8)
save_plot(FOLDERS["trust"], "trust_module_involvement.png")

# Weight sensitivity: show the reported summary interval, not a fabricated histogram.
sens = trust_sensitivity.iloc[0]
plt.figure()
plt.hlines(
    y=0,
    xmin=float(sens["auc_min"]),
    xmax=float(sens["auc_max"]),
    linewidth=5,
)
plt.scatter(
    [float(sens["auc_p5"]), float(sens["auc_median"]),
     float(sens["auc_p95"]), float(sens["engine_auc_equal_weights"])],
    [0, 0, 0, 0],
    marker="o",
)
plt.yticks([])
plt.xlabel("ROC-AUC")
plt.title("Trust Engine: Reported Weight Sensitivity Range")
plt.legend(
    ["Minimum–maximum range", "5th percentile, median, 95th percentile, equal weights"],
    fontsize=8
)
save_plot(FOLDERS["trust"], "trust_weight_sensitivity_range.png")

for df, name in [
    (trust_rules, "trust_combination_rules"),
    (trust_scenarios, "trust_scenarios"),
    (trust_operating, "trust_operating_points"),
    (trust_availability, "trust_module_availability"),
    (trust_involvement, "trust_module_involvement"),
    (trust_sensitivity, "trust_weight_sensitivity"),
]:
    save_table(df, FOLDERS["trust"], name + ".csv")

save_markdown_table(
    trust_rules,
    FOLDERS["trust"],
    "trust_combination_rules.md",
    "Trust Engine Simulation: Combination Rules"
)

save_markdown_table(
    trust_operating,
    FOLDERS["trust"],
    "trust_operating_points.md",
    "Trust Engine Operating Points"
)

save_markdown_table(
    trust_scenarios,
    FOLDERS["trust"],
    "trust_scenarios.md",
    "Trust Engine Scenario Results"
)


# ============================================================
# 6. OVERALL RESULTS TABLES
# ============================================================

overall_rows = [
    {
        "module": "Seller risk",
        "evaluation": "Synthetic seller test set",
        "model_or_method": "Random Forest (10 deployable features)",
        "primary_metric": "PR-AUC",
        "value": 0.741,
    },
    {
        "module": "Product anomaly",
        "evaluation": "Synthetic listing test set",
        "model_or_method": "Isolation Forest",
        "primary_metric": "PR-AUC",
        "value": 0.925,
    },
    {
        "module": "Review analysis",
        "evaluation": "Public review test set",
        "model_or_method": "Linear SVM",
        "primary_metric": "PR-AUC",
        "value": 0.988,
    },
    {
        "module": "Review transfer",
        "evaluation": "Hand-labelled Daraz sample",
        "model_or_method": "TF-IDF + Logistic Regression",
        "primary_metric": "ROC-AUC",
        "value": 0.771,
    },
    {
        "module": "Reviewer graph",
        "evaluation": "Synthetic graph benchmark",
        "model_or_method": "Louvain (IDF)",
        "primary_metric": "F1-score",
        "value": 0.662,
    },
    {
        "module": "Trust engine",
        "evaluation": "Simulation",
        "model_or_method": "Weighted mean + escalation",
        "primary_metric": "ROC-AUC",
        "value": 0.909,
    },
]

overall = pd.DataFrame(overall_rows)
save_table(overall, FOLDERS["overall"], "overall_module_results.csv")
save_markdown_table(
    overall,
    FOLDERS["overall"],
    "overall_module_results.md",
    "Overall Project Evaluation"
)

print("\nEvidence generation completed.")
print(f"Output directory: {OUT}")

for key, folder in FOLDERS.items():
    print(f"{key}: {folder}")
