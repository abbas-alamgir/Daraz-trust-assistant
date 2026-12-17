# Daraz Trust Assistant
## Final Technical Evidence and Evaluation Report

### 1. Project Overview

Daraz Trust Assistant is an explainable AI-based marketplace trust and fraud-detection system. It combines seller risk assessment, suspicious review analysis, product anomaly detection, reviewer graph analysis and a multi-module trust engine.

The system consists of a Chrome Manifest V3 extension and a Python FastAPI backend.

This report documents the experiments, evaluation results, explainability evidence and system testing completed during development.

### 2. Dataset Evidence

The project uses a combination of synthetic, public and manually labelled data.

| Dataset | Records | Evidence type |
|---|---:|---|
| Synthetic sellers | 6,000 | Synthetic |
| Synthetic product listings | 4,598 | Synthetic |
| Daraz labelled reviews | 308 | Manually labelled |
| Public fake reviews | 72,222 | Public research data |

Synthetic datasets support controlled experimentation. They do not establish real-world fraud detection accuracy.

Evidence:
- `figures/01_dataset_analysis/dataset_inventory.png`
- `figures/01_dataset_analysis/dataset_inventory.csv`

### 3. Seller Risk Assessment

The seller module compares multiple machine learning algorithms using synthetic seller profiles.

The selected deployable model is Random Forest using 10 features available to the intended application.

Test results:

| Metric | Result |
|---|---:|
| Precision | 0.957 |
| Recall | 0.644 |
| F1-score | 0.770 |
| ROC-AUC | 0.821 |
| PR-AUC | 0.741 |

Confusion matrix:
- True negatives: 750
- False positives: 3
- False negatives: 37
- True positives: 67

The model was selected using validation PR-AUC among deployable models, not by selecting the best test result.

The full 12-feature experiment achieved higher performance but included features unavailable through the intended live marketplace interface. Therefore, the 10-feature model is used for deployment.

Robustness experiments evaluated missing feature values. ROC-AUC decreased from 0.821 with no hidden features to 0.808 with 40% hidden features and 0.778 with 60% hidden features.

Evidence:
- `figures/02_seller_risk/`
- `figures/seller_confusion_test.png`
- `fig/seller_calibration.png`
- `fig/seller_robustness.png`
- `seller_models_val.csv`
- `seller_models_test.csv`

### 4. Product Listing Anomaly Detection

The product module evaluates statistical rules and unsupervised anomaly detection algorithms.

Isolation Forest was selected as the operational detector. Its validation PR-AUC was 0.857, within 0.02 of the best validation result, and the selection policy prefers the simpler detector within that range.

Test results:

| Metric | Isolation Forest |
|---|---:|
| ROC-AUC | 0.983 |
| PR-AUC | 0.925 |
| Precision | 0.830 |
| Recall | 0.863 |
| F1-score | 0.846 |
| False-positive rate | 0.015 |

LOF achieved a higher validation PR-AUC of 0.868. Elliptic Envelope achieved a slightly higher test PR-AUC of 0.928. Test results were not used retrospectively to select the deployed detector.

The module also evaluates feature ablation, missing-data robustness, category-level flag rates and image similarity.

The anomaly percentile represents unusualness relative to the training reference distribution; it is not a probability of fraud.

Evidence:
- `figures/03_product_anomaly/`
- `fig/product_models_roc_test.png`
- `fig/product_robustness.png`
- `fig/product_score_by_kind.png`
- `product_models_val.csv`
- `product_models_test.csv`
- `product_ablation.csv`

### 5. Review Analysis

The review module evaluates public fake-review detection and cross-domain performance on a manually labelled Daraz sample.

On the public review benchmark, Linear SVM achieved:
- Accuracy: 0.946
- Precision: 0.951
- Recall: 0.940
- F1-score: 0.946
- ROC-AUC: 0.987
- PR-AUC: 0.988

Public benchmark performance does not represent Daraz performance.

Cross-domain evaluation demonstrated a substantial domain gap:
- Public model transfer ROC-AUC: 0.579
- Public model transfer F1-score: 0.157
- Daraz-trained TF-IDF and Logistic Regression ROC-AUC: 0.771
- Daraz-trained TF-IDF and Logistic Regression F1-score: 0.488

The limited manually labelled sample and its rating distribution constrain generalization. The results support treating suspicious reviews as risk indicators rather than confirmed fake reviews.

Evidence:
- `figures/04_review_analysis/`
- `fig/daraz_roc.png`
- `fig/daraz_confusion.png`
- `fig/review_models_roc_test.png`
- `review_models_transfer.csv`
- `review_daraz_results.csv`

### 6. Reviewer Graph Analysis

The reviewer graph module investigates groups of reviewers sharing products and potentially coordinated reviewing patterns.

On the synthetic graph benchmark, Louvain with IDF weighting achieved:
- Precision: 0.716
- Recall: 0.662
- F1-score: 0.662
- PR-AUC: 0.648
- Ring recall: 0.591
- Community purity: 0.698

The method outperformed the degree baseline in the benchmark, but weak coordination and camouflage remain challenging.

The real Daraz graph contains 260 reviewers and 23 products. The available data is limited, and the observed graph does not establish fraudulent coordination.

Evidence:
- `figures/05_reviewer_graph/`
- `fig/graph_example_detection.png`
- `fig/graph_f1_by_difficulty.png`
- `fig/graph_real.png`
- `graph_benchmark_test.csv`
- `graph_real_communities.csv`

### 7. Trust Assessment Engine

The trust engine combines available module outputs using reliability-adjusted weights and escalation rules.

It accounts for missing modules instead of interpreting missing information as low risk.

In the simulation evaluation:
- Weighted mean ROC-AUC: 0.909
- Trust engine ROC-AUC: 0.909
- Maximum concern ROC-AUC: 0.915
- Noisy-OR ROC-AUC: 0.888

Module availability experiment:

| Available modules | Trust engine ROC-AUC |
|---|---:|
| One | 0.750 |
| Two | 0.846 |
| Three | 0.916 |
| Four | 0.971 |

The results demonstrate the behavior of the aggregation design under simulated conditions. They do not establish real-world fraud detection performance.

Evidence:
- `figures/06_trust_engine/`
- `figures/07_overall_evaluation/overall_evaluation_dashboard.png`
- `trust_engine_by_modules_available.csv`
- `trust_engine_scenarios.csv`
- `trust_engine_weight_sensitivity.csv`

### 8. Explainability Evidence

The project evaluates explanations against model behavior and known synthetic ground truth where available.

Evidence includes:
- Seller explanation agreement and feature-deletion experiments.
- Product feature-group explanation comparisons.
- Review LIME explanations compared with exact linear-model contributions.

These experiments assess explanation consistency. They do not prove that every explanation is causally correct in real marketplace situations.

Evidence:
- `fig/explain_seller.png`
- `explain_seller_agreement.csv`
- `explain_seller_deletion.csv`
- `explain_product_groups.csv`
- `explain_review_lime.csv`
- `notes_explainability.md`

### 9. Backend, Extension and Security Testing

The existing test evidence records:
- 66 backend tests passed.
- 48 Chrome extension tests passed in a mocked JavaScript test environment.
- 8 security-focused backend tests.
- Extension contract tests covering request handling, reviewer-name minimization and opt-out behavior.

The extension tests use a mocked browser environment. They do not establish compatibility with every live Daraz page.

Security work includes input validation, CORS restrictions, host allow-listing, request body limits and reviewer-data minimization.

Evidence:
- `notes_extension.md`
- `run_logs/`
- Existing backend and extension test reports.

### 10. Limitations

1. Synthetic seller and product datasets cannot establish real-world detection accuracy.
2. The Daraz review sample is limited and does not represent the entire marketplace.
3. Public review datasets have a domain gap compared with Daraz reviews.
4. Real reviewer graph data is limited.
5. Trust engine evaluation is simulation-based.
6. Marketplace page structures and available fields may change.
7. Anomaly scores and risk levels are decision-support signals, not proof of fraud.

### 11. Conclusion

The project demonstrates an integrated marketplace trust-assessment system combining machine learning, NLP, anomaly detection, graph analysis, explainability and a multi-module trust engine.

The experiments provide evidence of model behavior, comparative performance, robustness, system integration and testing. The results must be interpreted according to their respective dataset sources and evaluation settings.

The system is designed to help buyers make more informed decisions by presenting potentially suspicious patterns and supporting evidence, without automatically declaring sellers or reviewers fraudulent.

### 12. Reproducibility and Supporting Evidence

Detailed experimental records are available in:
- `experiment_log.md`
- `FIGURE_INDEX.md`
- `run_logs/`
- Individual CSV result files
- Module-specific technical notes

The report summarizes existing evidence. It does not claim that new model training or system modifications were performed during report preparation.
