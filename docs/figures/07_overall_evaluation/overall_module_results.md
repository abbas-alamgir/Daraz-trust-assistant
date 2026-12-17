# Overall Project Evaluation

| module          | evaluation                 | model_or_method                        | primary_metric   |   value |
|:----------------|:---------------------------|:---------------------------------------|:-----------------|--------:|
| Seller risk     | Synthetic seller test set  | Random Forest (10 deployable features) | PR-AUC           |   0.741 |
| Product anomaly | Synthetic listing test set | Isolation Forest                       | PR-AUC           |   0.925 |
| Review analysis | Public review test set     | Linear SVM                             | PR-AUC           |   0.988 |
| Review transfer | Hand-labelled Daraz sample | TF-IDF + Logistic Regression           | ROC-AUC          |   0.771 |
| Reviewer graph  | Synthetic graph benchmark  | Louvain (IDF)                          | F1-score         |   0.662 |
| Trust engine    | Simulation                 | Weighted mean + escalation             | ROC-AUC          |   0.909 |
