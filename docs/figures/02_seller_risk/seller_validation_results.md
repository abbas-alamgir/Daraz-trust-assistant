# Seller Risk Model Validation Results

| features        | model                           |   precision |   recall |    f1 |   roc_auc |   pr_auc |
|:----------------|:--------------------------------|------------:|---------:|------:|----------:|---------:|
| deployable (10) | Majority class                  |       0.000 |    0.000 | 0.000 |     0.500 |    0.121 |
| deployable (10) | Naive Bayes                     |       0.869 |    0.510 | 0.642 |     0.813 |    0.632 |
| deployable (10) | k-NN (k=15)                     |       0.831 |    0.615 | 0.707 |     0.817 |    0.678 |
| deployable (10) | Logistic Regression             |       0.824 |    0.587 | 0.685 |     0.817 |    0.679 |
| deployable (10) | SVM (RBF)                       |       0.783 |    0.625 | 0.695 |     0.805 |    0.677 |
| deployable (10) | Decision Tree                   |       0.882 |    0.644 | 0.744 |     0.832 |    0.661 |
| deployable (10) | Random Forest                   |       0.943 |    0.635 | 0.759 |     0.823 |    0.722 |
| deployable (10) | Gradient Boosting               |       0.957 |    0.644 | 0.770 |     0.833 |    0.720 |
| deployable (10) | Hist Gradient Boosting          |       0.957 |    0.644 | 0.770 |     0.830 |    0.692 |
| deployable (10) | MLP (neural net)                |       0.939 |    0.596 | 0.729 |     0.805 |    0.694 |
| deployable (10) | XGBoost                         |       0.971 |    0.635 | 0.767 |     0.832 |    0.719 |
| deployable (10) | Single-feature rule (pct_4star) |       0.583 |    0.471 | 0.521 |     0.772 |    0.499 |
