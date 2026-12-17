# Seller Risk Model Test Results

| features        | model                           |   precision |   recall |    f1 |   roc_auc |   pr_auc |
|:----------------|:--------------------------------|------------:|---------:|------:|----------:|---------:|
| deployable (10) | Majority class                  |       0.000 |    0.000 | 0.000 |     0.500 |    0.121 |
| deployable (10) | Naive Bayes                     |       0.889 |    0.385 | 0.537 |     0.812 |    0.652 |
| deployable (10) | k-NN (k=15)                     |       0.824 |    0.587 | 0.685 |     0.808 |    0.673 |
| deployable (10) | Logistic Regression             |       0.847 |    0.481 | 0.613 |     0.816 |    0.655 |
| deployable (10) | SVM (RBF)                       |       0.812 |    0.625 | 0.707 |     0.825 |    0.723 |
| deployable (10) | Decision Tree                   |       0.872 |    0.654 | 0.747 |     0.825 |    0.693 |
| deployable (10) | Random Forest                   |       0.957 |    0.644 | 0.770 |     0.821 |    0.741 |
| deployable (10) | Gradient Boosting               |       1.000 |    0.615 | 0.762 |     0.824 |    0.745 |
| deployable (10) | Hist Gradient Boosting          |       0.985 |    0.644 | 0.779 |     0.836 |    0.748 |
| deployable (10) | MLP (neural net)                |       0.930 |    0.510 | 0.658 |     0.821 |    0.703 |
| deployable (10) | XGBoost                         |       1.000 |    0.625 | 0.769 |     0.828 |    0.745 |
| deployable (10) | Single-feature rule (pct_4star) |       0.457 |    0.356 | 0.400 |     0.711 |    0.449 |
