# Product Feature Ablation Results

| removed                  |   val_pr_auc |   val_roc_auc |   change_pr_auc |
|:-------------------------|-------------:|--------------:|----------------:|
| nothing (all 7 features) |        0.857 |         0.983 |           0.000 |
| price                    |        0.869 |         0.981 |           0.012 |
| specs+description        |        0.544 |         0.704 |          -0.313 |
| images                   |        0.880 |         0.987 |           0.023 |
| claimed discount         |        0.807 |         0.973 |          -0.050 |
