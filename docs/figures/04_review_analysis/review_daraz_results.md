# Review Model Transfer Results on Daraz Sample

| approach                        |   roc_auc | auc_ci95   |   pr_auc |   precision |   recall |    f1 |   accuracy |
|:--------------------------------|----------:|:-----------|---------:|------------:|---------:|------:|-----------:|
| A. Public model only (transfer) |     0.579 | 0.49-0.68  |    0.259 |       0.364 |    0.100 | 0.157 |      0.785 |
| B. Rule signals only            |     0.765 | 0.67-0.86  |    0.599 |       0.418 |    0.575 | 0.484 |      0.755 |
| C. Public model + rule signals  |     0.755 | 0.66-0.84  |    0.590 |       0.418 |    0.575 | 0.484 |      0.755 |
| D. TF-IDF + LR trained on Daraz |     0.771 | 0.68-0.85  |    0.494 |       0.476 |    0.500 | 0.488 |      0.790 |
