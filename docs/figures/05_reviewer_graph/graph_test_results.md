# Reviewer Graph Benchmark Test Results

| method                                        |   min_shared |   tau |   precision |   recall |    f1 |   pr_auc |   ring_recall |   community_purity |
|:----------------------------------------------|-------------:|------:|------------:|---------:|------:|---------:|--------------:|-------------------:|
| Degree (products per reviewer)                |      nan     | 4.000 |       0.364 |    0.736 | 0.475 |    0.397 |       nan     |            nan     |
| Co-review neighbours (no community detection) |        3.000 | 3.000 |       0.526 |    0.563 | 0.528 |    0.484 |       nan     |            nan     |
| Connected components (IDF)                    |        4.000 | 0.050 |       0.628 |    0.438 | 0.486 |    0.425 |         0.360 |              0.577 |
| Louvain (IDF)                                 |        3.000 | 0.300 |       0.716 |    0.662 | 0.662 |    0.648 |         0.591 |              0.698 |
| Louvain (no IDF, shared count)                |        3.000 | 1.000 |       0.648 |    0.644 | 0.620 |    0.618 |         0.571 |              0.624 |
| Label propagation (IDF)                       |        3.000 | 0.500 |       0.761 |    0.570 | 0.612 |    0.634 |         0.515 |              0.765 |
