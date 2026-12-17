# Trust Engine Scenario Results

| case                     | assessment            |   score |   information | strong_alarm_from                                            |   seller_concern |   reviews_concern |   product_concern |   graph_concern |
|:-------------------------|:----------------------|--------:|--------------:|:-------------------------------------------------------------|-----------------:|------------------:|------------------:|----------------:|
| clean                    | Low risk              |   0.129 |         0.617 | -                                                            |            0.130 |             0.000 |             0.190 |         nan     |
| suspicious_everything    | Very high risk        |   0.902 |         0.875 | Review analysis, Reviewer-network analysis, Listing analysis |            0.660 |             1.000 |             1.000 |           1.000 |
| bad_seller_only          | Moderate risk         |   0.346 |         0.617 | -                                                            |            0.660 |             0.000 |             0.190 |         nan     |
| manipulated_reviews_only | Moderate risk         |   0.327 |         0.625 | Review analysis                                              |            0.130 |             1.000 |             0.190 |         nan     |
| odd_listing_only         | Moderate risk         |   0.324 |         0.867 | Listing analysis                                             |            0.130 |             0.000 |             1.000 |           0.000 |
| product_page_only        | Insufficient evidence |   0.192 |         0.250 | -                                                            |          nan     |           nan     |             0.190 |         nan     |
