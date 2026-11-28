# Final results

Validation: 5-fold whole-sequence CV, prefix 90-220 (mean ± sd over folds). Test: provided test set, 900 sequences, 95% bootstrap interval; last column is the paired difference to the best selected model.

| name | exp_id | model | role | val_logloss | val_sd | test_logloss | test_ci_low | test_ci_high | test_diff_vs_best |
|---|---|---|---|---|---|---|---|---|---|
| ensemble | X01 | weighted average | selected | 1.4265 | 0.0031 | 1.4519 | 1.3703 | 1.5336 | 0.0000 |
| gru | G08 | GRU | selected | 1.4329 | 0.0032 | 1.4653 | 1.3790 | 1.5573 | 0.0134 |
| boosted_trees | T05 | gradient-boosted trees | selected | 1.4603 | 0.0026 | 1.4721 | 1.3891 | 1.5611 | 0.0201 |
| transformer | R09 | causal Transformer | selected | 1.4692 | 0.0030 | 1.4967 | 1.4058 | 1.5859 | 0.0448 |
| logistic_regression | T07 | logistic regression | selected | 1.5307 | 0.0028 | 1.5296 | 1.4458 | 1.6125 | 0.0776 |
| ngram_3 | B03 | 4-gram (last 3 events) | baseline | 1.6446 | 0.0028 | 1.6714 | 1.5900 | 1.7565 | 0.2194 |
| template_logreg | C00 | logistic regression | baseline | 1.7288 | 0.0020 | 1.7520 | 1.6746 | 1.8305 | 0.3001 |
| previous_event | B01 | 2-gram (last 1 event) | baseline | 1.7746 | 0.0025 | 1.8071 | 1.7310 | 1.8866 | 0.3551 |
| class_prior | B00 | class prior | baseline | 2.1695 | 0.0028 | 2.1714 | 2.1199 | 2.2249 | 0.7195 |
| uniform |  | 1/14 for every class | baseline | 2.6391 |  | 2.6391 | 2.6391 | 2.6391 | 1.1871 |
