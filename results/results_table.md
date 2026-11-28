# Results (validation: 5-fold whole-sequence CV, scored at prefix length 90-220)

Leak check: 52/52 runs passed

## Best run per model family

| family | exp | val log loss | setup |
|---|---|---|---|
| class prior | B00 | 2.1695 ± 0.0028 | event_type history only |
| previous-event table | B01 | 1.7746 ± 0.0025 | event_type history only |
| n-gram, last 3 events | B03 | 1.6446 ± 0.0028 | event_type history only |
| logistic regression, current row (template) | C00 | 1.7288 ± 0.0020 | current row only: event, raw measurements, context, noise (template-equivalent) |
| logistic regression, engineered features | T07 | 1.5307 ± 0.0028 | C01, C 0.1 |
| gradient-boosted trees | T05 | 1.4603 ± 0.0026 | C02, all training rows (no subsample) |
| causal Transformer | R09 | 1.4692 ± 0.0030 | D02, lr 3e-3 + context last 20 events (R07+E16 combined) |
| GRU | G08 | 1.4329 ± 0.0032 | D01, 50 epochs |
| ensemble | X01 | 1.4265 ± 0.0031 | weights fitted on out-of-fold predictions |

## Classical tuning: paired difference vs reference run

| exp | change | val log loss | ref | Δ vs ref | sd of Δ | folds worse |
|---|---|---|---|---|---|---|
| T01 | C02, learning_rate 0.05 | 1.4704 | C02 | -0.0040 | 0.0007 | 0/5 |
| T02 | C02, max_leaf_nodes 15 | 1.4734 | C02 | -0.0010 | 0.0005 | 0/5 |
| T03 | C02, max_leaf_nodes 63 | 1.4776 | C02 | +0.0032 | 0.0009 | 5/5 |
| T04 | C02, min_samples_leaf 400 | 1.4738 | C02 | -0.0006 | 0.0008 | 0/5 |
| T06 | C02, drop warm-up rows (event_index < 60) from training | 1.4813 | C02 | +0.0069 | 0.0006 | 5/5 |
| T08 | C01, C 10 | 1.5308 | C01 | +0.0000 | 0.0001 | 1/5 |
| T05 | C02, all training rows (no subsample) | 1.4603 | C02 | -0.0141 | 0.0008 | 0/5 |
| T07 | C01, C 0.1 | 1.5307 | C01 | -0.0001 | 0.0001 | 0/5 |

## Classical ablations: paired difference vs reference run

| exp | change | val log loss | ref | Δ vs ref | sd of Δ | folds worse |
|---|---|---|---|---|---|---|
| A01 | C02 without 'event' | 1.4747 | C02 | +0.0003 | 0.0006 | 3/5 |
| A02 | C02 without 'lags' | 1.4742 | C02 | -0.0002 | 0.0006 | 2/5 |
| A03 | C02 without 'measurements' | 1.4752 | C02 | +0.0008 | 0.0007 | 4/5 |
| A04 | C02 without 'trends' | 1.4797 | C02 | +0.0053 | 0.0010 | 5/5 |
| A05 | C02 without 'system_norm' | 1.4740 | C02 | -0.0004 | 0.0006 | 1/5 |
| A06 | C02 without 'history_counts' | 1.5016 | C02 | +0.0272 | 0.0010 | 5/5 |
| A07 | C02 without 'history_since' | 1.4923 | C02 | +0.0179 | 0.0006 | 5/5 |
| A08 | C02 without 'timing' | 1.4843 | C02 | +0.0099 | 0.0004 | 5/5 |
| A09 | C02 without 'position' | 1.4747 | C02 | +0.0003 | 0.0008 | 3/5 |
| A10 | C02 plus 'context' | 1.4746 | C02 | +0.0002 | 0.0007 | 3/5 |
| A11 | C02 plus 'noise' | 1.4749 | C02 | +0.0005 | 0.0005 | 4/5 |
| A12 | C02, spikes kept (no spike removal) | 1.4747 | C02 | +0.0003 | 0.0006 | 4/5 |
| A13 | C02, median imputation instead of carry-forward | 1.4749 | C02 | +0.0005 | 0.0004 | 5/5 |

## GRU tuning: paired difference vs reference run

| exp | change | val log loss | ref | Δ vs ref | sd of Δ | folds worse |
|---|---|---|---|---|---|---|
| G01 | D01, d=64 | 1.4685 | D01 | +0.0291 | 0.0005 | 5/5 |
| G02 | D01, d=256 | 1.4365 | D01 | -0.0029 | 0.0006 | 0/5 |
| G07 | D01, lr 3e-3 | 1.4342 | D01 | -0.0052 | 0.0006 | 0/5 |
| G09 | D01, d=256 + lr 3e-3 + 50 epochs (G02+G07+G08 combined) | 1.4550 | D01 | +0.0156 | 0.0017 | 5/5 |
| G08 | D01, 50 epochs | 1.4329 | D01 | -0.0065 | 0.0014 | 0/5 |

## Transformer tuning: paired difference vs reference run

| exp | change | val log loss | ref | Δ vs ref | sd of Δ | folds worse |
|---|---|---|---|---|---|---|
| R04 | D02, d=256 | 1.4974 | D02 | +0.0064 | 0.0029 | 5/5 |
| R07 | D02, lr 3e-3 | 1.4833 | D02 | -0.0077 | 0.0010 | 0/5 |
| R08 | D02, 50 epochs | 1.4911 | D02 | +0.0001 | 0.0017 | 3/5 |
| R09 | D02, lr 3e-3 + context last 20 events (R07+E16 combined) | 1.4692 | D02 | -0.0218 | 0.0021 | 0/5 |

## Deep input / context ablations: paired difference vs reference run

| exp | change | val log loss | ref | Δ vs ref | sd of Δ | folds worse |
|---|---|---|---|---|---|---|
| E01 | D01 without sensor measurements | 1.4543 | D01 | +0.0149 | 0.0009 | 5/5 |
| E02 | D01 without time gaps | 1.4544 | D01 | +0.0150 | 0.0006 | 5/5 |
| E04 | D01 events + severity only | 1.4686 | D01 | +0.0292 | 0.0003 | 5/5 |
| E05 | D01, warm-up targets (event_index < 60) excluded from the loss | 1.4439 | D01 | +0.0045 | 0.0006 | 5/5 |
| E15 | D02, context limited to last 5 events | 1.5184 | D02 | +0.0274 | 0.0019 | 5/5 |
| E16 | D02, context limited to last 20 events | 1.4751 | D02 | -0.0159 | 0.0014 | 0/5 |
| E17 | D02, context limited to last 50 events | 1.4930 | D02 | +0.0020 | 0.0003 | 5/5 |

## Seed variation

| exp | runs | mean val log loss | sd across seeds |
|---|---|---|---|
| G08 | 2 | 1.4329 | 0.0000 |
| R09 | 3 | 1.4700 | 0.0007 |

## All runs

| exp | model | setup | val log loss |
|---|---|---|---|
| C02 | gradient-boosted trees | engineered features (default groups) | 1.4744 ± 0.0021 |
| T01 | gradient-boosted trees | C02, learning_rate 0.05 | 1.4704 ± 0.0025 |
| T02 | gradient-boosted trees | C02, max_leaf_nodes 15 | 1.4734 ± 0.0023 |
| T03 | gradient-boosted trees | C02, max_leaf_nodes 63 | 1.4776 ± 0.0025 |
| T04 | gradient-boosted trees | C02, min_samples_leaf 400 | 1.4738 ± 0.0024 |
| C01 | logistic regression | engineered features (default groups) | 1.5308 ± 0.0028 |
| D01 | GRU | 2-layer GRU, d=128 | 1.4394 ± 0.0024 |
| D02 | causal Transformer | 4-layer causal Transformer, d=128, 4 heads | 1.4910 ± 0.0019 |
| T06 | gradient-boosted trees | C02, drop warm-up rows (event_index < 60) from training | 1.4813 ± 0.0024 |
| T08 | logistic regression | C01, C 10 | 1.5308 ± 0.0028 |
| A01 | gradient-boosted trees | C02 without 'event' | 1.4747 ± 0.0024 |
| A02 | gradient-boosted trees | C02 without 'lags' | 1.4742 ± 0.0021 |
| G01 | GRU | D01, d=64 | 1.4685 ± 0.0024 |
| B01 | 2-gram (last 1 event) | event_type history only | 1.7746 ± 0.0025 |
| B02 | 3-gram (last 2 events) | event_type history only | 1.6752 ± 0.0037 |
| B03 | 4-gram (last 3 events) | event_type history only | 1.6446 ± 0.0028 |
| B04 | 5-gram (last 4 events) | event_type history only | 1.6651 ± 0.0033 |
| B05 | 6-gram (last 5 events) | event_type history only | 1.7239 ± 0.0038 |
| A03 | gradient-boosted trees | C02 without 'measurements' | 1.4752 ± 0.0023 |
| A04 | gradient-boosted trees | C02 without 'trends' | 1.4797 ± 0.0025 |
| A05 | gradient-boosted trees | C02 without 'system_norm' | 1.4740 ± 0.0020 |
| A06 | gradient-boosted trees | C02 without 'history_counts' | 1.5016 ± 0.0019 |
| G02 | GRU | D01, d=256 | 1.4365 ± 0.0027 |
| A07 | gradient-boosted trees | C02 without 'history_since' | 1.4923 ± 0.0024 |
| A08 | gradient-boosted trees | C02 without 'timing' | 1.4843 ± 0.0023 |
| A09 | gradient-boosted trees | C02 without 'position' | 1.4747 ± 0.0022 |
| A10 | gradient-boosted trees | C02 plus 'context' | 1.4746 ± 0.0025 |
| G07 | GRU | D01, lr 3e-3 | 1.4342 ± 0.0025 |
| A11 | gradient-boosted trees | C02 plus 'noise' | 1.4749 ± 0.0025 |
| A12 | gradient-boosted trees | C02, spikes kept (no spike removal) | 1.4747 ± 0.0026 |
| A13 | gradient-boosted trees | C02, median imputation instead of carry-forward | 1.4749 ± 0.0021 |
| R04 | causal Transformer | D02, d=256 | 1.4974 ± 0.0031 |
| R07 | causal Transformer | D02, lr 3e-3 | 1.4833 ± 0.0013 |
| R08 | causal Transformer | D02, 50 epochs | 1.4911 ± 0.0030 |
| E01 | GRU | D01 without sensor measurements | 1.4543 ± 0.0026 |
| E02 | GRU | D01 without time gaps | 1.4544 ± 0.0024 |
| E04 | GRU | D01 events + severity only | 1.4686 ± 0.0025 |
| E05 | GRU | D01, warm-up targets (event_index < 60) excluded from the loss | 1.4439 ± 0.0029 |
| E15 | causal Transformer | D02, context limited to last 5 events | 1.5184 ± 0.0034 |
| E16 | causal Transformer | D02, context limited to last 20 events | 1.4751 ± 0.0027 |
| E17 | causal Transformer | D02, context limited to last 50 events | 1.4930 ± 0.0017 |
| G09 | GRU | D01, d=256 + lr 3e-3 + 50 epochs (G02+G07+G08 combined) | 1.4550 ± 0.0023 |
| R09 | causal Transformer | D02, lr 3e-3 + context last 20 events (R07+E16 combined) | 1.4692 ± 0.0030 |
| B00 | class prior | event_type history only | 2.1695 ± 0.0028 |
| C00 | logistic regression | current row only: event, raw measurements, context, noise (template-equivalent) | 1.7288 ± 0.0020 |
| T05 | gradient-boosted trees | C02, all training rows (no subsample) | 1.4603 ± 0.0026 |
| T07 | logistic regression | C01, C 0.1 | 1.5307 ± 0.0028 |
| G08 | GRU | D01, 50 epochs | 1.4329 ± 0.0032 |
| G08-s1 | GRU | D01, 50 epochs | 1.4329 ± 0.0024 |
| R09-s1 | causal Transformer | D02, lr 3e-3 + context last 20 events (R07+E16 combined) | 1.4704 ± 0.0028 |
| R09-s2 | causal Transformer | D02, lr 3e-3 + context last 20 events (R07+E16 combined) | 1.4703 ± 0.0012 |
| X01 | weighted average of gru + transformer + boosted_trees + logistic_regression | weights fitted on out-of-fold predictions | 1.4265 ± 0.0031 |
