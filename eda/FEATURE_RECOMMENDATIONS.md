# Round-2 feature recommendations

Source: `results/eda2_experiment_log.csv`, paired deltas in `results/eda2/feature_group_deltas.csv`, figure
`results/figures/eda2_feature_groups.png`. Protocol: 5-fold whole-sequence CV (seed 2210), scored on prefix 90–220,
leak check passed on every run (120 truncated histories, max |diff| 0). Each group was added **alone** on top of the
round-1 default groups. Baselines were rerun on the box under identical settings and reproduce round 1 exactly:
trees **E2H00 = C02 = 1.4744** (35% row subsample), logistic regression **E2L00 = T07 = 1.5307** (C = 0.1).

Scope / cost limits: screening used C02 settings (35% of rows) for the trees, not T05 (all rows, 1.4603), to keep each
run at ~6–7 min on 8 CPUs; no deep models were run (no GPU on the box).

## Results (Δ = mean paired fold delta; negative = better; fold-delta SD in brackets)

| Group | Trees Δ (vs 1.4744) | folds better | LogReg Δ (vs 1.5307) | folds better |
|---|---:|---:|---:|---:|
| long_lags | −0.0006 (0.0007) | 3/5 | **−0.0043** (0.0003) | 5/5 |
| severity_lags | −0.0005 (0.0005) | 4/5 | −0.0006 (0.0001) | 5/5 |
| run_length | +0.0002 (0.0005) | 2/5 | −0.0018 (0.0002) | 5/5 |
| gap_flags | +0.0001 (0.0009) | 3/5 | −0.0001 (0.0001) | 4/5 |
| early_mix | +0.0006 (0.0005) | 1/5 | −0.0003 (0.0001) | 5/5 |
| dynamics | +0.0006 (0.0009) | 2/5 | −0.0002 (0.0001) | 4/5 |
| ngram_soft | **+0.0079** (0.0007) | 0/5 | **+0.0067** (0.0009) | 0/5 |
| combo: long_lags + run_length | −0.0004 (0.0006) | 3/5 | — | — |
| combo: long_lags + run_length + severity_lags | — | — | **−0.0063** (0.0005) → 1.5244 | 5/5 |

For reference: round-1 X01 ensemble 1.4265; single models GRU G08 1.4329, trees T05 1.4603, Transformer R09 1.4692, LogReg T07 1.5307.

## Recommendations

1. **Trees: keep the round-1 feature set.** No group moves C02 by more than its fold noise (|Δ| ≤ 0.0006 with SD up to 0.0009).
   `long_lags` and `severity_lags` are the only consistently non-negative ones; they are optional, cheap, and worth one confirmation
   run at T05 settings (all rows) together, but do not expect more than ~0.001. Tree-side feature engineering looks saturated.
2. **Logistic regression: adopt `long_lags + run_length + severity_lags`** (1.5307 → 1.5244, 5/5 folds). LogReg had weight 0.0 in X01,
   so this matters for the report's classical-model comparison more than for the ensemble.
3. **Drop `ngram_soft`** as implemented: n-gram tables fitted on the same rows the model trains on are over-trusted (in-sample probabilities),
   +0.007–0.008 for both models. If revisited, fit the tables out-of-fold inside the training split (cross-fitting).
4. **Drop `gap_flags`, `dynamics`, `early_mix`** — consistent with EDA (§6–7 of FINDINGS): gaps (CMI 0.005), sensor dynamics and system
   "personality" (early-vs-later share correlation median 0.115) carry little beyond the round-1 groups.
5. **Where the remaining gains are likely:** sequence models, not features. EDA shows dependence 50–80 events back (MI 25–50× null),
   strong run/repeat structure (P(repeat) 0.25 → 0.77 with run length), and 31.6% of loss on next events unseen in the last 20 events.
   Priorities for the GPU queue: longer GRU context/hidden state experiments, explicit run-length / long-lag inputs to the token embedding,
   and class-aware weighting or loss analysis for the rare "novel" events (CONTROL_ALERT, ROUTINE_CHECK, PRESSURE_WARNING).
6. **No shift correction needed** (adversarial AUC 0.507); keep whole-sequence CV as the selection criterion. Optionally drop warm-up
   targets (< 50 events, JS 0.137 → < 0.002 after event 50) only if a controlled run confirms it — round-1 T06 (drop < 60) hurt the trees.
