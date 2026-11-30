# Round-2 deep EDA: findings

All numbers come from `scripts/run_eda2.py` (outputs in `results/eda2/`, summary in `results/eda2/summary.json`,
figures `results/figures/eda2_*.png`) and `scripts/run_eda2_experiments.py` (`results/eda2_experiment_log.csv`).
"Test-like rows" = training rows whose prefix length is 90–220 (596,953 rows), the round-1 validation protocol.
"Held-out" = 5-fold whole-sequence CV, folds seed 2210. MI = plug-in mutual information in nats.
The test labels were never read; test features are used only in §8.

## 1. Data shape (`eda2_lengths.png`)

- Train: 6,500 histories, 1,203,963 rows, length 120–250 (mean 185.2, median 185). 4,982 histories are ≤ 220 events.
- Test: 900 prefixes, 138,828 rows, prefix length 90–220 (mean 154.3, median 155) — consistent with uniform 90–220 (mean 155).
- Severity 0/1/2/3: 491,607 / 403,045 / 193,858 / 115,453 rows. Sensors and telemetry are each missing in 1.2–1.6% of rows (mean 1.35%).

## 2. Regimes: warm-up ends around event 50, and 90–220 is homogeneous (`eda2_position_drift.png`, `eda2_class_freq_by_regime.png`)

- Next-event mix in the first 10 events is far from the test-like mix (JS 0.137); JS falls below 0.002 from the 51–60 bin on.
- Inside 90–220 every 10-event bin is within JS 0.00028 of the pooled test-like mix, so one model for the whole window is fine.
- Late rows (> 220) are close to test-like (JS 0.00035); warm-up rows (< 60) are not (JS 0.0123): RECOVERY is 19.1% of next events in warm-up vs 30.7% at 90–220.
- Test-like class mix: RECOVERY 30.7%, MAINTENANCE_CHECK 13.9%, TEMP_WARNING 11.6% … rarest CONTROL_ALERT 0.81%, ROUTINE_CHECK 0.99%, PRESSURE_WARNING 1.31%. Entropy 2.164 nats (class-prior loss 2.1695).

## 3. Recent history: the 3-event context is the sweet spot for count tables (`eda2_ngram_curve.png`, `ngram_heldout.csv`)

| Context | Held-out log loss |
|---|---:|
| none (prior) | 2.1695 |
| last 1 event | 1.7746 |
| last 2 | 1.6752 |
| **last 3** | **1.6446** |
| last 4 | 1.6651 |
| last 5 | 1.7239 |
| last 6 | 1.8024 |
| last 1 / 2 / 3 events + their severities | 1.7687 / 1.6769 / 1.6890 |

These reproduce round-1 B00/B01/B03 exactly (sanity check). Longer tables lose to sparsity, not to lack of signal (see §4).
Severity adds only 0.006 at order 1 and hurts at orders 2–3; given the event type, severity still has 0.709 nats of entropy, but most of that is noise for the next event.

## 4. Information reaches far back (`eda2_lag_mi.png`, `lag_mutual_information.csv`)

MI between the next event and the event k steps back, at test-like rows (shuffled baseline ≈ 0.00015):
lag 1 0.332, lag 5 0.179, lag 10 0.092, lag 20 0.047, lag 30 0.013, lag 50 0.0072, lag 80 0.0038.
Even 50–80 events back the dependence is 25–50× the null. Severity at lag k carries about a third of the event's MI (0.122 at lag 1, 0.012 at lag 20).
→ Long-range structure exists that n-grams cannot use; it is what the GRU and count/recency features capture.

## 5. Runs and repeats are a strong, under-used signal (`eda2_run_length.png`, `run_length_repeat.csv`, `self_transition_rate.csv`)

- Overall P(next = current event) = 0.401 at test-like rows.
- It climbs with the length of the current run: run 1 → 0.247, 2 → 0.484, 3 → 0.629, 4 → 0.714, 5 → 0.759, 6+ → 0.766.
- Self-transition rates differ hugely by type: RECOVERY 0.740, COOLING_FAULT 0.541, TEMP_WARNING 0.381, VIBRATION_WARNING 0.298 vs CONTROL_ALERT 0.024, PRESSURE_WARNING 0.035, ROUTINE_CHECK 0.038.
- Run length alone (capped at 6) has MI 0.066 with the next event.

## 6. Time gaps and sensors add little beyond the event itself (`eda2_gap_by_next.png`, `eda2_sensor_mi.png`)

- Current event: MI 0.393. Current log-gap (deciles): MI 0.0073, conditional on the current event 0.0054. Gap z-score relative to the system's own running gaps: 0.0039.
- Mean log gap *into* an event ranges from −0.266 (COOLING_FAULT) to +0.067 (ROUTINE_CHECK), with SD ≈ 0.80 for every type — gaps are weak class cues.
- Sensors, MI conditional on the current event: vibration_reading 0.032, vibration_probe_b 0.030, coolant_flow 0.029, efficiency_estimate 0.018, temperature_reading 0.018; load/power/pressure/control/acoustic ≤ 0.009.
- Telemetry 1–4 conditional MI ≤ 0.0015 and ambient_index 0.0021 (≈ noise level); missing-value flags ≤ 0.00005. Confirms round 1's choice to drop `noise`.

## 7. Systems and context variables (`eda2_system_mix.png`, `system_heterogeneity.csv`)

- device_family / firmware_channel / operator_group / shift_code: MI with the next event ≤ 0.0012, conditional on the event ≤ 0.0011. Consistent with round-1 A10 (`context` did not help).
- Systems keep only a weak "personality": correlation between a type's share in the first 60 events and its share of next events at 90–220 has median 0.115 (max 0.330 for VIBRATION_WARNING, 0.272 TEMP_WARNING, 0.216 COOLING_FAULT).
- A pure per-system prefix-mix predictor barely beats the prior (best 2.1326 at beta=200 vs 2.1695).

## 8. Train vs test shift: none worth acting on (`eda2_shift.png`, `shift_sensors_ks.csv`, `shift_context.json`)

- Event mix, test prefixes vs train first 220 events: JS 0.000055. Last-event mix vs length-matched train cut points: JS 0.0020.
- Sensor KS statistics ≤ 0.020 (largest: control_signal); some are "significant" only because n is large, and the comparison mixes positions.
- device_family JS 0.00024, firmware_channel 0.00002.
- Adversarial validation (gradient-boosted classifier on per-system aggregates of the first 90 events): **AUC 0.507**. Train and test systems look exchangeable, so whole-sequence CV is a valid stand-in for the test set.

## 9. Where the loss is (`eda2_loss_by_target.png`, `loss_by_target_class.csv`, `rare_class_precursors.csv`)

- 17.0% of test-like next events did not occur in the last 20 events. On those, held-out trigram loss is 3.06 vs 1.35 on the rest, and they produce 31.6% of the total loss.
- By target: CONTROL_ALERT (loss 4.68; 80% unseen in last 20), ROUTINE_CHECK 4.24, PRESSURE_WARNING 4.16, LOAD_DECREASE 3.60, SENSOR_RESET 3.43, vs RECOVERY 0.56.
- The biggest *shares* of loss are the common warning/check classes: MAINTENANCE_CHECK 15.0%, VIBRATION_WARNING 12.0%, TEMP_WARNING 11.4%, RECOVERY 10.4%.
- Rare-class precursors are weak: best lifts are SENSOR_RESET after SENSOR_RESET ×14.8, ROUTINE_CHECK after ROUTINE_CHECK ×3.8, LOAD_DECREASE after LOAD_INCREASE ×3.7, CONTROL_ALERT after CONTROL_ALERT ×3.0.

## 10. Feature-group screening (CV) (`eda2_feature_groups.png`, `results/eda2/feature_group_deltas.csv`)

Baselines rerun on the box reproduce round 1 exactly: trees C02 settings 1.4744 (E2H00), logistic regression T07 1.5307 (E2L00).
Mean paired fold deltas when each group is added alone:

| Group | Trees Δ | LogReg Δ |
|---|---:|---:|
| long_lags | −0.0006 (3/5 folds) | −0.0043 (5/5) |
| severity_lags | −0.0005 (4/5) | −0.0006 (5/5) |
| run_length | +0.0002 (2/5) | −0.0018 (5/5) |
| gap_flags | +0.0001 (3/5) | −0.0001 (4/5) |
| early_mix | +0.0006 (1/5) | −0.0003 (5/5) |
| dynamics | +0.0006 (2/5) | −0.0002 (4/5) |
| ngram_soft | +0.0079 (0/5) | +0.0067 (0/5) |
| long_lags + run_length | −0.0004 (3/5) | — |
| long_lags + run_length + severity_lags | — | −0.0063 (5/5) → 1.5244 |

Trees are saturated on hand features (all |Δ| ≤ fold noise except the harmful `ngram_soft`); logistic regression gains from
explicit long lags and run lengths, which it cannot build from counts itself. None of this approaches the X01 ensemble (1.4265)
or GRU G08 (1.4329). Details and decisions: `eda/FEATURE_RECOMMENDATIONS.md`.
