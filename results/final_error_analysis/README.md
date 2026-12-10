# Final ensemble error analysis

## Scope and protocol

This is a post-selection analysis of the **exact saved final predictions on 900 held-out test systems**. Each system contributes one next-event prediction. The model selection, member predictions and ensemble weights are fixed before this analysis. No training, tuning, reweighting or recalibration is performed.

The existing `notebooks/02_error_analysis.ipynb` analyses GRU/trees on training-data out-of-fold predictions. This complementary analysis evaluates the actual final ensemble on the independent test histories; its numbers must not be described as validation results.

Saved ensemble weights (rounded in the experiment log): GRU 65.41%, Transformer 10.67%, Trees 23.92%, Logistic regression 0.00%.

All log-loss gains below are **comparator loss minus ensemble loss**: positive means the ensemble helps. Intervals use 5,000 paired bootstrap draws of complete test systems (seed 2210). They describe test-sample uncertainty conditional on the fitted models, not variation from retraining. Subgroup intervals are pointwise and exploratory, without multiple-comparison correction. Use these results to describe the frozen system, not to select a revised model on test labels.

## Main findings

- **The ensemble's benefit is uneven.** It improves 405/900 histories, with an average gain of 0.0978 nats on those histories. It worsens 495/900, with an average cost of 0.0556. The larger improvements outweigh the more frequent regressions.
- **Blending softens some expensive GRU mistakes.** On the 26 histories where the GRU gave the true event at most 1% probability, mean loss falls from 5.434 to 5.234. Where the GRU gave the true event over 50% probability (n=340), loss changes from 0.302 to 0.313. This is a retrospective description of the averaging trade-off, not a label-free decision rule.
- **There are class-specific trade-offs.** EMERGENCY_STOP has a mean gain of 0.134 nats (n=34, pointwise 95% interval [0.029, 0.262]). COOLING_ACTIVATED has a gain of -0.049 (n=36, [-0.094, -0.001]), so blending hurts it on this test sample. The ensemble improves average log loss without improving every class.
- **Disagreement identifies harder histories in this sample.** Mean ensemble loss is 1.956 when active members disagree (n=191), versus 1.316 when they agree (n=709). Agreement is not proof of correctness: the models can share the same blind spot.
- **Some of the largest losses occur when rare events receive very low probability.** The largest saved loss is PRESSURE_WARNING in TE00011, assigned probability 0.00096. The last eight observed events and member probabilities are recorded below and in the case tables. A rare event occurring does not, by itself, establish that its predicted probability was incorrectly estimated.
- **Calibration is a separate question.** Ensemble Brier score is 0.5949 versus 0.5994 for the GRU, while top-label ECE is 0.0455 versus 0.0404. Brier score measures overall probability quality, including both calibration and resolution. Its improvement alone does not establish better calibration, and the ECE difference is descriptive rather than a significance test.

## 1. Overall performance and the effect of blending

The ensemble's log loss is **1.4519**, versus **1.4653** for the GRU. The paired improvement is **0.0134** nats (95% interval [0.0049, 0.0225]). It assigns more probability to the true event on 405/900 histories and less on 495/900. A positive mean gain therefore does not mean every individual prediction improves.

| model | log_loss | loss_ci_low | loss_ci_high | accuracy | brier |
|---|---|---|---|---|---|
| ensemble | 1.4519 | 1.3676 | 1.5377 | 0.5722 | 0.5949 |
| gru | 1.4653 | 1.3799 | 1.5543 | 0.5633 | 0.5994 |
| transformer | 1.4967 | 1.4083 | 1.5890 | 0.5433 | 0.6087 |
| boosted_trees | 1.4721 | 1.3866 | 1.5609 | 0.5622 | 0.5988 |
| logistic_regression | 1.5296 | 1.4477 | 1.6147 | 0.5378 | 0.6170 |

| model | gain_from_ensemble | gain_ci_low | gain_ci_high | top1_errors_corrected | top1_errors_introduced |
|---|---|---|---|---|---|
| gru | 0.0134 | 0.0049 | 0.0225 | 17 | 9 |
| transformer | 0.0448 | 0.0244 | 0.0658 | 46 | 20 |
| boosted_trees | 0.0201 | 0.0032 | 0.0385 | 26 | 17 |
| logistic_regression | 0.0776 | 0.0495 | 0.1061 | 64 | 33 |

Relative to the GRU, blending corrects 17 top-1 errors and introduces 9. Top-1 changes are supplementary: the graded metric measures the whole probability distribution, including changes that leave the most likely class unchanged.

![Paired gains and regressions](paired_gains.png)

The following agreement groups use the top-1 predictions of members with non-negligible frozen weights. Agreement is computed without consulting the true next event.

| group | n | ensemble | gru | gain_vs_gru | gain_ci_low | gain_ci_high |
|---|---|---|---|---|---|---|
| all active members agree | 709 | 1.3161 | 1.3264 | 0.0103 | 0.0020 | 0.0189 |
| active members disagree | 191 | 1.9563 | 1.9812 | 0.0249 | 0.0007 | 0.0527 |

## 2. Which classes account for the loss?

The three largest loss contributors are MAINTENANCE_CHECK, VIBRATION_WARNING, TEMP_WARNING. Together they account for 37.7% of ensemble loss and 35.1% of test histories. Loss contribution combines frequency and difficulty; mean class loss measures difficulty when that class occurs.

| class | n | ensemble | gru | boosted_trees | loss_share | gain_vs_gru | gain_ci_low | gain_ci_high |
|---|---|---|---|---|---|---|---|---|
| MAINTENANCE_CHECK | 123 | 1.5764 | 1.5829 | 1.6044 | 0.1484 | 0.0064 | -0.0134 | 0.0292 |
| VIBRATION_WARNING | 102 | 1.6628 | 1.6899 | 1.6577 | 0.1298 | 0.0271 | 0.0064 | 0.0519 |
| TEMP_WARNING | 91 | 1.4242 | 1.4415 | 1.3941 | 0.0992 | 0.0174 | -0.0015 | 0.0370 |
| COMPONENT_REPLACED | 50 | 2.3741 | 2.3850 | 2.4393 | 0.0908 | 0.0109 | -0.0235 | 0.0459 |
| RECOVERY | 283 | 0.4158 | 0.4251 | 0.4149 | 0.0900 | 0.0093 | 0.0010 | 0.0183 |
| COOLING_FAULT | 90 | 1.1443 | 1.1492 | 1.1934 | 0.0788 | 0.0049 | -0.0263 | 0.0432 |
| EMERGENCY_STOP | 34 | 2.7132 | 2.8474 | 2.7137 | 0.0706 | 0.1342 | 0.0287 | 0.2622 |
| COOLING_ACTIVATED | 36 | 2.4632 | 2.4138 | 2.6413 | 0.0679 | -0.0493 | -0.0938 | -0.0008 |
| LOAD_INCREASE | 29 | 2.2917 | 2.3181 | 2.2229 | 0.0509 | 0.0264 | -0.0015 | 0.0551 |
| LOAD_DECREASE | 18 | 3.2995 | 3.3590 | 3.2227 | 0.0454 | 0.0596 | 0.0036 | 0.1203 |
| PRESSURE_WARNING | 12 | 4.2185 | 4.2002 | 4.3558 | 0.0387 | -0.0182 | -0.1117 | 0.0862 |
| ROUTINE_CHECK | 14 | 3.6133 | 3.5444 | 3.8531 | 0.0387 | -0.0689 | -0.1209 | -0.0149 |
| SENSOR_RESET | 12 | 3.5510 | 3.5725 | 3.6615 | 0.0326 | 0.0215 | -0.0756 | 0.1468 |
| CONTROL_ALERT | 6 | 3.9485 | 3.8843 | 4.1323 | 0.0181 | -0.0642 | -0.1450 | 0.0205 |

![Class contributions and paired gains](per_class.png)

Classes with fewer than 20 test examples: LOAD_DECREASE (n=18), PRESSURE_WARNING (n=12), ROUTINE_CHECK (n=14), SENSOR_RESET (n=12), CONTROL_ALERT (n=6). Treat their individual rankings and apparent gains cautiously.

`per_class.csv` also records recall, median probability assigned to the true class, and predicted versus observed prevalence. `confusion.csv` gives top-1 confusion rates normalized within each true class.

## 3. Situations visible in the observed prefix

These slices use only information available before the predicted event: recent recoveries/cooling faults, time in event steps since a replacement, prefix length and device family. Counts and paired intervals are included, so a dramatic small-group result is not mistaken for a reliable general pattern.

For example, mean ensemble loss is 1.113 at 1–5 events after a replacement (n=175), compared with 1.564 at 21 or more (n=383). The 'never replaced' group contains only 3 histories and cannot support a strong conclusion. The test sample does not show a strictly decreasing loss as recent recovery counts increase; the larger GRU validation study's qualitative findings should not simply be copied onto the final ensemble.

![Error by observed situation](situations.png)

| slice | group | n | ensemble | gru | boosted_trees | gain_vs_gru | gain_ci_low | gain_ci_high |
|---|---|---|---|---|---|---|---|---|
| recoveries_in_last_10 | 0 | 359 | 1.5966 | 1.6169 | 1.6136 | 0.0202 | 0.0061 | 0.0353 |
| recoveries_in_last_10 | 1-3 | 158 | 1.4662 | 1.4755 | 1.4952 | 0.0093 | -0.0119 | 0.0354 |
| recoveries_in_last_10 | 8-10 | 138 | 1.3925 | 1.4034 | 1.4177 | 0.0109 | -0.0094 | 0.0362 |
| recoveries_in_last_10 | 4-7 | 245 | 1.2642 | 1.2717 | 1.2803 | 0.0075 | -0.0049 | 0.0206 |
| cooling_faults_in_last_5 | 4-5 | 41 | 1.3304 | 1.3368 | 1.3669 | 0.0063 | -0.0234 | 0.0357 |
| cooling_faults_in_last_5 | 1 | 70 | 1.5694 | 1.5810 | 1.6044 | 0.0117 | -0.0188 | 0.0462 |
| cooling_faults_in_last_5 | 0 | 728 | 1.4639 | 1.4769 | 1.4847 | 0.0131 | 0.0037 | 0.0232 |
| cooling_faults_in_last_5 | 2-3 | 61 | 1.2564 | 1.2805 | 1.2402 | 0.0241 | -0.0104 | 0.0646 |
| events_since_replacement | 21+ | 383 | 1.5643 | 1.5798 | 1.5785 | 0.0155 | 0.0029 | 0.0295 |
| events_since_replacement | 1-5 | 175 | 1.1128 | 1.1362 | 1.1068 | 0.0233 | 0.0056 | 0.0425 |
| events_since_replacement | 6-20 | 298 | 1.5106 | 1.5159 | 1.5511 | 0.0053 | -0.0087 | 0.0212 |
| events_since_replacement | never | 3 | 1.5091 | 1.4597 | 1.8005 | -0.0494 | -0.2164 | 0.0586 |
| events_since_replacement | 0 | 41 | 1.4194 | 1.4346 | 1.4383 | 0.0151 | -0.0341 | 0.0904 |
| prefix_length | <=110 | 140 | 1.2964 | 1.3186 | 1.3212 | 0.0222 | -0.0030 | 0.0519 |
| prefix_length | 111-140 | 223 | 1.4582 | 1.4534 | 1.5041 | -0.0048 | -0.0176 | 0.0079 |
| prefix_length | 141-170 | 190 | 1.5273 | 1.5437 | 1.5422 | 0.0164 | -0.0021 | 0.0382 |
| prefix_length | >200 | 125 | 1.6003 | 1.6172 | 1.6063 | 0.0168 | -0.0034 | 0.0394 |
| prefix_length | 171-200 | 222 | 1.3957 | 1.4174 | 1.3994 | 0.0216 | 0.0044 | 0.0410 |
| device_family | F3 | 247 | 1.4089 | 1.4183 | 1.4392 | 0.0094 | -0.0063 | 0.0267 |
| device_family | F0 | 223 | 1.3785 | 1.3915 | 1.3813 | 0.0130 | -0.0016 | 0.0292 |
| device_family | F2 | 221 | 1.5311 | 1.5445 | 1.5517 | 0.0134 | -0.0018 | 0.0297 |
| device_family | F1 | 209 | 1.4974 | 1.5160 | 1.5236 | 0.0186 | -0.0025 | 0.0427 |

The groups overlap across different slice definitions. These are descriptive associations, not independent experiments or evidence that a particular recent event causes the prediction error.

## 4. Costly errors and representative histories

The worst 1% of ensemble predictions contribute 4.1% of its loss; the worst 5% contribute 16.8%. On 27 histories, the true event receives under 1% probability.

| model | worst_1pct_loss_share | worst_5pct_loss_share | n_true_probability_below_1pct | loss_share_true_probability_below_1pct |
|---|---|---|---|---|
| ensemble | 0.0411 | 0.1681 | 27 | 0.1089 |
| gru | 0.0429 | 0.1703 | 26 | 0.1071 |
| transformer | 0.0437 | 0.1748 | 33 | 0.1354 |
| boosted_trees | 0.0400 | 0.1694 | 30 | 0.1203 |
| logistic_regression | 0.0373 | 0.1551 | 23 | 0.0865 |

This next table is explicitly **retrospective**: groups depend on the probability the GRU assigned to the event that actually occurred. It shows whether blending softens costly GRU misses; it is not a deployable rule for knowing when the GRU will be wrong.

| group | n | ensemble | gru | gain_vs_gru | gain_ci_low | gain_ci_high |
|---|---|---|---|---|---|---|
| >50% | 340 | 0.3125 | 0.3020 | -0.0105 | -0.0148 | -0.0064 |
| 1-5% | 103 | 3.6340 | 3.7021 | 0.0682 | 0.0318 | 0.1080 |
| 5-20% | 191 | 2.2131 | 2.2380 | 0.0249 | 0.0068 | 0.0435 |
| <=1% | 26 | 5.2338 | 5.4344 | 0.2006 | 0.0398 | 0.3802 |
| 20-50% | 240 | 1.1142 | 1.1086 | -0.0056 | -0.0166 | 0.0054 |

### Largest remaining ensemble losses

Examples are selected by the stated numerical criterion, not by visual appeal.

**TE00011 — prefix length 163; true next event: PRESSURE_WARNING.**

Recent observed events: LOAD_INCREASE → PRESSURE_WARNING → COMPONENT_REPLACED → TEMP_WARNING → TEMP_WARNING → TEMP_WARNING → COOLING_ACTIVATED → VIBRATION_WARNING

Ensemble top three: TEMP_WARNING 0.439; MAINTENANCE_CHECK 0.246; EMERGENCY_STOP 0.157. Probability of the true event: 0.00096. Ensemble loss 6.945; GRU loss 7.232; paired gain +0.287.

Member probabilities for the true event: GRU **0.07%**, Transformer **0.05%**, Trees **0.18%**.

**Interpretation:** The largest weighted upward contribution relative to the GRU comes from the boosted-tree model. Blending softens this GRU miss, changing the true-event probability from 0.07% to 0.10%. The ensemble's top-1 prediction remains wrong; the log-loss improvement comes from assigning more probability to the event that occurred.

**TE01410 — prefix length 167; true next event: SENSOR_RESET.**

Recent observed events: TEMP_WARNING → TEMP_WARNING → TEMP_WARNING → MAINTENANCE_CHECK → TEMP_WARNING → TEMP_WARNING → VIBRATION_WARNING → MAINTENANCE_CHECK

Ensemble top three: MAINTENANCE_CHECK 0.324; COOLING_FAULT 0.256; TEMP_WARNING 0.235. Probability of the true event: 0.00116. Ensemble loss 6.757; GRU loss 7.046; paired gain +0.289.

Member probabilities for the true event: GRU **0.09%**, Transformer **0.10%**, Trees **0.20%**.

**Interpretation:** The largest weighted upward contribution relative to the GRU comes from the boosted-tree model. Blending softens this GRU miss, changing the true-event probability from 0.09% to 0.12%. The ensemble's top-1 prediction remains wrong; the log-loss improvement comes from assigning more probability to the event that occurred.

**TE00539 — prefix length 107; true next event: COOLING_FAULT.**

Recent observed events: TEMP_WARNING → LOAD_INCREASE → MAINTENANCE_CHECK → LOAD_DECREASE → TEMP_WARNING → TEMP_WARNING → MAINTENANCE_CHECK → COMPONENT_REPLACED

Ensemble top three: TEMP_WARNING 0.293; COOLING_ACTIVATED 0.265; RECOVERY 0.167. Probability of the true event: 0.00234. Ensemble loss 6.058; GRU loss 7.246; paired gain +1.188.

Member probabilities for the true event: GRU **0.07%**, Transformer **0.11%**, Trees **0.73%**.

**Interpretation:** The largest weighted upward contribution relative to the GRU comes from the boosted-tree model. Blending softens this GRU miss, changing the true-event probability from 0.07% to 0.23%. The ensemble's top-1 prediction remains wrong; the log-loss improvement comes from assigning more probability to the event that occurred.

### Largest improvements over the GRU

Examples are selected by the stated numerical criterion, not by visual appeal.

**TE01721 — prefix length 178; true next event: EMERGENCY_STOP.**

Recent observed events: CONTROL_ALERT → MAINTENANCE_CHECK → VIBRATION_WARNING → TEMP_WARNING → TEMP_WARNING → TEMP_WARNING → COOLING_ACTIVATED → TEMP_WARNING

Ensemble top three: TEMP_WARNING 0.332; COOLING_ACTIVATED 0.314; COOLING_FAULT 0.119. Probability of the true event: 0.02493. Ensemble loss 3.692; GRU loss 5.075; paired gain +1.383.

Member probabilities for the true event: GRU **0.63%**, Transformer **1.72%**, Trees **7.95%**.

**Interpretation:** The largest weighted upward contribution relative to the GRU comes from the boosted-tree model. Blending softens this GRU miss, changing the true-event probability from 0.63% to 2.49%. The ensemble's top-1 prediction remains wrong; the log-loss improvement comes from assigning more probability to the event that occurred.

**TE00539 — prefix length 107; true next event: COOLING_FAULT.**

Recent observed events: TEMP_WARNING → LOAD_INCREASE → MAINTENANCE_CHECK → LOAD_DECREASE → TEMP_WARNING → TEMP_WARNING → MAINTENANCE_CHECK → COMPONENT_REPLACED

Ensemble top three: TEMP_WARNING 0.293; COOLING_ACTIVATED 0.265; RECOVERY 0.167. Probability of the true event: 0.00234. Ensemble loss 6.058; GRU loss 7.246; paired gain +1.188.

Member probabilities for the true event: GRU **0.07%**, Transformer **0.11%**, Trees **0.73%**.

**Interpretation:** The largest weighted upward contribution relative to the GRU comes from the boosted-tree model. Blending softens this GRU miss, changing the true-event probability from 0.07% to 0.23%. The ensemble's top-1 prediction remains wrong; the log-loss improvement comes from assigning more probability to the event that occurred.

**TE01105 — prefix length 146; true next event: EMERGENCY_STOP.**

Recent observed events: RECOVERY → RECOVERY → MAINTENANCE_CHECK → RECOVERY → RECOVERY → RECOVERY → RECOVERY → RECOVERY

Ensemble top three: RECOVERY 0.925; COMPONENT_REPLACED 0.024; MAINTENANCE_CHECK 0.013. Probability of the true event: 0.01268. Ensemble loss 4.368; GRU loss 5.540; paired gain +1.172.

Member probabilities for the true event: GRU **0.39%**, Transformer **4.24%**, Trees **2.33%**.

**Interpretation:** The largest weighted upward contribution relative to the GRU comes from the boosted-tree model. Blending softens this GRU miss, changing the true-event probability from 0.39% to 1.27%. The ensemble's top-1 prediction remains wrong; the log-loss improvement comes from assigning more probability to the event that occurred.

### Largest regressions against the GRU

Examples are selected by the stated numerical criterion, not by visual appeal.

**TE01588 — prefix length 115; true next event: COOLING_ACTIVATED.**

Recent observed events: TEMP_WARNING → COOLING_FAULT → COOLING_FAULT → COOLING_FAULT → COOLING_FAULT → COOLING_FAULT → COOLING_FAULT → MAINTENANCE_CHECK

Ensemble top three: COOLING_FAULT 0.404; TEMP_WARNING 0.262; VIBRATION_WARNING 0.144. Probability of the true event: 0.11596. Ensemble loss 2.155; GRU loss 1.831; paired gain -0.324.

Member probabilities for the true event: GRU **16.03%**, Transformer **4.36%**, Trees **2.71%**.

**Interpretation:** The largest weighted downward contribution relative to the GRU comes from the boosted-tree model. Blending reduces the probability assigned by the GRU to the true event, changing the true-event probability from 16.03% to 11.60%.

**TE01076 — prefix length 208; true next event: EMERGENCY_STOP.**

Recent observed events: MAINTENANCE_CHECK → MAINTENANCE_CHECK → COMPONENT_REPLACED → RECOVERY → RECOVERY → CONTROL_ALERT → COMPONENT_REPLACED → RECOVERY

Ensemble top three: RECOVERY 0.609; COMPONENT_REPLACED 0.157; MAINTENANCE_CHECK 0.077. Probability of the true event: 0.05728. Ensemble loss 2.860; GRU loss 2.556; paired gain -0.303.

Member probabilities for the true event: GRU **7.76%**, Transformer **3.47%**, Trees **1.18%**.

**Interpretation:** The largest weighted downward contribution relative to the GRU comes from the boosted-tree model. Blending reduces the probability assigned by the GRU to the true event, changing the true-event probability from 7.76% to 5.73%.

**TE01334 — prefix length 165; true next event: COOLING_FAULT.**

Recent observed events: RECOVERY → COMPONENT_REPLACED → RECOVERY → RECOVERY → RECOVERY → RECOVERY → RECOVERY → RECOVERY

Ensemble top three: RECOVERY 0.408; LOAD_INCREASE 0.102; LOAD_DECREASE 0.094. Probability of the true event: 0.00547. Ensemble loss 5.208; GRU loss 4.948; paired gain -0.260.

Member probabilities for the true event: GRU **0.71%**, Transformer **0.29%**, Trees **0.22%**.

**Interpretation:** The largest weighted downward contribution relative to the GRU comes from the boosted-tree model. Blending reduces the probability assigned by the GRU to the true event, changing the true-event probability from 0.71% to 0.55%.

## 5. Calibration and uncertainty

| model | accuracy | brier | top_label_ece | pooled_class_ece |
|---|---|---|---|---|
| ensemble | 0.5722 | 0.5949 | 0.0455 | 0.0052 |
| gru | 0.5633 | 0.5994 | 0.0404 | 0.0057 |
| transformer | 0.5433 | 0.6087 | 0.0316 | 0.0052 |
| boosted_trees | 0.5622 | 0.5988 | 0.0416 | 0.0045 |
| logistic_regression | 0.5378 | 0.6170 | 0.0349 | 0.0047 |

![Calibration diagnostics](calibration.png)

Top-label ECE uses ten fixed-width bins of the most likely class's confidence. Pooled-class ECE uses 15 quantile bins over all (history, class) pairs, including many low probabilities; it can be much smaller and must not be substituted for top-label or class-specific calibration. The plotted accuracy intervals are Wilson intervals within confidence bins. Brier score is the mean sum of squared errors across 14 classes; it reflects overall probability quality, not calibration alone.

These finite-sample diagnostics describe calibration. They do not prove perfect calibration, irreducible uncertainty, or that temperature scaling could never help. No recalibration is fitted on the test set.

## Reproduction and interpretation limits

Run `python scripts/run_final_error_analysis.py` from the repository root after placing `eventflow_test.csv` and `eventflow_test_labels.csv` in `data/` (or setting `EVENTFLOW_DATA_DIR`). It reads the committed predictions and writes this separate output folder. The training CSV is not required. No out-of-fold cache or model retraining is needed. `manifest.json` records hashes of the input files and analysis source.

Predictions are stored at six decimal places. Recomputed losses are checked against the original four-decimal final results with a 0.0001 tolerance; probability-sum differences up to 0.00001 are accepted as CSV rounding. Neither original predictions nor final scores are overwritten. Bootstrap intervals here use 5,000 draws, so they may differ slightly from the original final evaluation's 2,000-draw intervals.

There are 900 independent test systems, not hundreds of thousands of independent next-event trials. Rare-class and small-context conclusions are consequently limited. This analysis supplements the much larger GRU/tree validation analysis; it does not turn the ensemble's development CV into fully nested validation.
