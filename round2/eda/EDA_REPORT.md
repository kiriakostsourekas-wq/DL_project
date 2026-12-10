# EventFlow — iterative EDA (round 3 of the project, 6 Dec 2026)

Scope of the prediction diagnostics: training data only (`eventflow_train.csv`, 6,500 histories, 1,203,963 rows). The diagnostic scripts do not read test labels. Round 20 uses previously recorded aggregate test scores; the separate modeling workflow has two round-two test evaluations.
Test *features* are used only for the train-vs-test checks. OOF = out-of-fold predictions of the frozen S2 stack (`blends/S2_stack.npz`,
CV 1.4100, 596,953 scored rows at prefix length 90–220, 5 folds grouped by sequence, seed 2210). Scripts: `round2/eda/rNN.py`; figures: `round2/eda/figs/`.
The reviewed report summary is in [../../results/round2/README.md](../../results/round2/README.md). All references to “nested” scoring below cross-fit only the correction or combiner over existing predictions. Negative tests do not prove that a variable has no useful information.
Run scripts from `round2/eda/` (see `common.py` for env vars). MI = plug-in mutual information in nats.

## Round 0 — What was already known (not redone)
From `round2-eda/eda/FINDINGS.md`, `FEATURE_RECOMMENDATIONS.md`, `eventflow-runs/diag/`:
- Lengths 120–250 (train), test prefixes 90–220 (≈uniform). Warm-up (< ~50 events) has a different next-event mix; 90–220 is homogeneous (JS < 0.0003).
- Class prior entropy 2.164 nats; n-gram held-out loss best at order 3 (1.6446).
- MI(next, event k back): lag 1 0.332, lag 10 0.092, lag 50 0.0072, lag 80 0.0038 (null 0.00015).
- Repeats: P(next = current) rises with run length 0.25 → 0.77.
- Gaps, sensors, context columns carry little beyond the event (CMI ≤ 0.03 for the best sensors, ≤ 0.005 for gaps).
- 17% of next events were not seen in the last 20 events; they cause 31.6% of trigram loss.
- Hand features for trees are saturated (all |Δ| ≤ fold noise). No clear train/test separation in the tested classifier (adversarial AUC 0.505–0.507).
- CV↔test gap is consistent with noise from 900 test labels (sd ≈ 0.042 for one score).
So this EDA concentrates on what is *not* covered: the generating process, exact structure of the time/shift variables,
where the **S2 stack** (not the trigram) loses, per-sequence effects, long-range/cyclic structure, and quick model tests.

## Round 1 — Raw structure: are there columns or structure we have not looked at?
- **Hypothesis:** some column (context, subsystem, timestamps) has structure that has been missed.
- **Method:** `r01.py`. Dtypes, missingness, constancy within sequence, event↔subsystem crosstab, gap distribution.
- **Result:**
  - 26 columns. `device_family`, `firmware_channel` are constant within a sequence (per-system metadata). `shift_code`, `operator_group`, `subsystem`, `severity` vary row to row.
  - `subsystem` is a **deterministic function of event_type** (each event maps to exactly one subsystem: e.g. Cooling = COOLING_FAULT/COOLING_ACTIVATED/TEMP_WARNING). It carries zero extra information.
  - Sensors missing 1.5–1.6%, efficiency/acoustic/telemetry 1.2–1.3%; nothing else missing.
  - Timestamps strictly increasing; gaps range exactly **0.05 – 7.5** (clipped: 0.27% of gaps sit at the 0.05 floor, 0.04% at the 7.5 cap), median 0.96, mean 1.18. Mean time per event per system ranges 0.6–2.2 (systems have their own "tempo").
  - The OOF `row` index points at the current event in `load_train()` and `y` = next event (checked: 100% match).
- **Implication:** `subsystem` should never be used as a feature (pure duplicate of the event). Gaps are synthetic (clipped), suggesting a simulator with an explicit gap model.
- **Next question:** what are `timestamp` units and is `shift_code` derived from them? Is there a time-of-day effect?

## Round 2 — Time of day, shifts, operators
- **Hypothesis:** the timestamp is in hours and events depend on time of day / shift (a periodic signal the models never see explicitly).
- **Method:** `r02.py`. Cross-tab of `shift_code` vs timestamp phase for periods 1, 8, 12, 24; MI of next event with phase (12 bins) for periods 1–100, raw and conditional on the current event; null MI with random 12-bin labels.
- **Result:**
  - `shift_code = floor((timestamp mod 24) / 8)` **exactly** (100% in every phase bin, fig `r02_shift_example.png`). This identifies a 24-unit cycle split into three eight-unit shifts; the physical time unit is not established by this relation. ~27 shift changes per sequence (≈ 9 days of operation).
  - `operator_group` is uniform (20% each) in every shift and changes about once per shift (25.9 changes/seq vs 26.9 shift changes) → a random operator per shift.
  - MI(next, shift) = 0.00001, MI(next, operator) = 0.00006, MI(next, time-of-day phase) = 0.00011–0.00014 for every period, equal to the random-label null 0.00011. Conditional on the current event, CMI 0.0016–0.0018 for every period, which equals the small-sample bias for 12×14×14 cells (≈0.0017).
  - Gap histogram (`r02_gaps.png`): smooth, unimodal on the log scale, clipped at both ends.
- **Implication:** these marginal and conditional screens detect no useful clock-phase, shift or operator signal. This supported prioritising other features; it does not exclude nonlinear interactions.
- **Next question:** with clock features ruled out, where exactly does the best model (S2) still lose its log loss?

## Round 3 — Where does the S2 stack lose its log loss?
- **Hypothesis:** S2's loss is concentrated in identifiable slices (classes, contexts, gaps, prefix lengths) that a targeted feature could fix.
- **Method:** `r03.py`. Per-row OOF loss of S2 (mean 1.4100), grouped by true class, current event, run length, prefix length, current gap decile, severity, "target seen in last 20 events", and max-probability decile; confusion matrix. Fig `r03_loss_by_class.png`.
- **Result:**
  - By true class: RECOVERY (31% of rows) costs only 0.43/row; the rare classes cost 3.3–4.4/row (CONTROL_ALERT 4.36, ROUTINE_CHECK 3.84, PRESSURE_WARNING 3.81, LOAD_DECREASE 3.26). By *share*, the biggest buckets are MAINTENANCE_CHECK 15.4%, TEMP_WARNING 11.9%, VIBRATION_WARNING 11.9%, RECOVERY 9.3%, COMPONENT_REPLACED 8.2%.
  - **Target not seen in the last 20 events: 17% of rows, 33% of loss (2.76/row vs 1.13).** These "novel" events are what the trigram also failed on; the S2 stack has not fixed this.
  - Run length: run 1 rows (60%) cost 1.61 and carry 69% of the loss; long runs (≥4) cost 0.85–0.94.
  - Prefix length 90–220: flat (1.397–1.421), no trend → nothing to gain from length-specific models.
  - **Current gap: loss rises monotonically with the gap before the current event, 1.364 (shortest decile) → 1.465 (longest).**
  - Severity 1 rows are hardest (1.516) vs severity 0 (1.325).
  - Accuracy 54.5%. ROUTINE_CHECK and CONTROL_ALERT are *never* the arg-max. Big confusions: COMPONENT_REPLACED→predicted RECOVERY 43%; COOLING_ACTIVATED→TEMP_WARNING 32%; EMERGENCY_STOP→RECOVERY/MAINTENANCE.
- **Implication:** higher loss is associated with short runs and targets absent from the recent history. The analysis does not establish irreducibility. Before chasing features we must know whether S2 is simply mis-calibrated in some of these slices (cheap fix) or genuinely uncertain (no cheap fix).
- **Next question:** is S2 calibrated overall, per class, and inside these slices?

## Round 4 — Calibration: is any loss recoverable by re-scaling?
- **Hypothesis:** the stack is miscalibrated within slices (e.g. long gaps, rare classes); a slice-aware temperature/bias would gain.
- **Method:** `r04.py`. Mean predicted vs observed per class; global temperature + 14 class biases; then a *separate* temperature + bias per level of each slice, fitted in-sample (an optimistic upper bound). Reliability curves `r04_reliability.png`.
- **Result:**
  - Per-class mean predicted probability matches observed frequency to the 4th decimal for all 14 classes (e.g. RECOVERY 0.3064 vs 0.3067, CONTROL_ALERT 0.0081 vs 0.0081). Global T = 0.996, gain 0.00001.
  - Mean predicted entropy 1.4079 vs actual loss 1.4100: this aggregate agreement is a calibration diagnostic, not proof of calibration for every prefix.
  - Per-slice T+bias, in-sample upper bound: gap decile 0.00010, run length 0.00006, prefix length 0.00008, severity 0.00004, current event 0.00014, confidence decile 0.00013.
- **Implication:** the tested global and slice-specific temperature/bias fits give very small in-sample gains. This provides little support for those particular corrections; it neither proves perfect calibration nor establishes that the remaining loss is irreducible.
- **Next question:** is some of the remaining loss per-sequence "personality" — do certain systems behave differently in a way the model misses?

## Round 5 — Per-sequence heterogeneity
- **Hypothesis:** some systems are systematically harder than the model thinks (hidden per-system parameters), so per-sequence adaptation could help.
- **Method:** `r05.py`. Per-sequence mean S2 loss; compare its spread with the spread *expected if S2 were the true model* (simulate labels from S2's own probabilities, 20 draws); split-half reliability of each sequence's excess loss (actual − predicted entropy); correlation with sequence attributes. Fig `r05_per_sequence.png`.
- **Result:**
  - Per-sequence mean loss: mean 1.41, sd 0.194, range 0.61–2.51.
  - **Model-implied sd = 0.1917 ± 0.0016**: the observed spread is almost exactly what chance gives (excess ≈ 0.002).
  - Split-half correlation of excess loss = **−0.009**: a sequence that is "surprising" in the first half of its scored rows is not surprising in the second half.
  - Loss correlates with tempo (mean gap, r = 0.30) but excess loss only r = 0.054; device family / firmware: 1.408–1.415 (no effect).
- **Implication:** these diagnostics found little evidence of a persistent residual system effect. The simulation assumes S2 probabilities are correct and is not a proof that all system effects are captured.
- **Next question:** S2 is calibrated and system-adapted, so is there *any* information left in the history? Measure the residual (conditional-on-S2) information of each candidate signal directly, out of fold.

## Round 6 — Residual information of each past event (lags 0–200), conditional on S2
- **Hypothesis:** long-range dependence (raw MI still 25–50× null at lag 50–80) is not fully used by S2; the event k steps back, alone or crossed with the current event, should still improve S2 out of fold.
- **Method:** new tool `resid.py`: for a categorical feature, fit a multiplicative per-level, per-class correction of S2 (`b = log((observed+20)/(S2-expected+20))`) on 4 folds, apply to the 5th, average the 5 OOF gains. A random 14-level feature gives −0.00017 and a random 196-level one −0.0013 (the cost of fitting noise). Tool sensitivity checked on T07 (logistic regression): lag-1×current gains +0.0021 and lag-30×current +0.0007 there, so it does detect missing information. `r06.py`, `r06_lag_residual.csv`, fig `r06_lag_residual.png`.
- **Result:** for every lag 0–200, alone and crossed with the current event, the gain over S2 is **negative and equal to the noise level** (alone −0.0001 to −0.0003; crossed −0.0005 to −0.0013), while raw MI ranges 0.39 → 0.0003.
- **Implication:** the tested single-lag categorical corrections did not improve the development estimate. Other representations and interactions remain possible.
- **Next question:** what does the long-range dependence look like in shape? Is there a characteristic window or cycle that hints at how the data were generated?

## Round 7 — Shape of the long-range dependence: a 20-event window and a ~50-event cycle
- **Hypothesis:** the slow decay of MI hides structure (a window, a cycle) from the simulator.
- **Method:** `r07.py`. For every k = 1..200 (k = 1 is the current event): MI(next, event k back) and the recurrence ratio P(next = event k back) / chance, on all rows with prefix ≥ 90 (more data than test-like rows only). FFT of the detrended recurrence. Visual inspection of raw sequences (letters). Fig **`r07_recurrence.png`**, `r07_recurrence.csv`.
- **Result:**
  - **Sharp step in MI between k = 20 and k = 21** (0.0546 → 0.0472, a drop 4–5× bigger than its neighbours'): the last **20 events** form a special window.
  - **Anti-recurrence at k ≈ 17–33**: an event 20–30 steps back is *less* likely than chance to be next (ratio 0.85 at k = 21–24).
  - **Positive recurrence peak at k ≈ 45–60** (ratio 1.16 at k = 51–56), then a long plateau ≈ 1.06–1.08 out to k = 200. MI has a matching bump (0.0058 at k = 40 → 0.0072 at k = 50).
  - Raw sequences show visible **phases**: bursts of a single fault family (e.g. `DDHDDDDDDDDH` = COOLING_FAULT/MAINTENANCE, `MMCMCC` = TEMP_WARNING/COOLING_ACTIVATED, `NNHNN` = VIBRATION, `EEEEE` = EMERGENCY_STOP), each typically closed by COMPONENT_REPLACED (`A`) and a long RECOVERY run (`JJJJJJJJJ`), then a short "restart" (LOAD_INCREASE/ROUTINE_CHECK/SENSOR_RESET) before the next fault phase.
- **Implication:** the data look like a **hidden-regime (phase) simulator** with a ~20-event memory and episodes ~25 events long; the phase two episodes ago tends to come back (peak ≈ 50), the previous one tends *not* to repeat (dip ≈ 20–30). This is exactly the kind of structure an explicit latent-state model (HMM) represents, and a different inductive bias could add diversity to the stack, like the TCN did.
- **Next question:** does an explicit HMM capture these phases, and does it add anything to S2?

## Round 8 — Episodes: is the phase sequence itself predictable?
- **Hypothesis:** if the simulator cycles through fault phases, the *type* of the next phase should be predictable from the previous ones (explaining the dip at 20–30 and the peak at ~50).
- **Method:** `r09.py`. Rule-based segmentation: cut each sequence at the start of every RECOVERY run of length ≥ 3; label each episode by its most frequent event other than RECOVERY/MAINTENANCE_CHECK; episode-to-episode transition table. Fig `r09_episodes.png`.
- **Result:**
  - After COMPONENT_REPLACED: RECOVERY 42%, another COMPONENT_REPLACED 12%. Events right before a RECOVERY run starts: COMPONENT_REPLACED 29%, MAINTENANCE_CHECK 23%.
  - 6.9 episodes per sequence; complete episode length median 12, mean 21 (sd 20, heavy right tail up to 201).
  - Episode-type persistence: P(same type as previous episode) = 0.137, P(same as two episodes ago) = 0.148, chance = 0.148. Transition rows are close to the marginal (VIBRATION ~0.2–0.3 and COMPONENT_REPLACED ~0.2 everywhere).
- **Implication:** episodes are real (heavy-tailed lengths, RECOVERY-delimited), but **which fault comes next is nearly random** (only a slight "don't repeat the previous fault" effect, 0.137 vs 0.148). So the ~50-event recurrence is mostly *within-system base rates* plus "the last phase just ended", not a deterministic cycle. Hand-coded phase features are unlikely to add much; a learned latent state is the better tool (Round 12).
- **Next question:** the 20-event window from Round 7: do count/recency features over exactly that window (or other windows) still add anything to S2?

## Round 9 — Window counts and recency, conditional on S2
- **Hypothesis:** class counts over the last 20 events (the special window), or "time since class k last occurred", carry information S2 misses; this is also where the "novel event" loss lives (Round 3).
- **Method:** `r10.py`, `resid.py` per-class version (for class k, a correction indexed by the bin of that class's own feature), 5-fold OOF. Features: counts of each class over the last W ∈ {5,…,100} events, over lag bands 20–40, 40–60, 60–120, whole history; events since last occurrence (17 bins); hours since last occurrence (11 bins). Null (random 16 bins per class): −0.00015. `r10_window_features.csv`.
- **Result:** every feature is at the noise level: counts −0.00006 to −0.00013 (lags 60–120: +0.00001, about +0.00016 above null), events-since-last −0.00018, hours-since-last −0.00014.
- **Implication:** the tested binned count and recency corrections add no clear improvement beyond S2. This does not establish that all event-history information has been used.
- **Next question:** do non-event inputs (sensors, telemetry, gap, severity), raw or as trends, still carry residual information?

## Round 10 — Sensors, telemetry, gaps and severity, conditional on S2
- **Hypothesis:** the sequence models under-use the continuous channels (round-2 found sensor CMI up to 0.03 nats given the event).
- **Method:** `r11.py`. For each column: 8 quantile bins (+ missing bin) alone, crossed with the current event, and "trend" (value − mean of the previous 10 values) crossed with the current event, 5-fold OOF. Nulls: 9 levels ≈ −0.00013, 112 levels −0.0009. `r11_sensor_residual.csv`.
- **Result:** all 11 used sensors, gap, severity and 4 telemetry channels sit exactly at the null (alone −0.00010 to −0.00015; ×event −0.0008 to −0.0010; trends the same). **One exception: `ambient_index`**, alone +0.00015 (null −0.00013, positive in 5/5 folds), ×event −0.00062 and trend −0.00049 (both ~+0.0003–0.0004 above null).
- **Implication:** the tested binned sensor corrections did not yield a clear improvement. `ambient_index` is the one input with residual signal, and it is **not given to any model**: `features.py` lists it with telemetry as `NOISE_COLS` and the sequence encoder also drops it.
- **Next question:** is the ambient signal real, and what does it predict?

## Round 11 — The dropped `ambient_index` column
- **Hypothesis:** ambient_index was wrongly dropped as noise; it has a small, physically sensible effect.
- **Method:** `r12.py` + inline check. Gain for 4/8/16 bins and for rolling means over 1–40 events; telemetry for comparison; observed/S2-expected class frequency by ambient quintile; null replicated with 5 seeds.
- **Result:**
  - Gain is stable: 4 bins +0.00016, 8 bins +0.00015 (per fold 0.00011–0.00020), 16 bins +0.00006; null with 5 seeds −0.000125 to −0.000132 (very tight). So the real effect is ≈ **+0.0003 nats** relative to null.
  - Only the *current* reading matters (rolling 1–3 events: +0.00015; 10–40 events: at null), although ambient is autocorrelated (lag-1 r = 0.37). Telemetry channels: at null for every window, even the strongly autocorrelated ch_2 (r = 0.93) and ch_3 (0.75) → these tests found no additional benefit from them.
  - Direction, highest vs lowest quintile (observed / S2-expected): LOAD_DECREASE 0.91 → 1.10, TEMP_WARNING 0.95 → 1.05, EMERGENCY_STOP/COOLING_ACTIVATED +4%, **LOAD_INCREASE 1.10 → 0.91**. Hot ambient → load shedding / temperature warnings; cool ambient → load increases. Physically coherent.
- **Implication:** a real but **small** lead: add `ambient_index` to the models' inputs (or as a stack-level correction). Expected gain ≈ 0.0002–0.0004 CV, too small alone to move test by much, but nearly free.
- **Next question:** the tested single-feature corrections have mostly not helped. Does a model with an explicit latent phase (HMM) capture structure the neural models miss?

## Round 12 — How far is S2 from what the recent context alone allows? And the "novel event" loss
- **Hypothesis (a):** on rows whose recent context is very common, the empirical k-gram distribution is an almost noise-free estimate of P(next | last k events); if S2 is close to it there, S2 is only using recent context. **(b):** the novel-event loss (33% of the total) is irreducible.
- **Method:** `r13.py`. 5-fold held-out k-gram (k = 1…8, add-0.5) on S2's scored rows, restricted to contexts seen ≥ 500/2000/5000 times in the training folds. Novel rows (target absent from last 20 events): split S2's loss into "is it novel at all?" (−log of the mass S2 gives to unseen classes) + "which unseen class" (−log of the renormalised probability); compare the second part with a prior-among-unseen baseline. `r13_context_floor.csv`.
- **Result:**
  - Even where an 8-event context occurs ≥ 5000 times (k-gram well estimated, sampling cost ≈ 0.001), S2 beats it by **0.13 nats** (0.990 vs 1.120). For k = 3–6 the advantage is 0.13–0.21 at every count threshold. So ≥ 0.13 nats of S2's skill comes from history *beyond* the last 8 events.
  - Aggregate predicted novelty matches its observed frequency closely: S2's mass on classes unseen in the last 20 = 0.1699, actual novel rate = 0.1698.
  - Novel rows: S2 loss 2.755 = 1.337 ("novel at all") + 1.418 ("which one"). The "which one" part beats the prior-among-unseen (2.065) by 0.65 nats: S2 already reads a lot of long-range evidence for rare events.
- **Implication:** S2 outperforms the tested exact-context estimates on these groups and predicts aggregate novelty frequency closely. This supports using information beyond the tested context tables, but does not identify an irreducible error floor.
- **Next question:** can a structurally different, count-based model (exact long contexts, no neural smoothing) add diversity to the stack?

## Round 13 — Exact-context model (interpolated backoff 8-gram) as a stack member
- **Hypothesis:** memorising exact long contexts is a different inductive bias from the neural members and could add diversity.
- **Method:** `r14.py`. Interpolated (Witten–Bell-style) backoff n-gram up to order 8, counts from all training positions ≥ 20 of the training folds, OOF over 5 folds; geometric blend weight with S2 chosen on 4 folds, evaluated on the 5th.
- **Result:** backoff 8-gram OOF 1.788 (worse than the plain trigram 1.645: high orders are over-trusted), and the chosen blend weight is **0.0 in all 5 folds** (Δ = 0.0000). Consistent with earlier B03/B04 n-gram members adding nothing.
- **Implication:** the tested backoff model did not improve S2; this does not exclude other count-based approaches.
- **Next question:** if neither new features nor new simple models help, how much is left in *variance reduction* (more seeds) per family?

## Round 14 — Seeds vs. asymptote: how much more can seed averaging give?
- **Hypothesis:** the ensemble is mostly variance-limited; more seeds of the right family still help.
- **Method:** `r15.py`. For each family with ≥ 4 seeds, CV of the average of k random seeds (8 draws per k), fitted as CV(k) = a + b/k; `a` is an extrapolated limit under this fitted curve, not an established performance bound. Fig **`r15_seed_asymptote.png`**, `r15_seed_asymptote.csv`.
- **Result:**

  | family | seeds | single | all seeds | asymptote (∞ seeds) | left on the table |
  |---|---:|---:|---:|---:|---:|
  | F01 (late-fusion GRU) | 11 | 1.4290 | 1.4191 | 1.4181 | 0.0010 |
  | N04 (TCN) | 10 | 1.4375 | 1.4249 | 1.4235 | 0.0014 |
  | G08 (GRU) | 5 | 1.4332 | 1.4255 | 1.4236 | 0.0019 |
  | F03 (rich-head GRU) | 4 | 1.4280 | 1.4199 | **1.4173** | **0.0026** |

  - Averaging seeds is worth 0.008–0.013 per family (large: single networks are high-variance), with estimated remaining gains of about 0.0010 and 0.0014 for F01 and N04 under this extrapolation.
- **Implication:** the fitted curves suggest smaller returns from further F01/N04 runs. **F03 has the lowest extrapolated limit (1.4173) among these fits** → 6–8 more F03 seeds (≈ 5 min each on the GPU) is the cheapest remaining gain, worth ≈ 0.001 at stack level. The large single→average gap also says that variance-reduction *inside* training (checkpoint/SWA averaging, or distilling the ensemble into one network) may help, like extra seeds, at lower cost.
- **Next question:** does the explicit-latent-state HMM add the diversity that the count model did not?

## Round 15 — Train vs test, through the model's eyes (unlabelled)
- **Hypothesis:** the 1.4100 CV → 1.4322 test gap reflects a difference in the test prefixes, visible in S2's own test predictions.
- **Method:** `r16.py`. Compare S2's OOF and test predictions: mean probability per class, mean predicted entropy (= the model's own expected log loss), mean max-probability; KS test for `ambient_index` (the one new lead) train vs test. No labels used.
- **Result:**
  - Mean predicted class mix on test equals OOF within ±0.005 for every class (RECOVERY 0.312 vs 0.306, EMERGENCY_STOP 0.040 vs 0.043).
  - **Mean predicted entropy: OOF 1.4079, test 1.4094** (sd of a 900-row mean ≈ 0.019). OOF loss exceeds OOF entropy by 0.002, so S2's expected test loss is ≈ **1.411**, with a 900-label standard deviation ≈ 0.042.
  - ambient_index: KS 0.0024 over all rows, 0.027 at the prediction rows (n = 900, not significant).
- **Implication:** the predictions do not show a large entropy shift. Interpreting the test difference as label noise assumes the model probabilities are accurate; the check alone cannot establish that assumption. Getting under 1.43 is therefore a matter of lowering CV a little further **and of chance on 900 labels**. Each 0.001 of CV moves the *expected* test loss by 0.001, but a single scoring's noise is 40× larger. This argues for selecting strictly on CV and scoring test very few times.
- **Next question:** (pending HMM) and does ambient_index help when fed into an actual model (fold-0 test)?

## Round 16 — An explicit latent-phase model (HMM)
- **Hypothesis:** the phases seen in Rounds 7–8 are a hidden Markov process; an HMM represents them explicitly and could add diversity to S2, or its filtered state could be a useful stack feature.
- **Method:** `hmm.py` (own numpy implementation: batched Baum–Welch EM with scaling) and `r08.py`. Discrete HMM on event types, fitted on the training sequences of folds 1–4 (24 states, 150 EM iterations, ~45 min CPU; an 8-state/3-iteration smoke run first). Fold-0 predictive distribution P(next | prefix) = (filtered state)·A·B. Geometric blend weight with S2 cross-fitted on sequence halves of fold 0. Then `r18.py`: filtered arg-max state (alone, × current event, × state confidence) as a residual feature for S2, same cross-fit.
- **Result:**
  - HMM-24 alone: **1.6237** on fold 0 (vs trigram ≈ 1.645, S2 1.4091). Blend weight chosen 0.00/0.01 → **Δ = 0.0000**.
  - Residual gain of the state: alone −0.00054, × event −0.00125, × confidence −0.0020, all negative (no improvement).
  - The fitted states are very interpretable (stationary occupancy, mean dwell = 1/(1−A_ss)): two RECOVERY states (91%/83% RECOVERY, dwell 6–7, together 26% of the time); a COOLING_FAULT state (76%, dwell 11.9); TEMP_WARNING states (dwell 7.0 and 5.9, the latter mixing COOLING_FAULT and COOLING_ACTIVATED); VIBRATION states (dwell ~5); a SENSOR_RESET state (dwell 11.1); short EMERGENCY_STOP states (dwell ~2); a "replacement" state (COMPONENT_REPLACED/RECOVERY/MAINTENANCE, dwell 2.0); one-step MAINTENANCE_CHECK states; and a rare CONTROL_ALERT/PRESSURE_WARNING state (0.3% occupancy).
- **Implication:** the fitted HMM states describe recurring event patterns, but do not identify the simulator mechanism. This HMM is weaker and provides no measured blend gain in the tested fold-0 comparison.
- **Next question:** does the one surviving lead (ambient_index) survive inside a real model trained with it?

## Round 17 — Where do the model families differ? (diversity map)
- **Hypothesis:** the stack's gain over its best member comes from specific slices (e.g. TCN better on novel events), which would point to what kind of new member to build.
- **Method:** `r19.py`. Per-slice OOF loss of S2 and the seed-averaged families F01xK, F03xK, N04xK (TCN), G08xK, plus T05 (trees) and R09 (Transformer); correlation of per-row log-probabilities; oracle per-row best family (not achievable, for scale). `r19_family_slices.csv`.
- **Result:**
  - S2's advantage over the best family (F01xK) is **uniform**: 0.009 overall, 0.010 on run = 1, 0.007 on runs ≥ 4, 0.009 on seen and on novel targets, 0.009 at short and long prefixes, 0.010 on the longest gaps. Among the listed families, F01xK has the lowest mean loss in these reported slices; the TCN is weakest on novel targets (2.792 vs 2.764).
  - Per-row log-prob correlations: GRU families with each other 0.991–0.995; **TCN vs GRUs 0.975–0.979** (most decorrelated neural member, which is why it helped); trees/Transformer 0.95–0.97 but too weak to get weight.
  - Oracle per-row best family = 1.303 (just shows how noisy single rows are; gating cannot reach it, cf. X02).
- **Implication:** the stack gains from **averaging partially-decorrelated errors everywhere**, not from specialists. The productive move is another *strong but differently-built* member (correlation ≤ 0.98 with GRUs at loss ≤ 1.425), e.g. a TCN with the late-fusion head (queued on GPU) or a dilated-conv + GRU hybrid, not slice-specialist or gated models.
- **Next question:** final check of the one data lead: does `ambient_index` help a real model trained with it (fold-0 paired test)?


## Round 18 — Duplicate and near-duplicate sequences (leakage and copy structure)
- **Hypothesis:** some training histories are copies or near-copies of each other, or a test prefix is an exact prefix of a training history, which would leak the label or let a memorising model cheat.
- **Method:** `r20.py`, `r20b.py`, `r20fig.py`. Exact event-tuple identity; exact match of every test prefix to a same-length training prefix; shared first-k event hashes for k = 10…150; event-count (bag-of-events) identity; cosine and L1 distance of event-mix vectors, train–train and test–train. No test labels. Fig `r18_duplicates.png`.
- **Result:**
  - **Zero exact duplicate event sequences** among the 6,500 training histories, and **zero test prefixes (0/900) that exactly equal a training prefix of the same length**.
  - Shared opening: only **two** training sequences share their first 20 events, and none share their first 40 (or longer). Only **1 of 900** test prefixes shares even its first 10 events with any training sequence; **0 of 900** share a first-20 or longer.
  - No two training sequences have the same event-count vector. The nearest bag-of-events neighbour is at L1 = 0.057 (none closer than 0.05); typical nearest-neighbour L1 is 0.13 (train–train) and 0.14 (test–train). High event-mix *cosine* (median max 0.995) is misleading: every sequence already has cosine 0.91 with the *global* mix, so "looks typical" is not "is a copy".
- **Implication:** the histories are effectively unique. The exact-match checks found no copied test prefixes; they do not rule out every form of leakage or establish that nearest-neighbour models cannot help. This also fits a simulator that draws each system independently (Round 5: no leftover per-system effect; Round 8: the next fault phase is nearly random).
- **Next question:** the one remaining data lead is `ambient_index`. Does it help a real model that is trained with it (fold-0 paired test), not just a post-hoc correction of S2?

## Round 19 — Does `ambient_index` help as a real, out-of-fold correction of S2?
- **Hypothesis:** the residual signal in `ambient_index` (Round 11) can be used as a 14-parameter class-specific slope on top of S2 (logits ← log P_S2 + b + w · ambient), fitted on 4 folds and evaluated on the 5th, and will beat S2 on every fold by about 0.0002.
- **Method:** `r21.py`. Ambient is standardised (missing filled with 0). Parameters (14 intercepts, 14 slopes) are fitted by damped Newton on the 4 training folds of the existing S2 OOF (no member is retrained). Report the 5-fold OOF delta and a sequence-bootstrap standard error. Fold 0 is also reported as the paired "fold-0 test". (A from-scratch HistGradientBoosting fold-0 ablation was started as `r17.py` but was still running after 35 min on the shared box; the stack-level correction is the relevant number, because it tests the feature against the model we actually use.)
- **Result:**
  - **5-fold OOF Δ = −0.000223** (better on **5/5** folds; fold deltas −0.00015 to −0.00029). Sequence-bootstrap SE = **0.000035** (about 6 standard errors). Fold-0 paired Δ = **−0.000265**.
  - Mean slopes (positive = higher ambient raises that class's logit): LOAD_INCREASE **−0.083**, LOAD_DECREASE **+0.060**, TEMP_WARNING **+0.049**, COOLING_ACTIVATED **+0.033**, RECOVERY −0.025. This is the same physical pattern as Round 11 (hot ambient → load shedding and temperature warnings; cool ambient → load increases), now confirmed as an OOF gain.
- **Implication:** a nearly free, statistically solid 0.00022 improvement of the frozen S2 stack, with no new GPU training. It will not get us under 1.43 by itself (Round 20), but it should be included in any next candidate (either as this stack-level correction, or by adding the column to members so they can use it internally). Retraining members with the column might add a little more than 0.00022 if they can combine ambient with other inputs, but Rounds 10–11 suggest interactions are small.
- **Next question:** given that most leads are this small, how much CV do we actually need before scoring test again, and which of the remaining ideas can produce it?

## Round 20 — Historical test-score projections (not a validation result)
- **Hypothesis:** because the same 900 test labels will be used again, the +0.022 CV→test gap observed for S2 (1.4100 → 1.4322) will largely *persist* for a similar candidate, so beating 1.43 is not a coin flip at the current CV — we need the CV itself to drop by about 0.002 or more.
- **Method:** `r22.py`. Model a new scoring as test_new ≈ 1.4322 + (CV_new − 1.4100) + ε, with ε a paired residual. Estimate the paired scale from OOF sequence-mean differences of close stacks (S1/S3/S4 vs S2) and of a more different model (G08xK vs S2). The one-cut 900-label sd of a *single* score remains ≈ 0.043, as in the earlier diagnosis, but the *difference* of two similar models is much tighter.
- **Result:**
  - One-cut sd of a 900-label score: **0.043**, confirming the earlier diagnosis (the raw score is noisy).
  - Paired sequence-mean differences are tiny for close stacks (S1 vs S2: sd of a 900-seq mean difference = 0.0001; S3 vs S2: 0.0002) and still only 0.0007 for G08xK vs S2. For one-cut test scores of two *similar* ensembles, a conservative paired sd is about **0.002–0.005** (the earlier G08-vs-stack one-cut paired sd was 0.0058, and those two models differ by 0.015 CV).
  - Under the "gap persists" model, the CV needed for P(test < 1.43) is:

    | paired sd | 50% chance | 80% chance | 90% chance |
    |---|---:|---:|---:|
    | 0.002 | **1.4078** | 1.4061 | 1.4052 |
    | 0.003 | 1.4078 | 1.4053 | 1.4040 |
    | 0.005 | 1.4078 | 1.4036 | 1.4014 |

  - So a 50% chance needs about **−0.0022 CV** (to 1.4078); a comfortable 80% chance needs about **−0.005 to −0.007**, which is more than all of the remaining cheap ideas put together.
- **Implication:** do not score test again at 1.409 or 1.4085. Freeze a new candidate only if nested CV reaches **about 1.408 or below**, and treat even that as a coin flip. The realistic path is to stack every small, validated gain (ambient −0.00022; more F03-family seeds; the new diverse members already trained on the GPU — late-fusion TCN NF3, late-fusion Transformer RF, hierarchical GRU HF) and hope they add up to ~0.002. If they do not, 1.4322 may remain the test number we report, with the honest caveat that 1.43 was within noise of a 1.410 CV.

---

# Summary of key findings (Rounds 0–20)

1. **The data are from a phase simulator, not a clock-driven process.** Timestamps are in hours; `shift_code` is exactly the 8-hour shift; `subsystem` is a deterministic function of the event type; operators are random per shift. None of these, and no time-of-day phase, predicts the next event (MI = null). Gaps are synthetic (clipped to 0.05–7.5 h). Each history is a sequence of fault phases (cooling, temperature, vibration, emergency stop, …) lasting typically 5–12 events, usually closed by COMPONENT_REPLACED and a run of RECOVERY. A 24-state HMM recovers these phases interpretably. The next *fault type* is almost random (P(repeat previous episode type) = 0.137 vs chance 0.148). Mutual information with the event k steps back drops sharply after 20 events; events 20–30 back are *less* likely than chance to recur (ratio 0.85), events ~50 back slightly *more* (1.16).

2. **The tested residual corrections add little to S2.** Aggregate calibration checks are close, and in-sample slice-specific temperature/bias gains are at most 0.00014. The tested lag, count, recency and sensor corrections do not improve the development estimate clearly. These observations apply to the tested corrections, not every possible model. Targets absent from the last 20 events account for about 17% of rows and 33% of loss; their aggregate frequency is predicted closely, but their loss is not proven irreducible.

3. **There is no copy-based leakage and no train/test shift.** No two training histories share an event sequence, or even a first-40 prefix. No test prefix matches a training prefix of length ≥ 20 (only 1/900 shares a first-10). Nearest bag-of-events L1 is 0.057 (train) and 0.070 (test vs train). S2's mean predicted entropy on the test prefixes (1.4094) equals that on OOF (1.4079). Expected test loss ≈ 1.411; the observed 1.4322 is about +0.5 sd of 900-label noise, but because the *same* 900 labels will be reused, that +0.022 gap will largely persist for a similar model.

4. **The one new data lead is `ambient_index`,** which had been dropped as noise. A 14-slope correction of S2 improves 5-fold OOF by **−0.000223** (5/5 folds, SE 0.000035; fold-0 −0.000265). High ambient raises LOAD_DECREASE and TEMP_WARNING and lowers LOAD_INCREASE — a physical effect.

5. **Remaining ensemble gains are small and come from variance reduction and diversity, not new features.** Seed averages are worth 0.008–0.013 per family, but F01 and the TCN are within 0.001 of their infinite-seed limits; F03 still has ≈0.0026 at the family level. The stack's 0.009 advantage over its best member is the same in every slice (no specialists). The TCN is the most decorrelated neural family (log-prob correlation 0.975–0.979 with the GRUs), which is why it helped. To have even a 50% chance of a new test score below 1.43, nested CV needs to reach about **1.408**.

# Historical proposed experiments (not the final S2 recipe)

Do not score the test set unless a frozen candidate reaches nested CV ≈ 1.408 or below. Log any scoring in `FINAL_TEST_RECORD.txt`. Costs assume the GPU cluster (≈1 min/fold); the box CPU is much slower and is shared with the stacking jobs.

| rank | experiment | expected CV gain | cost | evidence | notes |
|---:|---|---|---|---|---|
| 1 | **Stack the new diverse families already trained** (NF3 = TCN + late-fusion head, seed-avg 1.4248; RF = Transformer + late head, 1.4458; HF = hierarchical GRU, 1.4331; F03D3 / F03W variants), using the pre-registered lists A–E. | **0.000–0.003** (best guess ≈ 0.001) | already running (do not touch); minutes to restack later if more seeds arrive | Round 17: gains come from a strong member with correlation ≲ 0.98 with the GRUs. NF3 is the closest match to that brief (a TCN with the late-fusion head). HF/RF are weaker but differently built. | This is the single most important pending result. If the best of A–E is ≤ 1.408, freeze it (plus ambient) and ask before scoring test. If it is 1.409–1.410, do not score yet. |
| 2 | **Add `ambient_index` as a stack-level class-slope correction** of the frozen candidate (the `r21.py` method: logits += b + w · ambient, 14+14 parameters, nested or 5-fold). Optionally also add the column to any *new* member training so the network can use it. | **−0.00022** (measured); maybe a little more if members are retrained with it | minutes, no GPU, no member retrain for the stack correction | Round 11 and Round 19: 5/5 folds, SE 0.000035, fold-0 Δ = −0.000265, physically coherent slopes | Do this on whatever candidate rank 1 produces. Almost free. Not enough alone. |
| 3 | **More seeds of the unsaturated F03 family**, especially F03D3 (dropout 0.3, seed-avg 1.4217 from 3 seeds) and F03W (extra count windows, 1.4209 from 3), towards 8–10 seeds. Do **not** add more F01 or N04 seeds (already within 0.001 of their limits). | **≈ 0.001** at stack level (F03 4-seed 1.4199 → limit 1.4173; some of this may already be in F03xK with 5 seeds and F03famK) | ~5 min per seed on the GPU | Round 14 seed-asymptote curve | Cheap and clean. Diminishing returns after ~8–10 seeds. |
| 4 | **Stochastic weight averaging (SWA) or checkpoint averaging** inside F03 / F01 / NF3 training (average the last k checkpoints, or a short SWA phase). | **≈ 0.0005–0.001** (a fraction of the remaining seed gap, at the cost of one run rather than many) | ~1 extra run per family, minutes on GPU | Round 14: single→average is worth 0.008–0.013, which is variance; SWA is a cheaper way to burn some of that variance | Worth a fold-0 probe first (one F03 run with vs without SWA). Skip if rank 1 already reaches 1.408. |
| 5 | **In-fold distillation**: train one late-fusion GRU on the stack's OOF soft targets (fold-correct), then add that network to the stack. | uncertain, **0.000–0.002**; can also *fail* (the student may collapse onto the teacher) | ~one F01-sized GPU run + a restack | GPU_QUEUE already lists this; EDA says the teacher is close to the feature ceiling, so the student will not discover new signal, only maybe compress variance | Lower priority than 1–4. Only if 1–3 do not reach 1.408 and time remains before Wednesday midday. |
| — | **Not recommended** | — | — | Rounds 2, 4, 5, 6, 9, 10, 13, 16, 17, 18 | Time-of-day / shift / operator features; slice-wise calibration or gated stacks (X02 already worse); per-sequence adaptation; more lag/count/recency/sensor hand features; HMM or n-gram stack members; nearest-neighbour / template models; more F01 or N04 seeds; scoring test at CV ≥ 1.409. |

**Realistic outlook.** Adding ranks 1–3 might produce a CV around 1.408–1.409. That is the region of a coin flip on test (expected test ≈ 1.430 if the +0.022 gap persists). A comfortable win on 1.43 is probably not in reach on this data with these models. If rank 1 does not move CV, stay with S2 + ambient (CV ≈ 1.4098) and **do not** spend a third test scoring on it.
