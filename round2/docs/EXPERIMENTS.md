# EventFlow round 2: experiment log (box, CPU)

Historical chronological record. “Test scored 0 times” in early entries refers to that stage of round two; the final count is two, recorded in FINAL_TEST_RECORD.txt. “Nested CV” means cross-fitting only the combiner over existing OOF predictions. Current reproduction and interpretation: [../README.md](../README.md).

Protocol for every row: 5-fold whole-sequence CV (folds by `sequence_id`, seed 2210, same as round 1),
scored at prefix lengths 90–220. Combiners (blends, temperature, stacking) are scored with nested CV
(fit on 4 folds' OOF rows, score the 5th). Test labels: **not read** (test-scoring count so far: 0).

Reference (round 1, Kyriakos): X01 = linear blend of G08/R09/T05/T07, nested CV **1.4265 ± 0.0031**,
test 1.4519 (scored once, 28 Nov).

Code: this branch (`round2-iskhak`); history of the former local branch `round2-cpu` is included.
OOF files: `$EVENTFLOW_RUNS/oof/<id>.npz` (not in git) (row, fold, y, proba, test_proba = mean of 5 fold models, test_seq).
Blend outputs: `$EVENTFLOW_RUNS/blends/<members>_<combiner>.npz` (not in git). Raw records: `round2/docs/results.jsonl` (+ `gpu_results.jsonl`).
Times are Gulf time (UTC+4). Machine: 8 CPU cores, 16 GB RAM, no GPU; two jobs share the cores.

| id | description | CV log loss (± sd over folds) | round-1 CV | runtime | status / date |
|---|---|---|---|---|---|
| T07 | logistic regression, default groups, C=0.1 (OOF regenerated) | 1.5307 ± 0.0028 | 1.5307 | 3.1 min | done 4 Dec 23:12 — exact reproduction |
| T05 | HistGradientBoosting, default groups, all rows (OOF regenerated) | 1.4603 ± 0.0026 | 1.4603 | 29.0 min | done 4 Dec 23:50 — exact reproduction |
| T05+T07 lin | linear blend (sanity check of blend code) | 1.4601 ± 0.0025 (w 0.95/0.05) | – | 0.6 min | done |
| T05+T07 geo | geometric blend (X08 code check) | 1.4598 ± 0.0026 | – | 0.6 min | done |
| T05+T07 lin+temp | linear + temperature/class bias (X10 code check) | 1.4600 ± 0.0026 | – | 0.6 min | done |
| G08 | GRU 2x128, 50 epochs, CPU (OOF regenerated) | 1.4329 ± 0.0026 | 1.4329 | 106 min | done 5 Dec 00:56 — exact reproduction |
| F01 | late-fusion GRU: G08 + counts/recency/timing at the head only | **1.4283 ± 0.0025** | – (G08 1.4329) | 778.7 min (CPU contention) | done 5 Dec 13:55; beats G08 on all 5 folds; leak guard passed |
| R09 | causal Transformer, lr 3e-3, context 20 (OOF regenerated) | 1.4692 ± 0.0018 | 1.4692 | 891.7 min (CPU contention) | done 5 Dec 14:34 — exact reproduction; leak guard passed |
| W03 | T05 + decay counts (half-life 5, 20 events; 10 time units) | 1.4595 ± 0.0023 | – (T05 1.4603) | 350.6 min (contention) | done 5 Dec ~21:35. −0.0008 vs T05: within noise as a single model; small weight in blends |
| G08-s1 | G08 second seed (for seed averaging) | 1.4331 ± 0.0024 | 1.4329 (round-1 s1) | 499.7 min (contention) | done 5 Dec ~22:15 |
| G08+T05+T07 lin (X01-style, no R09) | linear blend, nested | 1.4271 ± 0.0024 (G08 .72, T05 .28, T07 0) | – | 1 min | done 5 Dec |
| G08+T05+T07 hill (X09) | Caruana hill climbing | 1.4271 ± 0.0024 (G08 .75, T05 .25) | – | <1 min | done |
| G08+T05+T07 geo (X08) | weighted geometric mean | 1.4258 ± 0.0026 | – | 1 min | done |
| G08+T05+T07 lin+temp (X10) | linear + temperature + 14 class biases | 1.4268 ± 0.0025 | – | 1 min | done |
| G08+T05+T07 geo+temp (X08+X10) | geometric + temperature/bias | 1.4257 ± 0.0027 | – | 1 min | done |
| G08+T05+T07 stack (X03) | multinomial LR on member log-probs (C=0.05) | 1.4236 ± 0.0027 | – | 8 min | done 5 Dec 01:06 — beat X01's 1.4265 without R09. C=0.05 fixed a priori |
| G08+F01+T05+T07 lin | linear blend, nested | 1.4215 ± 0.0024 (F01 .51, G08 .30, T05 .19, T07 0) | – | 4 min | done 5 Dec 14:01 |
| G08+F01+T05+T07 hill (X09) | Caruana hill climbing | 1.4215 ± 0.0024 (F01 .50, G08 .33, T05 .17) | – | <1 min | done |
| G08+F01+T05+T07 geo (X08) | weighted geometric mean | 1.4205 ± 0.0025 | – | 1 min | done |
| G08+F01+T05+T07 lin+temp (X10) | linear + temperature + 14 class biases | 1.4213 ± 0.0024 | – | 4 min | done |
| G08+F01+T05+T07 geo+temp (X08+X10) | geometric + temperature/bias | 1.4204 ± 0.0025 | – | 1 min | done |
| G08+F01+T05+T07 stack (X03) | multinomial LR on member log-probs (C=0.05, fixed a priori) | **1.4193 ± 0.0025** | – | 4 min | done 5 Dec 14:11. Best so far. Vs X01 1.4265: −0.0072. Vs earlier stack (no F01) 1.4236: −0.0043 |
| G08+F01+R09+T05+T07 lin | linear blend, nested, R09 added | 1.4214 ± 0.0024 (F01 .50, G08 .29, T05 .18, R09 .04, T07 0) | – | 7.2 min | done 5 Dec 20:04. Tiny vs no-R09 lin 1.4215 |
| G08+F01+R09+T05+T07 hill (X09) | Caruana hill climbing | 1.4215 ± 0.0024 (F01 .50, G08 .33, T05 .17, R09 0) | – | 0.2 min | done 5 Dec 20:05. Identical to no-R09 hill (R09 never picked) |
| G08+F01+R09+T05+T07 geo (X08) | weighted geometric mean | 1.4204 ± 0.0025 (F01 .46, G08 .27, T05 .23, R09 .04, T07 0) | – | 0.7 min | done 5 Dec 20:05. Tiny vs no-R09 geo 1.4205 |
| G08+F01+R09+T05+T07 lin+temp (X10) | linear + temperature + 14 class biases | 1.4212 ± 0.0024 | – | 7.1 min | done 5 Dec 20:12. Tiny vs no-R09 lin+temp 1.4213 |
| G08+F01+R09+T05+T07 geo+temp (X08+X10) | geometric + temperature/bias | 1.4203 ± 0.0025 | – | 1.2 min | done 5 Dec 20:13. Tiny vs no-R09 geo+temp 1.4204 |
| G08+F01+R09+T05+T07 stack (X03) | multinomial LR on member log-probs (C=0.05, fixed a priori) | 1.4194 ± 0.0025 | – | 7.2 min | done 5 Dec 20:20. Slightly worse than no-R09 stack 1.4193 (does not take the lead) |

Adding R09 (round-1 CV 1.4692, reproduced exactly) to G08+F01+T05+T07 does not beat the current best. Linear, geometric, and temperature combiners improve by only ~0.0001, with R09 weight 0.04 or less; hill climbing ignores R09 entirely; the stack gets slightly worse (1.4194 vs 1.4193). All of these still beat X01 (1.4265). G08-s1 OOF is not in yet, so seed averaging is still pending. Test scored: **0 times**. Do not score test until a frozen final candidate is chosen after W03 and G08-s1 OOFs exist.

Smoke tests (250 sequences, 2-fold, 2 epochs, not a result): F01, F02, W03 all pass the lookahead guard (max diff 0).

## Round-2 additions after W03 (5 Dec 21:35–22:05, run by the parent agent)

| G08+F01+R09+W03+T05+T07 lin / geo / hill / lin+temp / geo+temp | combiners with W03 added | 1.4213 / 1.4202 / 1.4216 / 1.4210 / 1.4200 | done 5 Dec |
| G08+F01+R09+W03+T05+T07 stack (X03) | LR stack, C=0.05 | 1.4192 ± 0.0024 | done 5 Dec. Same as the frozen 4-member stack (1.4193) |

## Test scoring #1 of round 2 (5 Dec 22:05 Gulf) — see FINAL_TEST_RECORD.txt

| candidate | nested CV | TEST (900 seq) |
|---|---|---|
| stack G08+F01+T05+T07 (frozen before scoring) | 1.4193 | **1.4495** |
| G08 alone (sanity check; round 1 refit model scored 1.4653) | 1.4329 | 1.4606 |

## D01–D05: CV-vs-test gap diagnostics (5 Dec 22:06–22:20, no test labels used) — files in diag/

| id | check | result |
|---|---|---|
| D01 | test pipeline: our G08 test probabilities vs round-1 `test_gru.csv` | same sequence order; argmax agrees on 95.4% (shuffled: 24%); mean abs diff 0.006. Same for T05 (95.4%), T07 (96.1%), R09 (90.1%). Pipeline is aligned. 1.4606 vs 1.4653 is fold-average vs single refit, not a bug |
| D02 | test prefix-length distribution | uniform over 90–220 (median 155); CV rows skew short (median 137). Re-weighting CV rows to a uniform prefix length changes every model by < 0.001 (stack 1.4194 → 1.4190). Not the cause |
| D03 | other covariates (last event mix, device family, firmware, time) | match train closely. Adversarial classifier train-cut vs test-last-row: AUC 0.505 without position columns (0.594 with them, only because my train cuts are not exactly uniform in length). No covariate shift |
| D04 | label-free expected test loss: mean predictive entropy of the stack on test vs on OOF | 1.4214 vs 1.4185: the model expects test only ~0.003 harder |
| D05 | noise of a 900-sequence one-cut score (2000 simulated draws from OOF) | sd **0.042** (95% range 1.338–1.503 for the stack, CV mean 1.419). The paired model-vs-model difference is much tighter: sd 0.006 |

Conclusion: the ~0.03 CV→test gap is mostly sampling noise from only 900 test labels (0.7 sd), not a protocol or distribution mismatch. Differences between models do carry over (CV: G08−stack = 0.0135; test: 1.4606−1.4495 = 0.011). So a test of 1.43 needs about 0.02 better CV than now (~1.40), or luck; there is no "gap fix" to be had.

## Round 2b jobs (launched 5 Dec ~22:10; resumable per fold)

| id | description | status |
|---|---|---|
| X02 gate stack | LR stack on G08,F01,R09,W03,T05 + context (prefix length, current event, severity) + log-prob × prefix-length interactions, C=0.05 | **1.4204 ± 0.0024** — worse than the plain stack (1.4192); lbfgs hit 300 iterations. Negative result: no regime effect worth gating on (consistent with D02: loss is flat in prefix length) |
| F03 | F01 + richer head (decay, trends, system_norm, severity_lags, gap_flags, run_length; d_late 128) | running (queueC) |
| L02 | late-fusion LSTM (F01 recipe) | queued after F03 |
| F01-s1, F01-s2 | F01 seeds for seed averaging | running (queueD started F01-s1 ~22:15) |
| G08x2 | average of G08 and G08-s1 probabilities (seed averaging) | **1.4278 ± 0.0024** (single seeds 1.4329 / 1.4331): −0.005 |
| G08x2+F01+R09+W03+T05+T07 geo / geo+temp | combiners with the 2-seed GRU | 1.4197 / 1.4195 |
| G08x2+F01+R09+W03+T05+T07 stack | LR stack C=0.05 | **1.4185 ± 0.0024** — new best CV (frozen stack 1.4193): −0.0008 |

## Re-blend with W03 (5 Dec 2026, 22:15 Gulf; G08-s1 not ready, fold 5 of 5 running)
W03 finished (CV 1.4595 ± 0.0023, leak guard passed). Members G08, F01, R09, W03, T05, T07; nested CV; test scored 0 times.
| G08+F01+R09+W03+T05+T07 lin | 1.4213 ± 0.0024 (F01 .50, G08 .29, W03 .11, T05 .08, R09 .03) |
| ... hill | 1.4216 ± 0.0024 (F01 .50, G08 .25, W03 .25) |
| ... geo | 1.4202 ± 0.0025 |
| ... lin+temp | 1.4210 ± 0.0024 |
| ... geo+temp | 1.4200 ± 0.0024 |
| ... stack (C=0.05, fixed a priori) | **1.4192 ± 0.0024** | new best by 0.0001 vs 1.4193 (within noise); vs X01 1.4265: -0.0073 |
W03 gives only ~0.0001 gain: it overlaps with T05/F01 (it takes T05's weight). Not a meaningful improvement.

## 6 Dec 01:15 — partial-fold comparison (folds 0–3; diag/partial_F03_F01s1.txt; same protocol, prefix 90–220)

| fold | G08 | G08-s1 | F01 | F01-s1 | F03 |
|---|---|---|---|---|---|
| 0 | 1.4296 | 1.4311 | 1.4264 | 1.4276 | 1.4312 |
| 1 | 1.4324 | 1.4326 | 1.4295 | 1.4301 | 1.4296 |
| 2 | 1.4368 | 1.4359 | 1.4307 | 1.4334 | 1.4308 |
| 3 | 1.4348 | 1.4357 | 1.4307 | 1.4337 | 1.4295 |
| mean (0–3) | 1.4334 | 1.4338 | 1.4293 | 1.4312 | 1.4303 |

Findings: F01 seed 1 is 0.0019 worse than F01 seed 0, so F01's headline gain over G08 (−0.0046) was partly seed luck; the
true late-fusion gain is about −0.003 (F01-s1 vs G08/G08-s1: −0.0022/−0.0026). F03 (richer head) is no better than F01
(+0.0009 vs F01, −0.0031 vs G08). More head features don't help: the GRU already extracts most of what the counts give.
Seeds differ by ~±0.002, so differences below ~0.003 between single runs are noise.

Rationale for next CPU jobs: (1) seed averaging is the only reliably positive lever so far (G08 pair: −0.005), so keep
adding diverse members rather than richer heads (no F03 seeds). (2) G08/F01 best epochs sit near the 50-epoch cap (38–49)
while d=256 overfits (best epoch ~18), so longer training at d=128 is the cheapest untested capacity change: F04 = F01 with
80 epochs, patience 6 (~65 min/fold uncontended). (3) L02 (LSTM) adds architecture diversity. Order: F04 then F01-s2 after
F01-s1 (queueE); L02 after F03 (queueC). Auto re-stack watcher (`watch_restack.sh`) builds F01x2 and F01x2+F03 stacks, C=0.05 fixed.
Realistic outlook: CV will likely land ~1.416–1.418 on CPU; ~1.40 is not reachable by seeds/heads alone.

## 6 Dec 03:50–04:05 — F01/F03 members and re-stacks (nested CV; stack C=0.05 fixed; compare with previous best 1.4185)

| id | description | CV | vs 1.4185 |
|---|---|---|---|
| F01-s1 | F01 seed 1 | 1.4301 ± 0.0031 | – (F01 s0: 1.4283) |
| F03 | F01 + richer head | 1.4290 ± 0.0025 | – (no F03 seeds) |
| F01x2 | mean of F01, F01-s1 | 1.4234 ± 0.0028 | – (seed averaging −0.005 again) |
| F01F03 | mean of F01, F01-s1, F03 | 1.4208 ± 0.0025 | – (3-model late-fusion average, −0.003 vs F01x2) |
| G08x2+F01x2+R09+W03+T05+T07 geo | | 1.4187 ± 0.0027 | +0.0002 |
| G08x2+F01x2+R09+W03+T05+T07 stack | | 1.4177 ± 0.0026 | −0.0008 |
| G08x2+F01x2+F03+R09+W03+T05+T07 geo | F03 as separate member | 1.4177 ± 0.0024 (F01x2 .39, F03 .24, G08x2 .18, W03 .11, T05 .10) | −0.0008 |
| G08x2+F01x2+F03+R09+W03+T05+T07 stack | | **1.4169 ± 0.0023** | **−0.0016 — NEW BEST CV** |
| G08x2+F01F03+R09+W03+T05+T07 geo | | 1.4177 ± 0.0024 | −0.0008 |
| G08x2+F01F03+R09+W03+T05+T07 stack | | **1.4169 ± 0.0024** | −0.0016 (tie) |

New best CV **1.4169** (vs X01 1.4265: −0.0096; vs frozen test candidate 1.4193: −0.0024). Gains per added member are
now ~0.0008, as predicted. Not enough for a test scoring (trigger: ~1.41). Test scored: still 1 time in round 2.
Queues healthy at 04:05: F04 (queueE, started 03:49) → F01-s2; L02 (queueC, started 03:51); folds resume from oof/parts/.
Both log files are redirected correctly (they stay empty until a fold finishes). F04 and L02 each need 5–6 h at 2 jobs on 8 cores.

## 6 Dec 04:20 — CPU-only plan (GPU dropped; experiments wrap up by Wed 9 Dec midday)

Ranked by expected CV gain per CPU-hour (8 cores, 2 big jobs already running, so extras get 1–2 threads):

| rank | idea | expected gain | cost | status / rationale |
|---|---|---|---|---|
| 1 | N04 causal dilated TCN + late-fusion head | −0.001…−0.003 in stack | ~2 h/5 folds at 2 threads (guess) | **running** (queueG). Different inductive bias from GRU (fixed look-back, no recurrence) → most diverse cheap member. Leak guard passed |
| 2 | F05: F01 + auxiliary heads predicting events t+2 and t+3 | −0.002…−0.004 single model | = F01 (~3.5 h) | **queued after F04 (queueF), replaces F01-s2.** Extra targets regularise the hidden state toward longer-horizon structure; heads are dropped at prediction time. Also a new seed, so averaging gain is kept |
| 3 | L02 LSTM, F04 80-epoch F01 | −0.001 each in stack | running | L02 fold 0: 1.4312, F04 fold 0: 1.4290 vs F01 1.4264/1.4276 (seed noise ±0.002): no single-model gain, they are diversity/seed members |
| 4 | Markov/n-gram member (B03 4-gram) | ~0 | seconds | **done, rejected:** B03 1.6446 alone; added to the best stack it gets weight 0 and CV is unchanged (1.4169) |
| 5 | richer tree features (HGB with run_length, severity_lags, gap_flags, dynamics, decay) | −0.0005 | ~1 h at 2 threads | not started: EDA found these within noise; trees already have weight ~0.2 and W03 (decay) gave only −0.0008 |
| 6 | label smoothing, SWA/EMA | ≤ 0.001 | needs a full retrain each | not started: round 1 measured ECE 0.0005 (already calibrated, smoothing would hurt); the cosine schedule already ends at lr→0, which is most of what SWA gives |
| 7 | train only on prefix lengths 90–220 / reweight to test lengths | negative | – | **rejected on evidence:** round-1 E05 (drop warm-up targets from the loss) was worse, 1.4439 vs 1.4394; and test lengths don't change validation (D02) |
| 8 | per-prefix-length-bucket stacking | ~0 | minutes | **rejected on evidence:** X02 gate was worse (1.4204 vs 1.4192); loss is flat across prefix length |
| 9 | distillation of the stack into one net | unclear | needs inner-fold OOF stack (nested), ≥2× cost | skipped: complex and leaky if done carelessly; gain is mostly already captured by the stack |

F01-s2 is dropped (F05 serves as the next F01-family member with more expected upside).

## 6 Dec 04:45 — fold-0 results and re-plan (partial: fold 0 only; blends scored by 2-way sequence-parity split inside fold 0)

| model | fold 0 alone | geo-blend of G08+F01+T05 on fold 0 | with it added |
|---|---|---|---|
| (reference: F01 1.4264, F01-s1 1.4276, G08 1.4296) | | 1.4185 | |
| N04 causal TCN (20 min/fold at 2 threads) | 1.4358 | | **1.4137 (−0.0048)** |
| L02 late-fusion LSTM | 1.4312 | | 1.4175 (−0.0010) |
| F04 F01 80 epochs | 1.4290 | | 1.4184 (−0.0001) |
| N04+L02+F04 | | | 1.4132 (−0.0053) |

Decision: the TCN is only 0.006 worse than the GRU alone but makes quite different errors, so it adds almost 5× more to the blend than the LSTM
and ~50× more than the longer-trained GRU, and it costs 1/3 of a GRU run. **Killed F04 (no gain) and L02 (small gain; fold 1–2 files kept
in oof/parts/, resumable) to free cores. Running now: F05 (aux heads, 4 threads), N04 folds 2–5 (2 threads), N05 = TCN with kernel 5 (2 threads), then N04 seed 1.**
NOTE: the routine at 09:45 that re-stacks with L02 and F04 will find neither complete — it should be run later with N04/N05/F05 instead.

## 6 Dec 18:05–18:30 — TCN members and new best CV (nested CV; stack C=0.05 fixed; base members G08x2, F01F03, R09, W03, T05, T07)

| id | description | CV | note |
|---|---|---|---|
| N04 | causal TCN, k=3, d=96, receptive field 127, late-fusion head | 1.4370 ± 0.0025 | 6 pp worse than the GRU alone |
| N05 | TCN, kernel 5, d=112 | 1.4456 ± 0.0026 | |
| N04N05 | average of N04 and N05 | 1.4316 ± 0.0025 | averaging two TCNs −0.005 |
| base + N05, geo | | 1.4151 ± 0.0024 | vs 1.4169: −0.0018 |
| base + N05, **stack** | | **1.4135 ± 0.0023** | −0.0034 |
| base + N04 + N05 (separate), geo | | 1.4138 ± 0.0024 | |
| base + N04 + N05 (separate), **stack** | | **1.4119 ± 0.0023** | **NEW BEST CV (vs 1.4169: −0.0050; vs X01 1.4265: −0.0146; vs scored candidate 1.4193: −0.0074)** |
| base + N04N05 (averaged), geo / stack | | 1.4139 / 1.4119 | same as separate |
| F05 (aux heads) | folds 0–3: 1.4294, 1.4332, 1.4334, 1.4360 vs F01 1.4264, 1.4295, 1.4307, 1.4307 | | worse than F01 by 0.003 on average: **rejected, killed (3 of 5 folds saved)** |

The fold-0 forecast held: TCNs are the most valuable diverse member (−0.005 in the stack). Weights in the geometric blend: F01F03 0.47, N04 0.22, G08x2 0.12, N05 0.11, W03 0.05, T05 0.04.
Test not scored this session (round-2 count stays 1). Best CV 1.4119 is still above the ~1.41 trigger; more TCN seeds/variants are the next lever.

### Slowdown diagnosis (6 Dec 18:05)
The box VM was paused/restored over and over: `dmesg` shows 212 "random: crng reseeded due to virtual machine fork" events (snapshot/restore),
plus "virtio_balloon Out of puff" memory-balloon messages. File times of saved folds show multi-hour gaps with no progress (e.g. 10:09 → 14:15), while
process run time (etime) is only ~1.5 h for jobs launched 04:45 — so the jobs got only a small fraction of the wall-clock time as CPU time. Fold "durations" in the logs are wall-clock and include the paused time. No crash:
no job died (the OOM message at 18:20 killed nothing that mattered; all jobs are alive). Practical consequence: background jobs advance mainly while the box is awake; plan on far less than 24 h/day of compute.

### Queue state 18:30 (all resumable from oof/parts/, 8 threads)
N04-s1 (2 thr, fold 2/5), N05-s1 (3 thr), N06 = TCN with receptive field 255 (3 thr). F05 killed (no gain). L02 (2 of 5) and F04 (1 of 5) stay paused: LSTM/long GRU added ≤0.001 in fold-0 tests.

## 6 Dec 18:15–18:40 — GPU arm on the MBZUAI student cluster (OOF only; no stacking, no test scoring here)

Setup: `~/eventflow_gpu` on login-student-lab (chmod 700): `code/` (copy of round2-cpu src+scripts, plus `scripts/gpu_oof.py`),
`data/` (train + test CSVs only; **test labels not copied**), own conda env `env/` (python 3.13, torch 2.11.0+cu128 — 2.14.1 has no
cu128 wheel and the node driver 570 tops out at CUDA 12.8; numpy 2.5.3, pandas 3.1.0, scikit-learn 1.9.1 same as box).
Copies of the job scripts: `round2/gpu/`.
`gpu_oof.py` = `cpu_oof.py` with `--device cuda`, `--override` JSON (bigger variants), `--tag`, smoke flags; same folds (seed 2210),
same per-fold resume cache, same npz keys/dtypes/rows (checked: row/fold/y/test_seq identical to box G08.npz).
Scheduler limits found: ws-ia QOS = 2 running jobs per user, **shared with another agent of the same user (it holds both)**, so ws-ia is not used.
Partition `gpu` QOS gpu-1 = 1 GPU / 16 CPU / 90 GB per user, 8 h wall. We run one `ef_pool` job there: 4 model processes share the GPU.
TF32 is switched off (exact fp32) after the TCN failed the fold-0 look-ahead check at max|diff| ~2e-4 > atol 1e-5 with TF32 on
(numerical, not a leak: the same model passes at 0.0 on CPU). Those 4 N04 runs were discarded and re-queued.

Smoke (job 354152, G08, 1 fold, 2 epochs): 0.2 min. Full G08 fold on GPU: ~0.8 min (box CPU: ~1.5–3 h/fold).

| id | where | CV | folds | note |
|---|---|---|---|---|
| G08-gpu | GPU | 1.4320 ± 0.0025 | 1.4302 1.4316 1.4353 1.4341 1.4286 | reproduction of box G08 (1.4329; 1.4296 1.4324 1.4368 1.4348 1.4311): within seed noise; OOF corr 0.995 |
| F01-s2 | GPU | 1.4286 ± 0.0032 | | |
| F01-s3 | GPU | 1.4304 ± 0.0020 | | |
| F01-s4 | GPU | 1.4285 ± 0.0031 | | |
| F01-s5 | GPU | 1.4293 ± 0.0026 | | |

OOFs: `oof/gpu/*.npz` (same format as `oof/*.npz`). Per-model CV records: `logs/gpu_results.jsonl`.

### GPU arm update 6 Dec 19:15 (34 OOFs on box in oof/gpu/, all format-checked vs box G08.npz; all passed the fold-0 look-ahead check)
Pool job 354169 (4 procs sharing 1 GPU) runs ~3.5–6 min per model (5 folds), i.e. ~0.8–1.2 min per fold per process. Whole 48-task list finishes ~19:20.
Single-model CV (GPU): N04 seeds s2–s10: 1.4369–1.4385 (mean ≈1.4376); N06 s2–s5: 1.4412–1.4430; F01 s2–s10: 1.4282–1.4304;
F03 s1–s3: 1.4265–1.4292; G08 s2–s3: 1.4339, 1.4350; L02-s1 1.4317; bigger variants were WORSE: N04-d256 1.4454, G08-d256 1.4403,
F01-d256 1.4371, F01-d256-e80 1.4375, N04-d192-k5 1.4470. Seeds are the lever, not width. R09-s3 1.4752. Full table: logs/gpu_results.jsonl.

## 6 Dec 19:15 — GPU seed OOFs: pre-registered averaging and candidate member lists (written BEFORE any stack was run)

GPU OOFs (oof/gpu/, symlinked into oof/; checked: row, fold, y, test_seq identical to the box OOFs, probabilities sum to 1; per-model CVs in logs/gpu_results.jsonl).
Box CPU runs stopped to free CPU: N04-s1 (2 folds saved), N06 (partial), queues H/I; N05-s1 left running (N05 is not on the GPU).

Seed-average definitions (mean of probabilities, no refit, no selection among seeds):
- G08xK = G08, G08-s1, G08-gpu, G08-s2, G08-s3 · F01xK = F01, F01-s1, F01-s2…s10 · F03xK = F03, F03-s1…s3
- N04xK = N04, N04-s2…s10 · N06xK = N06-s2…s5 · L02xK = L02-s1 (s2 added when it arrives)
- F01d256x2 = F01-d256, F01-d256-e80 (the two d256 F01 runs); N04-d256, G08-d256 stay single.
- N05 (single, 1.4456), R09, W03, T05, T07 as before.

Candidate member lists (stack C=0.05 fixed, geometric blend, linear blend; nested CV; compare to best 1.4119):
- S1: G08xK, F01xK, F03xK, N04xK, N06xK, L02xK, N05, R09, W03, T05, T07
- S2: G08xK, F01xK, F03xK, N04xK, N05, R09, W03, T05, T07 (no N06/L02: tests whether they add anything)
- S3 (compact): GRUfam = mean(G08xK, F01xK, F03xK), TCNfam = mean(N04xK, N06xK, N05), L02xK, R09, W03, T05, T07
- S4: S1 + F01d256x2 + N04-d256 + G08-d256 (tests the d256 variants)
Selection rule: the best of these by nested CV; no other subsets get tried after seeing results. Test is not scored.

### Results of the pre-registered runs (6 Dec 19:35; nested CV, stack C=0.05; previous best 1.4119)

Seed averages (CV): G08xK 1.4255 (5 runs; single seeds ≈1.433) · F01xK **1.4190** (11 runs; single ≈1.429) · F03xK 1.4199 (4) · N04xK 1.4249 (10; single ≈1.437) ·
N06xK 1.4299 (4; single ≈1.442) · L02xK 1.4317 (1) · F01d256x2 1.4344 · GRUfam (=mean G08xK,F01xK,F03xK) 1.4181 · TCNfam (=mean N04xK,N06xK,N05) 1.4263.
d256 singles: F01-d256 1.4371, F01-d256-e80 1.4375, N04-d256 1.4454, G08-d256 1.4403, N04-d192-k5 1.4470 (all worse than their d128/d96 versions: bigger = no better).

| candidate | geometric | stack | vs 1.4119 |
|---|---|---|---|
| S1 (all averaged members incl. N06, L02, N05) | 1.4139 | 1.4102 ± 0.0022 | −0.0017 |
| **S2** (G08xK, F01xK, F03xK, N04xK, N05, R09, W03, T05, T07) | 1.4120 | **1.4100 ± 0.0023** | **−0.0019 — NEW BEST CV** |
| S3 (GRUfam, TCNfam, L02xK, R09, W03, T05, T07) | 1.4127 | 1.4107 ± 0.0021 | −0.0012 |
| S4 (S1 + d256 variants) | 1.4139 | 1.4109 ± 0.0023 | −0.0010 |

Reading: ~30 extra seeds moved the stack only 1.4119 → 1.4100. All four candidates are within 0.001 of each other (fold sd 0.0022): the ensemble is saturating, more seeds of the same
architectures will give ≲0.001. N06/L02/d256 members add nothing (S2 without them ≥ S1, S4). Geometric weights in S2: N04xK 0.35, F03xK 0.31, F01xK 0.25.
Caveat: the geometric optimiser (L-BFGS from equal weights) gave S1 geo worse than S2 geo although S1 ⊃ S2 — it stops early on a flat objective, so geo numbers for big member lists are pessimistic; the stack numbers are the ones to trust.
Frozen-candidate suggestion (selected by CV only): S2 stack, CV 1.4100. Test not scored.

## 6 Dec 19:35–20:35 — GPU arm, new kinds of member (single-model CV; seed-average = mean of OOF probabilities over seeds, fold-mean log loss; OOFs in oof/gpu/)
Code (local branch round2-cpu, not pushed): `networks.py` +LateFusionTransformer, +HierLateFusionGRU, `Head(d_hidden)`; `trainer.py` ARCHS; `registry.py` NF3, RF, HF, HF60, HF100, RF50, F03H, F03D3, F03D1, F03W, NF3K5.
All new nets unit-tested for causality (perturbing events after t leaves outputs ≤ t unchanged: max diff 0.0) and passed the fold-0 look-ahead check inside the runs.
1-fold check (fold 0, 1 seed): NF3 1.4340 (N04 1.4363), RF 1.4611 (R09 1.4670), HF-30 1.4644 (F01 1.4263), F03 1.4264.

| member | what | single-seed CV | seeds | seed-average CV |
|---|---|---|---|---|
| NF3 | N04 TCN + F03 rich late head (d_late 128) | 1.4356–1.4360 (mean 1.4358) | s1–s4 (s5–s8 queued) | **1.4248** (N04 single 1.4370) |
| RF | R09 Transformer trunk (ctx 20, lr 3e-3) + F03 late head | 1.4600–1.4617 (1.4609) | s1–s4 (s5–s6 queued) | 1.4458 (R09 single 1.4692) |
| HF100 | hierarchical GRU: local GRUs over blocks of 100 (+ half-shifted) + GRU on pooled block summaries + late head | 1.4452–1.4492 (1.4476) | s1–s4 (s5–s6 queued) | 1.4331 |
| HF60 | same, blocks of 60 | 1.4510, 1.4486 | s1–s2 | 1.4415 |
| HF (blocks of 30) | same, blocks of 30 | 1.4652 | s1 | – (local window too short → weak; superseded by HF100) |
| F03H | F03, head d_late 256 + hidden 512 | 1.4286 / 1.4295 / 1.4299 | s1–s3 | 1.4211 |
| F03D3 | F03, dropout 0.3 | 1.4273 / 1.4286 / 1.4267 (1.4275) | s1–s3 (s4–s5 queued) | 1.4217 |
| F03D1 | F03, dropout 0.1 | 1.4319 / 1.4323 / 1.4315 | s1–s3 | 1.4225 |
| F03W | F03, extra count windows (5,10,20,50,100,200) + trend windows | 1.4285 / 1.4295 / 1.4275 (1.4285) | s1–s3 (s4–s5 queued) | 1.4209 |
| RF50 | RF with context 50 | 1.4927 | s1 | rejected (much worse than ctx 20) |
Reading: NF3 is the best TCN (−0.0012 vs N04 single, seed average 1.4248); F03D3 (dropout 0.3) and F03W are the best F03 variants (−0.001 vs F03 ≈1.4285); larger head / dropout 0.1 no gain. The hierarchical GRU is much weaker than the plain GRU alone
(1.4476 vs 1.4283) but is a different kind of model; usefulness for the stack is not yet measured (stack is run by the other worker). Also pulled: R09 s1–s3 (1.4706/1.4708/1.4752), N05 s2–s4, N06 s6–s8 (1.441–1.443), G08 s4–s6 (1.4336–1.4341), F03 s4–s5 (1.4281/1.4283), L02-s2 1.4319.
Timing: 4 models share one RTX 5000 Ada: 3.5–6.5 min per 5-fold model (≈1 min/fold).

## Test scoring #2 of round 2 (6 Dec 19:53 Gulf; approved by Iskhak) — see FINAL_TEST_RECORD.txt

| candidate | nested CV | TEST (900 seq) |
|---|---|---|
| S2 stack (G08xK, F01xK, F03xK, N04xK, N05, R09, W03, T05, T07; C=0.05; frozen on CV before scoring) | 1.4100 ± 0.0023 | **1.4322** |
| G08 alone (pipeline sanity check) | 1.4329 | 1.4606 (reproduces scoring #1 to 6 digits) |

CV→test gap 0.022 (scoring #1: 0.030; X01 round 1: 0.025), all within the ±0.04 sampling noise of 900 labels (diag/). Test-scoring count in round 2: **2** (disclose in the report).
Improvement on test vs scoring #1: 1.4495 → 1.4322 (−0.0173) while CV improved 1.4193 → 1.4100 (−0.0093), vs X01 test 1.4519: −0.0197.

## 6 Dec 20:40 — rebuilt seed averages and PRE-REGISTERED candidate lists for the 77-OOF batch (written before any stack was run)

All 77 GPU OOFs verified aligned (row, fold, y, test_seq identical). Averages (mean of probabilities, all listed seeds, no selection among seeds):
G08xK = G08, G08-s1, G08-gpu, G08-s2…s6 · F01xK = F01, F01-s1, F01-s2…s10 · F03xK = F03, F03-s1…s5 · F03famK = F03xK runs + F03D1/F03D3/F03H/F03W seeds 1–3 (one average) ·
N04xK = N04, N04-s2…s10 · NF3xK = NF3-s1…s4 · N05xK = N05, N05-s1 (box), N05-s2…s4 · N06xK = N06-s2…s8 · RFxK = RF-s1…s4 · HFxK = HF60-s1,s2 + HF100-s1…s4 ·
L02xK = L02-s1, s2 · R09xK = R09, R09-s1…s3. W03, T05, T07 single.

Candidates (stack C=0.05 and geometric blend; nested CV; reference best 1.4100):
- A = S2 rebuilt: G08xK, F01xK, F03xK, N04xK, N05xK, R09xK, W03, T05, T07
- B = A + NF3xK
- C = A + HFxK + RFxK
- E = A + NF3xK + HFxK + RFxK
- D = all families: G08xK, F01xK, F03famK, N04xK, NF3xK, N05xK, N06xK, RFxK, HFxK, L02xK, R09xK, W03, T05, T07
Rule: report all; best by nested CV is the next frozen candidate. No test scoring. At most 4 threads (EDA job shares the box).

### Results (6 Dec 21:10; nested CV; reference best 1.4100 = scored S2)

Seed averages (runs): G08xK 1.4244 (8) · F01xK 1.4190 (11) · F03xK 1.4190 (6) · **F03famK 1.4180 (18, best single family)** · N04xK 1.4249 (10) · NF3xK 1.4248 (4; single ≈1.436) · N05xK 1.4297 (5) · N06xK 1.4283 (7) ·
RFxK 1.4458 (4; late-fusion Transformer, single ≈1.461) · HFxK 1.4303 (6; hierarchical GRU, single ≈1.45) · L02xK 1.4246 (2; single 1.432: LSTM benefits most from averaging) · R09xK 1.4501 (4; single 1.4692–1.4752).

| candidate | stack | geometric |
|---|---|---|
| A = S2 rebuilt with more seeds | 1.4095 ± 0.0023 | 1.4118 |
| B = A + NF3xK | **1.4090 ± 0.0023** | 1.4114 |
| C = A + HFxK + RFxK | 1.4094 ± 0.0023 | 1.4118 |
| E = A + NF3xK + HFxK + RFxK | **1.4090 ± 0.0023** | 1.4120 |
| D = all families | **1.4090 ± 0.0023** | 1.4114 |

Best by nested CV: B = E = D tie at **1.4090** (−0.0010 vs scored S2 1.4100; −0.0175 vs X01 1.4265). Simplest of the tie: **B**. Saturated: every candidate is within 0.0005 of the others (fold sd 0.0023).
Which families matter (geometric weights, D): F03famK 0.30, NF3xK 0.27, F01xK 0.17, N04xK 0.12, L02xK 0.07, W03 0.02, T05 0.03, G08xK 0.03; **zero weight: RFxK, HFxK, N05xK, N06xK, R09xK, T07**.
Stack without F03/NF3 weights gets A→B only −0.0005 from NF3; HF/RF add nothing (C vs A −0.0001; E = B). NF3 (TCN with F03's richer head) took over weight from N04 (0.33 → 0.12) — the richer head is what matters in both GRU and TCN.
Not scored on test. (Round-2 test scorings: 2.) Expected test for B ≈ S2's 1.4322 minus ≈0.001 — i.e. no real change.

### GPU arm pull 6 Dec 21:30 (DLE-2)
Pulled and format-checked (rows/folds/y/test_seq identical to box G08.npz, finite, rows sum to 1): NF3-s5 1.4362, NF3-s6 1.4349, NF3-s7 1.4367, F03D3-s4 1.4268, F03W-s5 1.4277 → oof/gpu/ now 82 files.
NOT produced: NF3-s8, NF3K5-s1..s3, HF100-s5/s6, RF-s5/s6, F03D3-s5, F03W-s4. Cause: CUDA out-of-memory at 20:32–20:36 — the GPU Slurm gave us (gpu-01, GPU 6) is also used by other users' processes (another user held 32 GB of its 32 GB). Nothing wrong with our code. HF100-s5/6 and RF-s5/6 dropped from the queue (zero stack weight).
Fix: ef_pool now waits for ≥10 GB free on its GPU and retries OOM-failed tasks up to 8×; our own pool jobs only.

### GPU arm pull 6 Dec 23:05 (DLE-2): all 24 retry-pool OOFs arrived and passed the format check (rows/folds/y/test_seq identical to box G08.npz, finite, rows sum to 1). oof/gpu/ now 106 files.
Single-seed CV: NF3 s8/s9/s10 1.4359/1.4360/1.4368 · F03D3 s5–s10 1.4268 1.4261 1.4299 1.4292 1.4273 1.4274 · F03W s4,s6–s10 1.4267 1.4265 1.4279 1.4278 1.4286 1.4280 ·
F03L (F03 head on an LSTM) s1–s6 1.4313 1.4306 1.4300 1.4300 1.4311 1.4306 · NF3K5 (TCN k5/d112 + F03 head) s1–s3 1.4434 1.4424 1.4437.
Seed-average CV (mean of OOF probabilities over all seeds in oof/gpu/): **F03W ×10 1.4178**, F03L ×6 1.4190, F03D3 ×10 1.4198, NF3 ×10 1.4232, NF3K5 ×3 1.4315.
Reading: F03W is the best F03-head family; the LSTM head F03L is as good as the GRU ones and a different cell (candidate for diversity); NF3K5 is weaker than NF3 (like N05 vs N04).

## 6 Dec 23:10 — PRE-REGISTERED averages and candidates for the 106-OOF batch (written before any run)

Seed averages (mean of probabilities, every listed run, no seed selection):
- G08xK2, F01xK2, N04xK2, N05xK, L02xK2, R09xK, W03, T05, T07: as in the 21:10 batch.
- F03xK2 = F03, F03-s1…s5 (6) · F03D3xK = F03D3-s1…s10 · F03WxK = F03W-s1…s10 · F03HxK = F03H-s1…s3
- F03famK2 = ALL F03-head GRU runs pooled: F03, F03-s1…s5, F03D1-s1…s3, F03D3-s1…s10, F03H-s1…s3, F03W-s1…s10 (32 runs)
- NF3xK2 = NF3-s1…s10 · NF3K5xK = NF3K5-s1…s3 · F03LxK = F03L-s1…s6 (F03 head on an LSTM)

Candidates (stack C=0.05 and geometric blend; nested CV on the same 5 folds, seed 2210; reference: B 1.4090, S2 1.4100):
- B'  = G08xK2, F01xK2, F03famK2, N04xK2, N05xK, R09xK, W03, T05, T07, NF3xK2
- B'L = B' + F03LxK
- B'LK = B' + F03LxK + NF3K5xK
- B'sep = G08xK2, F01xK2, F03xK2, F03D3xK, F03WxK, F03HxK, N04xK2, N05xK, R09xK, W03, T05, T07, NF3xK2, F03LxK (F03 variants kept separate)
Then: ambient_index 14-intercept + 14-slope class correction (EDA r21 method: logits += b + w*ambient, ambient standardised, missing→0) fitted on 4 folds of the best candidate's nested OOF and applied to the 5th; per-fold delta reported.
Rule: report all four; best by nested CV (ties → fewest members) is the frozen candidate. No test scoring. ≤ 2+2 threads.
