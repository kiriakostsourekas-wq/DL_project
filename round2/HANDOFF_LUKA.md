# Round 2 handoff (engineering notes)

Historical handoff from 6 December. For the integrated frozen S2 recipe, current commands and reviewed interpretation limits, use [README.md](README.md). The predictions and numerical records below have been preserved. “Nested CV” here means combiner cross-fitting only; calibration and no-signal statements below are exploratory interpretations, not proofs.

Status as of 6 Dec 2026 23:30 (Gulf). Experiments are **stopped**; everything below is reproducible from this branch plus the course CSVs.
Author of the round-2 work: Iskhak (with an automated assistant). Next: Luka continues (re-stack, remaining gains, report numbers).

## 1. Where things are

| path | content |
|---|---|
| `src/eventflow/registry.py`, `seqmodels/networks.py`, `seqmodels/trainer.py` | model registry and networks (all round-2 members); `features.py`/`data.py` carry the round-2 causal feature groups (off by default) |
| `src/eventflow/blending.py` | combiners: linear, geometric (X08), hill climbing (X09), class-temperature (X10), LR stack (X03); nested-CV scorer |
| `scripts/cpu_oof.py`, `scripts/gpu_oof.py` | 5-fold OOF + test-probability driver for one registry id (GPU version adds `--device cuda`, `--override` JSON, `--tag`, smoke flags) |
| `scripts/avg_oof.py` | seed averaging (mean of probabilities, no refit) |
| `scripts/blend.py` | members -> combiners, nested CV, writes `blends/<tag>_<combiner>.npz` |
| `scripts/gate_stack.py`, `scripts/ambient_corr.py`, `scripts/partial.py` | regime-gated stack (worse, X02), nested `ambient_index` correction, partial-fold scorer |
| `round2/gpu/` | Slurm scripts: `ef_pool.sh` (pool), `ef_array.sh`, `ef_smoke.sh`, `setup.sh` (env), `tasks.tsv` (final task list) |
| `round2/queues/` | the shell drivers that were actually run (seed lists, candidate lists). Historical: paths were generalised but they were not re-run after cleanup |
| `round2/eda/` | `EDA_REPORT.md` (20 rounds), `rNN.py`, `hmm.py`, CSV outputs, `figs/*.png` |
| `round2/docs/` | `EXPERIMENTS.md` (full log), `FINAL_TEST_RECORD.txt`, `GPU_QUEUE.md`, `results.jsonl`, `gpu_results.jsonl` (per-model/blend CV records), `logs/` |
| `eda/`, `results/eda2*`, `notebooks/03_deep_eda.ipynb` | earlier round-2 EDA (feature groups); documented in `eda/FINDINGS.md` |

**Not in git (git-ignored): data, OOF arrays, blend arrays, weights.** OOF/blend `.npz` files total ~7 GB on Iskhak's box (`oof/` 5 GB, `blends/` 2.2 GB), so they must be regenerated with the scripts below or shared out of band. Data: `eventflow_*.csv` stay out of the repo (public repo, test labels).

Environment variables:
- `EVENTFLOW_DATA_DIR` folder with `eventflow_train.csv`, `eventflow_test.csv` (OOF/stack work does not need the labels file).
- `EVENTFLOW_RUNS` where `oof/`, `blends/`, `logs/` live (default `<repo>/round2_runs`). `mkdir -p $EVENTFLOW_RUNS/{oof,blends,logs}` first.

## 2. Results

Protocol: 5-fold CV grouped by `sequence_id` (seed 2210), scored at prefix lengths 90-220 (596,953 rows); combiners are scored with **nested CV** (fit on 4 folds' OOF rows, score the fifth); LR stack C=0.05 fixed a priori (not tuned); selection on CV only.

| model | nested CV | test (900) | note |
|---|---|---|---|
| X01 (round 1, Kyriakos): G08+R09+T05+T07 linear blend | 1.4265 | 1.4519 | baseline we are beating |
| 4-member stack G08+F01+T05+T07 | 1.4193 | 1.4495 | round-2 test scoring #1 (5 Dec 22:05) |
| **S2 stack** (G08xK, F01xK, F03xK, N04xK, N05, R09, W03, T05, T07; C=0.05) | **1.4100 ± 0.0023** | **1.4322** | round-2 test scoring #2 (6 Dec 19:53, approved by Iskhak). Best *scored* model |
| candidate B = S2 rebuilt with more seeds + NF3xK (77 OOFs) | **1.4090 ± 0.0023** | not scored | best CV. Frozen by CV only. B/E/D tie; B has the fewest members |

**Test-scoring count in round 2 is 2 (#1 and #2); it must be disclosed in the report** (see `round2/docs/FINAL_TEST_RECORD.txt`). Do not score more than necessary: with 900 labels the test score has sd ~0.04.

CV-to-test gap: 0.030 (#1), 0.022 (#2), 0.025 (X01). Rule of thumb: with a ~0.022 gap you need **CV ≈ 1.408** for an even chance at test < 1.43. B (1.4090) projects to ≈ 1.431.

Single-family seed averages (CV, mean of probabilities over seeds): F03W x10 1.4178, F03L x6 1.4190, F03D3 x10 1.4198, F03 x6 1.4190, F01 x11 1.4190, NF3 x10 1.4232, N04 x10 1.4249, G08 x8 1.4244, NF3K5 x3 1.4315. Singles: F03-head GRU ~1.427-1.430, G08 ~1.433, N04 ~1.437, NF3 ~1.436, RF ~1.461, HF100 ~1.448, R09 ~1.47.

**The 24 later OOFs (retry batch: seeds that extend F03W to x10, F03L x6, F03D3 x10, NF3 x10, NF3K5 x3; 106 GPU OOFs in total) were produced but never re-stacked** because the run was stopped. The pre-registered candidate lists for that batch (B', B'L, B'LK, B'sep) are at the end of `round2/docs/EXPERIMENTS.md`; no result exists for them.

What the stack uses (candidate D, geometric weights): F03-head GRU family 0.30, NF3 0.27, F01 0.17, N04 0.12, L02 0.07, W03 0.02, T05 0.03, G08 0.03. Zero weight: RF, HF, N05, N06, R09, T07. The richer late-fusion head is what helps (GRU and TCN). Width (d256) is worse; more F01/N04 seeds are saturated.

## 3. Models (registry ids)

All sequence models are causal; each run does a fold-0 look-ahead leak guard (perturb future events, outputs must not change; TF32 must stay off).
- `G08` GRU 2x128 (round 1). `F01` late-fusion GRU (counts/recency/timing concatenated at the head). `F03` richer late head (d_late 128, feature groups decay/trends/system_norm/severity_lags/gap_flags/run_length). Variants: `F03H` bigger head, `F03D1`/`F03D3` dropout 0.1/0.3, `F03W` extra count/trend windows, `F03L` LSTM cell.
- `N04`, `N05` (k5, d112), `N06` (full-prefix) causal TCNs; `NF3` = N04 trunk + F03 head; `NF3K5` = N05-style + F03 head.
- `L02` late-fusion LSTM; `R09` causal Transformer (ctx 20, lr 3e-3); `RF` = R09 + F03 head; `HF`/`HF60`/`HF100` hierarchical GRU.
- `W03` HistGB + decay counts; `T05` HistGB; `T07` logistic regression.
- Rejected: RF50, HF (block 30), F05 (aux horizons), d256 variants, HMM / n-gram members, gated stack (X02).

## 4. Reproduce

```bash
export EVENTFLOW_DATA_DIR=/path/to/csvs EVENTFLOW_RUNS=$PWD/round2_runs; mkdir -p $EVENTFLOW_RUNS/{oof,blends,logs}
# one model, one seed (5 folds, resumable per fold; writes $EVENTFLOW_RUNS/oof/<tag>.npz)
python scripts/gpu_oof.py F03W --seed 3 --tag F03W-s3          # GPU
python scripts/cpu_oof.py F01 --seed 1 --threads 4               # CPU (hours per model; ~1 min/fold on a GPU)
python scripts/cpu_oof.py T05; python scripts/cpu_oof.py T07; python scripts/cpu_oof.py W03   # classical members
# seed average (mean of probabilities)
python scripts/avg_oof.py F03WxK F03W-s1,F03W-s2,...,F03W-s10
# stack and geometric blend with nested CV (C=0.05 for the stack); writes blends/<tag>_stack.npz, _geo.npz
python scripts/blend.py G08xK2,F01xK2,F03xK2,N04xK2,N05xK,R09xK,W03,T05,T07 --tag cA --only stack,geo
# ambient_index class-slope correction on a blend's nested OOF
python scripts/ambient_corr.py $EVENTFLOW_RUNS/blends/cA_stack.npz
```
Seed lists for every average and every candidate that was run: `round2/queues/run_b2_avg.sh`, `run_gpu_avg.sh`, `run_b2_X.sh`, `run_gpu_stackA.sh` and the "pre-registered" sections of `round2/docs/EXPERIMENTS.md`. The seed numbering for the GPU tags is in `round2/gpu/tasks.tsv` (tag = id-s<seed>). Note `tasks.tsv` contains a few duplicate lines (retries); finished tags are skipped.
OOF npz keys: `row` (index into `load_train()`), `fold`, `y`, `proba`, `test_proba` (mean of the 5 fold models), `test_seq`. All OOFs share `row/fold/y/test_seq`; `blend.py` asserts this.
Test labels are only needed to score a frozen blend: take `test_proba` (order `test_seq`) from `blends/<tag>_stack.npz` and compute log loss against the labels file; no script for this is committed on purpose. Log every scoring in `FINAL_TEST_RECORD.txt`.

## 5. Running on the MBZUAI cluster (Slurm)

- Partition `gpu` (gpu-01..04, RTX 5000 Ada): QOS gives **1 GPU / 16 CPU / ~90 GB per user, 8 h**. So one `ef_pool` job per user; it runs 4 model processes sharing the GPU (~1 min per fold per process, 3.5-6.5 min per 5-fold model).
- Partition `ws-ia`: 2 running jobs per user; it was occupied by other jobs, so it was not used.
- The GPUs are shared with other users' processes. `ef_pool.sh` waits up to 15 min for >= 10 GB free on its GPU, then runs tasks from `tasks.tsv` top-down (re-read each time, claims via `runs/claims/`), retrying a failed task (CUDA OOM) up to 8 times; each task resumes per fold. Failed tasks: `runs/failed/<tag>`. If it gives up (exit 3) resubmit; it may land on another GPU.
- Layout: `$HOME/eventflow_gpu/{code,data,env,logs,runs,tasks.tsv}`. Submit with `cd $HOME && sbatch eventflow_gpu/ef_pool.sh` (`#SBATCH --output` is relative). `setup.sh` builds a conda env (python 3.13, torch cu128; the node driver 570 caps at CUDA 12.8, so torch 2.11 cu128 was used). Copy only train/test CSVs, **never the labels file**.
- Pull results: `runs/oof/*.npz` (each ~95 MB for deep models; split large batches).

## 6. EDA conclusions (full text: `round2/eda/EDA_REPORT.md`)

- Looks like a phase simulator: fault bursts are usually closed by COMPONENT_REPLACED then RECOVERY; a ~20-event window and a ~50-event cycle in the long-range dependence. `subsystem` is a deterministic function of `event_type` (no information).
- Shift, operator, time of day: no signal. Gaps/sensors/telemetry: no signal beyond the event once S2 is in place. Telemetry channels are noise.
- S2 is already calibrated; it has absorbed lags, counts, sensors; an explicit HMM adds nothing (Delta 0.0000); n-gram/exact-context members add nothing; no train/test shift (adversarial AUC ~0.505); no leakage found; no duplicate-sequence leakage.
- Only lead: `ambient_index` (dropped column) has a small real, physically coherent effect (hot -> load shedding/temp warnings, cool -> load increase). As a nested class-slope correction on S2: **about -0.0002 CV**.
- Seed asymptotes: F03 is the least saturated family (1.4173 at infinite seeds); F01 and N04 are within 0.001 of their limits.

## 7. Ranked next steps (expected CV gain)

1. Re-stack with the new seeds: F03W x10, F03D3 x10, F03L x6, NF3 x10 (+NF3K5 x3). Use the pre-registered lists B', B'L, B'LK, B'sep from `EXPERIMENTS.md`; pick by nested CV only. Expect ~0.001.
2. `ambient_index` class-slope correction on the winning blend (~ -0.0002), or as an input feature in F03-head models.
3. A few more F03W/F03D3 seeds (F03 is the least saturated family, asymptote 1.4173); ~5 min per model on a GPU.
4. SWA / checkpoint averaging inside F03/F01/NF3 (probe on fold 0 first; ~0.0005-0.001).
5. In-fold distillation of the stack into one late-fusion GRU (0.000-0.002, can fail).
Not recommended: time-of-day/shift/operator features, more hand features, gated stacks, HMM/n-gram members, more F01/N04 seeds, bigger (d256) models.
Realistic outlook: steps 1-3 give CV ~1.408-1.409, i.e. about a coin flip for test < 1.43. Do not spend a third test scoring unless CV <= ~1.408 on the frozen candidate.

## 8. Caveats

- `queues/*.sh` and `round2/docs/logs/` are the historical drivers/logs from the original machine (paths generalised only).
- Geometric-blend numbers for long member lists are pessimistic (L-BFGS stops early on a flat objective); trust the stack numbers.
- EDA scripts pass intermediates via `/tmp/ef_*` files; run `r01..r22` in order from `round2/eda/`. `r08.py`/`hmm.py` (24-state HMM) take ~45 min of CPU.
