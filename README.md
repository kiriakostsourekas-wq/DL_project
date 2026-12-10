# EventFlow: Temporal Event Prediction

AI2210 Deep Learning & Neural Networks, group project.
**Team:** BigThree — Kyriakos Tsourekas, Luka Tsulaia, Iskhak Tazhibaev

Given the observed history of a simulated industrial system (timestamped events with subsystem, severity, context and 16 sensor/telemetry channels), predict a probability distribution over the 14 possible next events. The metric is multiclass log loss. The project also includes a generative study: autoregressive rollouts from held-out prefixes, evaluated against real continuations.

## Final predictive system

The reported final system is **S2**, Iskhak's round-two stack: **validation log loss 1.4100 ± 0.0023; recorded test log loss 1.4322**. It combines seed-averaged GRUs, late-fusion GRUs and causal TCNs with the original Transformer, trees and logistic regression. The original X01 ensemble (test 1.4519) remains a documented baseline.

- [Frozen S2 recipe and reproduction](round2/README.md)
- [Recorded results and S2 validation error analysis](results/round2/README.md)
- [Report PDF](report/main.pdf) and [LaTeX source](report/main.tex)

The later candidate B has validation loss 1.4090 and **no recorded test score**. It is an exploratory extension, not the source of the S2 score. Saved round-two prediction arrays are not committed; the training recipe regenerates them. The published S2 analysis summarizes Iskhak's committed validation records. The older `results/final_error_analysis/` uses X01's 900 test predictions and must not be described as S2 analysis.

## Repository layout

```
data/                         EventFlow CSVs (not in git, see "Data")
notebooks/
  00_template_baseline.ipynb  course-provided logistic-regression baseline
  01_eda.ipynb                exploratory analysis -> results/figures/eda_*.png
  02_error_analysis.ipynb     where the round-one GRU loses (out-of-fold predictions) -> results/figures/err_*.png
scripts/
  run_ngram_baselines.py      count baselines (class prior, n-grams) -> experiment log
  check_split_validity.py     rolling vs whole-sequence split comparison, drift tests
  run_classical.py            logistic regression + boosted trees: main runs, tuning, ablations
  run_deep.py                 GRU + causal Transformer: main runs, tuning, input/context ablations
  run_generation.py           generation study: rollouts from held-out prefixes + diagnostics
  final_evaluation.py         original round-one models: out-of-fold predictions, refit, test predictions, ensemble, test score
  run_final_error_analysis.py original X01 ensemble: paired test comparisons, failure cases, context and calibration
  summarize_results.py        round-one results table + ablation figure
  reproduce_s2.py             frozen S2 training, stacking, predictions and analysis
  analyse_s2.py               S2 validation diagnostics from an existing archive
  summarize_round2.py         report tables from committed round-two records
src/eventflow/
  registry.py                 original and round-two model configurations by experiment ID
  runner.py                   original experiment driver and CSV logger
  data.py                     loading, column groups, next-event targets
  validation.py               whole-sequence folds, test-like scoring mask
  leakage.py                  lookahead guard (truncation test)
  experiments.py              cross-validation runner (runs the guard) + experiment log writer
  features.py                 causal feature engineering, in ablatable groups
  classical.py                logistic regression / gradient-boosted trees on those features
  seqmodels/                  encoding, GRU/LSTM, causal Transformer/TCN, late fusion, trainer
  generation.py               event + time-gap generator (GRU) and Markov reference generators
  sequence_metrics.py         generated-vs-real diagnostics (marginal, ordering, diversity, timing)
  ensemble.py                 original X01 weighted probability average
  blending.py                 round-two combiners, including logistic stacking
  round2_io.py                prediction validation and training-cache provenance
  error_analysis.py           per-class loss, confusion, calibration, loss by situation, hardest cases
  baselines.py                class prior / n-gram models
  analysis.py                 mutual-information tools used in EDA
  plotting.py                 shared figure style
tests/                        unit tests: leak guard, validation split, features, models, test scoring
results/
  experiment_log.csv          original round-one experiments
  split_check_*.csv           evidence for the validation design
  final_selection.json        original round-one selection, frozen before its evaluation
  final_results.csv / .md     original round-one validation and test results
  final_test_record.txt       when the test labels were scored, and at which commit
  predictions/                original round-one test-set probabilities
  generation_*.csv / .md      generation-study diagnostics and example rollouts
  final_error_analysis/       original X01 test analysis and input provenance
  round2/                     curated round-two tables and S2 validation analysis
  figures/                    figures used in the report and slides
round2/                       frozen S2 recipe, experiment records, EDA and historical queues
report/                       the written report (LaTeX: main.tex, references.bib)
```

## Setup

Python 3.13. The commands below set up the original CPU/MPS environment. For the recorded round-two CUDA environment, see [round2/README.md](round2/README.md).

```bash
python3.13 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## Data

Download the three files from the course link and put them in `data/`:

```
data/eventflow_train.csv
data/eventflow_test.csv
data/eventflow_test_labels.csv
```

Or point `EVENTFLOW_DATA_DIR` at another folder. The data is not committed: it is course-provided, and the training file (439 MB) is over GitHub's file-size limit. The first load writes a pickle cache to `data/cache/`.

## Reproducing S2

```bash
python scripts/reproduce_s2.py --plan
python scripts/reproduce_s2.py --stage all
```

The default follows the recorded CPU/CUDA assignments and requires a CUDA GPU for the GPU runs. `--neural-device cpu` is a portable but slower alternative; hardware/library changes can change the trained probabilities. The 35 base runs each use five folds. Training, combining and validation analysis do not read test labels. Outputs go to ignored `round2_runs/s2_frozen/`, including `outputs/test_s2.csv`. See the [full instructions](round2/README.md) for environment versions, stage-by-stage use and explicit test scoring.

To rebuild the report tables from the committed logs without training:

```bash
python scripts/summarize_round2.py
```

## Reproducing the original experiments and generation

Run from the repository root:

```bash
jupyter execute --inplace notebooks/01_eda.ipynb
```

```bash
python scripts/run_ngram_baselines.py
```

```bash
python scripts/check_split_validity.py
```

```bash
python scripts/run_classical.py
```

Run the reported deep experiments and their additional seed runs:

```bash
python scripts/run_deep.py --only D01,D02,G01,G02,G07,G08,G09,R04,R07,R08,R09,E01,E02,E04,E05,E15,E16,E17
python scripts/run_deep.py --only G08 --seeds 1
python scripts/run_deep.py --only R09 --seeds 1,2
```

Running `python scripts/run_deep.py` without `--only` also runs additional registered configurations that are not included in the reported results.

```bash
python scripts/run_generation.py
```

```bash
python scripts/summarize_results.py
```

Original round-one models and test score. This reads the selection in `results/final_selection.json`, refits each selected model using its recorded sampling and early-stopping settings, and writes test predictions. Trees and neural models retain an internal hold-out for early stopping; the selected logistic regression uses a 35% sample of eligible training rows. Only `--score-test` reads `eventflow_test_labels.csv`.

```bash
python scripts/final_evaluation.py --score-test
```

GRU/tree validation error analysis, from the out-of-fold predictions that `final_evaluation.py` saves in `results/oof/` (validation only, no test labels):

```bash
jupyter execute --inplace notebooks/02_error_analysis.ipynb
```

Original X01 ensemble error analysis uses the saved final predictions and only `eventflow_test.csv` and `eventflow_test_labels.csv`; the training CSV is not required. It compares the frozen ensemble with its members, including paired uncertainty intervals, per-class and context slices, calibration, and representative improvements and failures. It runs without training or OOF caches and writes a separate output folder; it does not change predictions, model selection or the original final scores.

```bash
python scripts/run_final_error_analysis.py
```

Read the [X01 test analysis](results/final_error_analysis/README.md). This is a post-selection test analysis, separate from the GRU/tree validation analysis above; its findings must not be used to tune models on the test set.

The original experiment scripts refresh their own rows in `results/experiment_log.csv`; round-two drivers write JSONL records under `EVENTFLOW_RUNS`. Approximate run times on an Apple-silicon laptop (14 CPU cores, the GPU via PyTorch MPS):

| script | runtime |
|---|---|
| `run_classical.py` | about 2 hours (`--only C` for just the main runs, about 8 minutes) |
| `run_deep.py` | about 6 hours for main runs and tuning (`--only D` for just the main runs, about 40 minutes) |
| `run_generation.py` | about 10 minutes |

The original deep-model driver selects Apple MPS when available and otherwise uses CPU. The S2 runner selects CPU/CUDA explicitly, with CPU, CUDA and MPS overrides available.

The report (`report/main.tex`, LaTeX) builds locally with `tectonic` from inside `report/`, reading figures from `results/figures/`. For Overleaf, pack it with its figures and upload the zip (New Project → Upload Project):

```bash
bash scripts/pack_report.sh
```

Run the tests:

```bash
python -m unittest discover -s tests -t .
```

## Validation protocol

Test prefixes are 90-220 events long and come from systems never seen in training. Local validation uses whole-system splits and the same prefix-length range (`src/eventflow/validation.py`):

- **5 folds of whole sequences** (seed 2210): a system is never in both training and validation.
- **Scored only at test-like positions**: rows where the observed prefix is 90-220 events long. The first ~60 events of every history follow a different regime, so scoring all positions would measure the wrong problem.
- Reported number: mean log loss over folds, with the standard deviation across folds. Scoring every eligible position gives longer histories more weight than the test set, which has one cutoff per system.
- Every preprocessing step that learns from data is fitted on the training folds only.
- Test labels are excluded from training and combiner fitting. The original round-one evaluation and two subsequent round-two evaluations are recorded separately. Development continued after earlier scores were known; this is not one untouched final test evaluation.

**Why not a rolling (forward-chaining) split?** Rolling splits protect against a shared timeline, where training on later periods leaks into earlier ones. Here there is none: every system, in train and test alike, runs on its own clock starting at t≈0. The checked statistics show no detected drift with system order (all p > 0.3). At equal training size, the tested rolling and random whole-sequence splits differ by +0.001 log loss on average, with a standard deviation of 0.018 across comparisons. These checks support the split choice here; they do not establish robustness to future distribution shift. See `scripts/check_split_validity.py` and `results/split_check_*.csv`.

**Lookahead guard.** Inside a history, a prediction must use only information available at that point. `cross_validate` checks this on sampled histories in every individual-model experiment:
- Some fold-0 validation histories are cut at random positions t.
- The model's prediction at t on the cut copy must match its prediction at t on the full history within numerical tolerance.
- A discrepancy above the tolerance raises an error and prevents the experiment from being logged. The check detects leaks that affect the sampled predictions; passing it does not rule out every possible source of leakage.
- The result is recorded in the `leak_check` column of the log. `tests/test_leakage.py` shows the guard catching seven kinds of leak and passing causal features.

## Original round-one results

Validation: 5-fold whole-sequence CV at prefix length 90-220 (mean ± sd over folds). Ensemble validation cross-fits weights over existing out-of-fold predictions; base-model fitting and configuration selection are not repeated within those splits. Its CV score is therefore a development estimate, not fully nested validation. Historical selection and experiment records retain their original "nested CV" wording, which refers only to weight cross-fitting.

Round-one test: the 900 provided prefixes were evaluated after the selection in `results/final_selection.json` was committed (`results/final_test_record.txt`). The table below preserves the original 95% intervals from 2,000 bootstrap resamples of test histories. The X01 test error analysis uses 5,000 resamples, so interval endpoints differ slightly; the fitted predictions and point estimates are unchanged.

| exp | model | val log loss | test log loss [95% CI] |
|---|---|---|---|
| B00 | class prior | 2.170 ± 0.003 | 2.171 [2.120, 2.225] |
| B01 | previous-event table | 1.775 ± 0.003 | 1.807 [1.731, 1.887] |
| C00 | logistic regression, current row (course template) | 1.729 ± 0.002 | 1.752 [1.675, 1.831] |
| B03 | n-gram, last 3 events | 1.645 ± 0.003 | 1.671 [1.590, 1.757] |
| T07 | logistic regression, engineered features | 1.531 ± 0.003 | 1.530 [1.446, 1.613] |
| R09 | causal Transformer | 1.469 ± 0.003 | 1.497 [1.406, 1.586] |
| T05 | gradient-boosted trees | 1.460 ± 0.003 | 1.472 [1.389, 1.561] |
| G08 | GRU | 1.433 ± 0.003 | 1.465 [1.379, 1.557] |
| X01 | ensemble (GRU 0.65, trees 0.24, Transformer 0.11, logistic regression 0) | **1.427 ± 0.003** | **1.452 [1.370, 1.534]** |

The round-one models rank in the same order on validation and test. On test the ensemble beats each single model in paired bootstrap (GRU by 0.013 [0.005, 0.023]). Every experiment: [results/experiment_log.csv](results/experiment_log.csv), summarised in [results/results_table.md](results/results_table.md); final numbers in [results/final_results.md](results/final_results.md).

## Constraints followed

- No pretrained models, pretrained embeddings or external data. All parameters are trained from scratch on `eventflow_train.csv`.
- The test set is never used as training data.
