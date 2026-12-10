# Round two: S2 and the completed experiments

S2 is the reported final scored system: **1.4100 ± 0.0023 validation log loss and 1.4322 recorded test log loss**. The original X01 ensemble scored 1.4519 on test. Candidate B later reached 1.4090 on validation, but has no recorded test evaluation. We retain S2 as the completed scored system and report B as an exploratory extension.

## Evidence and scope

- [s2_manifest.json](s2_manifest.json): fixed model IDs, seeds, CPU/CUDA assignments and nine stack inputs for the **19:35 candidate on 6 December**. These come from the original [averaging recipe](queues/run_gpu_avg.sh) and [stack recipe](queues/run_gpu_stackA.sh).
- [Experiment log](docs/EXPERIMENTS.md), [raw CV records](docs/results.jsonl), [GPU records](docs/gpu_results.jsonl), and [test-scoring record](docs/FINAL_TEST_RECORD.txt).
- [Curated model results and S2 validation error analysis](../results/round2/README.md), derived from those records and the committed [family slices](eda/r19_family_slices.csv).
- [Full exploratory analysis](eda/EDA_REPORT.md). Its probes describe the tested models and corrections; they do not establish a data-generating mechanism or an irreducible error floor.
- `gpu/` and `queues/` preserve the historical cluster and queue scripts. They are records of the original runs; use the entry point below for reproduction.

S2 is a regularised logistic stack of concatenated log probabilities, with C=0.05 and max_iter=300. It receives G08 (5 runs), F01 (11), F03 (4), N04 (10), and one run each of N05, R09, W03, T05 and T07. These are **35 base runs, each using five training folds**. G08's five runs include the original CPU run and a CUDA reproduction with the same default seed (2210); these are not five distinct seed values. Test predictions average the five fold models within each run, then seeds within each listed group, then apply the fitted stack. This differs from the original X01 final-refit procedure.

Later queue scripts reused names such as `G08xK` for larger averages. The new runner uses `S2_G08xK`, etc., and reconstructs them from the frozen member lists. Do not substitute a later average into the scored S2 recipe.

## Environment and data

Use Python 3.13. The original CPU/MPS environment is pinned in `requirements.txt`. The historical round-two GPU runs used PyTorch 2.11.0 with CUDA 12.8, while the CPU runs used 2.14.1. The other numerical dependencies are recorded in the logs and pinned in the requirements files.

For a CUDA reproduction environment:

```bash
python3.13 -m venv .venv-cuda
source .venv-cuda/bin/activate
pip install -r requirements-cuda.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

Put the supplied training and test CSVs in `data/`, or set `EVENTFLOW_DATA_DIR`. Training and stacking do not require the test-label CSV. Use a fresh `EVENTFLOW_RUNS` directory; the default for the S2 runner is `round2_runs/s2_frozen/`.

Hardware, library versions and numerical kernels can change fitted predictions. The default runner follows the historical CPU/CUDA assignments within the active environment. To reproduce both historical environments, run the CPU commands from `--plan` in the original environment and the CUDA commands in the CUDA environment, sharing the same run directory. `--neural-device cpu`, `cuda` or `mps` instead trains all neural runs on that device; this reproduces the recipe, not necessarily the exact historical arrays. CUDA training disables TF32 as in the original runs.

## Run from the repository root

Inspect the complete training recipe without running it:

```bash
python scripts/reproduce_s2.py --plan
```

Train the frozen recipe, combine its predictions, export the 900 test distributions, and analyse validation errors:

```bash
python scripts/reproduce_s2.py --stage all
```

Stages can also run separately:

```bash
python scripts/reproduce_s2.py --stage train
python scripts/reproduce_s2.py --stage combine
python scripts/reproduce_s2.py --stage analyse
python scripts/reproduce_s2.py --stage export
```

`--runs /path/to/runs` chooses the run directory; `--threads 4` bounds CPU workers. Training is resumable by fold. Cache identity includes settings, source files, library versions and data hashes. A changed run or an old cache without identity metadata is rejected instead of silently mixed with new predictions. Use a fresh run directory to retrain historical caches.

The output directory contains:

```
oof/                         base and frozen seed-average predictions
blends/S2_stack.npz           cross-fitted validation and final test probabilities
outputs/test_s2.csv           one probability distribution per test system
outputs/prediction_manifest.json
outputs/validation_analysis/ class/context errors, calibration and largest-loss cases
logs/results.jsonl           reproduced CV scores
metadata/                    training-cache identity records
```

No test labels are accessed by those four stages. To explicitly score the reproduced predictions, place the labels CSV in the data folder and run:

```bash
python scripts/reproduce_s2.py --stage export --score-test
```

This appends a dated, hashed record under `outputs/test_evaluations.jsonl`; it does not replace the historical evaluation record or the original X01 results.

## Using the original saved S2 archive

The original multi-gigabyte OOF archives are not in Git. A team-supplied `S2_stack.npz` is sufficient to regenerate its validation analysis and export its test predictions, without fitting any model. Put it under a chosen run directory's `blends/` subfolder and run the `analyse` and `export` stages with `--runs` pointing to that directory. A direct analysis command is also available:

```bash
python scripts/analyse_s2.py --archive /path/to/S2_stack.npz --out round2_runs/s2_original_analysis
```

Only load NumPy archives produced by the project or supplied by the team: the historical format stores string IDs in an object array. The loader checks row, fold, label and test-ID alignment, probability ranges, and row sums before averaging or stacking.

To rebuild the published tables from the already committed records, without these arrays or training:

```bash
python scripts/summarize_round2.py
```

## Evaluation limits

The stack's validation fits the combiner on four folds' existing OOF predictions and scores the fifth. Base-model fits and model selection are not repeated inside that split. This is **combiner cross-fitting, not fully nested pipeline validation**. The historical logs use “nested CV” for this narrower operation.

The S2 log contains optimizer convergence warnings at the 300-iteration limit. We preserve the fitted recipe and its recorded scores; a larger iteration budget would be a new experiment. Geometric-blend weights describe a different combiner and must not be presented as S2's logistic-stack weights.

There were **three project test-scoring sessions**: the original X01 evaluation, round-two evaluation #1 on 5 December, and evaluation #2 on 6 December. Each round-two candidate was recorded before its scoring, but later development took place after earlier scores were known. The final report discloses this limitation. Test labels were not used as supervised training examples.

The published S2 error analysis uses **596,953 development validation positions across 6,500 systems**. The original `results/final_error_analysis/` instead concerns **X01 on 900 test systems**. Its example histories, uncertainty intervals and calibration results do not describe S2. No statistical significance claim for the S2-versus-X01 test difference is made from the two aggregate scores alone.
