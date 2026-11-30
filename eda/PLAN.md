# Round-2 deep EDA: plan

Status: **executed on 30 Nov 2026** (Grok Bot box, 8 CPU, no GPU). Results in `eda/FINDINGS.md`.

> Provenance note: the overnight cloud agent (bc-6b4d3bd7…) reported that it had written a round-2 EDA plan,
> scripts and feature groups on an Origin branch `round2-eda`, but that branch and the agent's store were not
> reachable from the box (no Origin repository visible to this account, empty agent store). Everything on this
> branch was therefore re-implemented from the round-1 code on GitHub `main` (82bf351), following the same
> plan outline and the same file names. Treat this branch as the source of truth for round-2 EDA numbers.

## Questions

1. How much does the recent event history explain, and where does a longer context stop paying? (held-out n-gram curve)
2. How far back does information reach? (MI between next event and the event / severity at lag k)
3. Repeats and runs: does the length of the current run carry information beyond counts? (P(next = current | run length))
4. Regimes: where does the warm-up regime end, and is 90–220 homogeneous? (JS divergence by prefix bin)
5. Time gaps, severity, sensors, context variables: how much information does each add beyond the current event? (conditional MI)
6. Systems: do systems keep a stable "personality" (event mix) that a model could exploit? (early-vs-later correlation, prefix-mix predictor)
7. Where is the loss? (novel next events vs repeats, per target class)
8. Train vs test shift, using test **features only** (event mix, sensor KS, context mix, adversarial validation on the first 90 events).

## Feature groups to screen (all off by default)

`run_length`, `severity_lags`, `long_lags`, `gap_flags`, `early_mix`, `dynamics`, `ngram_soft`
(definitions in `src/eventflow/features.py` docstring; causality tested in `tests/test_round2_features.py`).

## Protocol (unchanged from round 1)

5-fold whole-sequence CV, folds seed 2210, scored on prefix length 90–220, leak check on fold 0,
preprocessing fitted on training folds only. Each group is added alone on top of the round-1 default groups and
compared with a baseline rerun under identical settings (paired by fold). Logged to `results/eda2_experiment_log.csv`.

## Rules

- `eventflow_test_labels.csv` is never read. The scripts run from a data folder that contains only the train and test CSVs
  (`EVENTFLOW_DATA_DIR=/workspace/eventflow-context/data-nolabels`), and `data_dir()` no longer requires the labels file.
- Test features are used only for the shift section.
- `results/experiment_log.csv` and all round-1 result files are untouched.
