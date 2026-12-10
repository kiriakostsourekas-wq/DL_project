"""Final models: out-of-fold predictions, refit with recorded training settings, test predictions,
ensemble, and (only with --score-test) evaluation on the provided test labels.
Refits retain each model's configured row sampling and internal early-stopping hold-out.

Reads results/final_selection.json, written when the final models are chosen
(before any test score exists):
  {"models":    {"<name>": "<registry id>", ...},   # selected model per family
   "baselines": {"<name>": "<registry id>", ...},   # reference points
   "ensemble":  ["<name>", ...]}                    # members of the weighted average

Usage:
  python scripts/final_evaluation.py               # OOF + refit + test predictions, labels untouched
  python scripts/final_evaluation.py --score-test  # ... and score them on eventflow_test_labels.csv

Outputs
  results/oof/<id>.npz                       out-of-fold predictions (test-like rows), for error analysis
  results/predictions/test_<name>.csv        test-set probabilities, one row per test sequence
  results/final_results.csv / .md            validation (and test) log loss per model
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from eventflow import data as D
from eventflow import ensemble as ENS
from eventflow import registry, runner
from eventflow.experiments import CVResult, git_commit, log_experiment

RESULTS = D.REPO_ROOT / "results"
PRED_DIR = RESULTS / "predictions"
SELECTION = RESULTS / "final_selection.json"
N_BOOT = 2000
SEED = 2210


def oof_for(exp_id: str, train: pd.DataFrame) -> dict:
    path = runner.OOF_DIR / f"{exp_id}.npz"
    if not path.exists():
        runner.run(exp_id, train, save_oof=True)
    return dict(np.load(path))


def test_predictions(exp_id: str, train: pd.DataFrame, test: pd.DataFrame, order: np.ndarray) -> pd.DataFrame:
    model = registry.build_model(exp_id).fit(train)
    proba = model.predict_proba(test)
    last = test.groupby("sequence_id", sort=False).tail(1).index  # row just before the event to predict
    out = pd.DataFrame(proba[test.index.get_indexer(last)], columns=D.EVENT_TYPES)
    out.insert(0, "sequence_id", test.loc[last, "sequence_id"].to_numpy())
    return out.set_index("sequence_id").loc[order].reset_index()


def bootstrap_ci(loss: np.ndarray, rng) -> tuple[float, float]:
    idx = rng.integers(0, len(loss), size=(N_BOOT, len(loss)))
    means = loss[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-test", action="store_true", help="read the test labels and score (do this once)")
    parser.add_argument("--dry-run", metavar="SELECTION_JSON",
                        help="pipeline check: use this selection, write to --out, log nothing, never score")
    parser.add_argument("--out", default=str(RESULTS), help="output folder (dry runs)")
    args = parser.parse_args()
    if args.dry_run and args.score_test:
        parser.error("--dry-run never scores the test set")
    out_dir = Path(args.out)
    pred_dir = out_dir / "predictions"
    selection = json.loads(Path(args.dry_run or SELECTION).read_text())
    entries = {**selection.get("baselines", {}), **selection["models"]}

    train = D.add_next_event(D.load_train())
    test = D.load_test()
    test["next_event_id"] = -1  # unknown by construction; the models never read it
    order = pd.unique(test["sequence_id"])
    pred_dir.mkdir(parents=True, exist_ok=True)

    oof, preds, rows = {}, {}, []
    for name, exp_id in entries.items():
        print(f"== {name} ({exp_id})", flush=True)
        oof[name] = oof_for(exp_id, train)
        preds[name] = test_predictions(exp_id, train, test, order)
        preds[name].to_csv(pred_dir / f"test_{name}.csv", index=False, float_format="%.6f")
        fold_scores = [ENS.mean_log_loss(oof[name]["proba"][oof[name]["fold"] == k], oof[name]["y"][oof[name]["fold"] == k])
                       for k in range(5)]
        rows.append({"name": name, "exp_id": exp_id, "model": registry.ALL[exp_id][0],
                     "role": "baseline" if name in selection.get("baselines", {}) else "selected",
                     "val_logloss": np.mean(fold_scores), "val_sd": np.std(fold_scores)})

    members = selection.get("ensemble", [])
    if members:
        ref_rows = oof[members[0]]["row"]
        assert all(np.array_equal(oof[m]["row"], ref_rows) for m in members), "OOF rows differ between members"
        probas = [oof[m]["proba"] for m in members]
        y, fold = oof[members[0]]["y"], oof[members[0]]["fold"]
        scores, fold_weights = ENS.nested_cv(probas, y, fold)
        weights = ENS.fit_weights(probas, y)
        if not args.dry_run:
            log_experiment(
                exp_id="X01", family="ensemble", model="weighted average of " + " + ".join(members),
                features="probabilities of the member models",
                params={"members": members, "weights": weights.round(4).tolist()},
                cv=CVResult(fold_scores=scores, leak_check="members passed individually"),
                notes=f"cross-fitted OOF weights, not fully nested base-model validation (weights per fold "
                      f"{[w.round(3).tolist() for w in fold_weights]})")
        blended = ENS.blend([preds[m][D.EVENT_TYPES].to_numpy() for m in members], weights)
        preds["ensemble"] = pd.DataFrame(blended, columns=D.EVENT_TYPES)
        preds["ensemble"].insert(0, "sequence_id", order)
        preds["ensemble"].to_csv(pred_dir / "test_ensemble.csv", index=False, float_format="%.6f")
        rows.append({"name": "ensemble", "exp_id": "X01", "model": "weighted average", "role": "selected",
                     "val_logloss": np.mean(scores), "val_sd": np.std(scores),
                     "weights": dict(zip(members, weights.round(3).tolist()))})

    table = pd.DataFrame(rows).set_index("name")
    if args.score_test:
        labels = D.load_test_labels().set_index("sequence_id").loc[order, "next_event_id"].to_numpy()
        table = score(table, preds, labels)
        (out_dir / "final_test_record.txt").write_text(
            f"test labels scored at {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC, commit {git_commit()}\n"
            f"selection: {json.dumps(selection)}\n")

    table.to_csv(out_dir / "final_results.csv", float_format="%.4f")
    write_markdown(table, args.score_test, out_dir)
    print(table.round(4).to_string())


def score(table: pd.DataFrame, preds: dict, labels: np.ndarray) -> pd.DataFrame:
    """Test log loss per model with 95% bootstrap intervals, plus the paired difference to the
    best selected model. Separate from main() so it can be tested without the real labels."""
    rng = np.random.default_rng(SEED)
    losses = {}
    for name, p in preds.items():
        P = p[D.EVENT_TYPES].to_numpy()
        losses[name] = -np.log(np.clip(P[np.arange(len(labels)), labels], 1e-15, 1.0))
    losses["uniform"] = np.full(len(labels), np.log(D.N_CLASSES))
    table = table.copy()
    table.loc["uniform", ["model", "role", "val_logloss"]] = ["1/14 for every class", "baseline", np.log(D.N_CLASSES)]
    best = min((n for n in losses if table.loc[n, "role"] == "selected"), key=lambda n: losses[n].mean())
    stats = {}
    for name, loss in losses.items():
        lo, hi = bootstrap_ci(loss, rng)
        d_lo, d_hi = bootstrap_ci(loss - losses[best], rng)
        stats[name] = {"test_logloss": loss.mean(), "test_ci_low": lo, "test_ci_high": hi,
                       "test_diff_vs_best": (loss - losses[best]).mean(), "diff_ci_low": d_lo, "diff_ci_high": d_hi}
    table = table.join(pd.DataFrame.from_dict(stats, orient="index"))
    table.attrs["best"] = best
    return table


def write_markdown(table: pd.DataFrame, scored: bool, out_dir: Path) -> None:
    cols = ["exp_id", "model", "role", "val_logloss", "val_sd"] + (
        ["test_logloss", "test_ci_low", "test_ci_high", "test_diff_vs_best"] if scored else [])
    t = table.reindex(columns=cols).sort_values("test_logloss" if scored else "val_logloss")
    lines = ["# Final results", "",
             "Validation: 5-fold whole-sequence CV, prefix 90-220 (mean ± sd over folds). "
             + ("Test: provided test set, 900 sequences, 95% bootstrap interval; last column is the "
                "paired difference to the best selected model." if scored else "Test labels not scored yet."), "",
             "| " + " | ".join(["name"] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, r in t.iterrows():
        cells = [name] + [f"{v:.4f}" if isinstance(v, float) and not np.isnan(v) else ("" if isinstance(v, float) else str(v))
                          for v in r.to_numpy()]
        lines.append("| " + " | ".join(cells) + " |")
    (out_dir / "final_results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
