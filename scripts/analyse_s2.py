"""Analyse S2 validation predictions without fitting models or reading test labels.

Uses the training CSV plus an S2 archive. Outputs are separate from the original
round-one test analysis. Rows from the same system are correlated: no row-wise
confidence intervals or significance tests are reported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventflow import data as D, error_analysis as EA
from eventflow.final_error_analysis import markdown_table, top_label_reliability
from eventflow.round2_io import load_predictions, sha256
from eventflow.validation import assign_folds, eval_mask


def analyse(train, record):
    rows, y, p = record["row"], record["y"], record["proba"].astype(float)
    expected_rows = np.flatnonzero(eval_mask(train))
    if not np.array_equal(np.sort(rows), expected_rows):
        raise ValueError("S2 archive must cover every test-like training position exactly once")
    if not np.array_equal(train.next_event_id.to_numpy()[rows], y):
        raise ValueError("S2 archive labels do not match the training CSV")
    folds = train.sequence_id.map(assign_folds(train.sequence_id)).to_numpy()[rows]
    if not np.array_equal(record["fold"], folds):
        raise ValueError("S2 archive folds do not match the fixed whole-system split")
    loss = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))
    e, seq = train.event_id.to_numpy(), train.sequence_id.to_numpy()
    lengths = np.ones(len(train), dtype=int)
    for i in np.flatnonzero((e[1:] == e[:-1]) & (seq[1:] == seq[:-1])) + 1:
        lengths[i] = lengths[i-1] + 1
    # Evaluation positions have at least 90 observed events, so these indices
    # cannot cross a sequence boundary.
    seen = np.any(np.stack([e[rows-k] == y for k in range(20)]), axis=0)
    gap = train.groupby("sequence_id", sort=False).timestamp.diff().to_numpy()[rows]
    prefix = train.event_index.to_numpy()[rows] + 1
    masks = {"all": np.ones(len(y), dtype=bool), "run=1": lengths[rows] == 1,
             "run>=4": lengths[rows] >= 4, "target seen in last 20": seen, "novel target": ~seen,
             "prefix 90-130": prefix <= 130, "prefix 180-220": prefix >= 180,
             "longest gap decile": np.log(gap) > 0.822}
    slices = pd.DataFrame([{"slice": name, "n": int(mask.sum()), "fraction": float(mask.mean()),
                            "log_loss": float(loss[mask].mean()), "loss_share": float(loss[mask].sum()/loss.sum())}
                           for name, mask in masks.items() if mask.any()]).set_index("slice")
    frame = {**record, "proba": p}
    per_class = EA.per_class(frame)
    calibration, ece = top_label_reliability(frame)
    order = np.argsort(-loss, kind="stable")[:20]
    cases = []
    for idx in order:
        row = rows[idx]
        cases.append({"sequence_id": seq[row], "prefix_length": int(prefix[idx]),
                      "true_next": D.EVENT_TYPES[y[idx]], "predicted_next": D.EVENT_TYPES[p[idx].argmax()],
                      "p_true": p[idx, y[idx]], "log_loss": loss[idx],
                      "recent_events": " -> ".join(train.iloc[row-7:row+1].event_type.tolist())})
    stats = {"scored_rows": len(y), "systems": len(set(seq[rows])), "pooled_log_loss": float(loss.mean()),
             "fold_log_losses": [float(loss[folds == k].mean()) for k in range(5)],
             "accuracy": float((p.argmax(1) == y).mean()), "top_label_ece_10_bins": ece,
             "brier": float(((p - np.eye(D.N_CLASSES)[y])**2).sum(1).mean())}
    return stats, {"slices": slices, "per_class": per_class, "reliability": calibration,
                   "confusion": EA.confusion(frame), "largest_losses": pd.DataFrame(cases)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train = D.add_next_event(D.load_train())
    record = load_predictions(args.archive)
    stats, tables = analyse(train, record)
    # Keep the frozen archive and original result folders read-only.
    out = args.out.resolve()
    if out == args.archive.resolve().parent or out == ROOT / "results" or out == ROOT / "results/final_error_analysis":
        raise ValueError("Choose a separate S2 analysis directory")
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", float_format="%.10g")
    (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    provenance = {"archive_sha256": sha256(args.archive), "training_sha256": sha256(D.data_dir() / D.TRAIN_FILE),
                  "script_sha256": sha256(Path(__file__)), "scope": "S2 cross-fitted validation predictions",
                  "test_labels_read": False, "validation_limit": "Only the combiner is cross-fitted; not fully nested pipeline validation"}
    (out / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    text = ["# S2 validation error analysis", "", f"{stats['scored_rows']:,} positions from {stats['systems']:,} training systems.", "",
            "These are development validation predictions, not predictions on the 900 test systems. "
            "Rows from each system are correlated and longer histories have more scored positions. "
            "The combiner is cross-fitted over existing OOF predictions; the whole pipeline is not nested.", "",
            "## Observed and retrospective slices", "", markdown_table(tables['slices']), "",
            "Target-seen and novel-target groups use the observed next event and are retrospective. "
            "Run length, prefix length and the preceding gap are observable before prediction. "
            "The longest-gap threshold is the fixed historical log-gap cutoff 0.822. Groups overlap.", "",
            "## Class errors", "", markdown_table(tables['per_class']), "",
            "## Calibration", "", f"Top-label ECE (10 fixed-width bins): {stats['top_label_ece_10_bins']:.5f}. "
            f"Brier score (sum across 14 classes): {stats['brier']:.5f}. "
            "These diagnostics do not establish perfect calibration or irreducible loss.", "",
            "The largest_losses.csv file lists the 20 largest row losses with their system, observed history and predicted probabilities. "
            "No model, combiner or calibration parameter is changed by this analysis.", ""]
    (out / "README.md").write_text("\n".join(text))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
