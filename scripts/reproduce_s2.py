"""Reproduce the frozen S2 recipe; test labels are read only with --score-test.

Use --plan to inspect the 35 runs. --stage all trains, averages, stacks, exports
test probabilities and produces validation diagnostics. Existing round-one
results are never overwritten. Original round-two records remain in round2/docs/.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventflow.data import EVENT_TYPES, TEST_LABELS_FILE
from eventflow.round2_io import load_predictions, sha256

MANIFEST = ROOT / "round2" / "s2_manifest.json"


def commands(spec, device, threads):
    for run in spec["runs"]:
        exp, tag, seed = run["experiment"], run["tag"], run["seed"]
        if exp in ("W03", "T05", "T07"):
            yield [sys.executable, str(ROOT / "scripts/cpu_oof.py"), exp, "--threads", str(threads)]
        else:
            target = run["recorded_device"] if device == "recorded" else device
            yield [sys.executable, str(ROOT / "scripts/gpu_oof.py"), exp, "--tag", tag,
                   "--seed", str(seed), "--device", target, "--threads", str(threads)]


def export_predictions(archive, output):
    data = load_predictions(archive)
    frame = pd.DataFrame(data["test_proba"], columns=EVENT_TYPES)
    frame.insert(0, "sequence_id", data["test_seq"])
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "test_s2.csv", index=False, float_format="%.10g")
    provenance = {"recipe_sha256": sha256(MANIFEST), "archive_sha256": sha256(archive),
                  "archive": str(archive.resolve()), "class_order": EVENT_TYPES,
                  "test_systems": len(frame), "test_labels_read": False}
    (output / "prediction_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return data


def score_test(data, output, folder):
    labels = pd.read_csv(folder / TEST_LABELS_FILE, dtype="string")
    ids = data["test_seq"]
    if labels.sequence_id.duplicated().any() or set(labels.sequence_id) != set(ids):
        raise ValueError("Test labels must cover the predicted systems exactly once")
    truth = labels.set_index("sequence_id").loc[ids, "next_event"]
    y = pd.Index(EVENT_TYPES).get_indexer(truth)
    if (y < 0).any():
        raise ValueError("Unknown test label")
    p = data["test_proba"].astype(float)
    score = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean())
    record = {"time_utc": datetime.now(timezone.utc).isoformat(), "model": "S2 reproduction",
              "log_loss": score, "n": len(y), "prediction_sha256": sha256(output / "test_s2.csv"),
              "labels_sha256": sha256(folder / TEST_LABELS_FILE)}
    with (output / "test_evaluations.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(f"S2 reproduction test log loss: {score:.8f} ({len(y)} systems)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["train", "combine", "analyse", "export", "all"], default="all")
    parser.add_argument("--plan", action="store_true", help="Print training commands without running them")
    parser.add_argument("--neural-device", choices=["recorded", "cpu", "cuda", "mps"], default="recorded")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=Path, default=Path(os.environ.get("EVENTFLOW_RUNS", ROOT / "round2_runs" / "s2_frozen")))
    parser.add_argument("--score-test", action="store_true", help="Explicit final evaluation; appends a dated record")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.score_test and args.stage not in ("all", "export"):
        parser.error("--score-test requires --stage export or all")
    spec = json.loads(MANIFEST.read_text())
    jobs = list(commands(spec, args.neural_device, args.threads))
    if args.plan:
        print(f"S2: {len(jobs)} runs, five folds each, {len(spec['members'])} stack inputs")
        for job in jobs:
            print(shlex.join(job))
        return
    root = args.runs.resolve()
    for name in ("oof", "blends", "logs", "outputs"):
        (root / name).mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "EVENTFLOW_RUNS": str(root)}
    # Bound BLAS workers for the logistic stack as well as torch workers.
    env.update({key: str(args.threads) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    def execute(command):
        subprocess.run(command, cwd=ROOT, env=env, check=True)
    if args.stage in ("train", "all"):
        for job in jobs:
            execute(job)
    if args.stage in ("combine", "all"):
        for name, tags in spec["averages"].items():
            # Separate names protect the frozen recipe from later xK averages.
            execute([sys.executable, "scripts/avg_oof.py", "S2_" + name, ",".join(tags)])
        names = ["S2_" + name if name in spec["averages"] else name for name in spec["members"]]
        execute([sys.executable, "scripts/blend.py", ",".join(names), "--tag", "S2", "--only", "stack"])
    archive = root / "blends" / "S2_stack.npz"
    if args.stage in ("analyse", "all"):
        execute([sys.executable, "scripts/analyse_s2.py", "--archive", str(archive),
                 "--out", str(root / "outputs" / "validation_analysis")])
    if args.stage in ("export", "all"):
        data = export_predictions(archive, root / "outputs")
        if args.score_test:
            folder = Path(os.environ.get("EVENTFLOW_DATA_DIR", ROOT / "data"))
            score_test(data, root / "outputs", folder)


if __name__ == "__main__":
    main()
