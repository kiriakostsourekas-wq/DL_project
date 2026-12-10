"""Average aligned seed predictions without fitting or accessing test labels."""
import argparse
import os
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eventflow.round2_io import load_predictions, check_alignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("members", help="Comma-separated OOF tags")
    args = parser.parse_args()
    root = Path(os.environ.get("EVENTFLOW_RUNS", Path(__file__).resolve().parents[1] / "round2_runs")) / "oof"
    ids = args.members.split(",")
    if len(set(ids)) != len(ids) or args.output in ids:
        raise ValueError("Seed members must be distinct; output must not overwrite a member")
    ref = load_predictions(root / f"{ids[0]}.npz")
    # Accumulate float32 means as in the original script, without retaining all
    # seed archives in memory at once.
    probability = ref["proba"].copy()
    test_probability = ref["test_proba"].copy()
    for name in ids[1:]:
        item = load_predictions(root / f"{name}.npz")
        check_alignment(ref, item, name)
        probability += item["proba"]
        test_probability += item["test_proba"]
    probability /= len(ids)
    test_probability /= len(ids)
    y, fold = ref["y"], ref["fold"]
    scores = [-np.log(np.clip(probability[fold == k][np.arange((fold == k).sum()), y[fold == k]], 1e-15, 1)).mean()
              for k in range(5)]
    np.savez_compressed(root / f"{args.output}.npz", row=ref["row"], fold=fold, y=y, proba=probability.astype(np.float32),
                        test_proba=test_probability.astype(np.float32), test_seq=ref["test_seq"], fold_scores=np.array(scores))
    print(args.output, ids, f"CV {np.mean(scores):.4f} ± {np.std(scores):.4f}")


if __name__ == "__main__":
    main()
