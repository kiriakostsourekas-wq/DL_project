"""Analyse the saved final ensemble on the held-out test histories; never train.

Usage: python scripts/run_final_error_analysis.py
Requires the supplied test CSV and labels plus committed final predictions.
Writes results/final_error_analysis/; preserves all original evaluation records.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eventflow import data as D
from eventflow.final_error_analysis import load_test_inputs, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=D.REPO_ROOT/"results"/"final_error_analysis")
    args = parser.parse_args()
    folder = Path(os.environ.get("EVENTFLOW_DATA_DIR", D.REPO_ROOT/"data"))
    histories, labels = load_test_inputs(folder)
    tables = run(histories, labels, D.REPO_ROOT/"results", args.out,
                 [folder/D.TEST_FILE, folder/D.TEST_LABELS_FILE])
    print(tables["overall"][["log_loss", "gain_from_ensemble", "gain_ci_low", "gain_ci_high"]].round(5).to_string())
    print(f"\nAnalysis, tables and figures: {args.out / 'README.md'}")


if __name__ == "__main__":
    main()
