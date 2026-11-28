"""Classical models on engineered features: main runs (C), tuning (T), ablations (A).

Usage:
  python scripts/run_classical.py                 # every classical experiment
  python scripts/run_classical.py --only C        # ids starting with C (main runs)
  python scripts/run_classical.py --only T01 --seeds 1,2,3

Definitions live in src/eventflow/registry.py (CLASSICAL). Every run is 5-fold
whole-sequence CV with the lookahead guard, logged to results/experiment_log.csv.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eventflow import registry, runner

if __name__ == "__main__":
    runner.main(registry.CLASSICAL)
