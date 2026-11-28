"""Deep sequence models: main runs (D), GRU tuning (G), Transformer tuning (R),
input / context ablations (E).

Usage:
  python scripts/run_deep.py --only D             # main runs
  python scripts/run_deep.py --only G02 --seeds 1,2,3

Definitions live in src/eventflow/registry.py (DEEP). Every run is 5-fold
whole-sequence CV with the lookahead guard, logged to results/experiment_log.csv;
per-fold training curves go to results/training_curves/<id>.json.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eventflow import registry, runner

if __name__ == "__main__":
    runner.main(registry.DEEP)
