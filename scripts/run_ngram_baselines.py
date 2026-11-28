"""Count-based reference baselines: class prior and n-gram models of order 1-5 (B00-B05).

Usage:  python scripts/run_ngram_baselines.py
Definitions live in src/eventflow/registry.py (BASELINES).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eventflow import registry, runner

if __name__ == "__main__":
    runner.main(registry.BASELINES)
