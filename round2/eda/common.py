"""Shared helpers for the round-2 EDA scripts (r01..r22). Run them from this folder (they write CSVs next to themselves).

Environment:
  EVENTFLOW_DATA_DIR  folder with eventflow_train.csv / eventflow_test.csv (required; not in git)
  EVENTFLOW_RUNS      folder with oof/*.npz and blends/*.npz produced by the scripts in ../../scripts (default <repo>/round2_runs)
Several scripts pass intermediate arrays through /tmp/ef_*.npy|pkl (r03 -> r10 -> r13/r14/r19 ...); run them in numeric order.
"""
import os, sys, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from eventflow import data as D
R = os.environ.get("EVENTFLOW_RUNS", str(REPO / "round2_runs"))
FIG = str(HERE / "figs")
EV = list(D.EVENT_TO_ID.keys()) if hasattr(D, "EVENT_TO_ID") else None
def train():
    df = D.add_next_event(D.load_train())
    g = df.groupby("sequence_id", sort=False)
    df["pos"] = df["event_index"]            # 0-based index of current event
    df["plen"] = df["pos"] + 1                # prefix length if we predict next
    df["gap"] = g["timestamp"].diff()
    return df
def s2():
    d = np.load(R + "/blends/S2_stack.npz", allow_pickle=True)
    return d["proba"].astype(np.float64), d["y"], d["fold"], d["row"]
