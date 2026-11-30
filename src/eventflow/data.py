"""Loading the EventFlow CSVs and building next-event targets.

Everything that reads the raw data goes through this module, so every notebook
and script sees the same column groups, dtypes and class order.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = "eventflow_train.csv"
TEST_FILE = "eventflow_test.csv"
TEST_LABELS_FILE = "eventflow_test_labels.csv"

# Fixed class order used everywhere (alphabetical, matches sklearn's classes_).
EVENT_TYPES = [
    "COMPONENT_REPLACED",
    "CONTROL_ALERT",
    "COOLING_ACTIVATED",
    "COOLING_FAULT",
    "EMERGENCY_STOP",
    "LOAD_DECREASE",
    "LOAD_INCREASE",
    "MAINTENANCE_CHECK",
    "PRESSURE_WARNING",
    "RECOVERY",
    "ROUTINE_CHECK",
    "SENSOR_RESET",
    "TEMP_WARNING",
    "VIBRATION_WARNING",
]
N_CLASSES = len(EVENT_TYPES)
EVENT_TO_ID = {e: i for i, e in enumerate(EVENT_TYPES)}

ID_COLS = ["sequence_id", "event_index", "timestamp"]
# Per-event categorical context. `subsystem` is a deterministic function of
# `event_type` (each event belongs to exactly one subsystem).
EVENT_CATEGORICAL_COLS = ["event_type", "subsystem", "severity", "shift_code", "operator_group"]
# Constant within a sequence: describes the system, not the event.
SYSTEM_CATEGORICAL_COLS = ["device_family", "firmware_channel"]
SENSOR_COLS = [
    "load_reading",
    "temperature_reading",
    "temp_probe_b",
    "vibration_reading",
    "vibration_probe_b",
    "pressure_reading",
    "power_draw",
    "coolant_flow",
    "control_signal",
    "ambient_index",
    "efficiency_estimate",
    "acoustic_level",
]
TELEMETRY_COLS = ["telemetry_ch_1", "telemetry_ch_2", "telemetry_ch_3", "telemetry_ch_4"]
NUMERIC_COLS = SENSOR_COLS + TELEMETRY_COLS

_STRING_COLS = ["sequence_id", "event_type", "subsystem", "operator_group", "device_family", "firmware_channel"]


def data_dir() -> Path:
    """Folder holding the three CSVs: $EVENTFLOW_DATA_DIR, else <repo>/data."""
    path = Path(os.environ.get("EVENTFLOW_DATA_DIR", REPO_ROOT / "data"))
    # Round 2: the labels file is only required by load_test_labels(), so EDA and CV
    # can run from a folder that does not contain the test labels at all.
    missing = [f for f in (TRAIN_FILE, TEST_FILE) if not (path / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {path}. Put the EventFlow CSVs in <repo>/data/ "
            "or set EVENTFLOW_DATA_DIR."
        )
    return path


def _read_events(path: Path) -> pd.DataFrame:
    dtypes = {c: "string" for c in _STRING_COLS}
    dtypes.update({c: "float32" for c in NUMERIC_COLS})
    df = pd.read_csv(path, dtype=dtypes)
    df["event_index"] = df["event_index"].astype("int32")
    df["severity"] = df["severity"].astype("int8")
    df["shift_code"] = df["shift_code"].astype("int8")
    df["timestamp"] = df["timestamp"].astype("float64")
    df["event_id"] = df["event_type"].map(EVENT_TO_ID).astype("int8")
    df = df.sort_values(["sequence_id", "event_index"], kind="stable").reset_index(drop=True)
    return df


def _cached(name: str, loader) -> pd.DataFrame:
    """Read a CSV once and keep a pickle next to the data for fast reloads."""
    cache = data_dir() / "cache" / f"{name}.pkl"
    source = data_dir() / f"{name}.csv"
    if cache.exists() and cache.stat().st_mtime >= source.stat().st_mtime:
        return pd.read_pickle(cache)
    df = loader(source)
    cache.parent.mkdir(exist_ok=True)
    df.to_pickle(cache)
    return df


def load_train() -> pd.DataFrame:
    """Full training histories, one row per event, sorted by sequence then index."""
    return _cached("eventflow_train", _read_events)


def load_test() -> pd.DataFrame:
    """Test prefixes, ending immediately before the event to predict."""
    return _cached("eventflow_test", _read_events)


def load_test_labels() -> pd.DataFrame:
    """True next event per test sequence. Final evaluation only: never train on these."""
    if not (data_dir() / TEST_LABELS_FILE).exists():
        raise FileNotFoundError(f"{TEST_LABELS_FILE} not in {data_dir()} (final evaluation only)")
    labels = pd.read_csv(data_dir() / TEST_LABELS_FILE, dtype="string")
    labels["next_event_id"] = labels["next_event"].map(EVENT_TO_ID).astype("int8")
    return labels


def add_next_event(df: pd.DataFrame) -> pd.DataFrame:
    """Add `next_event_id` (the following row's event within the same sequence).

    The last row of each sequence gets -1 because its next event is unobserved.
    """
    out = df.copy()
    nxt = out.groupby("sequence_id", sort=False)["event_id"].shift(-1)
    out["next_event_id"] = nxt.fillna(-1).astype("int8")
    return out


def sequence_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """Start row, length and system context per sequence (df must be sorted)."""
    seq = df["sequence_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
    lengths = np.diff(np.r_[starts, len(df)])
    return pd.DataFrame(
        {
            "sequence_id": seq[starts],
            "start": starts,
            "length": lengths,
            "device_family": df["device_family"].to_numpy()[starts],
            "firmware_channel": df["firmware_channel"].to_numpy()[starts],
        }
    )
