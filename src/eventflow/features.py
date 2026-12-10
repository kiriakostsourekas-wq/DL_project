"""Causal feature engineering for next-event prediction.

Every feature of row t uses only rows 0..t of the same history (checked by
tests/test_features.py with the lookahead guard). The only things learned from
data (per-sensor medians and spike bounds) come from `fit`, which must be called
on training sequences only.

Features are organised in named groups so each group can be ablated:

  event           current event (categorical), severity
  lags            the 3 previous events (categorical)
  measurements    current sensor readings, spikes removed, gaps filled; both probe averages
  trends          rolling means (5, 20 events) and 5-event change of key sensors
  system_norm     reading minus the system's own running mean (per-system offset removed)
  history_counts  count of each event type in the last 5 / 20 / 50 events
  history_since   events since the last occurrence of each type (log scale, capped)
  timing          gaps between recent events, event rate, time since each type
  position        event_index and timestamp (early changes and later drift)
  context         device_family, firmware_channel, operator_group, shift_code
  noise           telemetry_ch_1..4, ambient_index (no detectable individual signal in the EDA screen)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import EVENT_TYPES, N_CLASSES, TELEMETRY_COLS

SENSORS = [
    "load_reading", "temperature_reading", "temp_probe_b", "vibration_reading", "vibration_probe_b",
    "pressure_reading", "power_draw", "coolant_flow", "control_signal", "efficiency_estimate", "acoustic_level",
]
NOISE_COLS = TELEMETRY_COLS + ["ambient_index"]
TREND_SENSORS = [
    "vibration_avg", "temperature_avg", "coolant_flow", "pressure_reading",
    "load_reading", "power_draw", "efficiency_estimate", "control_signal",
]
ALL_GROUPS = [
    "event", "lags", "measurements", "trends", "system_norm", "history_counts",
    "history_since", "timing", "position", "context", "noise",
]
DEFAULT_GROUPS = [g for g in ALL_GROUPS if g not in ("context", "noise")]

SINCE_CAP = 250          # events; "never seen in this history" is encoded as the cap
TIME_SINCE_CAP = 500.0   # time units
TS_SCALE = 100_000       # timestamps have 5 decimals: integer arithmetic for exact time windows


def _short(event: str) -> str:
    return event.lower()


class FeatureBuilder:
    def __init__(
        self,
        groups=DEFAULT_GROUPS,
        spikes: str = "drop",        # "drop": readings > spike_mads MADs from the median become missing; "keep"
        impute: str = "ffill",       # "ffill": last valid reading of the same system, then median; "median"
        spike_mads: float = 6.0,
        count_windows=(5, 20, 50),
        trend_windows=(5, 20),
        time_windows=(5.0, 20.0),
    ):
        unknown = set(groups) - set(ALL_GROUPS)
        if unknown:
            raise ValueError(f"unknown feature groups {unknown}")
        self.groups = list(groups)
        self.spikes = spikes
        self.impute = impute
        self.spike_mads = spike_mads
        self.count_windows = tuple(count_windows)
        self.trend_windows = tuple(trend_windows)
        self.time_windows = tuple(time_windows)

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        cols = SENSORS + NOISE_COLS
        values = df[cols].astype("float64")
        self.median_ = values.median()
        self.mad_ = (values - self.median_).abs().median() * 1.4826
        return self

    # ------------------------------------------------------------ transform
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        idx = np.arange(n)
        seq = df["sequence_id"].to_numpy()
        is_start = np.r_[True, seq[1:] != seq[:-1]]
        starts = np.flatnonzero(is_start)
        seq_start = np.repeat(starts, np.diff(np.r_[starts, n]))
        seq_no = np.cumsum(is_start) - 1
        ev = df["event_id"].to_numpy().astype(np.int64)

        clean = self._clean(df, seq)
        out: dict[str, np.ndarray] = {}

        if "event" in self.groups:
            out["event"] = ev.astype(float)
            out["severity"] = df["severity"].to_numpy(dtype=float)

        if "lags" in self.groups:
            for lag in (1, 2, 3):
                ok = idx - lag >= seq_start
                out[f"lag{lag}_event"] = np.where(ok, ev[np.maximum(idx - lag, 0)], np.nan)

        if "measurements" in self.groups:
            for c in SENSORS + ["vibration_avg", "temperature_avg"]:
                out[c] = clean[c]

        if "trends" in self.groups or "system_norm" in self.groups:
            key = np.column_stack([clean[c] for c in TREND_SENSORS])
            cs = _cumsum0(key)
            if "trends" in self.groups:
                for w in self.trend_windows:
                    m = _window_mean(cs, idx, np.maximum(idx - w + 1, seq_start))
                    for j, c in enumerate(TREND_SENSORS):
                        out[f"{c}_mean{w}"] = m[:, j]
                back = np.maximum(idx - 5, seq_start)
                for j, c in enumerate(TREND_SENSORS):
                    out[f"{c}_change5"] = key[:, j] - key[back, j]
            if "system_norm" in self.groups:
                m = _window_mean(cs, idx, seq_start)
                for j, c in enumerate(TREND_SENSORS):
                    out[f"{c}_minus_system_mean"] = key[:, j] - m[:, j]

        if "history_counts" in self.groups:
            onehot = np.zeros((n, N_CLASSES))
            onehot[idx, ev] = 1.0
            cs = _cumsum0(onehot)
            for w in self.count_windows:
                lo = np.maximum(idx - w + 1, seq_start)
                counts = cs[idx + 1] - cs[lo]
                for k, e in enumerate(EVENT_TYPES):
                    out[f"count{w}_{_short(e)}"] = counts[:, k]

        need_last = "history_since" in self.groups or "timing" in self.groups
        if need_last:
            last = np.empty((n, N_CLASSES), dtype=np.int64)
            for k in range(N_CLASSES):
                last[:, k] = np.maximum.accumulate(np.where(ev == k, idx, -1))
            seen = last >= seq_start[:, None]

        if "history_since" in self.groups:
            since = np.where(seen, idx[:, None] - last, SINCE_CAP).clip(max=SINCE_CAP)
            for k, e in enumerate(EVENT_TYPES):
                out[f"log_events_since_{_short(e)}"] = np.log1p(since[:, k])

        if "timing" in self.groups:
            ts = df["timestamp"].to_numpy(dtype=float)
            first = idx == seq_start
            # The clock of every system starts at 0, so the first gap is the first timestamp.
            gap = np.where(first, ts, ts - ts[np.maximum(idx - 1, 0)])
            log_gap = np.log(np.maximum(gap, 1e-3))
            out["log_gap_prev"] = log_gap
            cs = _cumsum0(log_gap[:, None])
            for w in (5, 20):
                out[f"log_gap_mean{w}"] = _window_mean(cs, idx, np.maximum(idx - w + 1, seq_start))[:, 0]
            ts_int = np.rint(ts * TS_SCALE).astype(np.int64)
            key_t = ts_int + seq_no.astype(np.int64) * (10 ** 10)
            for t_win in self.time_windows:
                lo = np.searchsorted(key_t, key_t - int(round(t_win * TS_SCALE)), side="right")
                out[f"events_last_{t_win:g}t"] = (idx - np.maximum(lo, seq_start) + 1).astype(float)
            t_since = np.where(seen, ts[:, None] - ts[np.where(seen, last, 0)], TIME_SINCE_CAP)
            for k, e in enumerate(EVENT_TYPES):
                out[f"log_time_since_{_short(e)}"] = np.log1p(np.minimum(t_since[:, k], TIME_SINCE_CAP))

        if "position" in self.groups:
            out["event_index"] = df["event_index"].to_numpy(dtype=float)
            out["timestamp"] = df["timestamp"].to_numpy(dtype=float)

        if "context" in self.groups:
            out["device_family"] = df["device_family"].str[1:].astype(int).to_numpy(dtype=float)
            out["firmware_channel"] = df["firmware_channel"].str[2:].astype(int).to_numpy(dtype=float)
            out["operator_group"] = df["operator_group"].str[1:].astype(int).to_numpy(dtype=float)
            out["shift_code"] = df["shift_code"].to_numpy(dtype=float)

        if "noise" in self.groups:
            for c in NOISE_COLS:
                out[c] = clean[c]

        X = pd.DataFrame(out, index=df.index).astype("float32")
        self.feature_names_ = list(X.columns)
        self.categorical_ = [c in CATEGORICAL for c in X.columns]
        return X

    def _clean(self, df: pd.DataFrame, seq: np.ndarray) -> dict[str, np.ndarray]:
        cols = SENSORS + NOISE_COLS
        values = df[cols].astype("float64")
        if self.spikes == "drop":
            spike = (values - self.median_).abs() > self.spike_mads * self.mad_
            values = values.mask(spike)
        if self.impute == "ffill":
            values = values.groupby(seq, sort=False).ffill()
        values = values.fillna(self.median_)
        clean = {c: values[c].to_numpy() for c in cols}
        clean["vibration_avg"] = (clean["vibration_reading"] + clean["vibration_probe_b"]) / 2
        clean["temperature_avg"] = (clean["temperature_reading"] + clean["temp_probe_b"]) / 2
        return clean


CATEGORICAL = {
    "event", "lag1_event", "lag2_event", "lag3_event",
    "device_family", "firmware_channel", "operator_group", "shift_code",
}


def _cumsum0(x: np.ndarray) -> np.ndarray:
    """Cumulative sum with a leading zero row: cs[i] = x[:i].sum(axis=0)."""
    return np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])


def _window_mean(cs: np.ndarray, idx: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """Mean of rows lo..idx (inclusive) from a cumsum with leading zero row."""
    return (cs[idx + 1] - cs[lo]) / (idx - lo + 1)[:, None]
