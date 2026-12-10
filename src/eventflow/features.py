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

Round-2 candidate groups (all OFF by default; see eda/FEATURE_RECOMMENDATIONS.md):
  run_length      length of the current same-event run and same-severity run, distinct events in last 10/20
  severity_lags   severity of the 5 previous events, mean/max severity in recent windows, events since high severity
  long_lags       previous events 4..8 (categorical)
  gap_flags       current gap vs the system's own running gap statistics, burst / pause flags
  early_mix       event mix of the warm-up window (first 60 events) and of the whole prefix so far
  dynamics        20-event slope and standard deviation of key sensors
  ngram_soft      smoothed 1/2/3-gram next-event probabilities (tables fitted on training histories only)
  decay           (W03) exponentially decayed count of each event type: half-life in events and in time units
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
ROUND2_GROUPS = ["run_length", "severity_lags", "long_lags", "gap_flags", "early_mix", "dynamics", "ngram_soft",
                 "decay"]
ALL_GROUPS = [
    "event", "lags", "measurements", "trends", "system_norm", "history_counts",
    "history_since", "timing", "position", "context", "noise",
] + ROUND2_GROUPS
DEFAULT_GROUPS = [g for g in ALL_GROUPS if g not in ["context", "noise"] + ROUND2_GROUPS]
EARLY_WINDOW = 60        # events; the warm-up regime measured in EDA
NGRAM_ORDERS = (1, 2, 3)
NGRAM_ALPHA = 1.0

DECAY_EVENT_HALF_LIVES = (5.0, 20.0)   # events
DECAY_TIME_HALF_LIVES = (10.0,)       # time units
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
        # "High" severity = top decile of training severities (fixed at fit time, so causal).
        self.high_sev_ = float(np.percentile(df["severity"].to_numpy(), 90)) if len(df) else 3.0
        if "ngram_soft" in self.groups:
            self.ngram_tables_ = _fit_ngram_tables(df)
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
        out: dict[str, np.ndarray] = _Float32Dict()  # cast on insert: same values, half the peak memory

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

        # ------------------------------------------------ round-2 groups
        if any(g in self.groups for g in ROUND2_GROUPS):
            sev = df["severity"].to_numpy().astype(np.int64)
            pos = idx - seq_start  # position inside the history (0-based)

        if "run_length" in self.groups:
            out["run_len_event"] = np.log1p(_run_length(ev, is_start))
            out["run_len_severity"] = np.log1p(_run_length(sev, is_start))
            onehot = np.zeros((n, N_CLASSES), dtype=np.float32)
            onehot[idx, ev] = 1.0
            cs = _cumsum0(onehot)
            for w in (10, 20):
                lo = np.maximum(idx - w + 1, seq_start)
                out[f"distinct_last{w}"] = ((cs[idx + 1] - cs[lo]) > 0).sum(axis=1).astype(float)
            out["same_as_prev"] = np.where(pos >= 1, (ev == ev[np.maximum(idx - 1, 0)]).astype(float), 0.0)

        if "severity_lags" in self.groups:
            for lag in range(1, 6):
                ok = idx - lag >= seq_start
                out[f"sev_lag{lag}"] = np.where(ok, sev[np.maximum(idx - lag, 0)], -1).astype(float)
            sev_f = sev.astype(float)[:, None]
            cs = _cumsum0(sev_f)
            for w in (5, 20):
                out[f"sev_mean{w}"] = _window_mean(cs, idx, np.maximum(idx - w + 1, seq_start))[:, 0]
            out["sev_max10"] = _window_max(sev.astype(float), idx, seq_start, 10)
            hi = sev >= self.high_sev_
            last_hi = np.maximum.accumulate(np.where(hi, idx, -1))
            out["log_events_since_high_sev"] = np.log1p(
                np.where(last_hi >= seq_start, idx - last_hi, SINCE_CAP).clip(max=SINCE_CAP))

        if "long_lags" in self.groups:
            for lag in range(4, 9):
                ok = idx - lag >= seq_start
                out[f"lag{lag}_event"] = np.where(ok, ev[np.maximum(idx - lag, 0)], np.nan)

        if "gap_flags" in self.groups:
            ts = df["timestamp"].to_numpy(dtype=float)
            first = idx == seq_start
            gap = np.where(first, ts, ts - ts[np.maximum(idx - 1, 0)])
            lg = np.log(np.maximum(gap, 1e-3))
            cs1 = _cumsum0(lg[:, None])
            cs2 = _cumsum0((lg ** 2)[:, None])
            cnt = (idx - seq_start + 1).astype(float)
            mean = ((cs1[idx + 1] - cs1[seq_start]) / cnt[:, None])[:, 0]
            var = ((cs2[idx + 1] - cs2[seq_start]) / cnt[:, None])[:, 0] - mean ** 2
            sd = np.sqrt(np.maximum(var, 1e-6))
            z = np.where(cnt >= 5, (lg - mean) / sd, 0.0)
            out["gap_z_system"] = z
            out["gap_burst"] = (z < -1.5).astype(float)
            out["gap_pause"] = (z > 1.5).astype(float)
            out["log_gap_prev2"] = np.where(pos >= 1, lg[np.maximum(idx - 1, 0)], 0.0)
            out["log_gap_max10"] = _window_max(lg, idx, seq_start, 10)
            out["log_gap_min10"] = -_window_max(-lg, idx, seq_start, 10)

        if "early_mix" in self.groups:
            onehot = np.zeros((n, N_CLASSES), dtype=np.float32)
            onehot[idx, ev] = 1.0
            cs = _cumsum0(onehot)
            early_end = np.minimum(idx, seq_start + EARLY_WINDOW - 1)
            early = (cs[early_end + 1] - cs[seq_start]) / (early_end - seq_start + 1)[:, None]
            whole = (cs[idx + 1] - cs[seq_start]) / (idx - seq_start + 1)[:, None]
            for k, e in enumerate(EVENT_TYPES):
                out[f"early_frac_{_short(e)}"] = early[:, k]
                out[f"prefix_frac_{_short(e)}"] = whole[:, k]

        if "dynamics" in self.groups:
            key = np.column_stack([clean[c] for c in TREND_SENSORS])
            w = 20
            lo = np.maximum(idx - w + 1, seq_start)
            m = (idx - lo + 1).astype(float)
            t = pos.astype(float)
            cs_y = _cumsum0(key)
            cs_y2 = _cumsum0(key ** 2)
            cs_ty = _cumsum0(key * t[:, None])
            cs_t = _cumsum0(t[:, None])
            cs_t2 = _cumsum0((t ** 2)[:, None])
            sy = cs_y[idx + 1] - cs_y[lo]
            sy2 = cs_y2[idx + 1] - cs_y2[lo]
            sty = cs_ty[idx + 1] - cs_ty[lo]
            st = (cs_t[idx + 1] - cs_t[lo])[:, 0]
            st2 = (cs_t2[idx + 1] - cs_t2[lo])[:, 0]
            denom = m * st2 - st ** 2
            slope = np.where(denom[:, None] > 0, (m[:, None] * sty - st[:, None] * sy) /
                             np.where(denom > 0, denom, 1.0)[:, None], 0.0)
            std = np.sqrt(np.maximum(sy2 / m[:, None] - (sy / m[:, None]) ** 2, 0.0))
            for j, c in enumerate(TREND_SENSORS):
                out[f"{c}_slope20"] = slope[:, j]
                out[f"{c}_std20"] = std[:, j]

        if "ngram_soft" in self.groups:
            for order in NGRAM_ORDERS:
                table = self.ngram_tables_[order]
                code = np.zeros(n, dtype=np.int64)
                ok = np.ones(n, dtype=bool)
                for lag in range(order):
                    ok &= idx - lag >= seq_start
                    code = code * N_CLASSES + ev[np.maximum(idx - lag, 0)]
                code = np.where(ok, code, 0)
                probs = table[code]
                probs = np.where(ok[:, None], probs, self.ngram_tables_[0][0][None, :])
                for k, e in enumerate(EVENT_TYPES):
                    out[f"ng{order}_p_{_short(e)}"] = np.log(probs[:, k])

        if "decay" in self.groups:
            ts = df["timestamp"].to_numpy(dtype=float)
            first = idx == seq_start
            gap = np.where(first, 0.0, ts - ts[np.maximum(idx - 1, 0)])
            for name, factor in _decay_factors(gap, first, DECAY_EVENT_HALF_LIVES, DECAY_TIME_HALF_LIVES):
                d = _decayed_counts(ev, factor, first)
                for k, e in enumerate(EVENT_TYPES):
                    out[f"decay_{name}_{_short(e)}"] = d[:, k]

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
    "lag4_event", "lag5_event", "lag6_event", "lag7_event", "lag8_event",
    "device_family", "firmware_channel", "operator_group", "shift_code",
}


def _cumsum0(x: np.ndarray) -> np.ndarray:
    """Cumulative sum with a leading zero row: cs[i] = x[:i].sum(axis=0)."""
    return np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])


def _window_mean(cs: np.ndarray, idx: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """Mean of rows lo..idx (inclusive) from a cumsum with leading zero row."""
    return (cs[idx + 1] - cs[lo]) / (idx - lo + 1)[:, None]


def _run_length(values: np.ndarray, is_start: np.ndarray) -> np.ndarray:
    """1-based length of the run of identical values ending at each row (within a history)."""
    n = len(values)
    if n == 0:
        return np.zeros(0)
    new_run = is_start.copy()
    new_run[1:] |= values[1:] != values[:-1]
    run_start = np.maximum.accumulate(np.where(new_run, np.arange(n), 0))
    return (np.arange(n) - run_start + 1).astype(float)


def _window_max(x: np.ndarray, idx: np.ndarray, seq_start: np.ndarray, w: int) -> np.ndarray:
    """Max of x over rows max(idx-w+1, seq_start)..idx (small w: loop over offsets)."""
    best = x.astype(float).copy()
    for off in range(1, w):
        j = idx - off
        ok = j >= seq_start
        best = np.where(ok, np.maximum(best, x[np.maximum(j, 0)]), best)
    return best


def _fit_ngram_tables(df: pd.DataFrame) -> dict[int, np.ndarray]:
    """Smoothed next-event tables P(next | last k events), k in NGRAM_ORDERS, plus the prior (k=0).

    Order-k tables are smoothed toward order k-1 (additive, NGRAM_ALPHA * N_CLASSES pseudo-counts).
    Fitted on the given (training) histories only; rows without an observed next event are ignored.
    """
    ev = df["event_id"].to_numpy().astype(np.int64)
    y = df["next_event_id"].to_numpy().astype(np.int64)
    seq = df["sequence_id"].to_numpy()
    n = len(df)
    idx = np.arange(n)
    is_start = np.r_[True, seq[1:] != seq[:-1]]
    starts = np.flatnonzero(is_start)
    seq_start = np.repeat(starts, np.diff(np.r_[starts, n]))
    has_y = y >= 0
    prior = np.bincount(y[has_y], minlength=N_CLASSES).astype(float) + 1.0
    prior /= prior.sum()
    tables = {0: prior[None, :]}
    prev_table = None
    code = np.zeros(n, dtype=np.int64)
    ok = np.ones(n, dtype=bool)
    for order in range(1, max(NGRAM_ORDERS) + 1):
        lag = order - 1
        ok &= idx - lag >= seq_start
        code = code * N_CLASSES + ev[np.maximum(idx - lag, 0)]
        n_ctx = N_CLASSES ** order
        rows = ok & has_y
        counts = np.zeros((n_ctx, N_CLASSES))
        np.add.at(counts, (code[rows], y[rows]), 1.0)
        if prev_table is None:
            base = np.repeat(prior[None, :], n_ctx, axis=0)
        else:
            base = prev_table[np.arange(n_ctx) // N_CLASSES]  # drop the oldest event of the context
        a = NGRAM_ALPHA * N_CLASSES
        table = (counts + a * base) / (counts.sum(axis=1, keepdims=True) + a)
        tables[order] = table
        prev_table = table
    return tables


class _Float32Dict(dict):
    """dict that stores every column as float32 (the final dtype anyway)."""

    def __setitem__(self, key, value):
        super().__setitem__(key, np.asarray(value, dtype=np.float32))


def _decay_factors(gap, first, event_hls, time_hls):
    """Per-row multiplicative decay applied to the previous state (0 at a history start)."""
    for h in event_hls:
        yield f"e{h:g}", np.where(first, 0.0, 0.5 ** (1.0 / h))
    for h in time_hls:
        yield f"t{h:g}", np.where(first, 0.0, 0.5 ** (np.maximum(gap, 0.0) / h))


def _decayed_counts(ev: np.ndarray, factor: np.ndarray, first: np.ndarray) -> np.ndarray:
    """d_t = factor_t * d_{t-1} + onehot(ev_t); factor is 0 at a history start, so state resets.

    Causal by construction: row t uses rows <= t of the same history only.
    Equivalently d_t = sum_{s<=t} onehot_s * prod_{s<r<=t} factor_r.
    """
    n = len(ev)
    out = np.zeros((n, N_CLASSES), dtype=np.float64)
    state = np.zeros(N_CLASSES)
    # plain recurrence; ~1-2 s per million rows
    f = factor.tolist()
    e = ev.tolist()
    for t in range(n):
        state *= f[t]
        state[e[t]] += 1.0
        out[t] = state
    return out
