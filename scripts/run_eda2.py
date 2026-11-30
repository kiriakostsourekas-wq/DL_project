"""Round-2 deep EDA of the EventFlow training data (plus test FEATURES for shift checks).

Never reads eventflow_test_labels.csv. Everything learned from data (n-gram tables,
bin edges) is fitted on training folds or on the training file only.

Outputs: results/eda2/*.csv, results/eda2/summary.json, results/figures/eda2_*.png
Run:     EVENTFLOW_DATA_DIR=... python scripts/run_eda2.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eventflow import data as D  # noqa: E402
from eventflow.validation import MAX_PREFIX, MIN_PREFIX, assign_folds  # noqa: E402

OUT = ROOT / "results" / "eda2"
FIG = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
K = D.N_CLASSES
SHORT = [e.replace("_", " ").title() for e in D.EVENT_TYPES]
SUMMARY: dict = {}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def entropy(p):
    p = np.asarray(p, float)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log(p)).sum())


def js(p, q):
    p = np.asarray(p, float) / np.sum(p)
    q = np.asarray(q, float) / np.sum(q)
    m = (p + q) / 2
    return float(entropy(m) - (entropy(p) + entropy(q)) / 2)


def mutual_info(x, y, nx=None, ny=K):
    """MI in nats between two non-negative integer arrays (plug-in estimate)."""
    x = np.asarray(x, np.int64)
    y = np.asarray(y, np.int64)
    nx = int(x.max()) + 1 if nx is None else nx
    c = np.bincount(x * ny + y, minlength=nx * ny).reshape(nx, ny).astype(float)
    n = c.sum()
    px, py = c.sum(1, keepdims=True) / n, c.sum(0, keepdims=True) / n
    pxy = c / n
    nz = pxy > 0
    return float((pxy[nz] * np.log(pxy[nz] / (px @ py)[nz])).sum())


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"eda2_{name}.png", dpi=130)
    plt.close()


# ---------------------------------------------------------------- load
log("loading")
train = D.add_next_event(D.load_train())
test = D.load_test()  # features only; labels are never loaded
n = len(train)
idx = np.arange(n)
seq = train["sequence_id"].to_numpy()
is_start = np.r_[True, seq[1:] != seq[:-1]]
starts = np.flatnonzero(is_start)
lengths = np.diff(np.r_[starts, n])
seq_start = np.repeat(starts, lengths)
pos = idx - seq_start
ev = train["event_id"].to_numpy().astype(np.int64)
y = train["next_event_id"].to_numpy().astype(np.int64)
sev = train["severity"].to_numpy().astype(np.int64)
ts = train["timestamp"].to_numpy()
has_y = y >= 0
testlike = has_y & (pos + 1 >= MIN_PREFIX) & (pos + 1 <= MAX_PREFIX)
folds = assign_folds(seq)
fold_of_row = pd.Series(seq).map(folds).to_numpy()
gap = np.where(pos == 0, ts, ts - ts[np.maximum(idx - 1, 0)])
log_gap = np.log(np.maximum(gap, 1e-3))

# ---------------------------------------------------------------- 1. overview
te_len = test.groupby("sequence_id", sort=False).size().to_numpy()
SUMMARY["overview"] = {
    "train_sequences": int(len(starts)), "train_rows": int(n),
    "train_len": {k: float(v) for k, v in pd.Series(lengths).describe().round(1).items()},
    "test_sequences": int(len(te_len)), "test_rows": int(len(test)),
    "test_prefix_len": {k: float(v) for k, v in pd.Series(te_len).describe().round(1).items()},
    "testlike_rows": int(testlike.sum()),
    "train_seqs_shorter_than_221": int((lengths < 221).sum()),
    "severity_counts": {int(k): int(v) for k, v in pd.Series(sev).value_counts().sort_index().items()},
    "sensor_missing_rate_mean": float(train[D.NUMERIC_COLS].isna().mean().mean()),
}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].hist(lengths, bins=60, color="tab:blue")
ax[0].set_title("Train history length (events)")
ax[1].hist(te_len, bins=40, color="tab:orange")
ax[1].set_title("Test prefix length (events)")
savefig("lengths")
log("overview done")

# ---------------------------------------------------------------- 2. class frequencies by regime
regimes = {
    "all": has_y,
    "warmup_prefix_lt60": has_y & (pos + 1 < 60),
    "prefix_60_89": has_y & (pos + 1 >= 60) & (pos + 1 < 90),
    "testlike_90_220": testlike,
    "late_gt220": has_y & (pos + 1 > 220),
}
cf = pd.DataFrame({r: np.bincount(y[m], minlength=K) / m.sum() for r, m in regimes.items()}, index=D.EVENT_TYPES)
cf.round(5).to_csv(OUT / "class_freq_by_regime.csv")
SUMMARY["class_freq"] = {
    "testlike_entropy_nats": entropy(cf["testlike_90_220"]),
    "warmup_entropy_nats": entropy(cf["warmup_prefix_lt60"]),
    "js_warmup_vs_testlike": js(cf["warmup_prefix_lt60"], cf["testlike_90_220"]),
    "js_late_vs_testlike": js(cf["late_gt220"], cf["testlike_90_220"]),
    "rarest_testlike": cf["testlike_90_220"].nsmallest(3).round(4).to_dict(),
    "commonest_testlike": cf["testlike_90_220"].nlargest(3).round(4).to_dict(),
}
cf[["warmup_prefix_lt60", "testlike_90_220", "late_gt220"]].plot.barh(figsize=(8, 6))
plt.xlabel("share of next events")
plt.title("Next-event class mix by prefix regime")
savefig("class_freq_by_regime")

# ---------------------------------------------------------------- 3. drift along the history
bins = np.arange(0, 400, 10)
rows = []
ref = cf["testlike_90_220"].to_numpy()
for b in bins:
    m = has_y & (pos + 1 > b) & (pos + 1 <= b + 10)
    if m.sum() < 2000:
        continue
    dist = np.bincount(y[m], minlength=K) / m.sum()
    rows.append({"prefix_bin_start": int(b + 1), "rows": int(m.sum()), "entropy": entropy(dist),
                 "js_vs_testlike": js(dist, ref), **{e: dist[k] for k, e in enumerate(D.EVENT_TYPES)}})
drift = pd.DataFrame(rows)
drift.round(5).to_csv(OUT / "position_drift.csv", index=False)
settle = drift[(drift.js_vs_testlike < 0.002)].prefix_bin_start.min()
SUMMARY["position_drift"] = {"first_bin_with_js_below_0.002": int(settle),
                             "js_first_bin": float(drift.js_vs_testlike.iloc[0]),
                             "max_js_inside_90_220": float(drift[(drift.prefix_bin_start >= 91) & (drift.prefix_bin_start <= 211)].js_vs_testlike.max())}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(drift.prefix_bin_start, drift.js_vs_testlike, "o-")
ax[0].axvspan(MIN_PREFIX, MAX_PREFIX, color="tab:green", alpha=0.15, label="test-like 90-220")
ax[0].set_yscale("log"); ax[0].set_xlabel("prefix length"); ax[0].set_ylabel("JS vs test-like mix"); ax[0].legend()
top = cf["testlike_90_220"].nlargest(6).index
for e in top:
    ax[1].plot(drift.prefix_bin_start, drift[e], label=e)
ax[1].axvspan(MIN_PREFIX, MAX_PREFIX, color="tab:green", alpha=0.15)
ax[1].set_xlabel("prefix length"); ax[1].set_ylabel("share"); ax[1].legend(fontsize=7)
savefig("position_drift")
log("drift done")


# ---------------------------------------------------------------- 4. n-gram held-out curves (context variants)
def ctx_code(order, with_sev=False):
    code = np.zeros(n, np.int64)
    ok = np.ones(n, bool)
    base = K * 4 if with_sev else K
    for lag in range(order):
        ok &= idx - lag >= seq_start
        j = np.maximum(idx - lag, 0)
        sym = ev[j] * 4 + sev[j] if with_sev else ev[j]
        code = code * base + sym
    return np.where(ok, code, -1), base ** order


def heldout_ctx_loss(code, n_ctx, alpha=1.0, eval_mask=testlike):
    """5-fold whole-sequence held-out log loss of P(next | context), smoothed to the fold prior."""
    losses = np.zeros(n)
    for f in range(5):
        tr = has_y & (fold_of_row != f) & (code >= 0)
        prior = np.bincount(y[has_y & (fold_of_row != f)], minlength=K) + 1.0
        prior /= prior.sum()
        uniq, inv = np.unique(code[tr], return_inverse=True)
        counts = np.zeros((len(uniq), K))
        np.add.at(counts, (inv, y[tr]), 1.0)
        va = eval_mask & (fold_of_row == f)
        loc = np.searchsorted(uniq, code[va])
        loc = np.clip(loc, 0, max(len(uniq) - 1, 0))
        found = (len(uniq) > 0) & (uniq[loc] == code[va])
        c = np.where(found[:, None], counts[loc], 0.0)
        a = alpha * K
        p = (c + a * prior) / (c.sum(1, keepdims=True) + a)
        losses[va] = -np.log(p[np.arange(va.sum()), y[va]])
    return losses


rows = []
loss_by_order = {}
for order in range(0, 7):
    code, nc = ctx_code(order) if order else (np.zeros(n, np.int64), 1)
    l = heldout_ctx_loss(code, nc)
    loss_by_order[order] = l
    rows.append({"context": f"last {order} events", "order": order, "with_severity": False,
                 "heldout_logloss": float(l[testlike].mean())})
for order in range(1, 4):
    code, nc = ctx_code(order, with_sev=True)
    l = heldout_ctx_loss(code, nc)
    rows.append({"context": f"last {order} events + severities", "order": order, "with_severity": True,
                 "heldout_logloss": float(l[testlike].mean())})
ng = pd.DataFrame(rows)
ng.round(4).to_csv(OUT / "ngram_heldout.csv", index=False)
SUMMARY["ngram"] = ng.set_index("context")["heldout_logloss"].round(4).to_dict()
h_sev_given_ev = entropy(np.bincount(ev * 4 + sev)) - entropy(np.bincount(ev))
SUMMARY["severity_given_event_entropy_nats"] = round(h_sev_given_ev, 4)
fig, ax = plt.subplots(figsize=(6, 3.8))
a = ng[~ng.with_severity]
b = ng[ng.with_severity]
ax.plot(a.order, a.heldout_logloss, "o-", label="events only")
ax.plot(b.order, b.heldout_logloss, "s-", label="events + severity")
ax.axhline(1.4265, color="k", ls="--", lw=1, label="round-1 X01 (1.4265)")
ax.set_xlabel("context length (events)"); ax.set_ylabel("held-out log loss (5-fold, 90-220)")
ax.legend(); ax.set_title("How much does the recent event history explain?")
savefig("ngram_curve")
log("ngram done")

# ---------------------------------------------------------------- 5. long-range dependence: MI(next; event at lag k)
rows = []
tl = np.flatnonzero(testlike)
for lag in list(range(1, 21)) + [25, 30, 40, 50, 60, 80]:
    j = tl - lag
    ok = j >= seq_start[tl]
    mi_ev = mutual_info(ev[j[ok]], y[tl[ok]], nx=K)
    mi_sev = mutual_info(sev[j[ok]], y[tl[ok]], nx=4) if lag <= 20 else np.nan
    # shuffled-pairing baseline for the plug-in bias
    rng = np.random.default_rng(lag)
    mi_null = mutual_info(rng.permutation(ev[j[ok]]), y[tl[ok]], nx=K)
    rows.append({"lag": lag, "mi_event_nats": mi_ev, "mi_severity_nats": mi_sev, "mi_null_nats": mi_null})
lagmi = pd.DataFrame(rows)
lagmi.round(5).to_csv(OUT / "lag_mutual_information.csv", index=False)
SUMMARY["lag_mi"] = {"lag1": float(lagmi.mi_event_nats.iloc[0]),
                     "lag5": float(lagmi.set_index("lag").mi_event_nats[5]),
                     "lag10": float(lagmi.set_index("lag").mi_event_nats[10]),
                     "lag20": float(lagmi.set_index("lag").mi_event_nats[20]),
                     "lag50": float(lagmi.set_index("lag").mi_event_nats[50]),
                     "null": float(lagmi.mi_null_nats.mean())}
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(lagmi.lag, lagmi.mi_event_nats, "o-", label="event at lag k")
ax.plot(lagmi.lag, lagmi.mi_severity_nats, "s-", label="severity at lag k")
ax.plot(lagmi.lag, lagmi.mi_null_nats, "k:", label="shuffled baseline")
ax.set_yscale("log"); ax.set_xlabel("lag k (events back)"); ax.set_ylabel("MI with next event (nats)")
ax.legend(); ax.set_title("Long-range dependence at test-like positions")
savefig("lag_mi")
log("lag MI done")

# ---------------------------------------------------------------- 6. run lengths and repeats
new_run = is_start.copy()
new_run[1:] |= ev[1:] != ev[:-1]
run_start = np.maximum.accumulate(np.where(new_run, idx, 0))
run_len = idx - run_start + 1
rl = np.minimum(run_len, 6)
rows = []
for r in range(1, 7):
    m = testlike & (rl == r)
    rows.append({"run_length": r if r < 6 else "6+", "rows": int(m.sum()),
                 "p_next_same": float((y[m] == ev[m]).mean()) if m.sum() else np.nan})
runs = pd.DataFrame(rows)
runs.to_csv(OUT / "run_length_repeat.csv", index=False)
self_rate = pd.Series({e: float((y[testlike & (ev == k)] == k).mean()) for k, e in enumerate(D.EVENT_TYPES)})
self_rate.round(4).to_csv(OUT / "self_transition_rate.csv", header=["p_next_same"])
SUMMARY["runs"] = {"p_next_same_overall": float((y[testlike] == ev[testlike]).mean()),
                   "by_run_length": runs.set_index("run_length").p_next_same.round(4).to_dict(),
                   "mi_runlen_next_given_nothing": mutual_info(rl[testlike] - 1, y[testlike], nx=6)}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(runs.run_length.astype(str), runs.p_next_same)
ax[0].set_xlabel("current run length"); ax[0].set_ylabel("P(next = current event)")
self_rate.sort_values().plot.barh(ax=ax[1]); ax[1].set_xlabel("P(next = same event)")
savefig("run_length")
log("runs done")

# ---------------------------------------------------------------- 7. time gaps
lg_edges = np.quantile(log_gap[has_y], np.linspace(0, 1, 11)[1:-1])
gbin = np.searchsorted(lg_edges, log_gap)
SUMMARY["gaps"] = {"mi_current_gap_next": mutual_info(gbin[testlike], y[testlike], nx=10),
                   "mi_current_event_next": mutual_info(ev[testlike], y[testlike], nx=K)}
# conditional MI of gap given current event: I(gap; next | event)
cmi = 0.0
for k in range(K):
    m = testlike & (ev == k)
    if m.sum() > 100:
        cmi += m.sum() / testlike.sum() * mutual_info(gbin[m], y[m], nx=10)
SUMMARY["gaps"]["cmi_gap_next_given_event"] = cmi
# system-relative gap z-score
cs1 = np.r_[0, np.cumsum(log_gap)]
cs2 = np.r_[0, np.cumsum(log_gap ** 2)]
cnt = pos + 1
mean = (cs1[idx + 1] - cs1[seq_start]) / cnt
sd = np.sqrt(np.maximum((cs2[idx + 1] - cs2[seq_start]) / cnt - mean ** 2, 1e-6))
z = (log_gap - mean) / sd
zbin = np.digitize(z, [-1.5, -0.5, 0.5, 1.5])
SUMMARY["gaps"]["mi_gap_z_next"] = mutual_info(zbin[testlike], y[testlike], nx=5)
by_next = pd.DataFrame({"next": np.array(D.EVENT_TYPES)[y[testlike]], "log_gap_current": log_gap[testlike]})
gstats = by_next.groupby("next").log_gap_current.agg(["mean", "median", "std", "count"])
gstats.round(4).to_csv(OUT / "gap_by_next_event.csv")
# gap of the event to predict is unknown at prediction time; we look at gap *into* each event type
gap_into = pd.DataFrame({"event": np.array(D.EVENT_TYPES)[ev[has_y & (pos > 0)]],
                         "log_gap": log_gap[has_y & (pos > 0)]}).groupby("event").log_gap.agg(["mean", "std"])
gap_into.round(4).to_csv(OUT / "gap_into_event.csv")
SUMMARY["gaps"]["gap_into_event_mean_range"] = [float(gap_into["mean"].min()), float(gap_into["mean"].max())]
fig, ax = plt.subplots(figsize=(7, 4))
order = gstats["mean"].sort_values().index
ax.boxplot([by_next.log_gap_current[by_next.next == e].to_numpy() for e in order], showfliers=False)
ax.set_xticks(range(1, K + 1), [e[:10] for e in order], rotation=60, fontsize=7)
ax.set_ylabel("log gap of current event"); ax.set_title("Current time gap by the next event's class")
savefig("gap_by_next")
log("gaps done")

# ---------------------------------------------------------------- 8. sensors: MI with the next event
rows = []
for c in D.NUMERIC_COLS:
    v = train[c].to_numpy(dtype=float)
    miss = np.isnan(v)
    ok = testlike & ~miss
    edges = np.nanquantile(v[has_y], np.linspace(0, 1, 11)[1:-1])
    b = np.searchsorted(edges, v)
    mi = mutual_info(b[ok], y[ok], nx=11)
    cm = 0.0  # conditional on current event
    for k in range(K):
        m = ok & (ev == k)
        if m.sum() > 100:
            cm += m.sum() / ok.sum() * mutual_info(b[m], y[m], nx=11)
    # 5-event change (raw, within sequence)
    j = np.maximum(idx - 5, seq_start)
    d = v - v[j]
    okd = ok & ~np.isnan(d)
    de = np.nanquantile(d[has_y], np.linspace(0, 1, 11)[1:-1])
    mi_d = mutual_info(np.searchsorted(de, d[okd]), y[okd], nx=11)
    rows.append({"sensor": c, "missing_rate": float(miss.mean()), "mi_current": mi,
                 "cmi_given_event": cm, "mi_change5": mi_d,
                 "mi_missing_flag": mutual_info(miss[testlike].astype(int), y[testlike], nx=2)})
sens = pd.DataFrame(rows).sort_values("cmi_given_event", ascending=False)
sens.round(5).to_csv(OUT / "sensor_mutual_information.csv", index=False)
SUMMARY["sensors"] = {"top_cmi": sens.head(5).set_index("sensor").cmi_given_event.round(4).to_dict(),
                      "telemetry_cmi_max": float(sens[sens.sensor.str.startswith("telemetry")].cmi_given_event.max()),
                      "missing_flag_mi_max": float(sens.mi_missing_flag.max())}
fig, ax = plt.subplots(figsize=(7, 4.5))
s2 = sens.set_index("sensor")[["mi_current", "cmi_given_event", "mi_change5"]].sort_values("cmi_given_event")
s2.plot.barh(ax=ax); ax.set_xlabel("nats"); ax.set_title("Sensor information about the next event")
savefig("sensor_mi")
log("sensors done")

# ---------------------------------------------------------------- 9. system heterogeneity
# per-system prefix frequency as a causal predictor: P(next) ~ counts of each type so far + beta * prior
onehot_cs = np.zeros((n + 1, K))
np.add.at(onehot_cs, (idx + 1, ev), 1.0)
onehot_cs = np.cumsum(onehot_cs, axis=0)
prefix_counts = onehot_cs[idx + 1] - onehot_cs[seq_start]
rows = []
for beta in [5, 20, 50, 200]:
    l = np.zeros(n)
    for f in range(5):
        prior = np.bincount(y[has_y & (fold_of_row != f)], minlength=K) + 1.0
        prior /= prior.sum()
        va = testlike & (fold_of_row == f)
        p = (prefix_counts[va] + beta * prior) / (prefix_counts[va].sum(1, keepdims=True) + beta)
        l[va] = -np.log(p[np.arange(va.sum()), y[va]])
    rows.append({"beta": beta, "heldout_logloss": float(l[testlike].mean())})
sysmix = pd.DataFrame(rows)
sysmix.to_csv(OUT / "system_prefix_mix_predictor.csv", index=False)
# system context variables
ctx = {}
for c in ["device_family", "firmware_channel", "operator_group", "shift_code"]:
    codes = pd.factorize(train[c])[0]
    ctx[c] = {"mi_next": mutual_info(codes[testlike], y[testlike]),
              "cmi_given_event": float(sum((testlike & (ev == k)).sum() / testlike.sum()
                                           * mutual_info(codes[testlike & (ev == k)], y[testlike & (ev == k)])
                                           for k in range(K)))}
# between-system spread of class mix at test-like positions
seq_codes = np.cumsum(is_start) - 1
tl_rows = np.flatnonzero(testlike)
mix = np.zeros((len(starts), K))
np.add.at(mix, (seq_codes[tl_rows], y[tl_rows]), 1.0)
mix = mix / np.maximum(mix.sum(1, keepdims=True), 1)
early = np.zeros((len(starts), K))
er = np.flatnonzero(pos < 60)
np.add.at(early, (seq_codes[er], ev[er]), 1.0)
early = early / early.sum(1, keepdims=True)
corr = [float(np.corrcoef(early[:, k], mix[:, k])[0, 1]) for k in range(K)]
pd.DataFrame({"event": D.EVENT_TYPES, "corr_early60_vs_testlike_share": corr,
              "between_system_sd_testlike_share": mix.std(0)}).round(4).to_csv(OUT / "system_heterogeneity.csv", index=False)
SUMMARY["systems"] = {"prefix_mix_predictor": sysmix.set_index("beta").heldout_logloss.round(4).to_dict(),
                      "class_prior_heldout": float(loss_by_order[0][testlike].mean()),
                      "context_vars": {k: {kk: round(vv, 5) for kk, vv in v.items()} for k, v in ctx.items()},
                      "corr_early_vs_later_share_median": float(np.median(corr)),
                      "corr_early_vs_later_share_max": float(np.max(corr))}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(range(K), corr); ax[0].set_xticks(range(K), [e[:8] for e in D.EVENT_TYPES], rotation=70, fontsize=7)
ax[0].set_ylabel("corr(share in first 60, share at 90-220)"); ax[0].set_title("Do systems keep their early mix?")
ax[1].plot(sysmix.beta, sysmix.heldout_logloss, "o-", label="system prefix mix + prior")
ax[1].axhline(SUMMARY["systems"]["class_prior_heldout"], color="k", ls=":", label="global prior")
ax[1].set_xscale("log"); ax[1].set_xlabel("prior strength beta"); ax[1].set_ylabel("held-out log loss"); ax[1].legend()
savefig("system_mix")
log("systems done")

# ---------------------------------------------------------------- 10. regime changes / novelty
last20 = onehot_cs[idx + 1] - onehot_cs[np.maximum(idx - 19, seq_start)]
novel = testlike & (last20[idx, np.maximum(y, 0)] == 0)
l3 = loss_by_order[3]
SUMMARY["novelty"] = {"share_next_unseen_in_last20": float(novel.sum() / testlike.sum()),
                      "trigram_loss_novel": float(l3[novel].mean()),
                      "trigram_loss_seen": float(l3[testlike & ~novel].mean()),
                      "share_of_total_loss_from_novel": float(l3[novel].sum() / l3[testlike].sum())}
nov_by_class = pd.DataFrame({"event": D.EVENT_TYPES,
                             "share_testlike": cf["testlike_90_220"].to_numpy(),
                             "p_unseen_in_last20_when_next": [float(novel[testlike & (y == k)].mean()) for k in range(K)],
                             "trigram_loss_when_next": [float(l3[testlike & (y == k)].mean()) for k in range(K)]})
nov_by_class["share_of_trigram_loss"] = [float(l3[testlike & (y == k)].sum() / l3[testlike].sum()) for k in range(K)]
nov_by_class.round(4).to_csv(OUT / "loss_by_target_class.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 4))
nb = nov_by_class.sort_values("trigram_loss_when_next")
ax.barh(nb.event, nb.trigram_loss_when_next, color=plt.cm.viridis(nb.p_unseen_in_last20_when_next))
ax.set_xlabel("held-out trigram log loss when this is the next event")
ax.set_title("Hard targets (colour = share unseen in last 20 events)")
savefig("loss_by_target")
log("novelty done")

# ---------------------------------------------------------------- 11. rare-class precursors (lift)
rows = []
base = cf["testlike_90_220"]
for k in np.argsort(base.to_numpy())[:5]:
    for prev in range(K):
        m = testlike & (ev == prev)
        p = float((y[m] == k).mean())
        rows.append({"target": D.EVENT_TYPES[k], "current_event": D.EVENT_TYPES[prev], "p": p,
                     "lift": p / base.iloc[k], "rows": int(m.sum())})
prec = pd.DataFrame(rows).sort_values(["target", "lift"], ascending=[True, False]).groupby("target").head(3)
prec.round(4).to_csv(OUT / "rare_class_precursors.csv", index=False)
SUMMARY["rare_precursors"] = prec.groupby("target").head(1).set_index("target")[["current_event", "lift"]].round(2).to_dict("index")

# ---------------------------------------------------------------- 12. train vs test shift (test features only)
te = test
te_ev = te["event_id"].to_numpy()
te_seq = te["sequence_id"].to_numpy()
te_start = np.r_[True, te_seq[1:] != te_seq[:-1]]
te_pos = np.arange(len(te)) - np.repeat(np.flatnonzero(te_start), te_len)
cmp = pos < 220
ev_js = js(np.bincount(ev[cmp], minlength=K), np.bincount(te_ev, minlength=K))
last_te = np.r_[np.flatnonzero(te_start)[1:] - 1, len(te) - 1]
# train rows at matching cut positions (one per test-like row of each length, weighted like the test lengths)
rng = np.random.default_rng(0)
len_hist = np.bincount(te_len, minlength=221)
cand = np.flatnonzero(testlike)
w = len_hist[pos[cand] + 1].astype(float)
pick = rng.choice(cand, size=20000, p=w / w.sum())
last_js = js(np.bincount(ev[pick], minlength=K), np.bincount(te_ev[last_te], minlength=K))
rows = []
for c in D.NUMERIC_COLS:
    a = train[c].to_numpy()[cmp]
    b = te[c].to_numpy()
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    st = ks_2samp(rng.choice(a, 50000, replace=False), b)
    rows.append({"sensor": c, "ks_stat": st.statistic, "ks_p": st.pvalue,
                 "train_mean": float(a.mean()), "test_mean": float(b.mean()),
                 "train_missing": float(np.isnan(train[c].to_numpy()[cmp]).mean()),
                 "test_missing": float(te[c].isna().mean())})
shift = pd.DataFrame(rows)
shift.round(5).to_csv(OUT / "shift_sensors_ks.csv", index=False)
ctx_shift = {}
for c in ["device_family", "firmware_channel"]:
    a = train.loc[is_start, c].value_counts(normalize=True)
    b = te.loc[te_start, c].value_counts(normalize=True)
    ctx_shift[c] = {"train": a.round(4).to_dict(), "test": b.round(4).to_dict(), "js": js(a.reindex(b.index, fill_value=0) + 1e-9, b)}

# adversarial validation on the first 90 events of each history (test prefixes are all >= 90)
def seq_aggregates(df, pos_arr, start_mask):
    m = pos_arr < 90
    d = df.loc[m, ["sequence_id", "event_id", "severity", "timestamp"] + D.SENSOR_COLS].copy()
    oh = pd.get_dummies(d["event_id"].astype(int)).reindex(columns=range(K), fill_value=0).astype(float)
    oh.columns = [f"frac_{k}" for k in range(K)]
    d = pd.concat([d.reset_index(drop=True), oh.reset_index(drop=True)], axis=1)
    g = d.groupby("sequence_id", sort=False)
    agg = g[[f"frac_{k}" for k in range(K)] + ["severity"] + D.SENSOR_COLS].mean()
    agg["t90"] = g["timestamp"].max()
    return agg


from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

A = seq_aggregates(train, pos, is_start)
B = seq_aggregates(te, te_pos, te_start)
Xadv = pd.concat([A, B]).to_numpy()
yadv = np.r_[np.zeros(len(A)), np.ones(len(B))]
padv = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, random_state=0), Xadv, yadv,
                         cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
auc = roc_auc_score(yadv, padv)
SUMMARY["shift"] = {"event_freq_js_first220": ev_js, "last_event_js_test_vs_matched_train": last_js,
                    "max_sensor_ks": float(shift.ks_stat.max()),
                    "max_sensor_ks_sensor": shift.loc[shift.ks_stat.idxmax(), "sensor"],
                    "context": {k: round(v["js"], 5) for k, v in ctx_shift.items()},
                    "adversarial_auc_first90": float(auc),
                    "test_prefix_len_vs_uniform_90_220": {"mean": float(te_len.mean()), "uniform_mean": 155.0}}
json.dump(ctx_shift, open(OUT / "shift_context.json", "w"), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
tr_freq = np.bincount(ev[cmp], minlength=K) / cmp.sum()
te_freq = np.bincount(te_ev, minlength=K) / len(te_ev)
xx = np.arange(K)
ax[0].bar(xx - 0.2, tr_freq, 0.4, label="train (first 220)")
ax[0].bar(xx + 0.2, te_freq, 0.4, label="test prefixes")
ax[0].set_xticks(xx, [e[:8] for e in D.EVENT_TYPES], rotation=70, fontsize=7); ax[0].legend()
ax[0].set_title(f"Event mix, JS={ev_js:.5f}")
ax[1].barh(shift.sensor, shift.ks_stat); ax[1].set_xlabel("KS statistic train vs test")
ax[1].set_title(f"Sensors; adversarial AUC (first 90 ev) = {auc:.3f}")
savefig("shift")
log("shift done")

json.dump(SUMMARY, open(OUT / "summary.json", "w"), indent=1, default=float)
log(f"wrote {OUT/'summary.json'}")
print(json.dumps(SUMMARY, indent=1, default=float))
