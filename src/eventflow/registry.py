"""Every experiment, in one place: id -> (model name, description, config).

The experiment scripts run entries from here and the final evaluation rebuilds
selected entries from here, so a reported number and the final model always
come from the same definition.

Id prefixes
  B  count baselines (class prior, n-grams)
  C  classical main runs        T  classical tuning      A  classical ablations
  D  deep main runs             G  GRU tuning            R  Transformer tuning
  E  deep input / context ablations
"""

from __future__ import annotations

from .baselines import NGramModel
from .classical import ClassicalModel
from .features import DEFAULT_GROUPS
from .seqmodels import SequenceModel

# ------------------------------------------------------------------ baselines
BASELINES = {
    f"B{order:02d}": (
        "class prior" if order == 0 else f"{order + 1}-gram (last {order} event{'s' if order > 1 else ''})",
        "event_type history only; additive smoothing toward the class prior",
        {"order": order, "alpha": 1.0},
    )
    for order in range(6)
}

# ------------------------------------------------------------------ classical
HGB = {"kind": "hgb", "groups": DEFAULT_GROUPS}


def _without(group):
    return [g for g in DEFAULT_GROUPS if g != group]


CLASSICAL = {
    # main runs
    "C00": ("logistic regression", "current row only: event, raw measurements, context, noise (template-equivalent)",
            {"kind": "logreg", "groups": ["event", "measurements", "context", "noise"],
             "feature_kwargs": {"spikes": "keep", "impute": "median"}}),
    "C01": ("logistic regression", "engineered features (default groups)", {"kind": "logreg", "groups": DEFAULT_GROUPS}),
    "C02": ("gradient-boosted trees", "engineered features (default groups)", HGB),
    # tuning (one change from C02 / C01)
    "T01": ("gradient-boosted trees", "C02, learning_rate 0.05", {**HGB, "params": {"learning_rate": 0.05}}),
    "T02": ("gradient-boosted trees", "C02, max_leaf_nodes 15", {**HGB, "params": {"max_leaf_nodes": 15}}),
    "T03": ("gradient-boosted trees", "C02, max_leaf_nodes 63", {**HGB, "params": {"max_leaf_nodes": 63}}),
    "T04": ("gradient-boosted trees", "C02, min_samples_leaf 400", {**HGB, "params": {"min_samples_leaf": 400}}),
    "T05": ("gradient-boosted trees", "C02, all training rows (no subsample)", {**HGB, "row_subsample": 1.0}),
    "T06": ("gradient-boosted trees", "C02, drop warm-up rows (event_index < 60) from training", {**HGB, "min_index": 60}),
    "T07": ("logistic regression", "C01, C 0.1", {"kind": "logreg", "groups": DEFAULT_GROUPS, "params": {"C": 0.1}}),
    "T08": ("logistic regression", "C01, C 10", {"kind": "logreg", "groups": DEFAULT_GROUPS, "params": {"C": 10.0}}),
    # ablations (one change from C02)
    **{f"A{i:02d}": ("gradient-boosted trees", f"C02 without '{g}'", {**HGB, "groups": _without(g)})
       for i, g in enumerate(DEFAULT_GROUPS, start=1)},
    "A10": ("gradient-boosted trees", "C02 plus 'context'", {**HGB, "groups": DEFAULT_GROUPS + ["context"]}),
    "A11": ("gradient-boosted trees", "C02 plus 'noise'", {**HGB, "groups": DEFAULT_GROUPS + ["noise"]}),
    "A12": ("gradient-boosted trees", "C02, spikes kept (no spike removal)", {**HGB, "feature_kwargs": {"spikes": "keep"}}),
    "A13": ("gradient-boosted trees", "C02, median imputation instead of carry-forward",
            {**HGB, "feature_kwargs": {"impute": "median"}}),
}

# ----------------------------------------------------------------------- deep
GRU = {"arch": "gru"}
TRF = {"arch": "transformer"}
NO_MEAS = {"use_measurements": False}
EVENTS_ONLY = {"use_measurements": False, "use_gaps": False, "use_position": False}

DEEP = {
    # main runs: every event token carries type, severity, sensors, gap, position
    "D01": ("GRU", "2-layer GRU, d=128", GRU),
    "D02": ("causal Transformer", "4-layer causal Transformer, d=128, 4 heads", TRF),
    # GRU tuning (one change from D01)
    "G01": ("GRU", "D01, d=64", {**GRU, "net_kwargs": {"d_model": 64}}),
    "G02": ("GRU", "D01, d=256", {**GRU, "net_kwargs": {"d_model": 256}}),
    "G03": ("GRU", "D01, 1 layer", {**GRU, "net_kwargs": {"n_layers": 1}}),
    "G04": ("GRU", "D01, 3 layers", {**GRU, "net_kwargs": {"n_layers": 3}}),
    "G05": ("GRU", "D01, dropout 0.4", {**GRU, "net_kwargs": {"dropout": 0.4}}),
    "G06": ("GRU", "D01, lr 3e-4", {**GRU, "lr": 3e-4}),
    "G07": ("GRU", "D01, lr 3e-3", {**GRU, "lr": 3e-3}),
    "G08": ("GRU", "D01, 50 epochs", {**GRU, "max_epochs": 50}),
    # Transformer tuning (one change from D02)
    "R01": ("causal Transformer", "D02, 2 layers", {**TRF, "net_kwargs": {"n_layers": 2}}),
    "R02": ("causal Transformer", "D02, 6 layers", {**TRF, "net_kwargs": {"n_layers": 6}}),
    "R03": ("causal Transformer", "D02, d=64", {**TRF, "net_kwargs": {"d_model": 64, "d_ff": 128}}),
    "R04": ("causal Transformer", "D02, d=256", {**TRF, "net_kwargs": {"d_model": 256, "d_ff": 512, "n_heads": 8}}),
    "R05": ("causal Transformer", "D02, dropout 0.2", {**TRF, "net_kwargs": {"dropout": 0.2}}),
    "R06": ("causal Transformer", "D02, lr 3e-4", {**TRF, "lr": 3e-4}),
    "R07": ("causal Transformer", "D02, lr 3e-3", {**TRF, "lr": 3e-3}),
    "R08": ("causal Transformer", "D02, 50 epochs", {**TRF, "max_epochs": 50}),
    # input / context ablations (one change from D01 or D02)
    "E01": ("GRU", "D01 without sensor measurements", {**GRU, "encoder_kwargs": NO_MEAS}),
    "E02": ("GRU", "D01 without time gaps", {**GRU, "encoder_kwargs": {"use_gaps": False}}),
    "E03": ("GRU", "D01 without position", {**GRU, "encoder_kwargs": {"use_position": False}}),
    "E04": ("GRU", "D01 events + severity only", {**GRU, "encoder_kwargs": EVENTS_ONLY}),
    "E05": ("GRU", "D01, warm-up targets (event_index < 60) excluded from the loss", {**GRU, "min_index": 60}),
    "E11": ("causal Transformer", "D02 without sensor measurements", {**TRF, "encoder_kwargs": NO_MEAS}),
    "E12": ("causal Transformer", "D02 without time gaps", {**TRF, "encoder_kwargs": {"use_gaps": False}}),
    "E14": ("causal Transformer", "D02 events + severity only", {**TRF, "encoder_kwargs": EVENTS_ONLY}),
    "E15": ("causal Transformer", "D02, context limited to last 5 events", {**TRF, "net_kwargs": {"context": 5}}),
    "E16": ("causal Transformer", "D02, context limited to last 20 events", {**TRF, "net_kwargs": {"context": 20}}),
    "E17": ("causal Transformer", "D02, context limited to last 50 events", {**TRF, "net_kwargs": {"context": 50}}),
    # second tuning round: the single changes that helped, combined
    "G09": ("GRU", "D01, d=256 + lr 3e-3 + 50 epochs (G02+G07+G08 combined)",
            {**GRU, "net_kwargs": {"d_model": 256}, "lr": 3e-3, "max_epochs": 50}),
    "R09": ("causal Transformer", "D02, lr 3e-3 + context last 20 events (R07+E16 combined)",
            {**TRF, "lr": 3e-3, "net_kwargs": {"context": 20}}),
}

# --------------------------------------------------------- round 2 (CPU box run)
LATE = ["history_counts", "history_since", "timing"]
CLASSICAL.update({
    "W03": ("gradient-boosted trees", "T05 plus exponential decay counts (half-life 5, 20 events; 10 time units)",
            {**HGB, "groups": DEFAULT_GROUPS + ["decay"], "row_subsample": 1.0}),
})
DEEP.update({
    "F01": ("late-fusion GRU", "G08 with counts, recency and timing features joined only at the head",
            {"arch": "gru_late", "max_epochs": 50, "encoder_kwargs": {"late_groups": LATE}}),
    "F02": ("late-fusion GRU", "F01 plus decay counts at the head",
            {"arch": "gru_late", "max_epochs": 50, "encoder_kwargs": {"late_groups": LATE + ["decay"]}}),
    # round 2b (5 Dec evening)
    "F03": ("late-fusion GRU", "F01 with a richer head: + decay, trends, system_norm, severity_lags, gap_flags, run_length; d_late 128",
            {"arch": "gru_late", "max_epochs": 50, "net_kwargs": {"d_late": 128},
             "encoder_kwargs": {"late_groups": LATE + ["decay", "trends", "system_norm", "severity_lags",
                                                       "gap_flags", "run_length"]}}),
    "F04": ("late-fusion GRU", "F01 trained longer: 80 epochs (cosine schedule stretched), patience 6 (G08/F01 best epochs sat near the 50-epoch cap)",
            {"arch": "gru_late", "max_epochs": 80, "patience": 6, "encoder_kwargs": {"late_groups": LATE}}),
    "F05": ("late-fusion GRU", "F01 + auxiliary heads predicting the events 2 and 3 steps ahead (loss weight 0.3 each; training signal only)",
            {"arch": "gru_late", "max_epochs": 50, "net_kwargs": {"aux": 2}, "encoder_kwargs": {"late_groups": LATE}}),
    "N04": ("late-fusion TCN", "causal dilated TCN (6 blocks, k=3, d=96, receptive field 127) + late-fusion head",
            {"arch": "tcn_late", "max_epochs": 40, "encoder_kwargs": {"late_groups": LATE}}),
    "N05": ("late-fusion TCN", "N04 with kernel 5, dilations 1-16 (receptive field 125), d=112",
            {"arch": "tcn_late", "max_epochs": 40,
             "net_kwargs": {"kernel": 5, "dilations": (1, 2, 4, 8, 16), "d_model": 112},
             "encoder_kwargs": {"late_groups": LATE}}),
    "N06": ("late-fusion TCN", "N04 with a 7th block (dilation 64): receptive field 255 = the whole prefix",
            {"arch": "tcn_late", "max_epochs": 40,
             "net_kwargs": {"dilations": (1, 2, 4, 8, 16, 32, 64)},
             "encoder_kwargs": {"late_groups": LATE}}),
    "L02": ("late-fusion LSTM", "F01 with an LSTM instead of a GRU (architecture diversity)",
            {"arch": "gru_late", "max_epochs": 50, "net_kwargs": {"cell": "lstm"},
             "encoder_kwargs": {"late_groups": LATE}}),
})

# ---- round 2c (6 Dec evening, GPU): new kinds of member
F03_LATE = LATE + ["decay", "trends", "system_norm", "severity_lags", "gap_flags", "run_length"]
DEEP.update({
    "NF3": ("late-fusion TCN", "N04 TCN trunk with F03's rich late-fusion head (d_late 128, F03 feature groups)",
            {"arch": "tcn_late", "max_epochs": 40, "net_kwargs": {"d_late": 128}, "encoder_kwargs": {"late_groups": F03_LATE}}),
    "RF": ("late-fusion Transformer", "R09 causal Transformer trunk (context 20, lr 3e-3) + F03 late-fusion head",
           {"arch": "tf_late", "lr": 3e-3, "net_kwargs": {"context": 20, "d_late": 128}, "encoder_kwargs": {"late_groups": F03_LATE}}),
    "HF": ("hierarchical late-fusion GRU", "local GRUs over blocks of 30 events (+ half-shifted partition) + GRU over pooled block summaries + F03 late head",
           {"arch": "hier_late", "max_epochs": 50, "net_kwargs": {"d_late": 128}, "encoder_kwargs": {"late_groups": F03_LATE}}),
    "HF60": ("hierarchical late-fusion GRU", "HF with blocks of 60 events (local view up to 60, shifted partition 30)",
             {"arch": "hier_late", "max_epochs": 50, "net_kwargs": {"d_late": 128, "block": 60}, "encoder_kwargs": {"late_groups": F03_LATE}}),
    "HF100": ("hierarchical late-fusion GRU", "HF with blocks of 100 events (local view up to 100, shifted partition 50)",
              {"arch": "hier_late", "max_epochs": 50, "net_kwargs": {"d_late": 128, "block": 100}, "encoder_kwargs": {"late_groups": F03_LATE}}),
    "RF50": ("late-fusion Transformer", "RF with context 50 instead of 20",
             {"arch": "tf_late", "lr": 3e-3, "net_kwargs": {"context": 50, "d_late": 128}, "encoder_kwargs": {"late_groups": F03_LATE}}),
    "NF3K5": ("late-fusion TCN", "N05-style TCN (kernel 5, dilations 1-16, d=112) with F03's rich late head",
              {"arch": "tcn_late", "max_epochs": 40,
               "net_kwargs": {"kernel": 5, "dilations": (1, 2, 4, 8, 16), "d_model": 112, "d_late": 128},
               "encoder_kwargs": {"late_groups": F03_LATE}}),
    "F03L": ("late-fusion LSTM", "F03 (rich late head, d_late 128) with an LSTM instead of the GRU",
             {"arch": "gru_late", "max_epochs": 50, "net_kwargs": {"d_late": 128, "cell": "lstm"}, "encoder_kwargs": {"late_groups": F03_LATE}}),
    "F03H": ("late-fusion GRU", "F03 with a larger head: d_late 256, head hidden 512",
             {"arch": "gru_late", "max_epochs": 50, "net_kwargs": {"d_late": 256, "d_head": 512}, "encoder_kwargs": {"late_groups": F03_LATE}}),
    "F03D3": ("late-fusion GRU", "F03 with dropout 0.3 everywhere",
              {"arch": "gru_late", "max_epochs": 50, "net_kwargs": {"d_late": 128, "dropout": 0.3}, "encoder_kwargs": {"late_groups": F03_LATE}}),
    "F03D1": ("late-fusion GRU", "F03 with dropout 0.1 everywhere",
              {"arch": "gru_late", "max_epochs": 50, "net_kwargs": {"d_late": 128, "dropout": 0.1}, "encoder_kwargs": {"late_groups": F03_LATE}}),
    "F03W": ("late-fusion GRU", "F03 with extra count windows (5,10,20,50,100,200) and trend windows (5,20,50)",
             {"arch": "gru_late", "max_epochs": 50, "net_kwargs": {"d_late": 128},
              "encoder_kwargs": {"late_groups": F03_LATE, "feature_kwargs": {"count_windows": (5, 10, 20, 50, 100, 200), "trend_windows": (5, 20, 50)}}}),
})

ALL = {**BASELINES, **CLASSICAL, **DEEP}


def family(exp_id: str) -> str:
    if exp_id in BASELINES:
        return "count baseline"
    if exp_id in CLASSICAL:
        return "classical"
    if exp_id in DEEP:
        return "deep"
    raise KeyError(exp_id)


def build_model(exp_id: str, seed: int | None = None):
    """A fresh, unfitted model for a registered experiment (optionally with another seed)."""
    _, _, cfg = ALL[exp_id]
    cfg = dict(cfg)
    fam = family(exp_id)
    if seed is not None and fam != "count baseline":
        cfg["seed"] = seed
    if fam == "count baseline":
        return NGramModel(**cfg)
    if fam == "classical":
        return ClassicalModel(**cfg)
    return SequenceModel(**cfg)
