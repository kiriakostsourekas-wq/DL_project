"""Tables and figures from results/experiment_log.csv.

Usage:  python scripts/summarize_results.py
Writes results/results_table.md and, in results/figures/:
  model_comparison.png   best run of every model family, with fold spread
  ablation_classical.png paired effect of each classical ablation (A runs)
  ablation_deep.png      paired effect of each deep input / context ablation (E runs)

Tuning and ablation runs are compared with their reference run fold by fold
(all runs share the same folds), which cancels most fold-to-fold noise: the
paired difference is far more precise than either run's own spread.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from eventflow.experiments import LOG_PATH
from eventflow.plotting import INK_MUTED, SERIES, plt, savefig, setup_style

RESULTS = LOG_PATH.parent

SECTIONS = [  # (id prefix filter, title)
    (lambda i: i.startswith("T"), "Classical tuning"),
    (lambda i: i.startswith("A"), "Classical ablations"),
    (lambda i: i.startswith("G"), "GRU tuning"),
    (lambda i: i.startswith("R"), "Transformer tuning"),
    (lambda i: i.startswith("E"), "Deep input / context ablations"),
]

# Families for the comparison figure: (label, candidate ids; the best logged one is shown)
FAMILIES = [
    ("class prior", ["B00"]),
    ("previous-event table", ["B01"]),
    ("n-gram, last 3 events", ["B03"]),
    ("logistic regression, current row (template)", ["C00"]),
    ("logistic regression, engineered features", ["C01", "T07", "T08"]),
    ("gradient-boosted trees", ["C02"] + [f"T0{i}" for i in range(1, 7)]),
    ("causal Transformer", ["D02"] + [f"R0{i}" for i in range(1, 10)]),
    ("GRU", ["D01"] + [f"G0{i}" for i in range(1, 10)]),
    ("ensemble", ["X01"]),
]


def reference_for(exp_id: str) -> str:
    base = exp_id.split("-s")[0]
    if base in ("T07", "T08"):
        return "C01"
    if base[0] in "TA":
        return "C02"
    if base[0] == "G" or base in ("E01", "E02", "E03", "E04", "E05"):
        return "D01"
    if base[0] == "R" or base.startswith("E1"):
        return "D02"
    return base


def load_log() -> pd.DataFrame:
    log = pd.read_csv(LOG_PATH)
    log["folds"] = log["fold_scores"].apply(lambda s: np.array(json.loads(s)))
    log["description"] = log["notes"].str.split(";").str[0]
    return log.set_index("exp_id")


def paired(log: pd.DataFrame, ids) -> pd.DataFrame:
    rows = []
    for exp_id in ids:
        ref = reference_for(exp_id)
        if ref not in log.index or ref == exp_id:
            continue
        d = log.loc[exp_id, "folds"] - log.loc[ref, "folds"]
        rows.append({"exp_id": exp_id, "ref": ref, "change": log.loc[exp_id, "description"],
                     "val_logloss": log.loc[exp_id, "val_logloss"],
                     "delta_vs_ref": d.mean(), "delta_sd": d.std(ddof=1), "folds_worse": int((d > 0).sum())})
    return pd.DataFrame(rows).set_index("exp_id") if rows else pd.DataFrame()


def ablation_figure(table: pd.DataFrame, name: str, title: str) -> None:
    setup_style()
    t = table.sort_values("delta_vs_ref")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 1.3))
    yy = np.arange(len(t))
    # Colour only effects larger than their fold-to-fold spread; the rest are within noise.
    worse, better = t["delta_vs_ref"] > t["delta_sd"], t["delta_vs_ref"] < -t["delta_sd"]
    colors = np.where(worse, SERIES[7], np.where(better, SERIES[2], "#c9c8c3"))
    ax.barh(yy, t["delta_vs_ref"], color=colors, height=0.6, edgecolor="#fcfcfb", lw=1)
    ax.errorbar(t["delta_vs_ref"], yy, xerr=t["delta_sd"], fmt="none", ecolor=INK_MUTED, elinewidth=1, capsize=2)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SERIES[7], label="worse than reference"),
                       Patch(color=SERIES[2], label="better than reference"),
                       Patch(color="#c9c8c3", label="within fold-to-fold spread (± sd)")],
              loc="lower right", fontsize=8)
    ax.axvline(0, color=INK_MUTED, lw=1)
    labels = [f"{c.replace(r + ' ', '').replace(r + ', ', '')}  (vs {r})" for c, r in zip(t["change"], t["ref"])]
    ax.set_yticks(yy, labels, fontsize=8)
    ax.set_xlabel("change in validation log loss vs reference (paired over 5 folds; > 0 = worse)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    savefig(fig, name)
    plt.close(fig)


def comparison(log: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, ids in FAMILIES:
        present = [i for i in ids if i in log.index]
        if not present:
            continue
        best = min(present, key=lambda i: log.loc[i, "val_logloss"])
        rows.append({"family": label, "exp_id": best, "val_logloss": log.loc[best, "val_logloss"],
                     "sd": log.loc[best, "val_logloss_sd"], "setup": log.loc[best, "description"]})
    return pd.DataFrame(rows).set_index("family")


def comparison_figure(comp: pd.DataFrame) -> None:
    setup_style()
    t = comp.sort_values("val_logloss", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(t) + 1.3))
    yy = np.arange(len(t))
    deep = t.index.isin(["GRU", "causal Transformer"])
    classical = t.index.str.contains("logistic|trees")
    ensemble = t.index == "ensemble"
    colors = np.where(deep, SERIES[0], np.where(classical, SERIES[1], np.where(ensemble, SERIES[6], INK_MUTED)))
    ax.errorbar(t["val_logloss"], yy, xerr=t["sd"], fmt="none", ecolor=INK_MUTED, elinewidth=1, capsize=3)
    ax.scatter(t["val_logloss"], yy, c=colors, s=60, zorder=3, edgecolor="#fcfcfb", linewidth=1.5)
    for y, (v, e) in enumerate(zip(t["val_logloss"], t["exp_id"])):
        ax.annotate(f"{v:.3f} ({e})", (v, y), textcoords="offset points", xytext=(8, -3), fontsize=8,
                    color="#52514e")
    ax.set_yticks(yy, t.index, fontsize=9)
    ax.set_xlabel("validation log loss (5-fold whole-sequence CV, mean ± sd over folds; lower is better)")
    ax.set_title("Model comparison: best run of each family")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.12)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in
                       [(SERIES[0], "deep"), (SERIES[1], "classical"), (SERIES[6], "ensemble"), (INK_MUTED, "reference")]],
              loc="upper right", fontsize=8)
    savefig(fig, "model_comparison")
    plt.close(fig)


def main() -> None:
    log = load_log()
    out = ["# Results (validation: 5-fold whole-sequence CV, scored at prefix length 90-220)", ""]
    failed = log[~log["leak_check"].astype(str).str.startswith(("passed", "members"))]
    out += [f"Leak check: {len(log) - len(failed)}/{len(log)} runs passed"
            + ("" if failed.empty else f"; not passed: {', '.join(failed.index)}"), ""]

    comp = comparison(log)
    out += ["## Best run per model family", "", "| family | exp | val log loss | setup |", "|---|---|---|---|"]
    out += [f"| {f} | {r.exp_id} | {r.val_logloss:.4f} ± {r.sd:.4f} | {r.setup} |" for f, r in comp.iterrows()]
    out.append("")
    comparison_figure(comp)

    for match, title in SECTIONS:
        ids = [i for i in log.index if match(i) and "-s" not in i]
        table = paired(log, ids)
        if table.empty:
            continue
        out += [f"## {title}: paired difference vs reference run", "",
                "| exp | change | val log loss | ref | Δ vs ref | sd of Δ | folds worse |", "|---|---|---|---|---|---|---|"]
        out += [f"| {i} | {r.change} | {r.val_logloss:.4f} | {r.ref} | {r.delta_vs_ref:+.4f} | {r.delta_sd:.4f} | "
                f"{r.folds_worse}/5 |" for i, r in table.iterrows()]
        out.append("")
        if title == "Classical ablations":
            ablation_figure(table, "ablation_classical", "Classical: what each feature group and cleaning step is worth")
        if title.startswith("Deep input"):
            ablation_figure(table, "ablation_deep", "Deep: what each input and how much history are worth")

    seeds = [i for i in log.index if "-s" in i]
    if seeds:
        groups = {}
        for i in seeds:
            groups.setdefault(i.split("-s")[0], []).append(i)
        out += ["## Seed variation", "", "| exp | runs | mean val log loss | sd across seeds |", "|---|---|---|---|"]
        for base, ids in groups.items():
            vals = [log.loc[i, "val_logloss"] for i in ids] + ([log.loc[base, "val_logloss"]] if base in log.index else [])
            out.append(f"| {base} | {len(vals)} | {np.mean(vals):.4f} | {np.std(vals, ddof=1):.4f} |")
        out.append("")

    out += ["## All runs", "", "| exp | model | setup | val log loss |", "|---|---|---|---|"]
    out += [f"| {i} | {r['model']} | {r['description']} | {r['val_logloss']:.4f} ± {r['val_logloss_sd']:.4f} |"
            for i, r in log.iterrows()]
    (RESULTS / "results_table.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[: out.index("## All runs")]))


if __name__ == "__main__":
    main()
