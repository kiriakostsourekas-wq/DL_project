"""Post-selection error analysis of the saved final test predictions.

No model is fitted, selected, recalibrated or reweighted here. Each observation
is one held-out system, so paired bootstrap resampling uses whole systems.
The original prediction CSVs and final evaluation records are read-only inputs.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import error_analysis as EA
from .data import EVENT_TYPES, N_CLASSES, TEST_FILE, TEST_LABELS_FILE

SEED = 2210
N_BOOT = 5000
LABELS = {
    "ensemble": "Ensemble", "gru": "GRU", "boosted_trees": "Trees",
    "transformer": "Transformer", "logistic_regression": "Logistic regression",
}


def load_test_inputs(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read only the two test CSVs; no training-file check or pickle cache.

    The error analysis uses observed event history and device family, not sensor
    preprocessing or training data. Validate the contiguous histories assumed by
    the context diagnostics before computing their positional features.
    """
    folder = Path(folder)
    missing = [name for name in (TEST_FILE, TEST_LABELS_FILE) if not (folder/name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {missing} in {folder}. Set EVENTFLOW_DATA_DIR to the test CSV folder.")
    histories = pd.read_csv(folder/TEST_FILE, usecols=["sequence_id", "event_index", "event_type", "device_family"],
                            dtype={"sequence_id": "string", "event_index": "int32",
                                   "event_type": "string", "device_family": "string"})
    if histories.empty or histories.isna().any().any():
        raise ValueError("Test histories must contain non-missing IDs, event indices, events and device families")
    histories = histories.sort_values(["sequence_id", "event_index"], kind="stable").reset_index(drop=True)
    positions = histories.groupby("sequence_id", sort=False).cumcount().to_numpy()
    if not np.array_equal(positions, histories["event_index"].to_numpy()):
        raise ValueError("Each test history must have contiguous event indices starting at zero")
    ids = histories["event_type"].map({name: i for i, name in enumerate(EVENT_TYPES)})
    if ids.isna().any():
        raise ValueError("Unknown event type in test histories")
    histories["event_id"] = ids.astype("int8")
    labels = pd.read_csv(folder/TEST_LABELS_FILE, usecols=["sequence_id", "next_event"], dtype="string")
    return histories, labels


def load_records(histories: pd.DataFrame, labels: pd.DataFrame, results: Path) -> dict:
    """Align by system ID, never CSV row order; reject incomplete or invalid inputs."""
    selection = json.loads((results / "final_selection.json").read_text())
    members = selection["ensemble"]
    if not members or any(m not in selection["models"] for m in members):
        raise ValueError("Invalid frozen ensemble selection")
    last = histories.groupby("sequence_id", sort=False).tail(1)
    ids = last["sequence_id"].astype(str).to_numpy()
    rows = histories.index.get_indexer(last.index)
    if not histories.index.is_unique or len(ids) != len(set(ids)):
        raise ValueError("Histories must have unique row indices and system IDs")
    if labels["sequence_id"].duplicated().any() or set(labels["sequence_id"].astype(str)) != set(ids):
        raise ValueError("Test labels must contain exactly one label for every held-out system")
    truth = labels.assign(sequence_id=labels["sequence_id"].astype(str)).set_index("sequence_id").loc[ids, "next_event"]
    y = pd.Index(EVENT_TYPES).get_indexer(truth)
    if (y < 0).any():
        raise ValueError("Unknown next-event label")
    records = {}
    for name in ["ensemble", *members]:
        frame = pd.read_csv(results / "predictions" / f"test_{name}.csv", dtype={"sequence_id": str})
        if list(frame.columns) != ["sequence_id", *EVENT_TYPES]:
            raise ValueError(f"{name}: prediction columns differ from the fixed class order")
        if frame["sequence_id"].duplicated().any() or set(frame["sequence_id"]) != set(ids):
            raise ValueError(f"{name}: predictions must cover every held-out system exactly once")
        p = frame.set_index("sequence_id").loc[ids, EVENT_TYPES].to_numpy(dtype=float)
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError(f"{name}: invalid probabilities")
        if not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-5):
            raise ValueError(f"{name}: probabilities do not sum to one")
        # Keep the actual six-decimal CSV values; do not silently recalibrate them.
        records[name] = {"row": rows.copy(), "y": y.copy(), "proba": p, "sequence_id": ids.copy()}
    return records


def paired_bootstrap(losses: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Mean losses for shared bootstrap draws (rows = independent test systems).

    Columns must be aligned models. Reusing each draw for all columns preserves
    pairing; differences of these means provide intervals for model differences.
    """
    losses = np.asarray(losses, dtype=float)
    if losses.ndim != 2 or len(losses) < 2 or not np.isfinite(losses).all():
        raise ValueError("Expected finite model losses for at least two held-out systems")
    if n_boot < 2:
        raise ValueError("Need at least two bootstrap draws")
    rng = np.random.default_rng(seed)
    means = np.empty((n_boot, losses.shape[1]))
    for start in range(0, n_boot, 100):
        end = min(start + 100, n_boot)
        idx = rng.integers(0, len(losses), size=(end - start, len(losses)))
        means[start:end] = losses[idx].mean(axis=1)
    return means


def top_label_reliability(record: dict, n_bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Fixed-width confidence bins, with Wilson intervals for top-1 accuracy."""
    p, y = record["proba"], record["y"]
    confidence = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(float)
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    table = pd.DataFrame({"bin": bins, "confidence": confidence, "correct": correct}).groupby("bin").agg(
        n=("correct", "size"), confidence=("confidence", "mean"), accuracy=("correct", "mean"))
    table["bin_low"] = table.index / n_bins
    table["bin_high"] = (table.index + 1) / n_bins
    n, a, z = table["n"], table["accuracy"], 1.96
    centre = (a + z*z / (2*n)) / (1 + z*z/n)
    half = z * np.sqrt(a*(1-a)/n + z*z/(4*n*n)) / (1 + z*z/n)
    table["accuracy_ci_low"], table["accuracy_ci_high"] = centre-half, centre+half
    ece = float((table["n"] * abs(table["accuracy"] - table["confidence"])).sum() / n.sum())
    return table, ece


def overall_table(records: dict, n_boot: int = N_BOOT) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    names = list(records)
    losses = pd.DataFrame({name: EA.row_loss(record) for name, record in records.items()})
    boot = paired_bootstrap(losses.to_numpy(), n_boot)
    ens_idx = names.index("ensemble")
    ens_correct = records["ensemble"]["proba"].argmax(axis=1) == records["ensemble"]["y"]
    rows, reliability = [], {}
    for j, name in enumerate(names):
        record = records[name]
        p, y = record["proba"], record["y"]
        correct = p.argmax(axis=1) == y
        gain = losses[name] - losses["ensemble"]
        table, top_ece = top_label_reliability(record)
        reliability[name] = table
        _, pooled_ece = EA.reliability(record)
        lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
        gain_lo, gain_hi = np.quantile(boot[:, j] - boot[:, ens_idx], [0.025, 0.975])
        rows.append({"model": name, "n": len(y), "log_loss": losses[name].mean(),
                     "loss_ci_low": lo, "loss_ci_high": hi, "accuracy": correct.mean(),
                     "brier": np.mean(np.sum((p - np.eye(N_CLASSES)[y])**2, axis=1)),
                     "top_label_ece": top_ece, "pooled_class_ece": pooled_ece,
                     "gain_from_ensemble": gain.mean(), "gain_ci_low": gain_lo, "gain_ci_high": gain_hi,
                     "histories_ensemble_lower_loss": int((gain > 1e-12).sum()),
                     "histories_ensemble_higher_loss": int((gain < -1e-12).sum()),
                     "top1_errors_corrected": int((~correct & ens_correct).sum()),
                     "top1_errors_introduced": int((correct & ~ens_correct).sum())})
    return pd.DataFrame(rows).set_index("model"), losses, reliability


def group_table(groups, losses: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Exploratory group means and paired GRU-minus-ensemble intervals, with counts."""
    frame = losses.copy()
    frame["group"] = np.asarray(groups)
    rows = []
    for key, part in frame.groupby("group", observed=True, sort=False):
        gain = part["gru"] - part["ensemble"]
        lo = hi = np.nan
        if len(part) >= 2:
            boot = paired_bootstrap(part[["ensemble", "gru"]].to_numpy(), n_boot)
            lo, hi = np.quantile(boot[:, 1] - boot[:, 0], [0.025, 0.975])
        row = {"group": key, "n": len(part), **{name: part[name].mean() for name in losses},
               "gain_vs_gru": gain.mean(), "gain_ci_low": lo, "gain_ci_high": hi,
               "ensemble_better_fraction": (gain > 1e-12).mean()}
        rows.append(row)
    return pd.DataFrame(rows).set_index("group")


def diagnostic_tables(records: dict, histories: pd.DataFrame, losses: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    ens = records["ensemble"]
    ctx = EA.context_table(ens, histories).reset_index(drop=True)
    pc = group_table([EVENT_TYPES[k] for k in ens["y"]], losses, n_boot)
    pc.index.name = "class"
    details = EA.per_class(ens)
    pc["loss_share"] = details["contribution to total loss"]
    pc["median_true_probability"] = details["prob given when true (median)"]
    pc["recall_at_1"] = details["recall@1"]
    pc["predicted_prevalence"] = details["mean predicted prob"]
    pc["observed_prevalence"] = details["share"]
    pc = pc.sort_values("loss_share", ascending=False)
    situations = {
        "recoveries_in_last_10": pd.cut(ctx["recoveries in last 10"], [-1, 0, 3, 7, 10], labels=["0", "1-3", "4-7", "8-10"]),
        "cooling_faults_in_last_5": pd.cut(ctx["cooling faults in last 5"], [-1, 0, 1, 3, 5], labels=["0", "1", "2-3", "4-5"]),
        "events_since_replacement": pd.cut(ctx["events since component replaced"], [-2, -0.5, 0.5, 5.5, 20.5, np.inf],
                                          labels=["never", "0", "1-5", "6-20", "21+"]),
        "prefix_length": pd.cut(ctx["prefix length"], [0, 110, 140, 170, 200, np.inf],
                                 labels=["<=110", "111-140", "141-170", "171-200", ">200"]),
        "device_family": ctx["device_family"],
    }
    # Agreement is measured only over members with non-negligible saved weights.
    # The caller adds this slice using the frozen weights, not label-derived weights.
    slices = pd.concat({name: group_table(groups, losses, n_boot) for name, groups in situations.items()},
                       names=["slice", "group"])
    tails = []
    for name, loss in losses.items():
        p_true = records[name]["proba"][np.arange(len(loss)), ens["y"]]
        descending = np.sort(loss)[::-1]
        tails.append({"model": name, "worst_1pct_loss_share": descending[:math.ceil(.01*len(loss))].sum()/loss.sum(),
                      "worst_5pct_loss_share": descending[:math.ceil(.05*len(loss))].sum()/loss.sum(),
                      "n_true_probability_below_1pct": int((p_true < .01).sum()),
                      "loss_share_true_probability_below_1pct": loss[p_true < .01].sum()/loss.sum()})
    probability = records["gru"]["proba"][np.arange(len(losses)), ens["y"]]
    retrospective = group_table(pd.cut(probability, [-1, .01, .05, .2, .5, 1],
                                        labels=["<=1%", "1-5%", "5-20%", "20-50%", ">50%"]), losses, n_boot)
    return {"per_class": pc, "situations": slices, "tail_errors": pd.DataFrame(tails).set_index("model"),
            "gru_true_probability_slices": retrospective, "confusion": EA.confusion(ens), "context": ctx}


def case_table(indices, records: dict, histories: pd.DataFrame, losses: pd.DataFrame) -> pd.DataFrame:
    ens = records["ensemble"]
    rows = []
    for i in indices:
        r = int(ens["row"][i])
        system = histories.iloc[r]["sequence_id"]
        prefix = histories.iloc[:r+1]
        recent = prefix[prefix["sequence_id"] == system].tail(8)["event_type"]
        p, y = ens["proba"][i], int(ens["y"][i])
        top = np.argsort(p)[::-1][:3]
        rows.append({"sequence_id": system, "prefix_length": int(histories.iloc[r]["event_index"])+1,
                     "recent_events": " → ".join(recent), "true_next": EVENT_TYPES[y],
                     "ensemble_top3": "; ".join(f"{EVENT_TYPES[k]} {p[k]:.3f}" for k in top),
                     "ensemble_p_true": p[y], "ensemble_loss": losses.loc[i, "ensemble"],
                     "gru_loss": losses.loc[i, "gru"], "gain_vs_gru": losses.loc[i, "gru"]-losses.loc[i, "ensemble"],
                     **{f"{name}_p_true": records[name]["proba"][i,y] for name in records if name != "ensemble"}})
    return pd.DataFrame(rows).rename_axis("rank")


def markdown_table(frame: pd.DataFrame, digits: int = 4) -> str:
    """Small dependency-free Markdown table."""
    table = frame.reset_index()
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return "—" if not np.isfinite(value) else f"{value:.{digits}f}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(str, table.columns)) + " |", "|" + "---|"*len(table.columns)]
    lines.extend("| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False, name=None))
    return "\n".join(lines)


def figures(tables: dict, losses: pd.DataFrame, reliability: dict, out: Path) -> None:
    from .plotting import SERIES, plt, setup_style
    setup_style()
    pc = tables["per_class"].iloc[::-1]
    y = np.arange(len(pc))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    axes[0].barh(y, 100*pc["loss_share"], color=SERIES[6])
    axes[0].set_yticks(y, [f"{name} (n={int(n)})" for name, n in zip(pc.index, pc["n"])], fontsize=8)
    axes[0].set_xlabel("Share of the ensemble's total test loss (%)")
    axes[0].set_title("Which classes contribute most loss?")
    gain = pc["gain_vs_gru"].to_numpy()
    error = np.maximum(0, np.array([gain-pc["gain_ci_low"], pc["gain_ci_high"]-gain]))
    axes[1].errorbar(gain, y, xerr=error, fmt="o", color=SERIES[6], capsize=3)
    axes[1].axvline(0, color="#898781", lw=1)
    axes[1].set_xlabel("GRU loss − ensemble loss (positive = ensemble helps)")
    axes[1].set_title("Paired gain, with pointwise 95% intervals")
    fig.suptitle("Final held-out test set · one prediction per system", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "per_class.png")
    plt.close(fig)

    layouts = [
        ("recoveries_in_last_10", ["0", "1-3", "4-7", "8-10"], "Recoveries in the last 10 events"),
        ("cooling_faults_in_last_5", ["0", "1", "2-3", "4-5"], "Cooling faults in the last 5 events"),
        ("events_since_replacement", ["never", "0", "1-5", "6-20", "21+"], "Events since component replacement"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
    for ax, (key, order, title) in zip(axes, layouts):
        table = tables["situations"].xs(key).reindex(order).dropna(subset=["n"])
        x = np.arange(len(table))
        for name, color in [("ensemble", SERIES[6]), ("gru", SERIES[0]), ("boosted_trees", SERIES[1])]:
            enough = table["n"] >= 20
            ax.plot(x, table[name].where(enough), marker="o", label=LABELS[name], color=color)
            ax.scatter(x[~enough], table.loc[~enough, name], marker="x", color=color)
        ax.set_xticks(x, [f"{g}\n(n={int(n)})" for g, n in zip(table.index, table["n"])], fontsize=8)
        ax.set_xlabel(title, fontsize=9)
        ax.set_title("Replacement history" if key == "events_since_replacement" else title.split(" in ")[0], fontsize=10)
    axes[0].set_ylabel("Mean test log loss (lower is better)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Observed-prefix situations · × marks groups with fewer than 20 histories", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "situations.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].plot([0, 1], [0, 1], "--", color="#898781", lw=1)
    for name, color in [("ensemble", SERIES[6]), ("gru", SERIES[0])]:
        table = reliability[name]
        err = np.maximum(0, np.array([table["accuracy"]-table["accuracy_ci_low"],
                                     table["accuracy_ci_high"]-table["accuracy"]]))
        axes[0].errorbar(table["confidence"], table["accuracy"], yerr=err, fmt="o-", color=color,
                         label=LABELS[name], capsize=3, alpha=.85)
    axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean top-1 confidence", ylabel="Observed top-1 accuracy")
    axes[0].set_title("Confidence bins with 95% Wilson intervals")
    axes[0].legend()
    pc = tables["per_class"].sort_values("observed_prevalence")
    yy = np.arange(len(pc))
    axes[1].barh(yy, 100*(pc["predicted_prevalence"]-pc["observed_prevalence"]), color=SERIES[6])
    axes[1].set_yticks(yy, pc.index, fontsize=7)
    axes[1].axvline(0, color="#898781", lw=1)
    axes[1].set_xlabel("Mean predicted − observed prevalence (percentage points)")
    axes[1].set_title("Ensemble class-frequency calibration")
    fig.tight_layout()
    fig.savefig(out / "calibration.png")
    plt.close(fig)

    gain = losses["gru"]-losses["ensemble"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(losses["gru"], gain, s=12, alpha=.5, color=SERIES[6])
    axes[0].axhline(0, color="#898781", lw=1)
    axes[0].set(xlabel="GRU test loss on this history", ylabel="GRU loss − ensemble loss")
    axes[0].set_title("Does blending soften costly GRU errors?")
    axes[1].hist(gain, bins=45, color=SERIES[6], alpha=.8)
    axes[1].axvline(0, color="#898781", lw=1)
    axes[1].set(xlabel="Paired gain from the ensemble", ylabel="Number of held-out histories")
    axes[1].set_title("Both improvements and regressions")
    fig.tight_layout()
    fig.savefig(out / "paired_gains.png")
    plt.close(fig)


def write_report(tables: dict, records: dict, losses: pd.DataFrame, out: Path, n_boot: int) -> None:
    overall, pc = tables["overall"], tables["per_class"]
    ens, gru = overall.loc["ensemble"], overall.loc["gru"]
    top = pc.head(3)
    tail = tables["tail_errors"]
    rare = pc[pc["n"] < 20]
    weights = tables["weights"]
    gain = losses["gru"]-losses["ensemble"]
    helped, hurt = gain[gain > 0], -gain[gain < 0]
    retrospective = tables["gru_true_probability_slices"]
    emergency, cooling = pc.loc["EMERGENCY_STOP"], pc.loc["COOLING_ACTIVATED"]
    replacement = tables["situations"].xs("events_since_replacement")
    agreement = tables["member_agreement"]
    lines = [
        "# Final ensemble error analysis", "",
        "## Scope and protocol", "",
        f"This is a post-selection analysis of the **exact saved final predictions on {len(losses):,} held-out test systems**. "
        "Each system contributes one next-event prediction. The model selection, member predictions and ensemble weights "
        "are fixed before this analysis. No training, tuning, reweighting or recalibration is performed.", "",
        "The existing `notebooks/02_error_analysis.ipynb` analyses GRU/trees on training-data out-of-fold predictions. "
        "This complementary analysis evaluates the actual final ensemble on the independent test histories; its numbers "
        "must not be described as validation results.", "",
        "Saved ensemble weights (rounded in the experiment log): " + ", ".join(
            f"{LABELS.get(name,name)} {weight:.2%}" for name, weight in weights["weight"].items()) + ".", "",
        f"All log-loss gains below are **comparator loss minus ensemble loss**: positive means the ensemble helps. "
        f"Intervals use {n_boot:,} paired bootstrap draws of complete test systems (seed {SEED}). "
        "They describe test-sample uncertainty conditional on the fitted models, not variation from retraining. "
        "Subgroup intervals are pointwise and exploratory, without multiple-comparison correction. "
        "Use these results to describe the frozen system, not to select a revised model on test labels.", "",
        "## Main findings", "",
        f"- **The ensemble's benefit is uneven.** It improves {len(helped)}/{len(losses)} histories, "
        f"with an average gain of {helped.mean():.4f} nats on those histories. It worsens {len(hurt)}/{len(losses)}, "
        f"with an average cost of {hurt.mean():.4f}. The larger improvements outweigh the more frequent regressions.",
        f"- **Blending softens some expensive GRU mistakes.** On the {int(retrospective.loc['<=1%','n'])} histories "
        f"where the GRU gave the true event at most 1% probability, mean loss falls from "
        f"{retrospective.loc['<=1%','gru']:.3f} to {retrospective.loc['<=1%','ensemble']:.3f}. "
        f"Where the GRU gave the true event over 50% probability (n={int(retrospective.loc['>50%','n'])}), "
        f"loss changes from {retrospective.loc['>50%','gru']:.3f} to {retrospective.loc['>50%','ensemble']:.3f}. "
        "This is a retrospective description of the averaging trade-off, not a label-free decision rule.",
        f"- **There are class-specific trade-offs.** EMERGENCY_STOP has a mean gain of {emergency.gain_vs_gru:.3f} "
        f"nats (n={int(emergency.n)}, pointwise 95% interval [{emergency.gain_ci_low:.3f}, {emergency.gain_ci_high:.3f}]). "
        f"COOLING_ACTIVATED has a gain of {cooling.gain_vs_gru:.3f} "
        f"(n={int(cooling.n)}, [{cooling.gain_ci_low:.3f}, {cooling.gain_ci_high:.3f}]), so blending hurts it on this test sample. "
        "The ensemble improves average log loss without improving every class.",
        f"- **Disagreement identifies harder histories in this sample.** Mean ensemble loss is "
        f"{agreement.loc['active members disagree','ensemble']:.3f} when active members disagree "
        f"(n={int(agreement.loc['active members disagree','n'])}), versus "
        f"{agreement.loc['all active members agree','ensemble']:.3f} when they agree "
        f"(n={int(agreement.loc['all active members agree','n'])}). Agreement is not proof of correctness: "
        "the models can share the same blind spot.",
        f"- **Some of the largest losses occur when rare events receive very low probability.** The largest saved loss is "
        f"{tables['worst_cases'].iloc[0]['true_next']} in {tables['worst_cases'].iloc[0]['sequence_id']}, "
        f"assigned probability {tables['worst_cases'].iloc[0]['ensemble_p_true']:.5f}. The last eight observed events "
        "and member probabilities are recorded below and in the case tables. A rare event occurring does not, by itself, "
        "establish that its predicted probability was incorrectly estimated.",
        f"- **Calibration is a separate question.** Ensemble Brier score is {ens.brier:.4f} versus {gru.brier:.4f} "
        f"for the GRU, while top-label ECE is {ens.top_label_ece:.4f} versus {gru.top_label_ece:.4f}. "
        "Brier score measures overall probability quality, including both calibration and resolution. "
        "Its improvement alone does not establish better calibration, and the ECE difference is descriptive rather than a significance test.", "",
        "## 1. Overall performance and the effect of blending", "",
        f"The ensemble's log loss is **{ens.log_loss:.4f}**, versus **{gru.log_loss:.4f}** for the GRU. "
        f"The paired improvement is **{gru.gain_from_ensemble:.4f}** nats "
        f"(95% interval [{gru.gain_ci_low:.4f}, {gru.gain_ci_high:.4f}]). "
        f"It assigns more probability to the true event on {int(gru.histories_ensemble_lower_loss)}/{len(losses)} histories "
        f"and less on {int(gru.histories_ensemble_higher_loss)}/{len(losses)}. "
        "A positive mean gain therefore does not mean every individual prediction improves.", "",
        markdown_table(overall[["log_loss", "loss_ci_low", "loss_ci_high", "accuracy", "brier"]]), "",
        markdown_table(overall.drop(index="ensemble")[["gain_from_ensemble", "gain_ci_low", "gain_ci_high",
                                                        "top1_errors_corrected", "top1_errors_introduced"]]), "",
        f"Relative to the GRU, blending corrects {int(gru.top1_errors_corrected)} top-1 errors and introduces "
        f"{int(gru.top1_errors_introduced)}. Top-1 changes are supplementary: the graded metric measures the "
        "whole probability distribution, including changes that leave the most likely class unchanged.", "",
        "![Paired gains and regressions](paired_gains.png)", "",
        "The following agreement groups use the top-1 predictions of members with non-negligible frozen weights. "
        "Agreement is computed without consulting the true next event.", "",
        markdown_table(tables["member_agreement"][["n", "ensemble", "gru", "gain_vs_gru", "gain_ci_low", "gain_ci_high"]]), "",
        "## 2. Which classes account for the loss?", "",
        f"The three largest loss contributors are {', '.join(top.index)}. Together they account for "
        f"{top.loss_share.sum():.1%} of ensemble loss and {top.n.sum()/len(losses):.1%} of test histories. "
        "Loss contribution combines frequency and difficulty; mean class loss measures difficulty when that class occurs.", "",
        markdown_table(pc[["n", "ensemble", "gru", "boosted_trees", "loss_share", "gain_vs_gru",
                           "gain_ci_low", "gain_ci_high"]]), "",
        "![Class contributions and paired gains](per_class.png)", "",
        ("Classes with fewer than 20 test examples: " + ", ".join(f"{name} (n={int(row.n)})" for name,row in rare.iterrows())
         + ". Treat their individual rankings and apparent gains cautiously." if len(rare)
         else "Class sample counts are shown explicitly; smaller groups still have less precise estimates."), "",
        "`per_class.csv` also records recall, median probability assigned to the true class, and predicted versus "
        "observed prevalence. `confusion.csv` gives top-1 confusion rates normalized within each true class.", "",
        "## 3. Situations visible in the observed prefix", "",
        "These slices use only information available before the predicted event: recent recoveries/cooling faults, "
        "time in event steps since a replacement, prefix length and device family. Counts and paired intervals "
        "are included, so a dramatic small-group result is not mistaken for a reliable general pattern.", "",
        f"For example, mean ensemble loss is {replacement.loc['1-5','ensemble']:.3f} at 1–5 events after a replacement "
        f"(n={int(replacement.loc['1-5','n'])}), compared with {replacement.loc['21+','ensemble']:.3f} at 21 or more "
        f"(n={int(replacement.loc['21+','n'])}). The 'never replaced' group contains only "
        f"{int(replacement.loc['never','n'])} histories and cannot support a strong conclusion. "
        "The test sample does not show a strictly decreasing loss as recent recovery counts increase; "
        "the larger GRU validation study's qualitative findings should not simply be copied onto the final ensemble.", "",
        "![Error by observed situation](situations.png)", "",
        markdown_table(tables["situations"][["n", "ensemble", "gru", "boosted_trees", "gain_vs_gru",
                                             "gain_ci_low", "gain_ci_high"]]), "",
        "The groups overlap across different slice definitions. These are descriptive associations, not independent "
        "experiments or evidence that a particular recent event causes the prediction error.", "",
        "## 4. Costly errors and representative histories", "",
        f"The worst 1% of ensemble predictions contribute {tail.loc['ensemble','worst_1pct_loss_share']:.1%} of its loss; "
        f"the worst 5% contribute {tail.loc['ensemble','worst_5pct_loss_share']:.1%}. "
        f"On {int(tail.loc['ensemble','n_true_probability_below_1pct'])} histories, the true event receives under 1% probability.", "",
        markdown_table(tail), "",
        "This next table is explicitly **retrospective**: groups depend on the probability the GRU assigned to the "
        "event that actually occurred. It shows whether blending softens costly GRU misses; it is not a deployable "
        "rule for knowing when the GRU will be wrong.", "",
        markdown_table(tables["gru_true_probability_slices"][["n", "ensemble", "gru", "gain_vs_gru",
                                                              "gain_ci_low", "gain_ci_high"]]), "",
    ]
    for key, title in [("worst_cases", "Largest remaining ensemble losses"),
                       ("largest_improvements", "Largest improvements over the GRU"),
                       ("largest_regressions", "Largest regressions against the GRU")]:
        lines.extend([f"### {title}", "", "Examples are selected by the stated numerical criterion, not by visual appeal.", ""])
        for row in tables[key].head(3).itertuples(index=False):
            lines.extend([f"**{row.sequence_id} — prefix length {row.prefix_length}; true next event: {row.true_next}.**", "",
                          f"Recent observed events: {row.recent_events}", "",
                          f"Ensemble top three: {row.ensemble_top3}. Probability of the true event: {row.ensemble_p_true:.5f}. "
                          f"Ensemble loss {row.ensemble_loss:.3f}; GRU loss {row.gru_loss:.3f}; paired gain {row.gain_vs_gru:+.3f}.", ""])
            active = {name: float(weight) for name, weight in weights["weight"].items() if weight > 1e-4}
            probabilities = {name: getattr(row, f"{name}_p_true") for name in active}
            lines.extend(["Member probabilities for the true event: " + ", ".join(
                f"{LABELS.get(name,name)} **{p:.2%}**" for name, p in probabilities.items()) + ".", ""])
            # Compare each non-GRU member's weighted contribution with the GRU
            # probability. This explains the blend, without inferring what
            # unobserved internal features caused a member's prediction.
            effects = {name: weight*(probabilities[name]-row.gru_p_true)
                       for name, weight in active.items() if name != "gru"}
            if effects and row.gain_vs_gru != 0:
                is_improvement = row.gain_vs_gru > 0
                contributor = max(effects, key=effects.get) if is_improvement else min(effects, key=effects.get)
                direction = "upward" if is_improvement else "downward"
                action = "softens this GRU miss" if is_improvement else "reduces the probability assigned by the GRU to the true event"
                source = {"boosted_trees": "the boosted-tree model", "transformer": "the Transformer"}.get(
                    contributor, LABELS.get(contributor, contributor))
                explanation = (f"**Interpretation:** The largest weighted {direction} contribution relative to the GRU "
                              f"comes from {source}. Blending {action}, changing the true-event "
                              f"probability from {row.gru_p_true:.2%} to {row.ensemble_p_true:.2%}. "
                              + ("The ensemble's top-1 prediction remains wrong; the log-loss improvement comes from "
                                 "assigning more probability to the event that occurred."
                                 if is_improvement and row.ensemble_top3.split()[0] != row.true_next else ""))
                lines.extend([explanation.rstrip(), ""])
    lines.extend([
        "## 5. Calibration and uncertainty", "",
        markdown_table(overall[["accuracy", "brier", "top_label_ece", "pooled_class_ece"]]), "",
        "![Calibration diagnostics](calibration.png)", "",
        "Top-label ECE uses ten fixed-width bins of the most likely class's confidence. Pooled-class ECE uses "
        "15 quantile bins over all (history, class) pairs, including many low probabilities; it can be much smaller "
        "and must not be substituted for top-label or class-specific calibration. The plotted accuracy intervals "
        "are Wilson intervals within confidence bins. Brier score is the mean sum of squared errors across 14 classes; "
        "it reflects overall probability quality, not calibration alone.", "",
        "These finite-sample diagnostics describe calibration. They do not prove perfect calibration, irreducible "
        "uncertainty, or that temperature scaling could never help. No recalibration is fitted on the test set.", "",
        "## Reproduction and interpretation limits", "",
        "Run `python scripts/run_final_error_analysis.py` from the repository root after placing "
        "`eventflow_test.csv` and `eventflow_test_labels.csv` in "
        "`data/` (or setting `EVENTFLOW_DATA_DIR`). It reads the committed predictions and writes this separate output folder. "
        "The training CSV is not required. No out-of-fold cache or model retraining is needed. "
        "`manifest.json` records hashes of the input files and analysis source.", "",
        "Predictions are stored at six decimal places. Recomputed losses are checked against the original four-decimal "
        "final results with a 0.0001 tolerance; probability-sum differences up to 0.00001 are accepted as CSV rounding. "
        "Neither original predictions nor final scores are overwritten. Bootstrap intervals here use 5,000 draws, "
        "so they may differ slightly from the original final evaluation's 2,000-draw intervals.", "",
        "There are 900 independent test systems, not hundreds of thousands of independent next-event trials. "
        "Rare-class and small-context conclusions are consequently limited. This analysis supplements the much larger "
        "GRU/tree validation analysis; it does not turn the ensemble's development CV into fully nested validation.", "",
    ])
    (out / "README.md").write_text("\n".join(lines))


def run(histories: pd.DataFrame, labels: pd.DataFrame, results: Path, out: Path,
        data_paths: list[Path], n_boot: int = N_BOOT) -> dict:
    """Analyse frozen predictions; all generated outputs go into a separate folder."""
    results, out = results.resolve(), out.resolve()
    if out == results or results / "predictions" == out or results / "predictions" in out.parents:
        raise ValueError("Analysis output must not replace original results or predictions")
    records = load_records(histories, labels, results)
    overall, losses, reliability = overall_table(records, n_boot)
    expected = pd.read_csv(results / "final_results.csv").set_index("name")
    for name, row in overall.iterrows():
        if abs(row.log_loss - expected.loc[name, "test_logloss"]) > .0001:
            raise ValueError(f"{name}: saved probabilities/labels do not reproduce the recorded test score")
    log = pd.read_csv(results / "experiment_log.csv").set_index("exp_id")
    logged = json.loads(log.loc["X01", "params"])
    weights = pd.Series(logged["weights"], index=logged["members"], name="weight")
    if set(weights.index) != set(records)-{"ensemble"} or (weights < 0).any() or abs(weights.sum()-1) > 1e-3:
        raise ValueError("Logged ensemble weights disagree with frozen selection")
    blended = sum(weights[name]*records[name]["proba"] for name in weights.index)
    blended /= blended.sum(axis=1, keepdims=True)
    if not np.allclose(blended, records["ensemble"]["proba"], rtol=0, atol=1e-4):
        raise ValueError("Saved ensemble differs from its logged member weights beyond rounding tolerance")
    tables = diagnostic_tables(records, histories, losses, n_boot)
    active = [records[name]["proba"].argmax(axis=1) for name in weights.index if weights[name] > 1e-4]
    agreement = np.all(np.array(active) == active[0], axis=0)
    tables["member_agreement"] = group_table(np.where(agreement, "all active members agree", "active members disagree"), losses, n_boot)
    tables["overall"], tables["weights"] = overall, weights.to_frame()
    gain = losses["gru"]-losses["ensemble"]
    tables["worst_cases"] = case_table(np.argsort(losses["ensemble"].to_numpy())[::-1][:10], records, histories, losses)
    tables["largest_improvements"] = case_table(gain[gain > 0].sort_values(ascending=False).index[:10], records, histories, losses)
    tables["largest_regressions"] = case_table(gain[gain < 0].sort_values().index[:10], records, histories, losses)
    for name, table in reliability.items():
        tables[f"reliability_{name}"] = table
    per_history = tables["context"].copy()
    for name in losses:
        per_history[f"{name}_loss"] = losses[name].to_numpy()
        per_history[f"{name}_p_true"] = records[name]["proba"][np.arange(len(losses)), records[name]["y"]]
    per_history["gain_vs_gru"] = gain
    per_history["active_members_agree"] = agreement
    tables["per_history"] = per_history.set_index("sequence_id")
    del tables["context"]
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", float_format="%.8f")
    figures(tables, losses, reliability, out)
    write_report(tables, records, losses, out, n_boot)
    inputs = [results/"final_selection.json", results/"final_results.csv", results/"experiment_log.csv",
              *[results/"predictions"/f"test_{name}.csv" for name in records], *data_paths]
    sources = [Path(__file__), Path(EA.__file__), Path(__file__).parents[2]/"scripts"/"run_final_error_analysis.py"]
    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024*1024), b""):
                h.update(block)
        return h.hexdigest()
    manifest = {"evaluation": "frozen final test predictions; post-selection descriptive analysis",
                "n_systems": len(losses), "bootstrap_draws": n_boot, "seed": SEED,
                "numpy": np.__version__, "pandas": pd.__version__,
                "inputs_sha256": {p.name: digest(p) for p in inputs},
                "analysis_source_sha256": {p.name: digest(p) for p in sources}}
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return tables
