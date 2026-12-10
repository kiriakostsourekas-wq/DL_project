"""Generation study: multi-step rollouts from held-out prefixes, compared with
the real continuations.

Protocol
- The generator (event + gap GRU, see eventflow/generation.py) is trained on
  folds 1-4; fold 0 is held out entirely.
- 500 held-out histories are cut at a random prefix length in [90, min(220, L-30)],
  so every prefix has a real 30-event continuation.
- 20 sampled continuations of 30 events per prefix (temperature 1), plus:
  temperature 0.7, near-greedy sampling at T=0.0001 (a low-diversity contrast),
  order-0 (frequencies only) and order-1 (transition table) Markov generators.
- Reference "real vs real": continuations from a second, disjoint set of 500
  held-out systems (60 in --quick mode). This estimates finite-sample variation,
  not a theoretical lower bound. The saved "GRU greedy (contrast)" label refers
  to sampling at T=0.0001; it is retained for compatibility with the result tables.

Usage:  python scripts/run_generation.py [--quick]
Writes results/generation_diagnostics.csv, results/generation_examples.md,
results/figures/generation_*.png
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from eventflow import data as D
from eventflow import sequence_metrics as M
from eventflow import validation as V
from eventflow.generation import EventGapGenerator, MarkovGenerator
from eventflow.plotting import INK_MUTED, SERIES, plt, savefig, setup_style

RESULTS = D.REPO_ROOT / "results"
SEED = 2210
SHORT = ["COMP_REPL", "CTRL_ALERT", "COOL_ACT", "COOL_FAULT", "E_STOP", "LOAD_DEC", "LOAD_INC", "MAINT",
         "PRESS_W", "RECOVERY", "ROUTINE", "SENS_RST", "TEMP_W", "VIB_W"]


def cut_prefixes(held: pd.DataFrame, n_prefixes: int, horizon: int, rng, exclude=()):
    b = D.sequence_bounds(held)
    b = b[(b.length >= V.MIN_PREFIX + horizon) & ~b.sequence_id.isin(exclude)]
    b = b.sample(n=n_prefixes, random_state=int(rng.integers(1 << 31)))
    ts = held["timestamp"].to_numpy()
    ev = held["event_id"].to_numpy()
    pref_rows, real_ev, real_gap, rec_share = [], [], [], []
    for start, length in zip(b.start, b.length):
        p = int(rng.integers(V.MIN_PREFIX, min(V.MAX_PREFIX, length - horizon) + 1))
        pref_rows.append(np.arange(start, start + p))
        cont = np.arange(start + p, start + p + horizon)
        real_ev.append(ev[cont])
        real_gap.append(ts[cont] - ts[cont - 1])
        rec_share.append((ev[start:start + p] == M.RECOVERY).mean())
    prefixes = held.iloc[np.concatenate(pref_rows)]
    real = {"events": np.array(real_ev)[:, None, :], "gaps": np.array(real_gap)[:, None, :]}
    return prefixes, real, np.array(rec_share)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="tiny run to check the pipeline")
    args = parser.parse_args()
    n_prefixes, n_samples, horizon = (60, 5, 30) if args.quick else (500, 20, 30)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    train = D.add_next_event(D.load_train())
    fold = train["sequence_id"].map(V.assign_folds(train["sequence_id"])).to_numpy()
    fit_df, held = train[fold != 0], train[fold == 0]

    gen = EventGapGenerator(max_epochs=2 if args.quick else 30, verbose=True).fit(fit_df)
    gen_score = gen.score(held)
    print(f"generator on held-out fold: next-event log loss {gen_score['event_logloss']:.4f} "
          f"(test-like positions), gap-bin log loss {gen_score['gap_bin_logloss']:.4f}", flush=True)

    prefixes, real, rec_share = cut_prefixes(held, n_prefixes, horizon, rng)
    seen8 = M.training_ngrams([g.to_numpy() for _, g in fit_df.groupby("sequence_id", sort=False)["event_id"]], 8)

    runs = {
        "GRU generator (T=1.0)": gen.rollout(prefixes, n_samples, horizon, temperature=1.0, seed=1),
        "GRU generator (T=0.7)": gen.rollout(prefixes, n_samples, horizon, temperature=0.7, seed=2),
        "GRU greedy (contrast)": gen.rollout(prefixes, n_samples, horizon, temperature=1e-4, seed=3),
        "Markov order 1": MarkovGenerator(1).fit(fit_df).rollout(prefixes, n_samples, horizon, seed=4),
        "frequencies only (order 0)": MarkovGenerator(0).fit(fit_df).rollout(prefixes, n_samples, horizon, seed=5),
    }
    table = {name: M.compare(r, real, seen8, rec_share) for name, r in runs.items()}

    # Reference: real continuations of a second, disjoint set of held-out histories,
    # scored like a generator. Distances provide a finite-sample reference, not a
    # lower bound; diversity / novelty / persistence describe that held-out sample.
    other_prefixes, other_real, other_share = cut_prefixes(
        held, n_prefixes, horizon, rng, exclude=prefixes["sequence_id"].unique())
    table["real continuations (reference)"] = M.compare(other_real, real, seen8, other_share)
    diag = pd.DataFrame(table)
    diag.index.name = "diagnostic"
    diag.to_csv(RESULTS / "generation_diagnostics.csv", float_format="%.4f")
    print(diag.round(4).to_string())

    write_examples(prefixes, real, runs["GRU generator (T=1.0)"], horizon)
    figures(real, runs, horizon)
    hist = pd.DataFrame(gen.history_)
    hist.to_csv(RESULTS / "generation_training_curve.csv", index=False)
    (RESULTS / "generation_summary.txt").write_text(
        f"prefixes {n_prefixes}, samples per prefix {n_samples}, horizon {horizon}\n"
        f"generator held-out next-event log loss {gen_score['event_logloss']:.4f}, "
        f"gap-bin log loss {gen_score['gap_bin_logloss']:.4f}\n")


def write_examples(prefixes, real, gen_run, horizon, n=3, show=15):
    ids = gen_run["prefix_ids"]
    lines = ["# Example rollouts (held-out prefixes)", "",
             f"Last 8 events of the prefix, then the real next {show} events and 3 sampled continuations "
             f"(GRU generator, T=1). Gaps in time units.", ""]
    for i in range(n):
        pref = prefixes[prefixes["sequence_id"] == ids[i]]
        lines.append(f"## {ids[i]} (prefix of {len(pref)} events)")
        lines.append("")
        lines.append("prefix ... " + " → ".join(SHORT[e] for e in pref["event_id"].to_numpy()[-8:]))
        lines.append("")
        fmt = lambda evs, gaps: " → ".join(f"{SHORT[e]}({g:.2f})" for e, g in zip(evs[:show], gaps[:show]))
        lines.append(f"- **real**: {fmt(real['events'][i, 0], real['gaps'][i, 0])}")
        for s in range(3):
            lines.append(f"- sample {s + 1}: {fmt(gen_run['events'][i, s], gen_run['gaps'][i, s])}")
        lines.append("")
    (RESULTS / "generation_examples.md").write_text("\n".join(lines))


def figures(real, runs, horizon):
    setup_style()
    show = ["GRU generator (T=1.0)", "Markov order 1", "frequencies only (order 0)"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"wspace": 0.45})

    ax = axes[0]
    lags = np.arange(1, 11)
    ax.plot(lags, M.self_recurrence(real["events"]), color="#0b0b0b", lw=2.5, label="real")
    for i, name in enumerate(show):
        ax.plot(lags, M.self_recurrence(runs[name]["events"]), color=SERIES[i], marker="o", ms=4, label=name)
    ax.set_xlabel("lag k (events)")
    ax.set_ylabel("P(event at t+k = event at t)")
    ax.set_title("Ordering: self-recurrence by lag")
    ax.legend(fontsize=8)

    ax = axes[1]
    real_f = np.bincount(real["events"].ravel(), minlength=14) / real["events"].size
    gen_f = np.bincount(runs[show[0]]["events"].ravel(), minlength=14) / runs[show[0]]["events"].size
    order = np.argsort(real_f)
    yy = np.arange(14)
    ax.barh(yy + 0.2, real_f[order], height=0.4, color=INK_MUTED, label="real")
    ax.barh(yy - 0.2, gen_f[order], height=0.4, color=SERIES[0], label=show[0])
    ax.set_yticks(yy, [SHORT[k] for k in order], fontsize=8)
    ax.set_xlabel("share of events in continuations")
    ax.set_title("Marginal: event frequencies")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[2]
    bins = np.linspace(np.log(0.05), np.log(7.5), 40)
    ax.hist(np.log(real["gaps"].ravel()), bins=bins, density=True, histtype="step", color="#0b0b0b", lw=2.5, label="real")
    ax.hist(np.log(runs[show[0]]["gaps"].ravel()), bins=bins, density=True, histtype="step", color=SERIES[0], lw=2,
            label=show[0])
    ax.set_xlabel("log gap between events")
    ax.set_ylabel("density")
    ax.set_title("Temporal: inter-event gaps")
    ax.legend(fontsize=8)
    savefig(fig, "generation_diagnostics")
    plt.close(fig)


if __name__ == "__main__":
    main()
