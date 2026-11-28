"""Run a registered experiment: 5-fold CV with the lookahead guard, then log it."""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .data import REPO_ROOT
from .experiments import CVResult, cross_validate, log_experiment
from .registry import ALL, build_model, family

CURVES = REPO_ROOT / "results" / "training_curves"
OOF_DIR = REPO_ROOT / "results" / "oof"


def log_id(exp_id: str, seed: int | None) -> str:
    return exp_id if seed is None else f"{exp_id}-s{seed}"


def run(exp_id: str, train: pd.DataFrame, seed: int | None = None, save_oof: bool = False) -> CVResult:
    model_name, description, _ = ALL[exp_id]
    fam = family(exp_id)
    fitted = []

    def fit_predict(tr, va):
        model = build_model(exp_id, seed).fit(tr)
        fitted.append(model)
        return model.predict_proba(va)

    t0 = time.time()
    cv = cross_validate(fit_predict, train, return_oof=save_oof)
    minutes = (time.time() - t0) / 60
    lid = log_id(exp_id, seed)
    first = fitted[0]

    if fam == "count baseline":
        features, params, extra = "event_type history only", {"order": first.order, "alpha": first.alpha}, ""
    elif fam == "classical":
        config = first.config()
        features = "+".join(config["groups"])
        params = {k: v for k, v in config.items() if k != "groups"}
        extra = f"iterations per fold {[m.n_iter_ for m in fitted]}; train rows/fold ~{first.n_train_rows_:,}"
    else:
        enc = first.encoder_
        used = {"type+severity": True, "measurements": enc.use_measurements, "gaps": enc.use_gaps,
                "position": enc.use_position}
        features = "event tokens: " + ", ".join(k for k, v in used.items() if v)
        params = first.config()
        n_params = sum(p.numel() for p in first.net_.parameters())
        extra = f"{n_params:,} parameters; best epoch per fold {[m.best_epoch_ for m in fitted]}"
        CURVES.mkdir(parents=True, exist_ok=True)
        (CURVES / f"{lid}.json").write_text(json.dumps([m.history_ for m in fitted], indent=1))

    if seed is not None:
        params = {**params, "seed": seed}
    notes = "; ".join(x for x in [description, f"seed {seed}" if seed is not None else "", extra,
                                  f"{minutes:.1f} min"] if x)
    row = log_experiment(exp_id=lid, family=fam, model=model_name, features=features, params=params, cv=cv,
                         notes=notes)
    if save_oof:
        OOF_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OOF_DIR / f"{lid}.npz", **cv.oof)
    print(f"{lid:10s} {description[:70]:70s} val {row.val_logloss:.4f} ± {row.val_logloss_sd:.4f}  "
          f"({minutes:.1f} min)", flush=True)
    return cv


def main(registry: dict, argv=None) -> None:
    """Shared command line for the experiment scripts."""
    import argparse

    from . import data as D

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="comma-separated ids or id prefixes")
    parser.add_argument("--seeds", default="", help="comma-separated seeds (default: the model's own seed)")
    parser.add_argument("--save-oof", action="store_true", help="also save out-of-fold predictions")
    args = parser.parse_args(argv)
    wanted = [w for w in args.only.split(",") if w]
    ids = [e for e in registry if not wanted or any(e == w or e.startswith(w) for w in wanted)]
    seeds = [int(s) for s in args.seeds.split(",") if s] or [None]
    train = D.add_next_event(D.load_train())
    print(f"running {ids} with seeds {seeds}", flush=True)
    for exp_id in ids:
        for seed in seeds:
            run(exp_id, train, seed, save_oof=args.save_oof)
