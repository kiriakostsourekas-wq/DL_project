"""Classical models on engineered features.

ClassicalModel(kind="hgb")     gradient-boosted trees (sklearn HistGradientBoosting)
ClassicalModel(kind="logreg")  multinomial logistic regression

Both take whole histories in fit/predict_proba and build features with
FeatureBuilder, fitted on the training histories only.

Training rows: every row with an observed next event (optionally only from
event_index >= min_index), randomly subsampled by `row_subsample`. Neighbouring
rows of one history are highly correlated, so a subsample loses little and
makes ablations affordable.

Early stopping (trees) uses an inner split of whole training systems, scored on
their test-like positions, never on rows of the outer validation fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import N_CLASSES
from .features import DEFAULT_GROUPS, FeatureBuilder
from .validation import eval_mask

HGB_DEFAULTS = {
    "learning_rate": 0.1,
    "max_iter": 1000,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 100,
    "l2_regularization": 1.0,
    "n_iter_no_change": 20,
}
LOGREG_DEFAULTS = {"C": 1.0, "max_iter": 500}


class ClassicalModel:
    def __init__(
        self,
        kind: str = "hgb",
        groups=DEFAULT_GROUPS,
        feature_kwargs: dict | None = None,
        params: dict | None = None,
        row_subsample: float = 0.35,
        min_index: int = 0,
        inner_val_frac: float = 0.1,
        seed: int = 2210,
    ):
        if kind not in ("hgb", "logreg"):
            raise ValueError(kind)
        self.kind = kind
        self.groups = list(groups)
        self.feature_kwargs = feature_kwargs or {}
        defaults = HGB_DEFAULTS if kind == "hgb" else LOGREG_DEFAULTS
        self.params = {**defaults, **(params or {})}
        self.row_subsample = row_subsample
        self.min_index = min_index
        self.inner_val_frac = inner_val_frac
        self.seed = seed

    def config(self) -> dict:
        return {"kind": self.kind, "groups": self.groups, "feature_kwargs": self.feature_kwargs,
                "params": self.params, "row_subsample": self.row_subsample, "min_index": self.min_index}

    def fit(self, df: pd.DataFrame) -> "ClassicalModel":
        rng = np.random.default_rng(self.seed)
        self.fb_ = FeatureBuilder(self.groups, **self.feature_kwargs).fit(df)
        X = self.fb_.transform(df)
        y = df["next_event_id"].to_numpy()
        usable = (y >= 0) & (df["event_index"].to_numpy() >= self.min_index)
        sampled = rng.random(len(df)) < self.row_subsample

        if self.kind == "hgb":
            seq = df["sequence_id"].to_numpy()
            ids = np.unique(seq)
            val_ids = rng.choice(ids, size=max(1, int(len(ids) * self.inner_val_frac)), replace=False)
            in_val = np.isin(seq, val_ids)
            fit_rows = usable & sampled & ~in_val
            val_rows = in_val & eval_mask(df)
            self.model_ = HistGradientBoostingClassifier(
                loss="log_loss",
                categorical_features=np.asarray(self.fb_.categorical_),
                early_stopping=True,
                random_state=self.seed,
                **self.params,
            )
            self.model_.fit(X[fit_rows], y[fit_rows], X_val=X[val_rows], y_val=y[val_rows])
            self.n_iter_ = int(self.model_.n_iter_)
        else:
            fit_rows = usable & sampled
            cats = [c for c, is_cat in zip(self.fb_.feature_names_, self.fb_.categorical_) if is_cat]
            nums = [c for c in self.fb_.feature_names_ if c not in cats]
            pre = ColumnTransformer([
                ("cat", Pipeline([("fill", SimpleImputer(strategy="constant", fill_value=-1)),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cats),
                ("num", StandardScaler(), nums),
            ])
            self.model_ = Pipeline([("pre", pre), ("clf", LogisticRegression(**self.params))])
            self.model_.fit(X[fit_rows], y[fit_rows])
            self.n_iter_ = int(np.max(self.model_.named_steps["clf"].n_iter_))
        self.n_train_rows_ = int(fit_rows.sum())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self.fb_.transform(df)
        p = self.model_.predict_proba(X)
        classes = self.model_.classes_
        out = np.full((len(df), N_CLASSES), 1e-9)
        out[:, classes] = p
        return out / out.sum(axis=1, keepdims=True)
