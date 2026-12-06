"""Training and prediction for the sequence models.

Training objective: next-event cross-entropy at every labelled position of every
training history (one forward pass yields all of them). Model selection: after
each epoch, log loss on the test-like positions of an inner hold-out of whole
training systems; the best epoch is kept (early stopping). The outer
validation fold is never seen during training.
"""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..data import N_CLASSES
from .encoding import IGNORE, EncodedSequences, SequenceEncoder
from .networks import (CausalTransformer, GRUNet, HierLateFusionGRU, LateFusionGRU, LateFusionTCN,
                       LateFusionTransformer)

ARCHS = {"gru": GRUNet, "transformer": CausalTransformer, "gru_late": LateFusionGRU, "tcn_late": LateFusionTCN,
         "tf_late": LateFusionTransformer, "hier_late": HierLateFusionGRU}


def default_device() -> torch.device:
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


class SequenceModel:
    def __init__(
        self,
        arch: str = "gru",
        net_kwargs: dict | None = None,
        encoder_kwargs: dict | None = None,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        batch_size: int = 64,
        max_epochs: int = 30,
        patience: int = 4,
        warmup_epochs: float = 1.0,
        inner_val_frac: float = 0.1,
        min_index: int = 0,
        seed: int = 2210,
        device: str | None = None,
        verbose: bool = False,
    ):
        if arch not in ARCHS:
            raise ValueError(arch)
        self.arch = arch
        self.net_kwargs = net_kwargs or {}
        self.encoder_kwargs = encoder_kwargs or {}
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.warmup_epochs = warmup_epochs
        self.inner_val_frac = inner_val_frac
        self.min_index = min_index
        self.seed = seed
        self.device = torch.device(device) if device else default_device()
        self.verbose = verbose

    def config(self) -> dict:
        return {"arch": self.arch, "net_kwargs": self.net_kwargs, "encoder_kwargs": self.encoder_kwargs,
                "lr": self.lr, "weight_decay": self.weight_decay, "batch_size": self.batch_size,
                "max_epochs": self.max_epochs, "patience": self.patience, "min_index": self.min_index}

    # ----------------------------------------------------------------- fit
    def fit(self, df: pd.DataFrame) -> "SequenceModel":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        seq = df["sequence_id"].to_numpy()
        ids = np.unique(seq)
        val_ids = rng.choice(ids, size=max(1, int(len(ids) * self.inner_val_frac)), replace=False)
        in_val = np.isin(seq, val_ids)
        fit_df, val_df = df[~in_val], df[in_val]

        self.encoder_ = SequenceEncoder(**self.encoder_kwargs).fit(fit_df)
        train = self.encoder_.transform(fit_df)
        val = self.encoder_.transform(val_df)
        if self.min_index > 0:  # drop warm-up targets from the loss (inputs still seen)
            early = np.arange(train.target.shape[1])[None, :] < self.min_index
            train.target = np.where(early, IGNORE, train.target)

        extra = {"n_late": self.encoder_.n_late} if self.arch in ("gru_late", "tcn_late", "tf_late", "hier_late") else {}
        self.aux_ = int(self.net_kwargs.get("aux", 0))
        self.aux_weight_ = 0.3
        self.net_ = ARCHS[self.arch](n_cont=self.encoder_.n_cont, **extra, **self.net_kwargs).to(self.device)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps_per_epoch = math.ceil(len(train) / self.batch_size)
        total = steps_per_epoch * self.max_epochs
        warm = max(1, int(steps_per_epoch * self.warmup_epochs))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

        best, best_state, bad = math.inf, None, 0
        self.history_ = []
        for epoch in range(self.max_epochs):
            t0 = time.time()
            self.net_.train()
            order = rng.permutation(len(train))
            train_loss = 0.0
            for b in range(steps_per_epoch):
                batch = train.subset(order[b * self.batch_size:(b + 1) * self.batch_size])
                logits, target = self._forward(batch)
                loss = F.cross_entropy(logits[..., :N_CLASSES].reshape(-1, N_CLASSES), target.reshape(-1), ignore_index=IGNORE)
                for k in range(1, self.aux_ + 1):
                    # auxiliary head k predicts the event k steps further ahead (training signal only; never used to predict)
                    shifted = torch.full_like(target, IGNORE)
                    shifted[:, :-k] = target[:, k:]
                    loss = loss + self.aux_weight_ * F.cross_entropy(
                        logits[..., k * N_CLASSES:(k + 1) * N_CLASSES].reshape(-1, N_CLASSES), shifted.reshape(-1),
                        ignore_index=IGNORE)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
                sched.step()
                train_loss += loss.item()
            val_loss = self._score(val)
            self.history_.append({"epoch": epoch + 1, "train_loss": train_loss / steps_per_epoch,
                                  "inner_val_logloss": val_loss, "seconds": time.time() - t0})
            if self.verbose:
                print(f"  epoch {epoch + 1:2d}  train {train_loss / steps_per_epoch:.4f}  "
                      f"inner-val {val_loss:.4f}  {time.time() - t0:.0f}s", flush=True)
            if val_loss < best - 1e-4:
                best, best_state, bad = val_loss, copy.deepcopy(self.net_.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.best_epoch_ = int(np.argmin([h["inner_val_logloss"] for h in self.history_]) + 1)
        self.inner_val_logloss_ = best
        return self

    # ------------------------------------------------------------- predict
    def _forward(self, batch: EncodedSequences):
        L = int(batch.lengths.max())
        to = lambda a, dtype: torch.as_tensor(a[:, :L], dtype=dtype, device=self.device)
        logits = self.net_(to(batch.event, torch.long), to(batch.severity, torch.long), to(batch.cont, torch.float32))
        return logits, to(batch.target, torch.long)

    @torch.no_grad()
    def _proba(self, enc: EncodedSequences) -> np.ndarray:
        """Probabilities on the padded grid, (S, L, 14)."""
        self.net_.eval()
        out = np.zeros(enc.target.shape + (N_CLASSES,), dtype=np.float64)
        order = np.argsort(enc.lengths)  # similar lengths together: less padding
        for b in range(0, len(enc), self.batch_size * 2):
            idx = order[b:b + self.batch_size * 2]
            logits, _ = self._forward(enc.subset(idx))
            p = torch.softmax(logits[..., :N_CLASSES].float(), dim=-1).cpu().numpy()
            out[idx, : p.shape[1]] = p
        return out

    def _score(self, enc: EncodedSequences) -> float:
        p = self._proba(enc)[enc.test_like]
        y = enc.target[enc.test_like]
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.0))))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        enc = self.encoder_.transform(df)
        grid = self._proba(enc)
        out = np.zeros((len(df), N_CLASSES))
        valid = enc.rows >= 0
        out[enc.rows[valid]] = grid[valid]
        return out
