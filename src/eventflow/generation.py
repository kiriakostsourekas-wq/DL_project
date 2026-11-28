"""Autoregressive event + time-gap generator (the generation study).

The main predictors read sensor measurements, which do not exist for generated
future events. So, as the brief allows, the generator is a reduced GRU over
(event type, time gap, position) only. It factorises one step as

    P(next event, next gap | history) = P(event | history) * P(gap | history, event)

The gap is predicted over quantile bins of log-gap fitted on training gaps;
a sampled bin is turned into a gap by drawing one of the training gaps that
fell in that bin. Rollouts: run the GRU over a real prefix, then repeatedly sample an
event, sample its gap, feed both back in, for `horizon` steps.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from .data import N_CLASSES
from .seqmodels.trainer import default_device
from .validation import eval_mask

IGNORE = -100
GAP_MIN, GAP_MAX = 0.05, 7.5  # observed clipping of inter-event gaps


class MarkovGenerator:
    """Reference generators: order 0 samples events from their overall frequency
    (right marginals, no order); order 1 samples from the previous-event
    transition table. Gaps are drawn from the empirical gaps that preceded the
    sampled event type in training."""

    def __init__(self, order: int = 1):
        if order not in (0, 1):
            raise ValueError("order must be 0 or 1")
        self.order = order

    def fit(self, df: pd.DataFrame) -> "MarkovGenerator":
        steady = df[df["event_index"] >= 60]
        ev = steady["event_id"].to_numpy()
        nxt = steady["next_event_id"].to_numpy()
        ok = nxt >= 0
        self.prior_ = np.bincount(ev, minlength=N_CLASSES) / len(ev)
        T = np.ones((N_CLASSES, N_CLASSES))  # add-one smoothing
        np.add.at(T, (ev[ok], nxt[ok]), 1)
        self.trans_ = T / T.sum(axis=1, keepdims=True)
        ts = df["timestamp"].to_numpy()
        first = np.r_[True, df["sequence_id"].to_numpy()[1:] != df["sequence_id"].to_numpy()[:-1]]
        gaps = np.where(first, ts, ts - np.r_[ts[0], ts[:-1]])[df["event_index"].to_numpy() >= 60]
        self.gaps_by_event_ = [gaps[ev == k] for k in range(N_CLASSES)]
        return self

    def rollout(self, prefixes: pd.DataFrame, n_samples: int = 20, horizon: int = 30, seed: int = 0) -> dict:
        rng = np.random.default_rng(seed)
        last = prefixes.groupby("sequence_id", sort=False)["event_id"].last()
        P = len(last)
        events = np.zeros((P, n_samples, horizon), dtype=np.int64)
        gaps = np.zeros((P, n_samples, horizon))
        cur = np.repeat(last.to_numpy(), n_samples)
        cdf_prior = np.cumsum(self.prior_)
        cdf_trans = np.cumsum(self.trans_, axis=1)
        for step in range(horizon):
            u = rng.random(len(cur))
            cdf = cdf_prior[None, :] if self.order == 0 else cdf_trans[cur]
            cur = np.minimum((u[:, None] > cdf).sum(axis=1), N_CLASSES - 1)
            events[:, :, step] = cur.reshape(P, n_samples)
            gaps[:, :, step] = np.array([rng.choice(self.gaps_by_event_[e]) for e in cur]).reshape(P, n_samples)
        return {"events": events, "gaps": gaps, "prefix_ids": last.index.to_numpy()}


class GapBinner:
    def __init__(self, n_bins: int = 20):
        self.n_bins = n_bins

    def fit(self, gaps: np.ndarray) -> "GapBinner":
        lg = np.log(np.clip(gaps, GAP_MIN, GAP_MAX))
        inner = np.quantile(lg, np.linspace(0, 1, self.n_bins + 1)[1:-1])
        self.edges_ = np.r_[np.log(GAP_MIN), inner, np.log(GAP_MAX)]
        # Training gaps sorted by bin: sampling draws a real gap from the chosen bin,
        # which keeps the shape inside wide outer bins (uniform draws flatten the tails).
        bins = self.to_bin(np.exp(lg))
        order = np.argsort(bins, kind="stable")
        self.pool_ = lg[order]
        self.offsets_ = np.r_[0, np.cumsum(np.bincount(bins, minlength=self.n_bins))]
        return self

    def to_bin(self, gaps: np.ndarray) -> np.ndarray:
        lg = np.log(np.clip(gaps, GAP_MIN, GAP_MAX))
        return np.clip(np.searchsorted(self.edges_, lg, side="right") - 1, 0, self.n_bins - 1)

    def sample(self, bins: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        lo, hi = self.offsets_[bins], self.offsets_[bins + 1]
        pick = lo + np.floor(rng.random(bins.shape) * (hi - lo)).astype(np.int64)
        return np.exp(self.pool_[pick])


class GeneratorNet(nn.Module):
    def __init__(self, n_gap_bins: int, d_model: int = 128, n_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.event_in = nn.Embedding(N_CLASSES, 32)
        self.gap_in = nn.Embedding(n_gap_bins, 16)
        self.proj = nn.Sequential(nn.Linear(32 + 16 + 1, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.rnn = nn.GRU(d_model, d_model, n_layers, batch_first=True, dropout=dropout)
        self.event_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(d_model, N_CLASSES))
        self.event_cond = nn.Embedding(N_CLASSES, 32)
        self.gap_head = nn.Sequential(nn.Linear(d_model + 32, d_model), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(d_model, n_gap_bins))

    def step(self, event, gap_bin, position, h=None):
        x = torch.cat([self.event_in(event), self.gap_in(gap_bin), position.unsqueeze(-1)], dim=-1)
        out, h = self.rnn(self.proj(x), h)
        return out, h

    def gap_logits(self, out, next_event):
        return self.gap_head(torch.cat([out, self.event_cond(next_event)], dim=-1))


def _encode(df: pd.DataFrame, binner: GapBinner):
    """Padded arrays: inputs (event, gap bin, position) and targets (next event, next gap bin)."""
    seq = df["sequence_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
    lengths = np.diff(np.r_[starts, len(df)])
    S, L = len(starts), int(lengths.max())
    s_idx = np.repeat(np.arange(S), lengths)
    t_idx = np.arange(len(df)) - np.repeat(starts, lengths)
    ts = df["timestamp"].to_numpy()
    first = t_idx == 0
    gap_prev = np.where(first, ts, ts - np.r_[ts[0], ts[:-1]])  # each system's clock starts at 0
    ev = df["event_id"].to_numpy().astype(np.int64)
    nxt = df["next_event_id"].to_numpy().astype(np.int64) if "next_event_id" in df else np.full(len(df), -1)
    gap_next = np.r_[gap_prev[1:], np.nan]
    has_next = nxt >= 0

    def grid(v, fill, dtype):
        out = np.full((S, L), fill, dtype=dtype)
        out[s_idx, t_idx] = v
        return out

    return {
        "event": grid(ev, 0, np.int64),
        "gap_bin": grid(binner.to_bin(gap_prev), 0, np.int64),
        "position": grid(t_idx / 250.0, 0.0, np.float32),
        "next_event": grid(np.where(has_next, nxt, IGNORE), IGNORE, np.int64),
        "next_gap_bin": grid(np.where(has_next, binner.to_bin(np.nan_to_num(gap_next, nan=1.0)), IGNORE), IGNORE, np.int64),
        "test_like": grid(eval_mask(df) if "next_event_id" in df else np.zeros(len(df), bool), False, bool),
        "lengths": lengths,
        "starts": starts,
    }


class EventGapGenerator:
    def __init__(self, d_model: int = 128, n_layers: int = 2, dropout: float = 0.2, n_gap_bins: int = 20,
                 lr: float = 1e-3, batch_size: int = 64, max_epochs: int = 30, patience: int = 4,
                 seed: int = 2210, device: str | None = None, verbose: bool = False):
        self.d_model, self.n_layers, self.dropout = d_model, n_layers, dropout
        self.n_gap_bins = n_gap_bins
        self.lr, self.batch_size, self.max_epochs, self.patience = lr, batch_size, max_epochs, patience
        self.seed = seed
        self.device = torch.device(device) if device else default_device()
        self.verbose = verbose

    def _t(self, a, dtype):
        return torch.as_tensor(a, dtype=dtype, device=self.device)

    def _losses(self, enc, idx):
        L = int(enc["lengths"][idx].max())
        g = lambda k, dt: self._t(enc[k][idx, :L], dt)
        out, _ = self.net_.step(g("event", torch.long), g("gap_bin", torch.long), g("position", torch.float32))
        nxt = g("next_event", torch.long)
        ev_logits = self.net_.event_head(out)
        gap_logits = self.net_.gap_logits(out, nxt.clamp(min=0))  # teacher forcing on the true next event
        ev_loss = F.cross_entropy(ev_logits.reshape(-1, N_CLASSES), nxt.reshape(-1), ignore_index=IGNORE)
        gap_loss = F.cross_entropy(gap_logits.reshape(-1, self.n_gap_bins), g("next_gap_bin", torch.long).reshape(-1),
                                   ignore_index=IGNORE)
        return ev_loss, gap_loss, ev_logits

    def fit(self, df: pd.DataFrame) -> "EventGapGenerator":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        ids = np.unique(df["sequence_id"])
        val_ids = rng.choice(ids, size=max(1, len(ids) // 10), replace=False)
        in_val = df["sequence_id"].isin(val_ids).to_numpy()
        ts = df["timestamp"].to_numpy()
        first = np.r_[True, df["sequence_id"].to_numpy()[1:] != df["sequence_id"].to_numpy()[:-1]]
        gaps = np.where(first, ts, ts - np.r_[ts[0], ts[:-1]])
        self.binner_ = GapBinner(self.n_gap_bins).fit(gaps[~in_val])
        train, val = _encode(df[~in_val], self.binner_), _encode(df[in_val], self.binner_)

        self.net_ = GeneratorNet(self.n_gap_bins, self.d_model, self.n_layers, self.dropout).to(self.device)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=0.01)
        S = len(train["lengths"])
        steps = math.ceil(S / self.batch_size)
        total = steps * self.max_epochs
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / steps) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
        best, best_state, bad, self.history_ = math.inf, None, 0, []
        for epoch in range(self.max_epochs):
            self.net_.train()
            order = rng.permutation(S)
            for b in range(steps):
                ev_loss, gap_loss, _ = self._losses(train, order[b * self.batch_size:(b + 1) * self.batch_size])
                opt.zero_grad(set_to_none=True)
                (ev_loss + gap_loss).backward()
                torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
                sched.step()
            ev_val, gap_val = self._evaluate(val)
            self.history_.append({"epoch": epoch + 1, "val_event_logloss": ev_val, "val_gap_logloss": gap_val})
            if self.verbose:
                print(f"  epoch {epoch + 1:2d}  val event {ev_val:.4f}  val gap {gap_val:.4f}", flush=True)
            score = ev_val + gap_val
            if score < best - 1e-4:
                best, best_state, bad = score, copy.deepcopy(self.net_.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _evaluate(self, enc) -> tuple[float, float]:
        """Event log loss on test-like positions; gap-bin log loss on all labelled positions."""
        self.net_.eval()
        ev_ll, n_ev, gap_ll, n_gap = 0.0, 0, 0.0, 0
        for b in range(0, len(enc["lengths"]), 256):
            idx = np.arange(b, min(b + 256, len(enc["lengths"])))
            L = int(enc["lengths"][idx].max())
            _, gap_loss, ev_logits = self._losses(enc, idx)
            nxt = enc["next_event"][idx, :L]
            mask = enc["test_like"][idx, :L]
            logp = torch.log_softmax(ev_logits, -1).cpu().numpy()
            ev_ll -= logp[mask, nxt[mask]].sum()
            n_ev += mask.sum()
            n_lab = (nxt != IGNORE).sum()
            gap_ll += gap_loss.item() * n_lab
            n_gap += n_lab
        return ev_ll / max(n_ev, 1), gap_ll / max(n_gap, 1)

    def score(self, df: pd.DataFrame) -> dict:
        return dict(zip(["event_logloss", "gap_bin_logloss"], self._evaluate(_encode(df, self.binner_))))

    @torch.no_grad()
    def rollout(self, prefixes: pd.DataFrame, n_samples: int = 20, horizon: int = 30,
                temperature: float = 1.0, seed: int = 0) -> dict:
        """Sample continuations of every history in `prefixes` (each used up to its last row).

        Returns arrays of shape (n_prefixes, n_samples, horizon): sampled events and gaps.
        """
        self.net_.eval()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        enc = _encode(prefixes, self.binner_)
        P = len(enc["lengths"])
        events = np.zeros((P, n_samples, horizon), dtype=np.int64)
        gaps = np.zeros((P, n_samples, horizon))
        for b in range(0, P, 64):
            idx = np.arange(b, min(b + 64, P))
            lengths = enc["lengths"][idx]
            # State after each prefix's own last event (a GRU's output there is its top-layer state).
            h = self._state_at_end(enc, idx).repeat_interleave(n_samples, dim=1)
            last = h[-1]
            pos = np.repeat(lengths, n_samples).astype(np.float64)
            for step in range(horizon):
                ev_p = torch.softmax(self.net_.event_head(last) / temperature, -1)
                ev = torch.multinomial(ev_p, 1).squeeze(-1)
                gap_p = torch.softmax(self.net_.gap_logits(last, ev) / temperature, -1)
                gb = torch.multinomial(gap_p, 1).squeeze(-1)
                ev_np, gb_np = ev.cpu().numpy(), gb.cpu().numpy()
                events[idx, :, step] = ev_np.reshape(len(idx), n_samples)
                gaps[idx, :, step] = self.binner_.sample(gb_np, rng).reshape(len(idx), n_samples)
                out, h = self.net_.step(ev[:, None], gb[:, None], self._t(pos[:, None] / 250.0, torch.float32), h)
                last = out[:, 0]
                pos += 1
        return {"events": events, "gaps": gaps, "prefix_ids": prefixes["sequence_id"].iloc[enc["starts"]].to_numpy()}

    def _state_at_end(self, enc, idx):
        """GRU hidden state after each prefix's last real event."""
        lengths = enc["lengths"][idx]
        h_all = torch.zeros(self.n_layers, len(idx), self.d_model, device=self.device)
        for length in np.unique(lengths):
            sel = np.flatnonzero(lengths == length)
            rows = idx[sel]
            g = lambda k, dt: self._t(enc[k][rows, :length], dt)
            _, h = self.net_.step(g("event", torch.long), g("gap_bin", torch.long), g("position", torch.float32))
            h_all[:, sel] = h
        return h_all
