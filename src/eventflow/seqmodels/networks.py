"""Two causal sequence architectures with the same token embedding and head.

GRUNet            recurrent: a fixed-size state carried forward event by event.
CausalTransformer self-attention over all earlier events (causal mask), so any
                  past event can be looked up directly, not only through a state.

Both output next-event logits at every position; position t only sees events
0..t (GRU by construction, Transformer by the causal mask). No batch-level
normalisation is used, so a history's predictions never depend on the other
histories in the batch.
"""

from __future__ import annotations

import torch
from torch import nn

from ..data import N_CLASSES


class TokenEmbedding(nn.Module):
    def __init__(self, n_cont: int, d_model: int, d_event: int = 32, d_cont: int = 64, dropout: float = 0.1):
        super().__init__()
        self.event = nn.Embedding(N_CLASSES, d_event)
        self.severity = nn.Embedding(4, 4)
        self.cont = nn.Sequential(nn.Linear(n_cont, d_cont), nn.GELU())
        self.proj = nn.Sequential(nn.Linear(d_event + 4 + d_cont, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))

    def forward(self, event, severity, cont):
        return self.proj(torch.cat([self.event(event), self.severity(severity), self.cont(cont)], dim=-1))


class Head(nn.Module):
    def __init__(self, d_model: int, dropout: float, n_out: int = N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(d_model, n_out))

    def forward(self, h):
        return self.net(h)


class GRUNet(nn.Module):
    def __init__(self, n_cont: int, d_model: int = 128, n_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.embed = TokenEmbedding(n_cont, d_model, dropout=dropout)
        self.rnn = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.head = Head(d_model, dropout)

    def forward(self, event, severity, cont):
        h, _ = self.rnn(self.embed(event, severity, cont))
        return self.head(h)


class CausalTransformer(nn.Module):
    def __init__(self, n_cont: int, d_model: int = 128, n_layers: int = 4, n_heads: int = 4,
                 d_ff: int = 256, dropout: float = 0.1, max_len: int = 256, context: int | None = None):
        super().__init__()
        self.embed = TokenEmbedding(n_cont, d_model, dropout=dropout)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = Head(d_model, dropout)
        self.context = context  # attend to at most this many most recent events (None = all)

    def attention_mask(self, length: int, device) -> torch.Tensor:
        i = torch.arange(length, device=device)
        allowed = i[None, :] <= i[:, None]                       # no looking ahead
        if self.context is not None:
            allowed &= i[None, :] > i[:, None] - self.context     # limited look-back
        return torch.zeros(length, length, device=device).masked_fill(~allowed, float("-inf"))

    def forward(self, event, severity, cont):
        L = event.shape[1]
        positions = torch.arange(L, device=event.device).clamp(max=self.pos.num_embeddings - 1)
        h = self.embed(event, severity, cont) + self.pos(positions)[None]
        h = self.encoder(h, mask=self.attention_mask(L, event.device))
        return self.head(h)


class LateFusionGRU(nn.Module):
    """F01: the G08 GRU, with engineered history features joined only at the head.

    `cont` carries the token channels first and `n_late` engineered features last
    (counts / recency / timing / decay at the current row, all causal). The GRU
    reads only the token channels; the late features go through a small MLP and
    are concatenated with the GRU state right before the classification head.
    So the recurrence learns its own summary and the head can correct it with
    exact counts the GRU would otherwise have to approximate.
    """

    def __init__(self, n_cont: int, n_late: int, d_model: int = 128, n_layers: int = 2, dropout: float = 0.2,
                 d_late: int = 64, cell: str = "gru", aux: int = 0):
        super().__init__()
        self.n_late = n_late
        self.aux = aux
        n_tok = n_cont - n_late
        self.embed = TokenEmbedding(n_tok, d_model, dropout=dropout)
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.rnn = rnn(d_model, d_model, num_layers=n_layers, batch_first=True,
                       dropout=dropout if n_layers > 1 else 0.0)
        self.late = nn.Sequential(nn.Linear(n_late, d_late), nn.GELU(), nn.Dropout(dropout))
        self.fuse = nn.Linear(d_model + d_late, d_model)
        self.head = Head(d_model, dropout, N_CLASSES * (1 + aux))

    def forward(self, event, severity, cont):
        tok, late = cont[..., : cont.shape[-1] - self.n_late], cont[..., cont.shape[-1] - self.n_late:]
        h, _ = self.rnn(self.embed(event, severity, tok))
        return self.head(self.fuse(torch.cat([h, self.late(late)], dim=-1)))


class _CausalBlock(nn.Module):
    """Residual block: causal dilated conv (left padding only) -> GELU -> 1x1 conv, with LayerNorm over channels.
    Output at t depends on inputs t, t-d, t-2d, ... only; no batch statistics."""

    def __init__(self, d: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, kernel, dilation=dilation)
        self.mix = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                        # x: (B, L, d)
        h = self.norm(x).transpose(1, 2)
        h = nn.functional.pad(h, (self.pad, 0))
        h = self.mix(nn.functional.gelu(self.conv(h)))
        return x + self.drop(h.transpose(1, 2))


class LateFusionTCN(nn.Module):
    """N03-lite: causal dilated TCN over event tokens (receptive field 1 + 2*(1+2+4+8+16+32) = 127 events with
    kernel 3), engineered history features joined at the head as in LateFusionGRU. A feed-forward sequence model:
    a different inductive bias from the GRU (fixed look-back window, no recurrence), for ensemble diversity."""

    def __init__(self, n_cont: int, n_late: int, d_model: int = 96, dilations=(1, 2, 4, 8, 16, 32), kernel: int = 3,
                 dropout: float = 0.2, d_late: int = 64):
        super().__init__()
        self.n_late = n_late
        self.embed = TokenEmbedding(n_cont - n_late, d_model, dropout=dropout)
        self.blocks = nn.ModuleList([_CausalBlock(d_model, kernel, d, dropout) for d in dilations])
        self.late = nn.Sequential(nn.Linear(n_late, d_late), nn.GELU(), nn.Dropout(dropout))
        self.fuse = nn.Linear(d_model + d_late, d_model)
        self.head = Head(d_model, dropout)

    def forward(self, event, severity, cont):
        tok, late = cont[..., : cont.shape[-1] - self.n_late], cont[..., cont.shape[-1] - self.n_late:]
        h = self.embed(event, severity, tok)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.fuse(torch.cat([h, self.late(late)], dim=-1)))
