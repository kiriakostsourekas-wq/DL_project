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
    def __init__(self, d_model: int, dropout: float, n_out: int = N_CLASSES, d_hidden: int | None = None):
        super().__init__()
        d_hidden = d_hidden or d_model
        self.net = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(d_hidden, n_out))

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
                 d_late: int = 64, cell: str = "gru", aux: int = 0, d_head: int | None = None):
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
        self.head = Head(d_model, dropout, N_CLASSES * (1 + aux), d_head)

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
                 dropout: float = 0.2, d_late: int = 64, d_head: int | None = None):
        super().__init__()
        self.n_late = n_late
        self.embed = TokenEmbedding(n_cont - n_late, d_model, dropout=dropout)
        self.blocks = nn.ModuleList([_CausalBlock(d_model, kernel, d, dropout) for d in dilations])
        self.late = nn.Sequential(nn.Linear(n_late, d_late), nn.GELU(), nn.Dropout(dropout))
        self.fuse = nn.Linear(d_model + d_late, d_model)
        self.head = Head(d_model, dropout, d_hidden=d_head)

    def forward(self, event, severity, cont):
        tok, late = cont[..., : cont.shape[-1] - self.n_late], cont[..., cont.shape[-1] - self.n_late:]
        h = self.embed(event, severity, tok)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.fuse(torch.cat([h, self.late(late)], dim=-1)))


class LateFusionTransformer(nn.Module):
    """RF: the R09 causal Transformer trunk (token channels only, causal mask, optional last-`context` window)
    with the F01/F03 late-fusion head: engineered history features go through a small MLP and are
    concatenated with the trunk output right before the classification head."""

    def __init__(self, n_cont: int, n_late: int, d_model: int = 128, n_layers: int = 4, n_heads: int = 4,
                 d_ff: int = 256, dropout: float = 0.1, max_len: int = 256, context: int | None = 20,
                 d_late: int = 64, d_head: int | None = None, late_dropout: float = 0.2):
        super().__init__()
        self.n_late = n_late
        self.embed = TokenEmbedding(n_cont - n_late, d_model, dropout=dropout)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.context = context
        self.late = nn.Sequential(nn.Linear(n_late, d_late), nn.GELU(), nn.Dropout(late_dropout))
        self.fuse = nn.Linear(d_model + d_late, d_model)
        self.head = Head(d_model, late_dropout, d_hidden=d_head)

    attention_mask = CausalTransformer.attention_mask

    def forward(self, event, severity, cont):
        tok, late = cont[..., : cont.shape[-1] - self.n_late], cont[..., cont.shape[-1] - self.n_late:]
        L = event.shape[1]
        positions = torch.arange(L, device=event.device).clamp(max=self.pos.num_embeddings - 1)
        h = self.embed(event, severity, tok) + self.pos(positions)[None]
        h = self.encoder(h, mask=self.attention_mask(L, event.device))
        return self.head(self.fuse(torch.cat([h, self.late(late)], dim=-1)))


class HierLateFusionGRU(nn.Module):
    """HF: two-level causal GRU + late-fusion head.

    Local level: the sequence is cut into blocks of `block` (=30) events; a 2-layer GRU runs inside each block,
    so a position sees the (up to) 30 most recent events of its block. A second partition shifted by block/2
    guarantees every position also has a local view of at least block/2 recent events.
    Coarse level: the token embeddings of each *completed* block are mean-pooled; a small GRU runs over the block
    summaries; its state after the previous block (a pooled summary of all earlier events) initialises the local GRU
    of the current block and is also given to the head. Everything is causal: position t only receives information
    from events <= t (blocks that contain t are never summarised for t), no batch statistics.
    """

    def __init__(self, n_cont: int, n_late: int, d_model: int = 128, n_layers: int = 2, dropout: float = 0.2,
                 d_late: int = 64, block: int = 30, d_head: int | None = None):
        super().__init__()
        self.n_late, self.block, self.n_layers, self.d = n_late, block, n_layers, d_model
        self.embed = TokenEmbedding(n_cont - n_late, d_model, dropout=dropout)
        drop = dropout if n_layers > 1 else 0.0
        self.local_a = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True, dropout=drop)
        self.local_b = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True, dropout=drop)
        self.coarse = nn.GRU(d_model, d_model, batch_first=True)
        self.init = nn.Linear(d_model, n_layers * d_model)
        self.late = nn.Sequential(nn.Linear(n_late, d_late), nn.GELU(), nn.Dropout(dropout))
        self.fuse = nn.Linear(3 * d_model + d_late, d_model)
        self.head = Head(d_model, dropout, d_hidden=d_head)

    def _local(self, x, rnn, h0=None):
        """x: (B, nb*block, d) -> run `rnn` independently inside each block."""
        B, T, d = x.shape
        nb = T // self.block
        out, _ = rnn(x.reshape(B * nb, self.block, d), h0)
        return out.reshape(B, T, d)

    def forward(self, event, severity, cont):
        tok, late = cont[..., : cont.shape[-1] - self.n_late], cont[..., cont.shape[-1] - self.n_late:]
        x = self.embed(event, severity, tok)                       # (B, L, d)
        B, L, d = x.shape
        blk, off = self.block, self.block // 2
        nb = -(-L // blk)
        xa = nn.functional.pad(x, (0, 0, 0, nb * blk - L))         # right-pad to whole blocks
        # coarse level: pooled summary per block -> GRU over blocks -> state of the previous (completed) block
        summ = xa.reshape(B, nb, blk, d).mean(dim=2)
        c, _ = self.coarse(summ)                                   # (B, nb, d), c[b] covers blocks <= b
        prev = torch.cat([torch.zeros_like(c[:, :1]), c[:, :-1]], dim=1)   # blocks < b only
        h0 = torch.tanh(self.init(prev)).reshape(B * nb, self.n_layers, d).transpose(0, 1).contiguous()
        ha = self._local(xa, self.local_a, h0)[:, :L]
        # shifted partition (no coarse initialisation): left-pad by block/2, right-pad to whole blocks
        nbs = -(-(L + off) // blk)
        xb = nn.functional.pad(x, (0, 0, off, nbs * blk - L - off))
        hb = self._local(xb, self.local_b)[:, off:off + L]
        pc = prev.repeat_interleave(blk, dim=1)[:, :L]
        return self.head(self.fuse(torch.cat([ha, hb, pc, self.late(late)], dim=-1)))
