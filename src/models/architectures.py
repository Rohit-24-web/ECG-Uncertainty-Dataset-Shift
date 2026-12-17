"""Model zoo. All models take input [B, L] and return logits [B, C].

MC-Dropout note: dropout is placed after EVERY conv block and before the
classifier in ECGNet, not merely once before the head. A single dropout layer on
a pooled 128-d vector gives a degenerate posterior and poorly calibrated
uncertainty; `mc=True` activates all of them at inference while BatchNorm stays
in eval mode (running statistics), which is the correct Gal & Ghahramani setup.
"""
from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class MCDropout(nn.Module):
    """Dropout that stays active when `mc` is requested, independent of module mode."""

    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor, mc: bool = False) -> torch.Tensor:
        return F.dropout(x, p=self.p, training=(self.training or mc))


class MultiHeadTemporalAttention(nn.Module):
    """Multi-head self-attention over the temporal axis of a [B, C, T] feature map."""

    def __init__(self, channels: int, n_heads: int = 4, dim_reduction: int = 4):
        super().__init__()
        d = max(n_heads, channels // dim_reduction)
        d = (d // n_heads) * n_heads
        self.n_heads, self.d_head = n_heads, d // n_heads
        self.q = nn.Conv1d(channels, d, 1)
        self.k = nn.Conv1d(channels, d, 1)
        self.v = nn.Conv1d(channels, d, 1)
        self.proj = nn.Conv1d(d, channels, 1)
        self.norm = nn.LayerNorm(channels)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        H, Dh = self.n_heads, self.d_head
        q = self.q(x).view(B, H, Dh, T).transpose(-2, -1)   # [B,H,T,Dh]
        k = self.k(x).view(B, H, Dh, T)                     # [B,H,Dh,T]
        v = self.v(x).view(B, H, Dh, T).transpose(-2, -1)   # [B,H,T,Dh]
        attn = torch.softmax(q @ k / (Dh ** 0.5), dim=-1)   # [B,H,T,T]
        out = (attn @ v).transpose(-2, -1).reshape(B, H * Dh, T)
        out = self.proj(out)
        y = x + self.gamma * out
        return self.norm(y.transpose(1, 2)).transpose(1, 2)


def _conv_block(cin: int, cout: int, k: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, padding=k // 2, bias=False),
        nn.BatchNorm1d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(2),
    )


# --------------------------------------------------------------------------- #
# Proposed model
# --------------------------------------------------------------------------- #
class ECGNet(nn.Module):
    """1D-CNN + temporal self-attention + MC-Dropout.

    `use_attention` / `dropout` are exposed so the ablation study reuses this exact
    class rather than a separate near-copy (guarantees a fair comparison).
    """

    def __init__(self, num_classes: int = 5, dropout: float = 0.3,
                 channels: Sequence[int] = (32, 64, 128),
                 kernel_sizes: Sequence[int] = (7, 5, 3),
                 attn_heads: int = 4, attn_dim_reduction: int = 4,
                 use_attention: bool = True):
        super().__init__()
        if len(channels) != len(kernel_sizes):
            raise ValueError("channels and kernel_sizes must have equal length")
        self.use_attention = use_attention

        blocks: List[nn.Module] = []
        cin = 1
        for cout, k in zip(channels, kernel_sizes):
            blocks.append(_conv_block(cin, cout, k))
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.drops = nn.ModuleList([MCDropout(dropout) for _ in blocks])

        self.attn = (MultiHeadTemporalAttention(channels[-2], attn_heads, attn_dim_reduction)
                     if use_attention else None)
        self.attn_after = len(channels) - 2  # attention on the mid-level feature map

        self.head_drop = MCDropout(dropout)
        self.fc = nn.Linear(channels[-1], num_classes)

    def forward(self, x: torch.Tensor, mc: bool = False) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)                     # [B, 1, L]
        for i, (blk, drop) in enumerate(zip(self.blocks, self.drops)):
            x = blk(x)
            x = drop(x, mc=mc)
            if self.attn is not None and i == self.attn_after:
                x = self.attn(x)
        x = F.adaptive_avg_pool1d(x, 1).flatten(1)
        x = self.head_drop(x, mc=mc)
        return self.fc(x)


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
class PlainCNN1D(nn.Module):
    def __init__(self, num_classes: int = 5, channels: Sequence[int] = (32, 64, 128),
                 kernel_sizes: Sequence[int] = (7, 5, 3), dropout: float = 0.0):
        super().__init__()
        layers, cin = [], 1
        for cout, k in zip(channels, kernel_sizes):
            layers.append(_conv_block(cin, cout, k))
            cin = cout
        self.net = nn.Sequential(*layers)
        self.drop = MCDropout(dropout)
        self.fc = nn.Linear(channels[-1], num_classes)

    def forward(self, x: torch.Tensor, mc: bool = False) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = F.adaptive_avg_pool1d(self.net(x), 1).flatten(1)
        return self.fc(self.drop(x, mc=mc))


def beat_lengths(x: torch.Tensor, min_len: int = 8) -> torch.Tensor:
    """Effective (non-padded) length of each beat.

    Beats are right-zero-padded to a fixed frame. Min-max normalisation puts the
    beat minimum at exactly 0 as well, so "last nonzero sample + 1" is the
    correct boundary, not "first zero".
    """
    L = x.shape[1]
    nz = (x.abs() > 1e-6)
    idx = torch.arange(1, L + 1, device=x.device).expand_as(x)
    last = (idx * nz).max(dim=1).values
    return last.clamp(min=min_len, max=L)


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM over the VALID part of each beat.

    The earlier version mean-pooled over the full 187-sample frame. Beats occupy
    roughly 40-120 of those samples, so most of the pooled vector was zero
    padding, and the backward direction read tens of padding steps before any
    signal. On the full MIT-BIH run 3 of 10 seeds collapsed to a constant
    majority-class predictor (balanced accuracy exactly 0.2000).

    This version:
      * packs each sequence to its own length, so both directions see signal only
      * pools with a length mask (mean over valid steps) and concatenates the
        final forward/backward hidden states
      * groups the signal into non-overlapping patches of `patch` samples
        (4 samples = 32 ms at 125 Hz), so the recurrence runs over ~47 steps of
        4-D input instead of 187 steps of a scalar. It remains a purely recurrent
        model: the patching is a reshape plus a linear projection, no convolution.
    """

    def __init__(self, num_classes: int = 5, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.0, patch: int = 4, input_proj: int = 32):
        super().__init__()
        self.patch = int(patch)
        self.proj = nn.Linear(self.patch, input_proj)
        self.lstm = nn.LSTM(input_proj, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True,
                            dropout=(0.1 if layers > 1 else 0.0))
        self.drop = MCDropout(dropout)
        self.fc = nn.Linear(hidden * 4, num_classes)

    def forward(self, x: torch.Tensor, mc: bool = False) -> torch.Tensor:
        if x.dim() == 3:
            x = x.squeeze(1)
        B, L = x.shape
        lengths = beat_lengths(x)                                   # samples
        pad = (-L) % self.patch
        if pad:
            x = F.pad(x, (0, pad))
        T = x.shape[1] // self.patch
        tokens = x.view(B, T, self.patch)                           # [B, T, patch]
        tok_len = torch.div(lengths + self.patch - 1, self.patch,
                            rounding_mode="floor").clamp(min=1, max=T)

        h = torch.tanh(self.proj(tokens))                           # [B, T, P]
        packed = nn.utils.rnn.pack_padded_sequence(
            h, tok_len.cpu(), batch_first=True, enforce_sorted=False)
        out_p, (h_n, _) = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            out_p, batch_first=True, total_length=T)                # [B, T, 2H]

        mask = (torch.arange(T, device=x.device)[None, :]
                < tok_len[:, None]).unsqueeze(-1).to(out.dtype)
        mean_pool = (out * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        last = torch.cat([h_n[-2], h_n[-1]], dim=1)                 # fwd + bwd final
        feats = torch.cat([mean_pool, last], dim=1)
        return self.fc(self.drop(feats, mc=mc))


class _ResBlock1D(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 5, stride: int = 2):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, padding=k // 2, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.short = (nn.Sequential() if (cin == cout and stride == 1) else
                      nn.Sequential(nn.Conv1d(cin, cout, 1, stride=stride, bias=False),
                                    nn.BatchNorm1d(cout)))

    def forward(self, x):
        idt = self.short(x)
        x = F.relu(self.b1(self.c1(x)), inplace=True)
        x = self.b2(self.c2(x))
        return F.relu(x + idt, inplace=True)


class ResNet1D(nn.Module):
    def __init__(self, num_classes: int = 5, channels: Sequence[int] = (32, 64, 128),
                 dropout: float = 0.0):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, channels[0], 7, padding=3, bias=False),
                                  nn.BatchNorm1d(channels[0]), nn.ReLU(inplace=True))
        blocks, cin = [], channels[0]
        for cout in channels:
            blocks.append(_ResBlock1D(cin, cout))
            cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.drop = MCDropout(dropout)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x: torch.Tensor, mc: bool = False) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.blocks(self.stem(x))
        x = F.adaptive_avg_pool1d(x, 1).flatten(1)
        return self.fc(self.drop(x, mc=mc))


# --------------------------------------------------------------------------- #
# Published baselines, re-implemented layer for layer (Reviewer 2 comment 2,
# Reviewer 3 comment 2). Neither has dropout in the original, so none is added:
# their uncertainty is the single-pass softmax, exactly as published.
# --------------------------------------------------------------------------- #
class _KachueeBlock(nn.Module):
    def __init__(self, ch: int = 32, k: int = 5):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.c2 = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.pool = nn.MaxPool1d(5, stride=2)

    def forward(self, x):
        y = self.c2(F.relu(self.c1(x)))
        return self.pool(F.relu(x + y))


class Kachuee2018(nn.Module):
    """Kachuee, Fazeli & Sarrafzadeh (2018), 'ECG heartbeat classification: a deep
    transferable representation', IEEE ICHI. The Kaggle MIT-BIH beat files used in this
    study were released with that paper, so this is the published model on its own data
    format: Conv(32, k5) -> 5 x [Conv-ReLU-Conv + skip, ReLU, MaxPool(5, s2)] ->
    FC 32 -> ReLU -> FC 32 -> FC 5."""

    def __init__(self, num_classes: int = 5, input_length: int = 187, **_):
        super().__init__()
        self.stem = nn.Conv1d(1, 32, 5, padding=2)
        self.blocks = nn.Sequential(*[_KachueeBlock() for _ in range(5)])
        with torch.no_grad():
            flat = self.blocks(self.stem(torch.zeros(1, 1, input_length))).numel()
        self.fc1 = nn.Linear(flat, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor, mc: bool = False) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.blocks(self.stem(x)).flatten(1)
        x = F.relu(self.fc2(F.relu(self.fc1(x))))
        return self.fc(x)


class Acharya2017(nn.Module):
    """Acharya et al. (2017), 'A deep convolutional neural network model to classify
    heartbeats', Computers in Biology and Medicine 89:389-396. Nine layers: Conv(5, k3) -
    MaxPool(2) - Conv(10, k4) - MaxPool(2) - Conv(20, k4) - MaxPool(2) - FC 30 - FC 20 -
    FC 5, leaky ReLU throughout."""

    def __init__(self, num_classes: int = 5, input_length: int = 187, **_):
        super().__init__()
        self.c1, self.c2, self.c3 = nn.Conv1d(1, 5, 3), nn.Conv1d(5, 10, 4), nn.Conv1d(10, 20, 4)
        with torch.no_grad():
            flat = self._conv(torch.zeros(1, 1, input_length)).numel()
        self.fc1 = nn.Linear(flat, 30)
        self.fc2 = nn.Linear(30, 20)
        self.fc = nn.Linear(20, num_classes)

    def _conv(self, x):
        for c in (self.c1, self.c2, self.c3):
            x = F.max_pool1d(F.leaky_relu(c(x), 0.01), 2, 2)
        return x

    def forward(self, x: torch.Tensor, mc: bool = False) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self._conv(x).flatten(1)
        x = F.leaky_relu(self.fc2(F.leaky_relu(self.fc1(x), 0.01)), 0.01)
        return self.fc(x)


PUBLISHED_BASELINES = ("Kachuee2018", "Acharya2017")


class RRFusionNet(nn.Module):
    """Waveform backbone + RR-interval branch, fused before the classifier.

    Input is one row of length input_length + n_rr: the beat waveform followed by its
    scaled RR features (see src/data/rr_features.py). Keeping both in one array means the
    trainer, MC-dropout, the detector benchmark and every evaluation run unchanged.
    `fc` is the classifier, so feature-space detectors and the last-layer Laplace see
    the fused representation.
    """

    def __init__(self, backbone: nn.Module, num_classes: int, input_length: int = 187,
                 n_rr: int = 8, rr_hidden: int = 32, dropout: float = 0.0):
        super().__init__()
        self.L, self.n_rr = int(input_length), int(n_rr)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        with torch.no_grad():
            was = backbone.training
            backbone.eval()
            d = backbone(torch.zeros(2, self.L)).shape[1]
            backbone.train(was)
        self.rr_mlp = nn.Sequential(nn.Linear(self.n_rr, rr_hidden), nn.ReLU(),
                                    nn.Linear(rr_hidden, rr_hidden), nn.ReLU())
        self.drop = MCDropout(dropout)
        self.fc = nn.Linear(d + rr_hidden, num_classes)

    def forward(self, x: torch.Tensor, mc: bool = False) -> torch.Tensor:
        if x.dim() == 3:
            x = x.squeeze(1)
        if x.shape[1] != self.L + self.n_rr:
            raise ValueError(f"RR model expects {self.L}+{self.n_rr} columns, got {x.shape[1]}")
        wave, rr = x[:, :self.L], x[:, self.L:]
        h = torch.cat([self.backbone(wave, mc=mc), self.rr_mlp(rr)], dim=1)
        return self.fc(self.drop(h, mc=mc))

MODEL_REGISTRY = {
    "ECGNet": ECGNet,
    "PlainCNN1D": PlainCNN1D,
    "BiLSTM": BiLSTMClassifier,
    "ResNet1D": ResNet1D,
    "Kachuee2018": Kachuee2018,
    "Acharya2017": Acharya2017,
}


def build_model(name: str, cfg, **overrides) -> nn.Module:
    if name.endswith("+RR"):                         # e.g. "ResNet1D+RR", "Kachuee2018+RR"
        base = build_model(name[:-3], cfg, **overrides)
        rr = cfg.get("rr", {}) or {}
        return RRFusionNet(base, cfg.data.num_classes, cfg.representation.input_length,
                           n_rr=int(rr.get("n_features", 8)),
                           rr_hidden=int(rr.get("hidden", 32)),
                           dropout=float(cfg.model.dropout))
    if name == "SNGP_ResNet1D":                      # lazy: sngp imports this module
        from .sngp import SNGPResNet1D
        kw = {"num_classes": cfg.data.num_classes, "channels": list(cfg.model.channels)}
        kw.update(cfg.get("sngp", {}) or {})
        kw.update(overrides)
        return SNGPResNet1D(**kw)
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {name!r}. Available: "
                       f"{list(MODEL_REGISTRY) + ['SNGP_ResNet1D']}")
    if name in PUBLISHED_BASELINES:                  # published layout; no dropout added
        kw = {"num_classes": cfg.data.num_classes,
              "input_length": cfg.representation.input_length}
        kw.update({k: v for k, v in overrides.items() if k != "dropout"})
        return MODEL_REGISTRY[name](**kw)
    m = cfg.model
    kwargs = {"num_classes": cfg.data.num_classes, "dropout": m.dropout}
    if name in ("ECGNet", "PlainCNN1D"):
        kwargs.update(channels=list(m.channels), kernel_sizes=list(m.kernel_sizes))
    if name == "ECGNet":
        kwargs.update(attn_heads=m.attn_heads, attn_dim_reduction=m.attn_dim_reduction)
    if name == "ResNet1D":
        kwargs.update(channels=list(m.channels))
    kwargs.update(overrides)
    return MODEL_REGISTRY[name](**kwargs)
