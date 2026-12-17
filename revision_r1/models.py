"""ResNet1D with k input channels and an optional RR branch.

Same backbone as the manuscript's ResNet (src.models.architectures.ResNet1D); only the
first convolution's input channels change, as the manuscript describes for its context
models. `fc` is the classifier, so feature-space detectors see the fused features.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.architectures import MCDropout, ResNet1D


class CtxRRNet(nn.Module):
    def __init__(self, n_ch: int, n_rr: int, num_classes: int = 4, length: int = 187,
                 channels=(32, 64, 128), dropout: float = 0.3, rr_hidden: int = 32):
        super().__init__()
        self.n_ch, self.n_rr, self.L = int(n_ch), int(n_rr), int(length)
        bb = ResNet1D(num_classes=num_classes, channels=tuple(channels), dropout=0.0)
        bb.stem[0] = nn.Conv1d(self.n_ch, channels[0], 7, padding=3, bias=False)
        bb.fc = nn.Identity()
        self.backbone = bb
        d = channels[-1]
        if self.n_rr:
            self.rr_mlp = nn.Sequential(nn.Linear(self.n_rr, rr_hidden), nn.ReLU(),
                                        nn.Linear(rr_hidden, rr_hidden), nn.ReLU())
            d += rr_hidden
        self.drop = MCDropout(dropout)
        self.fc = nn.Linear(d, num_classes)

    def forward(self, x: torch.Tensor, mc: bool = False) -> torch.Tensor:
        if x.dim() == 3:
            x = x.flatten(1)
        need = self.n_ch * self.L + self.n_rr
        if x.shape[1] != need:
            raise ValueError(f"expected {need} input columns, got {x.shape[1]}")
        w = x[:, :self.n_ch * self.L].reshape(-1, self.n_ch, self.L)
        h = self.backbone(w, mc=False)
        if self.n_rr:
            h = torch.cat([h, self.rr_mlp(x[:, self.n_ch * self.L:])], dim=1)
        return self.fc(self.drop(h, mc=mc))
