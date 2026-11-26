"""Coordinate reconstruction and vertex-wise tail risk (Sec. 3.4, Eq. (12))."""

import math

from torch import nn
from torch.nn import functional as F


class TRoPELoss(nn.Module):
    def __init__(self, rho=0.01, tail_weight=0.01, warmup_steps=200):
        super().__init__()
        if not 0 < rho <= 1 or tail_weight < 0 or warmup_steps < 0:
            raise ValueError('Invalid CVaR settings.')
        self.rho, self.tail_weight, self.warmup_steps = rho, tail_weight, warmup_steps

    def forward(self, prediction, target, step=0):
        if prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[-1] != 3:
            raise ValueError('Expected matching prediction and target tensors [B, T, N, 3].')
        prediction, target = prediction.float(), target.float()
        mse = F.mse_loss(prediction, target)
        vertex_error = (prediction - target).norm(dim=-1).mean(dim=1)
        count = max(1, math.ceil(self.rho * vertex_error.shape[-1]))
        tail = vertex_error.topk(count, dim=-1).values.mean()
        weight = min(1.0, max(0.0, float(step)) / self.warmup_steps) if self.warmup_steps else 1.0
        return dict(loss=mse + self.tail_weight * weight * tail,
                    coord_mse=mse, cvar=tail)
