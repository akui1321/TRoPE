"""Local sparse topology-aware attention (Eq. (3), Appendix A.2.4)."""

import math

import torch
from torch import nn


class PLTA(nn.Module):
    def __init__(self, dim=768, num_heads=12, gamma=0.5, chunk_size=512):
        super().__init__()
        if dim % num_heads or not 0 < gamma <= 1:
            raise ValueError('Invalid PLTA head count or gamma.')
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.gamma, self.chunk_size = gamma, chunk_size
        self.norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim),
                                  nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, features, neighbors, hops):
        batch, n, dim = features.shape
        normalized = self.norm(features)
        q, k, v = [layer(normalized).view(batch, n, self.num_heads, self.head_dim)
                   for layer in (self.q_proj, self.k_proj, self.v_proj)]
        rows = torch.arange(batch, device=features.device)[:, None, None]
        outputs = []
        for start in range(0, n, self.chunk_size):
            stop = min(start + self.chunk_size, n)
            ids = neighbors[:, start:stop]
            keys, values = k[rows, ids], v[rows, ids]
            logits = (q[:, start:stop, None].float() * keys.float()).sum(-1)
            logits = logits * self.head_dim ** -0.5
            logits = logits + math.log(self.gamma) * hops[:, start:stop, :, None]
            logits = logits.masked_fill(hops[:, start:stop, :, None] < 0, -torch.inf)
            weights = logits.softmax(dim=2).to(values.dtype)
            outputs.append((weights[..., None] * values).sum(2).reshape(batch, stop - start, dim))
        features = features + self.out_proj(torch.cat(outputs, dim=1))
        return features + self.ffn(features)
