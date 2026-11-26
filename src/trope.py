"""TRoPE: mesh-supported motion retrieval with topology-relative rotary phases."""

import argparse
import math

import torch
from torch import nn
from torch.nn import functional as F

from plta import PLTA
from topology import diffusion_features, farthest_point_sample, gather_points, topology_relation


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, value):
        normalized = value.float() * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + 1e-5)
        return normalized.to(value.dtype) * self.weight.to(value.dtype)


class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim, bias=False), nn.GELU(),
                                  nn.Linear(4 * dim, dim, bias=False))

    def forward(self, value):
        return self.mlp(value)


def rotary_weights(query, key, relation, frequencies):
    """Eqs. (8)–(10): q^T R(2*pi*frequency*relation) k / sqrt(head_dim).

    Q and K use [B, H, N, D]. The unrotated channels retain their content score. A pairwise phase is applied directly.
    """
    query, key = query.float(), key.float()
    rotary_dim = 2 * len(frequencies)
    if rotary_dim > query.shape[-1]:
        raise ValueError('Rotary channels exceed the attention head dimension.')
    score = query[..., rotary_dim:] @ key[..., rotary_dim:].transpose(-1, -2)
    for i, frequency in enumerate(frequencies):
        q0, q1 = query[..., 2 * i], query[..., 2 * i + 1]
        k0, k1 = key[..., 2 * i], key[..., 2 * i + 1]
        aligned = q0[..., None] * k0[:, :, None] + q1[..., None] * k1[:, :, None]
        crossed = q0[..., None] * k1[:, :, None] - q1[..., None] * k0[:, :, None]
        angle = (2 * math.pi * frequency * relation.float()).unsqueeze(1)
        score = score + aligned * angle.cos() + crossed * angle.sin()
    return (score * query.shape[-1] ** -0.5).softmax(dim=-1)


class CrossAttention(nn.Module):
    """Motion324-compatible projections with PyTorch attention."""
    def __init__(self, dim, head_dim, use_qk_norm=True):
        super().__init__()
        self.head_dim, self.num_heads = head_dim, dim // head_dim
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.fc = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(head_dim) if use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim) if use_qk_norm else nn.Identity()

    def split_heads(self, value):
        return value.reshape(*value.shape[:-1], self.num_heads, self.head_dim).transpose(-3, -2)

    def forward(self, query, key, value):
        q = self.q_norm(self.split_heads(self.to_q(query)))
        k = self.k_norm(self.split_heads(self.to_k(key)))
        v = self.split_heads(self.to_v(value))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.fc(out.transpose(-3, -2).flatten(-2))


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim, head_dim, separate_values=False, use_qk_norm=True):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim, bias=False)
        self.norm_kv = nn.LayerNorm(dim, bias=False)
        self.norm_v = nn.LayerNorm(dim, bias=False) if separate_values else None
        self.attn = CrossAttention(dim, head_dim, use_qk_norm)
        self.norm2 = nn.LayerNorm(dim, bias=False)
        self.mlp = MLP(dim)

    def forward(self, query, key, value):
        norm_v = self.norm_v if self.norm_v is not None else self.norm_kv
        out = query + self.attn(self.norm_q(query), self.norm_kv(key), norm_v(value))
        return out + self.mlp(self.norm2(out))


class SelfAttention(nn.Module):
    """Weight-compatible PyTorch backend for the host's self-attention layers."""
    def __init__(self, dim, head_dim, use_qk_norm=True):
        super().__init__()
        self.head_dim, self.num_heads = head_dim, dim // head_dim
        self.to_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.fc = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(head_dim) if use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim) if use_qk_norm else nn.Identity()

    def forward(self, features):
        q, k, v = [value.reshape(*features.shape[:2], self.num_heads, self.head_dim).transpose(1, 2)
                   for value in self.to_qkv(features).chunk(3, dim=-1)]
        out = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v)
        return self.fc(out.transpose(1, 2).flatten(-2))


class TRoPE(nn.Module):
    def __init__(self, dim=768, head_dim=64, anchors=1024, plta_heads=12,
                 gamma=0.5, taus=(0.25, 1, 4, 16), num_frequencies=8,
                 frequency_min=0.5, frequency_max=16, query_chunk=256,
                 use_qk_norm=True):
        super().__init__()
        if dim % head_dim or 2 * num_frequencies > head_dim or query_chunk <= 0:
            raise ValueError('Invalid TRoPE attention dimensions.')
        self.anchors, self.taus, self.query_chunk = anchors, taus, query_chunk
        self.plta = PLTA(dim, plta_heads, gamma)
        self.readout = CrossAttentionBlock(dim, head_dim, use_qk_norm=use_qk_norm)
        self.retrieval = CrossAttentionBlock(dim, head_dim, separate_values=True,
                                              use_qk_norm=use_qk_norm)
        self.register_buffer('frequencies', torch.logspace(math.log10(frequency_min),
                                                          math.log10(frequency_max),
                                                          num_frequencies), persistent=False)

    def forward(self, reference_features, motion_tokens, points, topology, coordinate_head=None):
        # Eq. (3): enrich the reference field before selecting global FPS anchors.
        features = self.plta(reference_features, topology['neighbors'], topology['hops'])
        anchor_ids = farthest_point_sample(points.float(), self.anchors)
        anchors = gather_points(features, anchor_ids)
        psi = diffusion_features(topology['phi'], topology['lam'], self.taus)
        anchor_psi = gather_points(psi, anchor_ids)
        anchor_component = gather_points(topology['component'], anchor_ids)

        # Eq. (4): anchor queries read the per-frame host tokens using content attention.
        motion = torch.stack([self.readout(anchors, tokens, tokens)
                              for tokens in motion_tokens.unbind(1)], dim=1)
        block = self.retrieval
        attn = block.attn
        key = attn.k_norm(attn.split_heads(attn.to_k(block.norm_kv(anchors))))
        values = attn.split_heads(attn.to_v(block.norm_v(motion)))  # [B, T, H, A, D]
        outputs = []
        for start in range(0, features.shape[1], self.query_chunk):
            stop = min(start + self.query_chunk, features.shape[1])
            reference = features[:, start:stop]
            query = attn.q_norm(attn.split_heads(attn.to_q(block.norm_q(reference))))
            relation = topology_relation(psi[:, start:stop], anchor_psi,
                                           topology['component'][:, start:stop], anchor_component)
            weights = rotary_weights(query, key, relation, self.frequencies)
            # Eq. (11): Q, K and attention weights are shared across all video frames.
            out = torch.einsum('bhna,bthad->bthnd', weights.to(values.dtype), values)
            out = out.transpose(-3, -2).flatten(-2)
            out = reference[:, None] + attn.fc(out)
            out = out + block.mlp(block.norm2(out))
            outputs.append(coordinate_head(out) if coordinate_head is not None else out)
        return torch.cat(outputs, dim=2)


def main():
    parser = argparse.ArgumentParser(description='Animate a reference mesh with Motion324 + TRoPE.')
    parser.add_argument('--motion324-root', required=True)
    parser.add_argument('--config', default='configs/trope.yaml')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--mesh', required=True)
    parser.add_argument('--video', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--frames', type=int, default=None)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--seam-consistency', action='store_true')
    parser.add_argument('--no-segmentation', action='store_true', help='Input video already has a black background.')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=777)
    args = parser.parse_args()
    from motion324 import run_inference
    run_inference(args)


if __name__ == '__main__':
    main()
