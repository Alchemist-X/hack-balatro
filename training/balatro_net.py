"""Candidate-action comparative actor-critic network for Balatro RL."""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(self.norm(x))
        h = F.silu(h)
        h = self.fc2(h)
        return x + h


class CandSelfAttentionBlock(nn.Module):
    """Lightweight pre-norm multi-head self-attention across valid candidates."""

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff1 = nn.Linear(dim, dim * 2)
        self.ff2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, K, D), mask: (B, K) bool (True = valid)
        b, k, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, k, 3, self.num_heads, self.head_dim)
        q, kk, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, K, Dh)
        kk = kk.transpose(1, 2)
        v = v.transpose(1, 2)

        # Scaled dot-product attention with additive mask (safe when padded rows exist)
        scores = torch.matmul(q, kk.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        key_valid = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, K)
        scores = scores.masked_fill(~key_valid, -1e4)
        attn = F.softmax(scores, dim=-1)
        attn = attn * key_valid.to(attn.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, k, d)
        x = x + self.proj(ctx)
        x = x + self.ff2(F.silu(self.ff1(self.norm2(x))))
        return x * mask.unsqueeze(-1).to(x.dtype)


class CandJokerCrossAttentionBlock(nn.Module):
    """Pre-norm multi-head cross-attention from candidates to owned Joker tokens (+ live stats).

    Directly models pairwise Joker synergies (Photo+Chad, Baron+Mime, Blueprint+XMult,
    Baseball+Uncommons, ReplaceJoker sell-vs-buy comparison) without collapsing owned Jokers
    into a single pooled vector.
    """

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, dim * 2)
        self.out_proj = nn.Linear(dim, dim)

    def forward(
        self,
        cand_x: torch.Tensor,
        cand_mask: torch.Tensor,
        joker_kv: torch.Tensor,
        joker_valid: torch.Tensor,
    ) -> torch.Tensor:
        # cand_x: (B, K, D), cand_mask: (B, K) bool
        # joker_kv: (B, 8, D), joker_valid: (B, 8) bool
        b, k, d = cand_x.shape
        has_any_j = joker_valid.any(dim=-1, keepdim=True)  # (B, 1)
        safe_j_valid = joker_valid.clone()
        safe_j_valid[:, 0] = safe_j_valid[:, 0] | (~has_any_j.squeeze(-1))

        q = self.q_proj(self.q_norm(cand_x)).view(b, k, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.kv_norm(joker_kv)).view(b, 8, 2, self.num_heads, self.head_dim)
        kk, vv = kv.unbind(dim=2)
        kk = kk.transpose(1, 2)
        vv = vv.transpose(1, 2)

        scores = torch.matmul(q, kk.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        jv_exp = safe_j_valid.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, 8)
        scores = scores.masked_fill(~jv_exp, -1e4)
        attn = F.softmax(scores, dim=-1) * jv_exp.to(scores.dtype)
        ctx = torch.matmul(attn, vv).transpose(1, 2).contiguous().view(b, k, d)
        gate = has_any_j.unsqueeze(-1).to(cand_x.dtype)
        out = cand_x + self.out_proj(ctx) * gate
        return out * cand_mask.unsqueeze(-1).to(cand_x.dtype)


class BalatroActorCritic(nn.Module):
    """Shared-embedding state encoder + comparative candidate-set scorer + candidate-aware critic."""

    def __init__(
        self,
        state_dim: int = 224,
        cand_dim: int = 42,
        vocab_size: int = 324,
        d_model: int = 256,
        item_emb_dim: int = 32,
        num_heads: int = 4,
        num_attn_layers: int = 2,
        use_joker_cross_attn: bool = False,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.cand_dim = cand_dim
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.use_joker_cross_attn = use_joker_cross_attn

        self.item_emb = nn.Embedding(vocab_size, item_emb_dim, padding_idx=0)
        self.joker_pos_emb = nn.Parameter(torch.randn(1, 8, item_emb_dim) * 0.02)
        self.boss_emb = nn.Embedding(32, 16, padding_idx=0)

        # Owned jokers: ordered slot summary -> mean + max + first/last concat via small MLP
        self.joker_proj = nn.Linear(item_emb_dim, 48)
        self.base_state_dim = min(state_dim, 224)
        self.base_cand_dim = min(cand_dim, 42)
        self.has_joker_stickers = state_dim >= 252
        state_in_dim = state_dim + 48 * 2 + 16 + item_emb_dim * 3
        self.state_in_norm = nn.LayerNorm(self.base_state_dim)
        self.state_in = nn.Linear(state_in_dim, d_model)
        self.state_blocks = nn.Sequential(ResBlock(d_model), ResBlock(d_model))

        # Candidate encoder conditioned on state via FiLM + concat
        self.cand_in = nn.Linear(cand_dim + item_emb_dim, d_model)
        self.state_to_cand = nn.Linear(d_model, d_model * 2)  # scale + shift
        if use_joker_cross_attn:
            j_tok_in = item_emb_dim + 6 + (3 if self.has_joker_stickers else 0)
            self.joker_tok_proj = nn.Linear(j_tok_in, d_model)
            self.joker_cross_attn = CandJokerCrossAttentionBlock(d_model, num_heads=num_heads)
        self.attn_layers = nn.ModuleList(
            [CandSelfAttentionBlock(d_model, num_heads=num_heads) for _ in range(num_attn_layers)]
        )

        # Policy scorer: combines candidate embedding, state embedding, and elementwise interaction
        self.policy_norm = nn.LayerNorm(d_model)
        self.policy_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

        # Critic sees both global state and masked mean/max over legal candidates
        self.value_head = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

        # Orthogonal init on final heads for stable PPO start
        nn.init.orthogonal_(self.policy_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.policy_head[-1].bias)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
        nn.init.zeros_(self.value_head[-1].bias)

    def forward(
        self,
        state_f: torch.Tensor,
        state_ids: torch.Tensor,
        cand_f: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Clamp IDs defensively
        s_ids = state_ids.long()
        joker_ids = s_ids[:, :8].clamp(0, self.vocab_size - 1)
        boss_id = s_ids[:, 8].clamp(0, 31)
        tag_id = s_ids[:, 9].clamp(0, self.vocab_size - 1)
        cons0_id = s_ids[:, 10].clamp(0, self.vocab_size - 1)
        cons1_id = s_ids[:, 11].clamp(0, self.vocab_size - 1)

        j_valid = (joker_ids > 0).unsqueeze(-1)  # (B, 8, 1)
        j_emb = self.item_emb(joker_ids) + self.joker_pos_emb
        j_h = F.silu(self.joker_proj(j_emb)) * j_valid.to(j_emb.dtype)
        j_cnt = j_valid.sum(dim=1).clamp(min=1).to(j_h.dtype)
        j_mean = j_h.sum(dim=1) / j_cnt
        j_max = j_h.masked_fill(~j_valid, -1e4).max(dim=1).values
        j_max = torch.where(j_valid.any(dim=1), j_max, torch.zeros_like(j_max))

        s_parts = [
            self.state_in_norm(state_f[:, : self.base_state_dim]),
            j_mean,
            j_max,
            self.boss_emb(boss_id),
            self.item_emb(tag_id),
            self.item_emb(cons0_id),
            self.item_emb(cons1_id),
        ]
        if self.state_dim > self.base_state_dim:
            s_parts.append(state_f[:, self.base_state_dim : self.state_dim])
        s_cat = torch.cat(s_parts, dim=-1)
        s_emb = self.state_blocks(F.silu(self.state_in(s_cat)))  # (B, D)

        mask = cand_mask.bool()
        # Ensure at least slot 0 is valid to prevent NaN softmax on degenerate terminal rows
        safe_mask = mask.clone()
        empty_rows = ~safe_mask.any(dim=-1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True

        c_ids = cand_ids.long().clamp(0, self.vocab_size - 1)
        c_parts = [cand_f[:, :, : self.base_cand_dim], self.item_emb(c_ids)]
        if self.cand_dim > self.base_cand_dim:
            c_parts.append(cand_f[:, :, self.base_cand_dim : self.cand_dim])
        c_emb = self.cand_in(torch.cat(c_parts, dim=-1))
        gamma, beta = self.state_to_cand(s_emb).chunk(2, dim=-1)
        c_h = F.silu(c_emb * (1.0 + torch.tanh(gamma).unsqueeze(1)) + beta.unsqueeze(1))
        c_h = c_h * safe_mask.unsqueeze(-1).to(c_h.dtype)

        if self.use_joker_cross_attn:
            # Slice owned joker runtime numeric features (8, 6) + optional sticker features (8, 3)
            j_rt = state_f[:, 56:104].view(-1, 8, 6)
            jt_parts = [j_emb, j_rt]
            if self.has_joker_stickers:
                jt_parts.append(state_f[:, 228:252].view(-1, 8, 3))
            j_tok = F.silu(self.joker_tok_proj(torch.cat(jt_parts, dim=-1)))
            c_h = self.joker_cross_attn(c_h, safe_mask, j_tok, j_valid.squeeze(-1))

        for layer in self.attn_layers:
            c_h = layer(c_h, safe_mask)

        c_norm = self.policy_norm(c_h)
        s_exp = s_emb.unsqueeze(1).expand_as(c_norm)
        logits = self.policy_head(torch.cat([c_norm, s_exp, c_norm * s_exp], dim=-1)).squeeze(-1)
        logits = logits.float().masked_fill(~safe_mask, -1e9)

        c_cnt = safe_mask.sum(dim=1, keepdim=True).clamp(min=1).to(c_norm.dtype)
        c_mean = (c_norm * safe_mask.unsqueeze(-1).to(c_norm.dtype)).sum(dim=1) / c_cnt
        c_max = c_norm.masked_fill(~safe_mask.unsqueeze(-1), -1e4).max(dim=1).values
        value = self.value_head(torch.cat([s_emb, c_mean, c_max], dim=-1)).squeeze(-1).float()
        return logits, value

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
