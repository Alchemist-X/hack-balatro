"""Candidate-action comparative actor-critic network for Balatro RL (v1 / v2.x / v3.0).

Supports zero-diff function-preserving expansion from v2.1 (6.79M) -> v3.0 (~10.5M):
  - `use_joker_self_attn`: Joker <-> Joker pre-norm self-attention before Cand -> Joker cross-attn
  - `use_hand_attn`: Cand -> visible Hand-Card token cross-attention (strictly zeroed on face_down)
  - `decouple_value`: dedicated Critic state/cand/hand trunk; ZERO value gradients enter Actor trunk
  - `use_dual_critic`: auxiliary exact-BCE terminal win-probability head `logit(p_win)`
  - `use_aux_heads`: dense per-step auxiliary heads (current-Ante Boss clear, remaining Antes,
    and log10 max hand score of current Ante)
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Tuple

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
    """Lightweight pre-norm multi-head self-attention across valid tokens (candidates or jokers)."""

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
        has_any = mask.any(dim=-1, keepdim=True)  # (B, 1)
        col0 = torch.arange(k, device=x.device).unsqueeze(0) == 0
        safe_mask = mask | ((~has_any) & col0)

        h = self.norm1(x)
        qkv = self.qkv(h).view(b, k, 3, self.num_heads, self.head_dim)
        q, kk, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, K, Dh)
        kk = kk.transpose(1, 2)
        v = v.transpose(1, 2)

        key_valid = safe_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, K)
        ctx = F.scaled_dot_product_attention(q, kk, v, attn_mask=key_valid)
        ctx = ctx.transpose(1, 2).contiguous().view(b, k, d)
        gate = has_any.unsqueeze(-1).to(x.dtype)
        x = x + self.proj(ctx) * gate
        x = x + self.ff2(F.silu(self.ff1(self.norm2(x)))) * gate
        return x * mask.unsqueeze(-1).to(x.dtype)


class CandJokerCrossAttentionBlock(nn.Module):
    """Pre-norm multi-head cross-attention from candidates `(B, K, D)` to context tokens `(B, M, D)`.

    Used for both `Cand -> Joker` (`M=8`) and `Cand -> HandCard` (`M=12`).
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
        ctx_kv: torch.Tensor,
        ctx_valid: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # cand_x: (B, K, D), cand_mask: (B, K) bool
        # ctx_kv: (B, M, D), ctx_valid: (B, M) bool
        b, k, d = cand_x.shape
        m = ctx_kv.shape[1]
        has_any = ctx_valid.any(dim=-1, keepdim=True)  # (B, 1)
        col0 = torch.arange(m, device=cand_x.device).unsqueeze(0) == 0
        safe_valid = ctx_valid | ((~has_any) & col0)

        q = self.q_proj(self.q_norm(cand_x)).view(b, k, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.kv_norm(ctx_kv)).view(b, m, 2, self.num_heads, self.head_dim)
        kk, vv = kv.unbind(dim=2)
        kk = kk.transpose(1, 2)
        vv = vv.transpose(1, 2)

        jv_exp = safe_valid.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, M)
        if attn_bias is None:
            ctx = F.scaled_dot_product_attention(q, kk, vv, attn_mask=jv_exp)
        else:
            comb_mask = attn_bias.to(q.dtype).masked_fill(~jv_exp, float("-inf"))
            ctx = F.scaled_dot_product_attention(q, kk, vv, attn_mask=comb_mask)
        ctx = ctx.transpose(1, 2).contiguous().view(b, k, d)
        gate = has_any.unsqueeze(-1).to(cand_x.dtype)
        out = cand_x + self.out_proj(ctx) * gate
        return out * cand_mask.unsqueeze(-1).to(cand_x.dtype)


class BalatroActorCritic(nn.Module):
    """Comparative candidate-set Actor-Critic with optional v3.0 decoupled Critic,
    Joker self-attention, Hand-card cross-attention, dual BCE win-prob Critic, and dense aux heads."""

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
        # v3.0 optional extensions (all default False so v1/v2.x checkpoints load cleanly!)
        hand_dim: int = 24,
        use_joker_self_attn: bool = False,
        use_hand_attn: bool = False,
        decouple_value: bool = False,
        use_dual_critic: bool = False,
        use_aux_heads: bool = False,
        # v6.0 zero-diff deep plastic extensions (all default to v3.0 values for exact backward parity!)
        num_state_blocks: int = 2,
        use_mid_joker_attn: bool = False,
        use_critic_cand_ids: bool = False,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.cand_dim = cand_dim
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.item_emb_dim = item_emb_dim
        self.num_heads = num_heads
        self.num_attn_layers = num_attn_layers
        self.use_joker_cross_attn = use_joker_cross_attn
        self.hand_dim = hand_dim
        self.use_joker_self_attn = use_joker_self_attn
        self.use_hand_attn = use_hand_attn
        self.decouple_value = decouple_value
        self.use_dual_critic = use_dual_critic
        self.use_aux_heads = use_aux_heads
        self.num_state_blocks = int(num_state_blocks)
        self.use_mid_joker_attn = bool(use_mid_joker_attn)
        self.use_critic_cand_ids = bool(use_critic_cand_ids)

        # === Actor encoder ===
        self.item_emb = nn.Embedding(vocab_size, item_emb_dim, padding_idx=0)
        self.joker_pos_emb = nn.Parameter(torch.randn(1, 8, item_emb_dim) * 0.02)
        self.boss_emb = nn.Embedding(32, 16, padding_idx=0)

        self.joker_proj = nn.Linear(item_emb_dim, 48)
        self.base_state_dim = min(state_dim, 224)
        self.base_cand_dim = min(cand_dim, 42)
        self.has_joker_stickers = state_dim >= 252
        state_in_dim = state_dim + 48 * 2 + 16 + item_emb_dim * 3
        self.state_in_norm = nn.LayerNorm(self.base_state_dim)
        self.state_in = nn.Linear(state_in_dim, d_model)
        self.state_blocks = nn.Sequential(*[ResBlock(d_model) for _ in range(self.num_state_blocks)])

        # Candidate encoder conditioned on state via FiLM + concat
        self.cand_in = nn.Linear(cand_dim + item_emb_dim, d_model)
        self.state_to_cand = nn.Linear(d_model, d_model * 2)  # scale + shift
        if use_joker_cross_attn:
            j_tok_in = item_emb_dim + 6 + (3 if self.has_joker_stickers else 0)
            self.joker_tok_proj = nn.Linear(j_tok_in, d_model)
            if use_joker_self_attn:
                self.joker_self_attn = CandSelfAttentionBlock(d_model, num_heads=num_heads)
            self.joker_cross_attn = CandJokerCrossAttentionBlock(d_model, num_heads=num_heads)
            if self.use_mid_joker_attn:
                self.joker_self_attn_2 = CandSelfAttentionBlock(d_model, num_heads=num_heads)
                self.joker_cross_attn_2 = CandJokerCrossAttentionBlock(d_model, num_heads=num_heads)
        if use_hand_attn:
            self.hand_tok_proj = nn.Linear(hand_dim, d_model)
            self.hand_cross_attn = CandJokerCrossAttentionBlock(d_model, num_heads=num_heads)
        self.attn_layers = nn.ModuleList(
            [CandSelfAttentionBlock(d_model, num_heads=num_heads) for _ in range(num_attn_layers)]
        )

        # Policy scorer
        self.has_hand_sel_bias = bool(use_hand_attn and cand_dim >= 72)
        if self.has_hand_sel_bias:
            # v4.0 zero-init per-head additive cross-attention bias for (selected=+1, Death-overwritten=-1) card slots
            self.hand_sel_bias = nn.Parameter(torch.zeros(num_heads, 2))
        self.policy_norm = nn.LayerNorm(d_model)
        self.policy_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

        # Dense per-step auxiliary heads on Actor trunk (boss clear BCE, rem antes, log10 max hand score)
        if use_aux_heads:
            self.aux_head = nn.Sequential(
                nn.LayerNorm(d_model * 3),
                nn.Linear(d_model * 3, d_model // 2),
                nn.SiLU(),
                nn.Linear(d_model // 2, 3),
            )

        # === Critic encoder (either shared or fully decoupled so ZERO value grads touch Actor!) ===
        if decouple_value:
            self.v_state_in_norm = nn.LayerNorm(self.base_state_dim)
            self.v_state_in = nn.Linear(state_in_dim, d_model)
            self.v_state_blocks = nn.Sequential(*[ResBlock(d_model) for _ in range(self.num_state_blocks)])
            self.v_hand_enc = nn.Linear(hand_dim, 64)
            self.v_cand_enc = nn.Linear(cand_dim, 64)
            if self.use_critic_cand_ids:
                self.v_cand_id_mlp = nn.Sequential(
                    nn.Linear(item_emb_dim, 64),
                    nn.SiLU(),
                    nn.Linear(64, 64),
                )
            self.v_extra_proj = nn.Linear(64 * 4, d_model)

        self.value_head = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        if use_dual_critic:
            self.win_prob_head = nn.Sequential(
                nn.LayerNorm(d_model * 3),
                nn.Linear(d_model * 3, d_model // 2),
                nn.SiLU(),
                nn.Linear(d_model // 2, 1),
            )

        # Orthogonal init on final heads for stable PPO start
        nn.init.orthogonal_(self.policy_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.policy_head[-1].bias)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
        nn.init.zeros_(self.value_head[-1].bias)
        if use_dual_critic:
            nn.init.orthogonal_(self.win_prob_head[-1].weight, gain=0.01)
            nn.init.zeros_(self.win_prob_head[-1].bias)
        if use_aux_heads:
            nn.init.orthogonal_(self.aux_head[-1].weight, gain=0.01)
            nn.init.zeros_(self.aux_head[-1].bias)

    def _critic_module_prefixes(self) -> Tuple[str, ...]:
        return (
            "value_head",
            "win_prob_head",
            "v_state_in_norm",
            "v_state_in",
            "v_state_blocks",
            "v_hand_enc",
            "v_cand_enc",
            "v_cand_id_mlp",
            "v_extra_proj",
        )

    def v6_new_module_prefixes(self) -> Tuple[str, ...]:
        """Module prefixes added in v6.0 expansion (used for two-speed plasticity LR)."""
        return (
            "state_blocks.2.",
            "state_blocks.3.",
            "attn_layers.2.",
            "attn_layers.3.",
            "attn_layers.4.",
            "attn_layers.5.",
            "joker_self_attn_2.",
            "joker_cross_attn_2.",
            "v_state_blocks.2.",
            "v_state_blocks.3.",
            "v_cand_id_mlp.",
        )

    def zero_init_v6_residuals(
        self,
        *,
        old_num_state_blocks: int = 2,
        old_num_attn_layers: int = 2,
        had_mid_joker_attn: bool = False,
        had_critic_cand_ids: bool = False,
    ) -> None:
        """Zero-initialize residual output projections of newly added v6.0 blocks for EXACT 0.0 diff."""
        with torch.no_grad():
            for idx in range(old_num_state_blocks, len(self.state_blocks)):
                self.state_blocks[idx].fc2.weight.zero_()
                self.state_blocks[idx].fc2.bias.zero_()
            if self.decouple_value:
                for idx in range(old_num_state_blocks, len(self.v_state_blocks)):
                    self.v_state_blocks[idx].fc2.weight.zero_()
                    self.v_state_blocks[idx].fc2.bias.zero_()
                if self.use_critic_cand_ids and not had_critic_cand_ids:
                    self.v_cand_id_mlp[-1].weight.zero_()
                    self.v_cand_id_mlp[-1].bias.zero_()
            for idx in range(old_num_attn_layers, len(self.attn_layers)):
                self.attn_layers[idx].proj.weight.zero_()
                self.attn_layers[idx].proj.bias.zero_()
                self.attn_layers[idx].ff2.weight.zero_()
                self.attn_layers[idx].ff2.bias.zero_()
            if self.use_joker_cross_attn and self.use_mid_joker_attn and not had_mid_joker_attn:
                self.joker_self_attn_2.proj.weight.zero_()
                self.joker_self_attn_2.proj.bias.zero_()
                self.joker_self_attn_2.ff2.weight.zero_()
                self.joker_self_attn_2.ff2.bias.zero_()
                self.joker_cross_attn_2.out_proj.weight.zero_()
                self.joker_cross_attn_2.out_proj.bias.zero_()

    def actor_parameters(self) -> Iterable[nn.Parameter]:
        cp = self._critic_module_prefixes()
        return [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith(cp)]

    def critic_parameters(self) -> Iterable[nn.Parameter]:
        cp = self._critic_module_prefixes()
        return [p for n, p in self.named_parameters() if p.requires_grad and n.startswith(cp)]

    def zero_init_v3_residuals(self) -> None:
        """Zero-initialize residual output projections of newly added v3.0 blocks
        for exact `0.00e+00` function-preserving warm-start from v2.1 weights."""
        with torch.no_grad():
            if self.use_joker_cross_attn and self.use_joker_self_attn:
                self.joker_self_attn.proj.weight.zero_()
                self.joker_self_attn.proj.bias.zero_()
                self.joker_self_attn.ff2.weight.zero_()
                self.joker_self_attn.ff2.bias.zero_()
            if self.use_hand_attn:
                self.hand_cross_attn.out_proj.weight.zero_()
                self.hand_cross_attn.out_proj.bias.zero_()
                if self.has_hand_sel_bias:
                    self.hand_sel_bias.zero_()
            if self.decouple_value:
                self.v_extra_proj.weight.zero_()
                self.v_extra_proj.bias.zero_()

    def forward_full(
        self,
        state_f: torch.Tensor,
        state_ids: torch.Tensor,
        cand_f: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
        hand_f: Optional[torch.Tensor] = None,
        hand_mask: Optional[torch.Tensor] = None,
        *,
        need_critic: bool = True,
        detach_actor: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        actor_ctx = torch.no_grad() if detach_actor else torch.enable_grad()
        with actor_ctx:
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

            boss_e = self.boss_emb(boss_id)
            tag_e = self.item_emb(tag_id)
            c0_e = self.item_emb(cons0_id)
            c1_e = self.item_emb(cons1_id)

            s_parts = [
                self.state_in_norm(state_f[:, : self.base_state_dim]),
                j_mean,
                j_max,
                boss_e,
                tag_e,
                c0_e,
                c1_e,
            ]
            if self.state_dim > self.base_state_dim:
                s_parts.append(state_f[:, self.base_state_dim : self.state_dim])
            s_cat = torch.cat(s_parts, dim=-1)
            s_emb = self.state_blocks(F.silu(self.state_in(s_cat)))  # (B, D)

            mask = cand_mask.bool()
            empty_rows = ~mask.any(dim=-1, keepdim=True)
            col0_c = torch.arange(mask.shape[1], device=mask.device).unsqueeze(0) == 0
            safe_mask = mask | (empty_rows & col0_c)

            c_ids = cand_ids.long().clamp(0, self.vocab_size - 1)
            c_id_emb = self.item_emb(c_ids)
            c_parts = [cand_f[:, :, : self.base_cand_dim], c_id_emb]
            if self.cand_dim > self.base_cand_dim:
                c_parts.append(cand_f[:, :, self.base_cand_dim : self.cand_dim])
            c_emb = self.cand_in(torch.cat(c_parts, dim=-1))
            gamma, beta = self.state_to_cand(s_emb).chunk(2, dim=-1)
            c_h = F.silu(c_emb * (1.0 + torch.tanh(gamma).unsqueeze(1)) + beta.unsqueeze(1))
            c_h = c_h * safe_mask.unsqueeze(-1).to(c_h.dtype)

            j_tok = None
            j_vmask = None
            if self.use_joker_cross_attn:
                j_rt = state_f[:, 56:104].view(-1, 8, 6)
                jt_parts = [j_emb, j_rt]
                if self.has_joker_stickers:
                    jt_parts.append(state_f[:, 228:252].view(-1, 8, 3))
                j_tok = F.silu(self.joker_tok_proj(torch.cat(jt_parts, dim=-1)))
                j_vmask = j_valid.squeeze(-1)
                if self.use_joker_self_attn:
                    j_tok = self.joker_self_attn(j_tok, j_vmask)
                c_h = self.joker_cross_attn(c_h, safe_mask, j_tok, j_vmask)

            if self.use_hand_attn and hand_f is not None and hand_mask is not None:
                hm_bool = hand_mask.bool()
                h_tok = F.silu(self.hand_tok_proj(hand_f)) * hm_bool.unsqueeze(-1).to(c_h.dtype)
                h_bias = None
                if self.has_hand_sel_bias:
                    sel = cand_f[:, :, 60:72]  # (B, K, 12)
                    m_len = h_tok.shape[1]
                    if sel.shape[-1] == m_len:
                        s_pos = sel.clamp(min=0.0).unsqueeze(1)  # (B, 1, K, M)
                        s_neg = (-sel).clamp(min=0.0).unsqueeze(1)
                        b_pos = self.hand_sel_bias[:, 0].view(1, self.num_heads, 1, 1)
                        b_neg = self.hand_sel_bias[:, 1].view(1, self.num_heads, 1, 1)
                        h_bias = s_pos * b_pos + s_neg * b_neg
                c_h = self.hand_cross_attn(c_h, safe_mask, h_tok, hm_bool, attn_bias=h_bias)

            for li, layer in enumerate(self.attn_layers):
                c_h = layer(c_h, safe_mask)
                if self.use_mid_joker_attn and self.use_joker_cross_attn and j_tok is not None and j_vmask is not None and li == 1:
                    j_tok2 = self.joker_self_attn_2(j_tok, j_vmask)
                    c_h = self.joker_cross_attn_2(c_h, safe_mask, j_tok2, j_vmask)

            c_norm = self.policy_norm(c_h)
            if not detach_actor:
                s_exp = s_emb.unsqueeze(1).expand_as(c_norm)
                logits: Optional[torch.Tensor] = self.policy_head(
                    torch.cat([c_norm, s_exp, c_norm * s_exp], dim=-1)
                ).squeeze(-1)
                logits = logits.float().masked_fill(~safe_mask, -1e9)
            else:
                logits = None

            if not need_critic:
                return {"logits": logits, "value": None, "win_logit": None, "aux_out": None}

            c_cnt = safe_mask.sum(dim=1, keepdim=True).clamp(min=1).to(c_norm.dtype)
            c_mean = (c_norm * safe_mask.unsqueeze(-1).to(c_norm.dtype)).sum(dim=1) / c_cnt
            c_max = c_norm.masked_fill(~safe_mask.unsqueeze(-1), -1e4).max(dim=1).values
            actor_pooled = torch.cat([s_emb, c_mean, c_max], dim=-1)

        if self.decouple_value:
            # Strict gradient firewall: detached Actor embeddings feed Critic's own dedicated trunk!
            vs_parts = [
                self.v_state_in_norm(state_f[:, : self.base_state_dim]),
                j_mean.detach(),
                j_max.detach(),
                boss_e.detach(),
                tag_e.detach(),
                c0_e.detach(),
                c1_e.detach(),
            ]
            if self.state_dim > self.base_state_dim:
                vs_parts.append(state_f[:, self.base_state_dim : self.state_dim])
            vs_emb = self.v_state_blocks(F.silu(self.v_state_in(torch.cat(vs_parts, dim=-1))))

            vc = F.silu(self.v_cand_enc(cand_f[:, :, : self.cand_dim]))
            if self.use_critic_cand_ids:
                vc = vc + self.v_cand_id_mlp(c_id_emb.detach())
            vc_m = safe_mask.unsqueeze(-1)
            vc_mean = (vc * vc_m.to(vc.dtype)).sum(dim=1) / c_cnt.to(vc.dtype)
            vc_max = vc.masked_fill(~vc_m, -1e4).max(dim=1).values
            if hand_f is not None and hand_mask is not None:
                hm_b = hand_mask.bool().unsqueeze(-1)
                vh = F.silu(self.v_hand_enc(hand_f)) * hm_b.to(vc.dtype)
                h_cnt = hm_b.sum(dim=1).clamp(min=1).to(vc.dtype)
                vh_mean = vh.sum(dim=1) / h_cnt
                vh_max = vh.masked_fill(~hm_b, -1e4).max(dim=1).values
                vh_max = torch.where(hm_b.any(dim=1), vh_max, torch.zeros_like(vh_max))
            else:
                vh_mean = torch.zeros_like(vc_mean)
                vh_max = torch.zeros_like(vc_max)
            vs_emb = vs_emb + self.v_extra_proj(torch.cat([vc_mean, vc_max, vh_mean, vh_max], dim=-1))
            v_feat = torch.cat([vs_emb, c_mean.detach(), c_max.detach()], dim=-1)
        else:
            v_feat = actor_pooled

        value = self.value_head(v_feat).squeeze(-1).float()
        win_logit = self.win_prob_head(v_feat).squeeze(-1).float() if self.use_dual_critic else None
        aux_out = (self.aux_head(actor_pooled).float() if (self.use_aux_heads and not detach_actor) else None)
        return {
            "logits": logits,
            "value": value,
            "win_logit": win_logit,
            "aux_out": aux_out,
        }

    def forward_logits(
        self,
        state_f: torch.Tensor,
        state_ids: torch.Tensor,
        cand_f: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
        hand_f: Optional[torch.Tensor] = None,
        hand_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.forward_full(
            state_f, state_ids, cand_f, cand_ids, cand_mask, hand_f, hand_mask, need_critic=False
        )
        assert out["logits"] is not None
        return out["logits"]

    def forward_win_logit(
        self,
        state_f: torch.Tensor,
        state_ids: torch.Tensor,
        cand_f: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
        hand_f: Optional[torch.Tensor] = None,
        hand_mask: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        out = self.forward_full(
            state_f, state_ids, cand_f, cand_ids, cand_mask, hand_f, hand_mask,
            need_critic=True, detach_actor=self.decouple_value,
        )
        return out["win_logit"]

    def forward(
        self,
        state_f: torch.Tensor,
        state_ids: torch.Tensor,
        cand_f: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
        hand_f: Optional[torch.Tensor] = None,
        hand_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.forward_full(state_f, state_ids, cand_f, cand_ids, cand_mask, hand_f, hand_mask)
        return out["logits"], out["value"]

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def expand_checkpoint_to_v3(
    ckpt: dict,
    *,
    state_dim: Optional[int] = None,
    cand_dim: Optional[int] = None,
    hand_dim: int = 24,
    use_joker_self_attn: bool = True,
    use_hand_attn: bool = True,
    decouple_value: bool = True,
    use_dual_critic: bool = True,
    use_aux_heads: bool = True,
    value_scale_factor: float = 1.0,
    # v6.0 optional deep plastic expansion
    num_state_blocks: Optional[int] = None,
    num_attn_layers: Optional[int] = None,
    use_mid_joker_attn: bool = False,
    use_critic_cand_ids: bool = False,
) -> Tuple[BalatroActorCritic, dict]:
    """Function-preserving warm-start expansion from v1/v2.x -> v3.0 or v3.0 -> v6.0.

    Guarantees `max_abs_diff(actor_logits_new, actor_logits_old) == 0.0` (in fp32)
    and clones Actor's state trunk into the decoupled Critic so Critic starts calibrated.
    """
    old_cfg = dict(ckpt["model_cfg"])
    sd_old = ckpt["model"]
    old_sb = int(old_cfg.get("num_state_blocks", 2))
    old_al = int(old_cfg.get("num_attn_layers", 2))
    old_mja = bool(old_cfg.get("use_mid_joker_attn", False))
    old_cci = bool(old_cfg.get("use_critic_cand_ids", False))
    new_cfg = {
        **old_cfg,
        "state_dim": int(state_dim or old_cfg.get("state_dim", 252)),
        "cand_dim": int(cand_dim or old_cfg.get("cand_dim", 48)),
        "hand_dim": int(hand_dim),
        "use_joker_cross_attn": bool(old_cfg.get("use_joker_cross_attn", True)),
        "use_joker_self_attn": bool(old_cfg.get("use_joker_self_attn", False) or use_joker_self_attn),
        "use_hand_attn": bool(old_cfg.get("use_hand_attn", False) or use_hand_attn),
        "decouple_value": bool(old_cfg.get("decouple_value", False) or decouple_value),
        "use_dual_critic": bool(old_cfg.get("use_dual_critic", False) or use_dual_critic),
        "use_aux_heads": bool(old_cfg.get("use_aux_heads", False) or use_aux_heads),
        "num_state_blocks": max(old_sb, int(num_state_blocks or old_sb)),
        "num_attn_layers": max(old_al, int(num_attn_layers or old_al)),
        "use_mid_joker_attn": bool(old_mja or use_mid_joker_attn),
        "use_critic_cand_ids": bool(old_cci or use_critic_cand_ids),
    }
    m_new = BalatroActorCritic(**new_cfg).eval()
    m_new.zero_init_v3_residuals()
    m_new.zero_init_v6_residuals(
        old_num_state_blocks=old_sb,
        old_num_attn_layers=old_al,
        had_mid_joker_attn=old_mja,
        had_critic_cand_ids=old_cci,
    )
    sd_new = m_new.state_dict()

    with torch.no_grad():
        for k, v in sd_old.items():
            if k not in sd_new:
                continue
            tgt = sd_new[k]
            if tgt.shape == v.shape:
                tgt.copy_(v)
            elif tgt.ndim == 2 and v.ndim == 2 and tgt.shape[0] == v.shape[0] and tgt.shape[1] > v.shape[1]:
                tgt.zero_()
                tgt[:, : v.shape[1]].copy_(v)
            else:
                raise RuntimeError(f"Incompatible tensor shape for {k}: {v.shape} vs {tgt.shape}")

        # If newly enabling decoupled Critic (not yet in sd_old), clone Actor's state trunk weights!
        if new_cfg["decouple_value"] and "v_state_in.weight" not in sd_old:
            for src_pref, dst_pref in (
                ("state_in_norm.", "v_state_in_norm."),
                ("state_in.", "v_state_in."),
                ("state_blocks.", "v_state_blocks."),
            ):
                for k in list(sd_new.keys()):
                    if k.startswith(src_pref):
                        dk = dst_pref + k[len(src_pref) :]
                        if dk in sd_new and sd_new[dk].shape == sd_new[k].shape:
                            sd_new[dk].copy_(sd_new[k])

        # Rescale existing value_head output cleanly when shifting reward_scale (e.g. raw -> /40)
        if abs(value_scale_factor - 1.0) > 1e-9:
            sd_new["value_head.3.weight"].mul_(value_scale_factor)
            sd_new["value_head.3.bias"].mul_(value_scale_factor)

    m_new.load_state_dict(sd_new)
    return m_new, new_cfg
