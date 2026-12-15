#!/usr/bin/env python3
"""High-throughput Masked Candidate-Action PPO (v3.0: P0-P2 upgrades) for Balatro.

Implemented algorithms (all opt-in via CLI flags; 100% backward compatible with v1/v2.x):
  P0-1: Reward-scale normalization (`--reward-scale`), Huber value loss (`--vf-loss huber`),
        optional adaptive `ret_std` value clipping, separate Actor & Critic AdamW optimizers
        with independent gradient clipping (`actor_gn` / `critic_gn`), Critic-only warmup
        (`--critic-warmup-updates`), Dual-Head Critic exact-BCE `p_win` (`--win-bce-coef`),
        and automatic `value_head` rescaling (`reward_scale / prev_reward_scale`).
  P0-2: Long-horizon credit assignment (`--rollout-len 128`, `--gae-lambda 0.985`, `--gamma 0.999`).
  P0-3: Ante-graded early-death penalty (`--early-loss-scale`) & reroll penalty control (`--reroll-penalty`).
  P1-4: Online continuous blind-scale auto-curriculum (`--scale-start`, `--scale-target`,
        `--scale-step`, `--scale-promote-wr`) + per-group multi-stake replay mixing (`--replay-frac`).
        ALL `dev`/`val`/`test` evaluations strictly use untouched vanilla `1.0.1o-FULL` scaling!
  P1-5: Same-seed parallel group rollouts (`--seed-group-size 4`) + leave-one-out RLOO / GRPO
        outcome advantage mixing (`--grpo-coef`), training-only with zero test-seed leakage.
  P1-6: Pivotal-seed ReST / Self-Imitation Learning ring buffer (`--sil-coef`, `--sil-cap`) with
        inverse-group-win-rate difficulty weighting and focal anti-collapse gating.
  P2-8: Zero-diff `v2.1 -> v3.0` upgrade (`--upgrade-v3`: Joker self-attn, Hand-card cross-attn,
        decoupled Critic trunk gradient firewall, Dual-Critic, and 3 dense per-step aux heads).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.balatro_net import BalatroActorCritic, expand_checkpoint_to_v3
from training.continuous_ctrl import (
    ContinuousCtrlState,
    blend_state_dicts,
    compute_online_knobs,
    evaluate_confirmation_gate,
    step_kl_adaptive_lr,
)
from training.macro_ei import BalatroMacroEI
from training.macro_mc import BalatroMacroMCTracker
from training.eval_policy import audit_policy_behavior, evaluate_policy
from training.vec_ctypes import BalatroVecEnv


def select_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_amp(device: torch.device, mode: str = "auto"):
    """Return (amp_ctx, grad_scaler_or_None, use_amp_bool, label)."""
    if mode == "none" or device.type == "cpu":
        return torch.autocast(device_type="cpu", enabled=False), None, False, "fp32"
    if device.type == "cuda":
        has_native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
        if mode == "bf16" or (mode == "auto" and has_native_bf16):
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16), None, True, "cuda-bf16"
        scaler = torch.amp.GradScaler("cuda")
        return torch.autocast(device_type="cuda", dtype=torch.float16), scaler, True, "cuda-fp16"
    if device.type == "mps":
        dt = torch.float16 if mode == "fp16" else torch.bfloat16
        return torch.autocast(device_type="mps", dtype=dt), None, True, f"mps-{'fp16' if dt == torch.float16 else 'bf16'}"
    return torch.autocast(device_type="cpu", enabled=False), None, False, "fp32"


def compute_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    t_len, n_envs = rewards.shape
    adv = torch.zeros((t_len, n_envs), dtype=torch.float32, device=rewards.device)
    last_gae = torch.zeros((n_envs,), dtype=torch.float32, device=rewards.device)
    for t in reversed(range(t_len)):
        next_non_term = 1.0 - dones[t]
        next_val = last_value if t == t_len - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * next_non_term - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_term * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


class PivotalSILBuffer:
    """Compact fp16-backed ring buffer storing winning transitions from pivotal (mixed-outcome) seeds."""

    def __init__(
        self,
        capacity: int,
        state_dim: int,
        state_ids_dim: int,
        max_cands: int,
        cand_dim: int,
        max_hand: int,
        hand_dim: int,
        uniform_weights: bool = False,
    ) -> None:
        self.capacity = max(512, int(capacity))
        self.uniform_weights = bool(uniform_weights)
        self.sf = np.zeros((self.capacity, state_dim), dtype=np.float16)
        self.si = np.zeros((self.capacity, state_ids_dim), dtype=np.int32)
        self.cf = np.zeros((self.capacity, max_cands, cand_dim), dtype=np.float16)
        self.ci = np.zeros((self.capacity, max_cands), dtype=np.int32)
        self.cm = np.zeros((self.capacity, max_cands), dtype=np.uint8)
        self.hf = np.zeros((self.capacity, max_hand, hand_dim), dtype=np.float16)
        self.hm = np.zeros((self.capacity, max_hand), dtype=np.uint8)
        self.act = np.zeros((self.capacity,), dtype=np.int64)
        self.wt = np.zeros((self.capacity,), dtype=np.float32)
        self.size = 0
        self.pos = 0
        self.total_added = 0
        self.pivotal_eps = 0
        self._cdf: Optional[np.ndarray] = None

    def push_episode(
        self,
        frames: List[tuple],
        weight: float,
        keep_prob: float,
        rng: np.random.Generator,
        is_pivotal: bool = False,
        late_boost: float = 1.0,
    ) -> int:
        if not frames or weight <= 0.0:
            return 0
        if keep_prob < 1.0:
            sel = rng.random(len(frames)) < keep_prob
            chosen = [f for f, k in zip(frames, sel) if k]
        else:
            chosen = frames
        if not chosen:
            return 0
        if is_pivotal:
            self.pivotal_eps += 1
        w = float(weight)
        lb = float(late_boost)
        for sf, si, cf, ci, cm, hf, hm, act in chosen:
            i = self.pos
            self.sf[i] = sf
            self.si[i] = si
            self.cf[i] = cf
            self.ci[i] = ci
            self.cm[i] = cm
            self.hf[i] = hf
            self.hm[i] = hm
            self.act[i] = act
            # v4.3: sf[7] = ante / 8.0 -> >= 0.62 corresponds strictly to Ante 5..8 late-game decisions
            self.wt[i] = (w * lb) if (lb > 1.0 and sf.shape[0] > 7 and float(sf[7]) >= 0.62) else w
            self.pos = (i + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1
            self.total_added += 1
        self._cdf = None
        return len(chosen)

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        if self.uniform_weights:
            idx = rng.integers(0, self.size, size=batch_size)
        else:
            if self._cdf is None:
                w = self.wt[: self.size].astype(np.float64)
                wsum = w.sum()
                if wsum <= 0.0:
                    self._cdf = np.empty(0, dtype=np.float64)
                else:
                    cdf = np.cumsum(w)
                    cdf /= cdf[-1]
                    cdf[-1] = 1.0
                    self._cdf = cdf
            if self._cdf.size == 0:
                idx = rng.integers(0, self.size, size=batch_size)
            else:
                idx = np.searchsorted(self._cdf, rng.random(batch_size), side="right")
                np.clip(idx, 0, self.size - 1, out=idx)
        return (
            torch.from_numpy(self.sf[idx].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(self.si[idx]).to(device, non_blocking=True),
            torch.from_numpy(self.cf[idx].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(self.ci[idx]).to(device, non_blocking=True),
            torch.from_numpy(self.cm[idx]).to(device, non_blocking=True),
            torch.from_numpy(self.hf[idx].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(self.hm[idx]).to(device, non_blocking=True),
            torch.from_numpy(self.act[idx]).to(device, non_blocking=True),
            torch.from_numpy(self.wt[idx]).to(device, non_blocking=True),
        )


def build_curriculum_arrays(
    num_envs: int,
    stake: int,
    cur_scale: float,
    replay_frac: float,
    group_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign `(stakes, scales, is_replay)` **per seed group** so same-seed GRPO compares apples-to-apples."""
    g = max(1, int(group_size))
    n_groups = max(1, (num_envs + g - 1) // g)
    stakes = np.full((num_envs,), int(stake), dtype=np.int32)
    scales = np.full((num_envs,), float(cur_scale) if cur_scale > 0.0 else 0.0, dtype=np.float64)
    is_replay = np.zeros((num_envs,), dtype=bool)

    if replay_frac <= 0.0 or (stake <= 1 and cur_scale <= 1.15):
        return stakes, scales, is_replay

    # Build replay menu: prior cleared stakes (exact vanilla scale=0) + slightly lower scale tiers
    menu: List[Tuple[int, float]] = []
    for st in range(max(1, stake - 2), stake):
        menu.append((st, 0.0))
    if cur_scale > 1.25:
        menu.append((stake, max(1.0, round(cur_scale - 0.4, 3))))
        menu.append((stake, max(1.0, round(cur_scale - 0.2, 3))))
    if not menu:
        return stakes, scales, is_replay

    n_rep_g = min(max(1, int(round(n_groups * replay_frac))), max(1, n_groups // 2))
    # Place replay groups at the tail so head groups always track target stake/scale cleanly
    for rg_i in range(n_rep_g):
        grp = n_groups - 1 - rg_i
        st_m, sc_m = menu[rg_i % len(menu)]
        lo = grp * g
        hi = min(num_envs, lo + g)
        stakes[lo:hi] = st_m
        scales[lo:hi] = sc_m
        is_replay[lo:hi] = True
    return stakes, scales, is_replay


def build_hard_seed_mask(
    num_envs: int,
    is_replay: np.ndarray,
    hard_seed_frac: float,
    group_size: int,
) -> Tuple[np.ndarray, int, int]:
    """Partition `[hard_lo_grp, hard_hi_grp)` immediately before tail replay groups for Hard-Seed Replay."""
    is_hard = np.zeros((num_envs,), dtype=bool)
    if hard_seed_frac <= 0.0:
        return is_hard, 0, 0
    g = max(1, int(group_size))
    n_groups = max(1, (num_envs + g - 1) // g)
    rep_idxs = np.nonzero(is_replay)[0]
    hard_hi_grp = (int(rep_idxs[0]) // g) if rep_idxs.size > 0 else n_groups
    if hard_hi_grp < 2:
        return is_hard, 0, 0
    n_hard_g = min(max(1, int(round(n_groups * hard_seed_frac))), hard_hi_grp // 2)
    hard_lo_grp = hard_hi_grp - n_hard_g
    lo = hard_lo_grp * g
    hi = min(num_envs, hard_hi_grp * g)
    is_hard[lo:hi] = True
    return is_hard, hard_lo_grp, hard_hi_grp


def save_ckpt(
    path: Path,
    model: BalatroActorCritic,
    actor_opt: torch.optim.Optimizer,
    model_cfg: dict,
    meta: dict,
    critic_opt: Optional[torch.optim.Optimizer] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    payload = {
        "model": model.state_dict(),
        "optimizer": actor_opt.state_dict(),
        "model_cfg": model_cfg,
        "meta": meta,
    }
    if critic_opt is not None:
        payload["critic_optimizer"] = critic_opt.state_dict()
    torch.save(payload, tmp)
    tmp.replace(path)


def run_bc_warmstart(
    model: BalatroActorCritic,
    env: BalatroVecEnv,
    device: torch.device,
    args: argparse.Namespace,
    log_f,
) -> None:
    if args.bc_updates <= 0:
        return
    opt = torch.optim.AdamW(model.parameters(), lr=args.bc_lr, weight_decay=1e-4)
    n = env.num_envs
    t_len = args.rollout_len
    amp_ctx, bc_scaler, _, _ = resolve_amp(device, getattr(args, "amp", "auto"))

    buf_sf = np.zeros((t_len, n, env.state_dim), dtype=np.float32)
    buf_si = np.zeros((t_len, n, env.state_ids_dim), dtype=np.int32)
    buf_cf = np.zeros((t_len, n, env.max_cands, env.cand_dim), dtype=np.float32)
    buf_ci = np.zeros((t_len, n, env.max_cands), dtype=np.int32)
    buf_cm = np.zeros((t_len, n, env.max_cands), dtype=np.uint8)
    buf_hf = np.zeros((t_len, n, env.max_hand_tokens, env.hand_feat_dim), dtype=np.float32)
    buf_hm = np.zeros((t_len, n, env.max_hand_tokens), dtype=np.uint8)
    buf_act = np.zeros((t_len, n), dtype=np.int64)
    buf_rew = np.zeros((t_len, n), dtype=np.float32)
    buf_done = np.zeros((t_len, n), dtype=np.float32)

    t0 = time.perf_counter()
    env.reset()
    total_bc_steps = 0
    print(f"=== BC Warm-Start: {args.bc_updates} updates x {t_len * n} steps ===")
    for upd in range(1, args.bc_updates + 1):
        for t in range(t_len):
            buf_sf[t] = env.state_f
            buf_si[t] = env.state_ids
            buf_cf[t] = env.cand_f
            buf_ci[t] = env.cand_ids
            buf_cm[t] = env.cand_mask
            buf_hf[t] = env.hand_f
            buf_hm[t] = env.hand_mask
            ha = env.heuristic_actions()
            buf_act[t] = ha
            env.step(ha)
            buf_rew[t] = env.rewards * args.reward_scale
            buf_done[t] = env.dones.astype(np.float32)
        total_bc_steps += t_len * n

        ret = np.zeros_like(buf_rew)
        running = np.zeros((n,), dtype=np.float32)
        for t in reversed(range(t_len)):
            running = buf_rew[t] + args.gamma * (1.0 - buf_done[t]) * running
            ret[t] = running

        bs = t_len * n
        sf = torch.from_numpy(buf_sf).view(bs, env.state_dim).to(device)
        si = torch.from_numpy(buf_si).view(bs, env.state_ids_dim).to(device)
        cf = torch.from_numpy(buf_cf).view(bs, env.max_cands, env.cand_dim).to(device)
        ci = torch.from_numpy(buf_ci).view(bs, env.max_cands).to(device)
        cm = torch.from_numpy(buf_cm).view(bs, env.max_cands).to(device)
        hf = torch.from_numpy(buf_hf).view(bs, env.max_hand_tokens, env.hand_feat_dim).to(device)
        hm = torch.from_numpy(buf_hm).view(bs, env.max_hand_tokens).to(device)
        act = torch.from_numpy(buf_act).view(bs).to(device)
        rt = torch.from_numpy(ret).view(bs).to(device)

        model.train()
        ce_sum, vf_sum, acc_sum, cnt = 0.0, 0.0, 0.0, 0
        mb = args.minibatch_size
        for _ in range(args.bc_epochs):
            perm = torch.randperm(bs, device=device)
            for start in range(0, bs, mb):
                idx = perm[start : start + mb]
                with amp_ctx:
                    logits, val = model(sf[idx], si[idx], cf[idx], ci[idx], cm[idx], hf[idx], hm[idx])
                ce = F.cross_entropy(logits, act[idx])
                vf = F.smooth_l1_loss(val, rt[idx], beta=args.huber_delta)
                loss = ce + 0.25 * vf
                opt.zero_grad(set_to_none=True)
                if bc_scaler is not None:
                    bc_scaler.scale(loss).backward()
                    bc_scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    bc_scaler.step(opt)
                    bc_scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                ce_sum += float(ce.item())
                vf_sum += float(vf.item())
                acc_sum += float((logits.argmax(dim=-1) == act[idx]).float().mean().item())
                cnt += 1

        if upd == 1 or upd % 5 == 0 or upd == args.bc_updates:
            dt = time.perf_counter() - t0
            rec = {
                "phase": "bc",
                "upd": upd,
                "steps": total_bc_steps,
                "ce": round(ce_sum / cnt, 4),
                "acc": round(acc_sum / cnt, 4),
                "vf": round(vf_sum / cnt, 4),
                "sec": round(dt, 1),
            }
            print(
                f"[BC {upd:3d}/{args.bc_updates}] steps={total_bc_steps:,} "
                f"ce={rec['ce']:.4f} acc={rec['acc']:.4f} vf={rec['vf']:.4f} ({dt:.1f}s)",
                flush=True,
            )
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("results/rl_runs/white_stake_ppo"))
    ap.add_argument("--deck", type=str, default="red")
    ap.add_argument("--stake", type=int, default=1)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 8))
    ap.add_argument("--rollout-len", type=int, default=64)
    ap.add_argument("--total-steps", type=int, default=20_000_000)
    ap.add_argument("--max-minutes", type=float, default=200.0)
    ap.add_argument("--target-win-rate", type=float, default=0.80)

    # Model architecture (v1/v2.x/v3.0)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--item-emb-dim", type=int, default=32)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--num-attn-layers", type=int, default=2)
    ap.add_argument("--use-joker-cross-attn", action="store_true")
    ap.add_argument("--upgrade-v3", action="store_true", help="Zero-diff expand model/checkpoint to v3.0 (joker self-attn, hand attn, decoupled Critic, dual-head BCE, aux heads)")
    ap.add_argument("--upgrade-v6", action="store_true", help="v6.0: Zero-diff deep plastic expansion (4 Actor/Critic ResBlocks, 6 Cand attn layers, 2-hop Joker attn, Shop-ID-aware Critic)")
    ap.add_argument("--new-layer-lr-mult", type=float, default=1.0, help="v6.0: Two-speed plasticity LR multiplier for newly added v6.0 residual layers (decays smoothly to 1.0 over 120M steps)")
    ap.add_argument("--auto-hand-order", type=int, default=1, choices=[0, 1])

    # Optional BC warm-start + annealing KL anchor
    ap.add_argument("--bc-updates", type=int, default=0)
    ap.add_argument("--bc-epochs", type=int, default=2)
    ap.add_argument("--bc-lr", type=float, default=6e-4)
    ap.add_argument("--bc-kl-coef", type=float, default=0.05)
    ap.add_argument("--bc-kl-decay-frac", type=float, default=0.25)

    # PPO hyperparams (P0)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--critic-lr-mult", type=float, default=1.5, help="Critic LR = lr * critic_lr_mult")
    ap.add_argument("--critic-warmup-updates", type=int, default=0, help="Updates stepping ONLY Critic before Actor moves")
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-coef", type=float, default=0.2)
    ap.add_argument("--dual-clip", type=float, default=0.0, help="v5.1: Dual-Clip PPO lower bound on negative advantages (e.g. 2.0; 0 disables)")
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--vf-loss", type=str, default="mse", choices=["mse", "huber"])
    ap.add_argument("--huber-delta", type=float, default=1.0)
    ap.add_argument("--vf-clip", type=float, default=-1.0, help="<0: legacy 4*clip_coef; 0: off; >0: vf_clip * ret_std")
    ap.add_argument("--win-bce-coef", type=float, default=0.25, help="Dual-critic terminal win-prob BCE weight")
    ap.add_argument("--aux-coef", type=float, default=0.05, help="Dense per-step Actor aux loss weight")
    ap.add_argument("--ent-start", type=float, default=0.018)
    ap.add_argument("--ent-end", type=float, default=0.004)
    ap.add_argument("--ent-cap", type=float, default=0.0, help="If >0, dampen ent_coef when batch entropy exceeds cap")
    ap.add_argument("--ppo-epochs", type=int, default=3)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--critic-max-grad-norm", type=float, default=1.0)

    # Rewards & normalization (P0-1 + P0-3)
    ap.add_argument("--win-reward", type=float, default=12.0)
    ap.add_argument("--loss-reward", type=float, default=-1.0)
    ap.add_argument("--early-loss-scale", type=float, default=0.0, help="Extra loss penalty per Ante below 5")
    ap.add_argument("--reroll-penalty", type=float, default=0.0, help="Penalty on RerollShop (0.0 allows deep late rerolls)")
    ap.add_argument("--shop-loop-penalty", type=float, default=-0.002)
    ap.add_argument("--unused-hand-bonus", type=float, default=0.03)
    ap.add_argument("--interest-scale", type=float, default=0.015, help="Per-$1 interest shaping (0.0 in v3.2 stops hoarding cash into death!)")
    ap.add_argument("--hoard-death-penalty", type=float, default=0.0, help="Penalty per unspent $1 on loss only (0.25x for Bull/Bootstraps)")
    ap.add_argument("--reward-scale", type=float, default=1.0, help="Multiply all env rewards before GAE (e.g. 0.025 = /40)")

    # P1-4: Online continuous blind-scale curriculum + multi-stake replay mixing (TRAINING ONLY!)
    ap.add_argument("--scale-start", type=float, default=0.0, help="0 disables override (exact vanilla); else 1.0=1x, 2.0=2x, 3.0=4x")
    ap.add_argument("--scale-target", type=float, default=0.0, help="Target scale level for auto-curriculum")
    ap.add_argument("--scale-step", type=float, default=0.20, help="Increment cur_scale by this on promotion")
    ap.add_argument("--scale-promote-wr", type=float, default=0.45, help="Rolling target-tier train_wr to raise cur_scale")
    ap.add_argument("--scale-min-eps", type=int, default=128, help="Min finished target-tier episodes before promoting scale")
    ap.add_argument("--replay-frac", type=float, default=0.0, help="Fraction of seed groups running easier replay stakes/scales")

    # P1-5 & P1-6: Same-seed group RLOO/GRPO + Pivotal-Seed ReST/SIL replay
    ap.add_argument("--seed-group-size", type=int, default=1, help="Parallel envs sharing each training seed (e.g. 4)")
    ap.add_argument("--grpo-coef", type=float, default=0.0, help="Same-seed leave-one-out RLOO outcome advantage weight")
    ap.add_argument("--sil-coef", type=float, default=0.0, help="Focal-gated pivotal-seed ReST/SIL loss weight")
    ap.add_argument("--sil-cap", type=int, default=24576, help="Max winning transitions in ReST ring buffer")
    ap.add_argument("--sil-mb", type=int, default=256, help="SIL batch size per PPO minibatch")

    # v4.0/v4.1/v4.3: Per-phase closed-loop entropy targeting, auto immature column boost, rare-macro exploration, EMA & GPU speedups
    ap.add_argument("--phase-ent", action="store_true", help="Independent per-phase entropy controllers for PreBlind/Blind/Shop/Pack")
    ap.add_argument("--phase-ent-targets", type=str, default="0.11,0.46,0.40,0.36", help="Comma-separated multi-choice target entropy for PreBlind,Blind,Shop,Pack")
    ap.add_argument("--phase-ent-end-scale", type=float, default=1.0, help="v4.1: linearly anneal phase-ent targets from 1.0x to this scale over frac in [0.3, 1.0]")
    ap.add_argument("--new-col-lr-mult", type=float, default=1.0, help="Effective step multiplier for immature newly expanded tail columns (norm < 0.20, Actor & Critic)")
    ap.add_argument("--rare-macro-eps", type=float, default=0.0, help="v4.1: training-only unbiased off-policy IS exploration floor for Director's Cut ($25+) and RerollBoss (scary boss)")
    ap.add_argument("--rare-macro-decay-frac", type=float, default=1.0, help="v4.3: linearly decay rare-macro-eps to 0 by this round frac (1.0 = constant)")
    ap.add_argument("--keep-optim-warmup", type=int, default=8, help="Linear LR warmup updates (0.2x->1.0x) when --keep-optim is set")
    ap.add_argument("--sil-late-boost", type=float, default=1.0, help="v4.3: sampling weight multiplier for Ante 5-8 frames inside Pivotal SIL buffer")
    ap.add_argument("--aux-buf-every", type=int, default=1, help="v4.3: run SIL/outcome auxiliary forward passes every K minibatches (cuts redundant GPU work)")
    ap.add_argument("--min-early-stop-frac", type=float, default=0.0, help="v4.3: minimum round frac before dev >= target_win_rate early-stop is allowed")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="v4.3/v4.5: Polyak EMA decay or Cosine-Tail SWA (when --ema-start-frac > 0) saved to ema.pt (0 disables)")
    ap.add_argument("--ema-start-frac", type=float, default=0.0, help="v4.5: if >0 (e.g. 0.50), accumulate exact equal-weight Cosine-Tail SWA starting at this round frac instead of step-0 EMA")
    ap.add_argument("--compile", action="store_true", help="v4.3: enable torch.compile on CUDA hot paths for ~1.5-2x GPU speedup")

    # v4.4: Training-only Ante 5-8 Hard-Seed Replay (G-aligned groups, strict seed >= 1e9 isolation)
    ap.add_argument("--hard-seed-frac", type=float, default=0.0, help="Fraction of env groups replaying hard training seeds (Ante >= min_ante losses)")
    ap.add_argument("--hard-seed-min-ante", type=int, default=5, help="Minimum terminal Ante on loss to enqueue a training seed into hard-seed bank")
    ap.add_argument("--hard-seed-pool-in", type=Path, default=None, help="Optional JSON file of prior-round training hard seeds (>= 1e9) to warm-start")
    ap.add_argument("--hard-seed-pool-out", type=Path, default=None, help="Optional JSON output path to persist unsolved training hard seeds for next round")

    # v5.0: Continuous Single-Session Adaptive RL (eliminates multi-round restarts, buffer wipes, and Groundhog-Day rollbacks!)
    ap.add_argument("--continuous-confirm-steps", type=int, default=0, help="v5.0: if >0 (e.g. 24000000), run single continuous session with in-loop val+audit confirmation, Window-Tail SWA, and online Greedy Soup every K steps")
    ap.add_argument("--kl-target", type=float, default=0.0, help="v5.0: if >0 (e.g. 0.0085), use KL-target adaptive LR instead of fixed cosine sawtooth")
    ap.add_argument("--lr-max", type=float, default=6.0e-5, help="v5.0: upper LR clamp for KL-target adaptive controller")
    ap.add_argument("--val-seeds", type=int, default=1024, help="v5.0: disjoint val confirmation seeds inside continuous loop")
    ap.add_argument("--val-seed-offset", type=int, default=820_000, help="v5.0: disjoint val confirmation seed offset")
    ap.add_argument("--audit-seeds", type=int, default=512, help="v5.0: disjoint diagnostic audit seeds (850k+) inside continuous loop")
    ap.add_argument("--audit-seed-offset", type=int, default=850_000, help="v5.0: disjoint diagnostic audit seed offset")
    ap.add_argument("--confirm-target-wr", type=float, default=0.60, help="v5.0: val confirmation gate to promote to next Stake")
    ap.add_argument("--summary-json", type=Path, default=None, help="v5.0: optional gauntlet_summary.json path updated live at each confirmation")
    ap.add_argument("--top-best-prefix", type=Path, default=None, help="v5.0: optional prefix (e.g. out/stake4_black) to mirror *_best.pt and *_best_w.pt live")
    ap.add_argument("--best-val-out", type=Path, default=None, help="v5.0: optional path to save best confirmed val checkpoint (e.g. s_dir/best_val.pt)")

    # v5.1: Full-Episode Same-Seed Group-Relative Macro-MC GRPO (ported & adapted from STS2 v6.5-v6.9)
    ap.add_argument("--macro-mc", action="store_true", help="v5.1: enable full-episode non-combat Macro-MC + waited G-group counterfactual GRPO updates")
    ap.add_argument("--macro-mc-grpo-weight", type=float, default=0.65, help="v5.1: blend weight on within-seed group counterfactual advantage in Macro-MC")
    ap.add_argument("--macro-mc-lr-scale", type=float, default=0.25, help="v5.1: gentle LR multiplier for eager Macro-MC step")
    ap.add_argument("--macro-mc-min-batch", type=int, default=512, help="v5.1: minimum ready macro transitions before firing a Macro-MC update")
    ap.add_argument("--macro-mc-max-batch", type=int, default=2048, help="v5.1: minibatch size per eager Macro-MC step")
    ap.add_argument("--macro-mc-max-steps", type=int, default=1, help="v5.2: max eager Macro-MC steps per fired update")
    ap.add_argument("--macro-mc-max-wait", type=int, default=4, help="v5.1: max PPO updates to wait for all G same-seed siblings before flushing group")
    ap.add_argument("--macro-mc-every", type=int, default=1, help="v5.2: fire eager Macro-MC step every K PPO updates (2 keeps KL gentle & groups crisp)")

    # v6.1: Local-optimum habit breakers (Forced Counterfactual G=8 Branching + Training-Time Macro-EI)
    ap.add_argument("--forced-branch-prob", type=float, default=0.0, help="v6.1: prob for 2 of G=8 siblings to force a counterfactual PreBlind/Shop branch (judged strictly by same-seed Macro-MC GRPO)")
    ap.add_argument("--macro-ei", action="store_true", help="v6.1: enable training-time Counterfactual Macro Expert Iteration via deterministic engine cloning (eval stays 100% pure NN!)")
    ap.add_argument("--macro-ei-every", type=int, default=12, help="v6.1: collect counterfactual Macro-EI branch overrides every K PPO updates")
    ap.add_argument("--macro-ei-roots", type=int, default=8, help="v6.1: number of live training macro roots evaluated per Macro-EI collection")
    ap.add_argument("--macro-ei-branches", type=int, default=4, help="v6.1: number of distinct candidate branches compared per root (branch 0 = greedy habit)")
    ap.add_argument("--macro-ei-rollouts", type=int, default=6, help="v6.1: paired policy continuation rollouts per (root, branch)")
    ap.add_argument("--macro-ei-horizon", type=int, default=80, help="v6.1: continuation horizon H (plus Critic V(s_H) tail) per Macro-EI branch")
    ap.add_argument("--macro-ei-coef", type=float, default=0.035, help="v6.1: trust-region-gated distillation loss weight on verified Macro-EI overrides")
    ap.add_argument("--macro-ei-z", type=float, default=1.5, help="v6.1: minimum statistical z-score (gain / SE_diff) to accept a Macro-EI override")
    ap.add_argument("--macro-ei-min-gain", type=float, default=0.035, help="v6.1: minimum scaled return gain over greedy habit to accept a Macro-EI override")

    # Eval / checkpointing (strictly disjoint seeds from training!)
    ap.add_argument("--train-seed-base", type=int, default=1)
    ap.add_argument("--dev-seeds", type=int, default=256)
    ap.add_argument("--dev-seed-offset", type=int, default=800_000)
    ap.add_argument("--test-seeds", type=int, default=1024)
    ap.add_argument("--test-seed-offset", type=int, default=900_000)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--resume-weights-only", action="store_true")
    ap.add_argument("--keep-optim", action="store_true", help="Restore Actor/Critic AdamW momentum when resuming matching arch")
    ap.add_argument("--reset-best", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--amp", type=str, default="auto", choices=["auto", "bf16", "fp16", "none"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed + 1337)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = select_device(args.device)
    amp_ctx, ppo_scaler, use_bf16, amp_label = resolve_amp(device, args.amp)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2)
    )

    env = BalatroVecEnv(
        num_envs=args.num_envs,
        num_threads=args.threads,
        base_seed=args.train_seed_base,
        deck=args.deck,
        stake=args.stake,
        auto_reset=True,
    )
    env.set_rewards(
        win_reward=args.win_reward,
        loss_reward=args.loss_reward,
        unused_hand_bonus=args.unused_hand_bonus,
        interest_cashout_scale=args.interest_scale,
        shop_loop_penalty=args.shop_loop_penalty,
        early_loss_scale=args.early_loss_scale,
        reroll_penalty=args.reroll_penalty,
        hoard_death_penalty_scale=args.hoard_death_penalty,
    )
    env.set_auto_hand_order(bool(args.auto_hand_order))

    if args.seed_group_size > 1:
        env.set_seed_group_size(args.train_seed_base, args.seed_group_size)

    cur_scale = float(args.scale_start) if args.scale_start > 0.0 else 0.0
    scale_target = float(args.scale_target) if args.scale_target > 0.0 else cur_scale
    if cur_scale > 0.0:
        scale_target = max(cur_scale, scale_target)
    env_stakes, env_scales, is_replay_env = build_curriculum_arrays(
        args.num_envs, args.stake, cur_scale, args.replay_frac, args.seed_group_size
    )
    if cur_scale > 0.0 or args.replay_frac > 0.0:
        env.set_env_configs(env_stakes, env_scales)

    resumed_ck = None
    if args.resume and args.resume.exists():
        resumed_ck = torch.load(args.resume, map_location="cpu", weights_only=False)

    start_step = 0
    best_dev_wr = -1.0
    best_dev_ante = -1.0
    if resumed_ck is not None:
        prev_rs = float(resumed_ck.get("meta", {}).get("reward_scale", 1.0))
        val_scale_factor = float(args.reward_scale) / max(1e-8, prev_rs)
        old_cfg = dict(resumed_ck["model_cfg"])
        want_v6 = bool(args.upgrade_v6)
        need_expand_v3 = (args.upgrade_v3 or want_v6) and not (
            old_cfg.get("use_joker_self_attn")
            and old_cfg.get("use_hand_attn")
            and old_cfg.get("decouple_value")
            and old_cfg.get("use_dual_critic")
            and old_cfg.get("use_aux_heads")
        )
        need_expand_v6 = want_v6 and not (
            int(old_cfg.get("num_state_blocks", 2)) >= 4
            and int(old_cfg.get("num_attn_layers", 2)) >= 6
            and bool(old_cfg.get("use_mid_joker_attn", False))
            and bool(old_cfg.get("use_critic_cand_ids", False))
        )
        if need_expand_v3 or need_expand_v6 or old_cfg.get("state_dim") != env.state_dim or old_cfg.get("cand_dim") != env.cand_dim:
            model, model_cfg = expand_checkpoint_to_v3(
                resumed_ck,
                state_dim=env.state_dim,
                cand_dim=env.cand_dim,
                hand_dim=env.hand_feat_dim,
                use_joker_self_attn=bool(args.upgrade_v3 or want_v6 or old_cfg.get("use_joker_self_attn", False)),
                use_hand_attn=bool(args.upgrade_v3 or want_v6 or old_cfg.get("use_hand_attn", False)),
                decouple_value=bool(args.upgrade_v3 or want_v6 or old_cfg.get("decouple_value", False)),
                use_dual_critic=bool(args.upgrade_v3 or want_v6 or old_cfg.get("use_dual_critic", False)),
                use_aux_heads=bool(args.upgrade_v3 or want_v6 or old_cfg.get("use_aux_heads", False)),
                value_scale_factor=val_scale_factor,
                num_state_blocks=4 if want_v6 else None,
                num_attn_layers=6 if want_v6 else None,
                use_mid_joker_attn=want_v6,
                use_critic_cand_ids=want_v6,
            )
            model = model.to(device)
            exp_lbl = "v6-expand" if want_v6 else "v3-expand"
            print(
                f"[{exp_lbl}] Zero-diff expanded checkpoint -> params={model.param_count():,} "
                f"(sb={model_cfg.get('num_state_blocks', 2)}, al={model_cfg.get('num_attn_layers', 2)}, "
                f"midJ={model_cfg.get('use_mid_joker_attn', False)}, cID={model_cfg.get('use_critic_cand_ids', False)}, "
                f"val_scale={val_scale_factor:.4f})",
                flush=True,
            )
        else:
            model_cfg = old_cfg
            model = BalatroActorCritic(**model_cfg).to(device)
            model.load_state_dict(resumed_ck["model"])
            if abs(val_scale_factor - 1.0) > 1e-6:
                with torch.no_grad():
                    model.value_head[3].weight.mul_(val_scale_factor)
                    model.value_head[3].bias.mul_(val_scale_factor)
                print(f"[val-rescale] Rescaled value_head by {val_scale_factor:.4f} (prev_rs={prev_rs} -> {args.reward_scale})", flush=True)
        if not args.resume_weights_only:
            start_step = int(resumed_ck.get("meta", {}).get("global_step", 0))
        if not args.reset_best:
            best_dev_wr = float(resumed_ck.get("meta", {}).get("best_dev_wr", -1.0))
            best_dev_ante = float(resumed_ck.get("meta", {}).get("best_dev_ante", -1.0))
    else:
        want_v6 = bool(args.upgrade_v6)
        model_cfg = {
            "state_dim": env.state_dim,
            "cand_dim": env.cand_dim,
            "vocab_size": env.vocab_size,
            "d_model": args.d_model,
            "item_emb_dim": args.item_emb_dim,
            "num_heads": args.num_heads,
            "num_attn_layers": max(args.num_attn_layers, 6) if want_v6 else args.num_attn_layers,
            "use_joker_cross_attn": bool(args.use_joker_cross_attn or args.upgrade_v3 or want_v6),
            "hand_dim": env.hand_feat_dim,
            "use_joker_self_attn": bool(args.upgrade_v3 or want_v6),
            "use_hand_attn": bool(args.upgrade_v3 or want_v6),
            "decouple_value": bool(args.upgrade_v3 or want_v6),
            "use_dual_critic": bool(args.upgrade_v3 or want_v6),
            "use_aux_heads": bool(args.upgrade_v3 or want_v6),
            "num_state_blocks": 4 if want_v6 else 2,
            "use_mid_joker_attn": want_v6,
            "use_critic_cand_ids": want_v6,
        }
        model = BalatroActorCritic(**model_cfg).to(device)

    actor_params = list(model.actor_parameters())
    critic_params = list(model.critic_parameters())
    cp_prefs = model._critic_module_prefixes()
    v6_prefs = model.v6_new_module_prefixes()
    use_v6_lr = float(args.new_layer_lr_mult) > 1.001
    a_base, a_new, c_base, c_new = [], [], [], []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_crit = pname.startswith(cp_prefs)
        is_v6n = use_v6_lr and pname.startswith(v6_prefs)
        if is_crit:
            (c_new if is_v6n else c_base).append(param)
        else:
            (a_new if is_v6n else a_base).append(param)
    a_groups: List[Dict[str, object]] = [{"params": a_base, "lr": args.lr, "is_v6_new": False}]
    if a_new:
        a_groups.append({"params": a_new, "lr": args.lr * float(args.new_layer_lr_mult), "is_v6_new": True})
    c_groups: List[Dict[str, object]] = [{"params": c_base, "lr": args.lr * args.critic_lr_mult, "is_v6_new": False}]
    if c_new:
        c_groups.append({"params": c_new, "lr": args.lr * args.critic_lr_mult * float(args.new_layer_lr_mult), "is_v6_new": True})
    if a_new or c_new:
        n_an = sum(p.numel() for p in a_new)
        n_cn = sum(p.numel() for p in c_new)
        print(
            f"[v6-plasticity] Two-speed LR enabled: new_layer_lr_mult={args.new_layer_lr_mult:.2f}x "
            f"(new_actor={n_an:,} params, new_critic={n_cn:,} params)",
            flush=True,
        )
    opt_kwargs: Dict[str, object] = {"eps": 1e-5, "weight_decay": 1e-4}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    try:
        actor_opt = torch.optim.AdamW(a_groups, **opt_kwargs)
        critic_opt = torch.optim.AdamW(c_groups, **opt_kwargs)
    except (TypeError, RuntimeError):
        opt_kwargs.pop("fused", None)
        actor_opt = torch.optim.AdamW(a_groups, **opt_kwargs)
        critic_opt = torch.optim.AdamW(c_groups, **opt_kwargs)

    # v4.3: optional torch.compile on CUDA hot paths (raw `model` remains untouched for clean state_dict/ckpt saving!)
    fn_roll = model
    fn_full = model.forward_full
    fn_logits = model.forward_logits
    fn_win = model.forward_win_logit
    compiled_ok = False
    if args.compile and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            fn_roll = torch.compile(model, mode="default")
            fn_full = torch.compile(model.forward_full, mode="default")
            fn_logits = torch.compile(model.forward_logits, mode="default")
            fn_win = torch.compile(model.forward_win_logit, mode="default")
            compiled_ok = True
        except Exception as ex:
            print(f"[compile] Fallback to eager mode: {ex}", flush=True)

    if resumed_ck is not None and args.keep_optim:
        try:
            if "optimizer" in resumed_ck and "critic_optimizer" in resumed_ck:
                actor_opt.load_state_dict(resumed_ck["optimizer"])
                critic_opt.load_state_dict(resumed_ck["critic_optimizer"])
                print("[optim] Restored Actor & Critic AdamW state cleanly.", flush=True)
        except Exception as ex:
            print(f"[optim] Skipped restoring AdamW state (arch changed): {ex}", flush=True)

    print(
        f"device={device} amp={amp_label} fused={bool(opt_kwargs.get('fused', False))} compile={compiled_ok} "
        f"params={model.param_count():,} "
        f"(actor={sum(p.numel() for p in actor_params):,} critic={sum(p.numel() for p in critic_params):,}) "
        f"v3={{jsa:{model.use_joker_self_attn}, ha:{model.use_hand_attn}, decV:{model.decouple_value}, "
        f"dual:{model.use_dual_critic}, aux:{model.use_aux_heads}}} "
        f"envs={args.num_envs} thr={args.threads} T={args.rollout_len} batch={args.num_envs * args.rollout_len:,} mb={args.minibatch_size} "
        f"rs={args.reward_scale} vf={args.vf_loss} G={args.seed_group_size} grpo={args.grpo_coef} "
        f"sil={args.sil_coef}(late={args.sil_late_boost}x,every={args.aux_buf_every}) ema={args.ema_decay} "
        f"scale={cur_scale:.2f}->{scale_target:.2f} rep={args.replay_frac:.2f}",
        flush=True,
    )

    if resumed_ck is not None:
        print(
            f"Resumed from {args.resume} (weights_only={args.resume_weights_only}, keep_optim={args.keep_optim}) "
            f"at start_step={start_step:,}, best_dev_wr={best_dev_wr:.4f}",
            flush=True,
        )
        if args.resume_weights_only and not (args.out_dir / "best.pt").exists():
            save_ckpt(
                args.out_dir / "best.pt",
                model,
                actor_opt,
                model_cfg,
                {
                    "global_step": 0,
                    "best_dev_wr": best_dev_wr,
                    "best_dev_ante": best_dev_ante,
                    "reward_scale": args.reward_scale,
                    "from": str(args.resume),
                },
                critic_opt=critic_opt,
            )

    log_f = open(args.out_dir / "metrics.jsonl", "a", encoding="utf-8")

    ref_model: BalatroActorCritic | None = None
    if args.bc_updates > 0 and resumed_ck is None:
        bc_env = BalatroVecEnv(
            num_envs=args.num_envs,
            num_threads=args.threads,
            base_seed=500_000,
            deck=args.deck,
            stake=args.stake,
            auto_reset=True,
        )
        bc_env.set_rewards(
            win_reward=args.win_reward,
            loss_reward=args.loss_reward,
            early_loss_scale=args.early_loss_scale,
            reroll_penalty=args.reroll_penalty,
        )
        bc_env.set_auto_hand_order(bool(args.auto_hand_order))
        try:
            run_bc_warmstart(model, bc_env, device, args, log_f)
        finally:
            bc_env.close()

        if args.bc_kl_coef > 0.0:
            ref_model = copy.deepcopy(model).eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)

        if args.dev_seeds > 0:
            ev = evaluate_policy(
                model, device, num_seeds=args.dev_seeds, seed_offset=args.dev_seed_offset,
                num_threads=args.threads, deck=args.deck, stake=args.stake, greedy=True,
                use_bf16=use_bf16, auto_hand_order=bool(args.auto_hand_order),
            )
            print(f"[BC-EVAL] dev-{args.dev_seeds} greedy wr={ev['win_rate']:.4f} CI={ev['ci95']} mean_ante={ev['mean_ante']:.2f}", flush=True)
            log_f.write(json.dumps({"phase": "bc_eval", **ev}) + "\n")
            log_f.flush()
            best_dev_wr = ev["win_rate"]
            best_dev_ante = ev["mean_ante"]
            for fn in ("bc_init.pt", "best.pt"):
                save_ckpt(
                    args.out_dir / fn, model, actor_opt, model_cfg,
                    {"global_step": 0, "best_dev_wr": best_dev_wr, "best_dev_ante": best_dev_ante, "reward_scale": args.reward_scale, "dev_eval": ev},
                    critic_opt=critic_opt,
                )

    n = args.num_envs
    t_len = args.rollout_len
    batch_steps = n * t_len
    num_updates = max(1, math.ceil((args.total_steps - start_step) / batch_steps))

    buf_sf = np.zeros((t_len, n, env.state_dim), dtype=np.float32)
    buf_si = np.zeros((t_len, n, env.state_ids_dim), dtype=np.int32)
    buf_cf = np.zeros((t_len, n, env.max_cands, env.cand_dim), dtype=np.float32)
    buf_ci = np.zeros((t_len, n, env.max_cands), dtype=np.int32)
    buf_cm = np.zeros((t_len, n, env.max_cands), dtype=np.uint8)
    buf_hf = np.zeros((t_len, n, env.max_hand_tokens, env.hand_feat_dim), dtype=np.float32)
    buf_hm = np.zeros((t_len, n, env.max_hand_tokens), dtype=np.uint8)
    buf_act = np.zeros((t_len, n), dtype=np.int64)
    buf_logp = np.zeros((t_len, n), dtype=np.float32)
    buf_val = np.zeros((t_len, n), dtype=np.float32)
    buf_rew = np.zeros((t_len, n), dtype=np.float32)
    buf_done = np.zeros((t_len, n), dtype=np.float32)
    buf_won = np.zeros((t_len, n), dtype=np.float32)
    buf_ante = np.zeros((t_len, n), dtype=np.float32)
    buf_boss_clr = np.zeros((t_len, n), dtype=np.float32)
    buf_play_l10 = np.zeros((t_len, n), dtype=np.float32)
    buf_seed = np.zeros((t_len, n), dtype=np.uint64)
    buf_ep_ret_end = np.zeros((t_len, n), dtype=np.float32)
    buf_forced = np.zeros((t_len, n), dtype=np.bool_)
    buf_beh_mod = np.zeros((t_len, n), dtype=np.bool_)
    ep_fb_used = np.zeros((n,), dtype=np.bool_)

    running_ep_ret = np.zeros((n,), dtype=np.float32)

    # P1-5 & P1-6 trackers (training-only, strictly disjoint training seeds)
    seed_outcomes: OrderedDict[int, List[Tuple[float, float]]] = OrderedDict()
    pending_wins: OrderedDict[int, List[List[tuple]]] = OrderedDict()
    sil_buf: Optional[PivotalSILBuffer] = None
    outcome_buf: Optional[PivotalSILBuffer] = None
    ep_frames: Optional[List[List[tuple]]] = None
    if args.sil_coef > 0.0:
        sil_buf = PivotalSILBuffer(
            args.sil_cap, env.state_dim, env.state_ids_dim,
            env.max_cands, env.cand_dim, env.max_hand_tokens, env.hand_feat_dim,
        )
    if model.use_dual_critic and args.win_bce_coef > 0.0:
        # v4.0/v4.3/v5.0: Complete-episode (step 0..done) uniform buffer (32k in continuous mode)
        out_cap = 32768 if int(args.continuous_confirm_steps) > 0 else 24576
        outcome_buf = PivotalSILBuffer(
            out_cap, env.state_dim, env.state_ids_dim,
            env.max_cands, env.cand_dim, env.max_hand_tokens, env.hand_feat_dim,
            uniform_weights=True,
        )
    if sil_buf is not None or outcome_buf is not None:
        ep_frames = [[] for _ in range(n)]

    def flush_pending_seed(sid: int, force: bool = False) -> None:
        if sil_buf is None or sid not in pending_wins:
            return
        outs = seed_outcomes.get(sid, [])
        m = len(outs)
        min_need = 1 if args.seed_group_size <= 1 else min(args.seed_group_size, 2)
        flush_at = max(1, int(args.seed_group_size))  # v4.0 fix: honor full G (was hardcoded cap 4)
        if not force and m < flush_at:
            return
        eps_list = pending_wins.pop(sid)
        if m <= 0:
            return
        k = sum(1 for w, _ in outs if w > 0.5)
        if args.seed_group_size <= 1:
            wt, kp, piv = 1.0, 0.5, False
        elif m < min_need:
            wt, kp, piv = 0.7, 0.4, False
        elif 0 < k < m:
            # Pivotal mixed-outcome seed: 1/4 clutch win gets highest weight!
            wt = 1.5 * (1.0 - k / m) + 0.25
            kp, piv = 1.0, True
        else:
            # All-win trivial god-seed: strongly downweight to avoid sloppy imitation
            wt, kp, piv = 0.15, 0.10, False
        for frames in eps_list:
            sil_buf.push_episode(frames, wt, kp, rng, is_pivotal=piv, late_boost=sil_late_boost_now)

    is_hard_env, hard_lo_grp, hard_hi_grp = build_hard_seed_mask(
        args.num_envs, is_replay_env, args.hard_seed_frac, args.seed_group_size
    )
    hard_seed_list: List[int] = []
    hard_seed_set: set[int] = set()
    new_hard_seeds: List[int] = []
    if hard_hi_grp > hard_lo_grp:
        env.set_hard_seed_groups(hard_lo_grp, hard_hi_grp)
        if args.hard_seed_pool_in and args.hard_seed_pool_in.exists():
            try:
                raw_hp = json.loads(args.hard_seed_pool_in.read_text())
                cand_seeds = raw_hp.get("seeds", raw_hp) if isinstance(raw_hp, dict) else raw_hp
                for s_val in cand_seeds:
                    sv = int(s_val)
                    if sv >= 1_000_000_000 and sv not in hard_seed_set:
                        hard_seed_set.add(sv)
                        hard_seed_list.append(sv)
                if len(hard_seed_list) > 4096:
                    hard_seed_list = hard_seed_list[-4096:]
                    hard_seed_set = set(hard_seed_list)
                if hard_seed_list:
                    pushed0 = env.push_hard_seeds(hard_seed_list)
                    print(
                        f"[hard-seed] Warm-started {pushed0} hard seeds from {args.hard_seed_pool_in.name} "
                        f"on groups [{hard_lo_grp}, {hard_hi_grp}) ({int(is_hard_env.sum())}/{args.num_envs} envs, min_ante={args.hard_seed_min_ante})",
                        flush=True,
                    )
            except Exception as ex:
                print(f"[hard-seed] warn loading {args.hard_seed_pool_in}: {ex}", flush=True)
        else:
            print(
                f"[hard-seed] Active online mining on groups [{hard_lo_grp}, {hard_hi_grp}) "
                f"({int(is_hard_env.sum())}/{args.num_envs} envs, min_ante={args.hard_seed_min_ante})",
                flush=True,
            )

    env.reset()
    recent_wins: deque[float] = deque(maxlen=512)
    recent_antes: deque[float] = deque(maxlen=512)
    recent_lens: deque[float] = deque(maxlen=512)
    recent_truncs: deque[float] = deque(maxlen=512)
    hard_wins: deque[float] = deque(maxlen=256)
    curr_tier_wins: deque[float] = deque(maxlen=max(128, args.scale_min_eps * 2))
    scale_promotions = 0
    sps_sum = 0.0
    sps_cnt = 0
    global_step = start_step
    t_start = time.perf_counter()
    last_entropy = 0.0
    pe_targets_base = [float(x) for x in args.phase_ent_targets.split(",")]
    assert len(pe_targets_base) == 4, "--phase-ent-targets requires 4 comma-separated floats (PreBlind,Blind,Shop,Pack)"
    pe_targets = list(pe_targets_base)
    # v4.1: proportional gentle startup init avoids keep_optim round-start entropy overshoot (e.g. W5 R7 0.36->0.553)
    phase_ent_coef = [
        min(0.004, pe_targets_base[0] * 0.04),
        float(args.ent_start),
        min(0.004, pe_targets_base[2] * 0.012),
        min(0.004, pe_targets_base[3] * 0.012),
    ]
    pe_lo = [-0.006, -0.012, -0.010, -0.010]
    pe_hi = [0.022, 0.012, 0.032, 0.032]
    last_pe = [0.0, 0.0, 0.0, 0.0]

    # v4.2/v4.3: auto-detect newly expanded OR immature (norm < 0.20) tail columns on BOTH Actor & Critic!
    new_s_idx: Optional[torch.Tensor] = None
    new_c_idx: Optional[torch.Tensor] = None
    new_vs_idx: Optional[torch.Tensor] = None
    new_vc_idx: Optional[torch.Tensor] = None
    boost_hsb = False
    if float(args.new_col_lr_mult) > 1.0:
        with torch.no_grad():
            if model.state_in.weight.shape[1] > 504:
                sn = model.state_in.weight[:, 504:].float().norm(dim=0)
                si_nz = torch.nonzero(sn < 0.20, as_tuple=False).squeeze(-1) + 504
                if si_nz.numel() > 0:
                    new_s_idx = si_nz.to(device)
            if model.cand_in.weight.shape[1] > 96:
                cn = model.cand_in.weight[:, 96:].float().norm(dim=0)
                ci_nz = torch.nonzero(cn < 0.20, as_tuple=False).squeeze(-1) + 96
                if ci_nz.numel() > 0:
                    new_c_idx = ci_nz.to(device)
            if getattr(model, "decouple_value", False):
                if hasattr(model, "v_state_in") and model.v_state_in.weight.shape[1] > 504:
                    vsn = model.v_state_in.weight[:, 504:].float().norm(dim=0)
                    vsi_nz = torch.nonzero(vsn < 0.20, as_tuple=False).squeeze(-1) + 504
                    if vsi_nz.numel() > 0:
                        new_vs_idx = vsi_nz.to(device)
                if hasattr(model, "v_cand_enc") and model.v_cand_enc.weight.shape[1] > 78:
                    vcn = model.v_cand_enc.weight[:, 78:].float().norm(dim=0)
                    vci_nz = torch.nonzero(vcn < 0.20, as_tuple=False).squeeze(-1) + 78
                    if vci_nz.numel() > 0:
                        new_vc_idx = vci_nz.to(device)
            if getattr(model, "has_hand_sel_bias", False) and float(model.hand_sel_bias.float().norm().item()) < 0.05:
                boost_hsb = True
        print(
            f"[new-col-boost] mult={args.new_col_lr_mult:.2f}x "
            f"state_cols={0 if new_s_idx is None else int(new_s_idx.numel())} "
            f"cand_cols={0 if new_c_idx is None else int(new_c_idx.numel())} "
            f"v_state_cols={0 if new_vs_idx is None else int(new_vs_idx.numel())} "
            f"v_cand_cols={0 if new_vc_idx is None else int(new_vc_idx.numel())} "
            f"hand_sel_bias={boost_hsb} rare_macro_eps={args.rare_macro_eps:.3f}(decay@{args.rare_macro_decay_frac:.2f})",
            flush=True,
        )

    # v4.3/v4.5/v5.0: optional in-round Polyak EMA, Cosine-Tail SWA, or v5.0 Rolling Window-Tail SWA
    continuous_mode = int(args.continuous_confirm_steps) > 0
    clip_now = float(args.clip_coef)
    sil_late_boost_now = float(args.sil_late_boost)
    hard_min_ante_now = int(args.hard_seed_min_ante)
    last_kl = 0.0
    ema_sd: Optional[Dict[str, torch.Tensor]] = None
    ema_updates = 0
    use_tail_swa = (float(args.ema_decay) > 0.0 and float(args.ema_start_frac) > 0.0) or continuous_mode
    if float(args.ema_decay) > 0.0 and not use_tail_swa:
        ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    # v4.5: Top killer Boss indices (The Needle/Water/Wall/Flint/Eye/Mouth, Violet Vessel, Amber Acorn, Crimson Heart)
    priority_boss_idxs = frozenset({7, 8, 9, 10, 11, 12, 24, 26, 28})

    # v5.1: Full-Episode Same-Seed Group-Relative Macro-MC GRPO tracker
    macro_mc: Optional[BalatroMacroMCTracker] = None
    last_mc_stat: Optional[dict] = None
    if args.macro_mc:
        macro_mc = BalatroMacroMCTracker(
            args.num_envs,
            gamma=float(args.gamma),
            group_size=max(1, int(args.seed_group_size)),
            grpo_weight=float(args.macro_mc_grpo_weight),
            max_group_wait=int(args.macro_mc_max_wait),
        )
        print(
            f"[v5.1 Macro-MC GRPO] enabled G={args.seed_group_size} grpo_w={args.macro_mc_grpo_weight:.2f} "
            f"lr_scale={args.macro_mc_lr_scale:.2f} dual_clip={args.dual_clip:.2f} "
            f"batch=[{args.macro_mc_min_batch},{args.macro_mc_max_batch}]x{args.macro_mc_max_steps} "
            f"wait={args.macro_mc_max_wait} forced_branch={args.forced_branch_prob:.2f}",
            flush=True,
        )

    # v6.1: Training-Time Counterfactual Macro Expert Iteration (100% pure NN at eval!)
    macro_ei: Optional[BalatroMacroEI] = None
    last_ei_stat: Optional[dict] = None
    if args.macro_ei:
        macro_ei = BalatroMacroEI(
            env,
            deck=args.deck,
            stake=args.stake,
            num_threads=args.threads,
            reward_kwargs={
                "win_reward": args.win_reward,
                "loss_reward": args.loss_reward,
                "unused_hand_bonus": args.unused_hand_bonus,
                "interest_cashout_scale": args.interest_scale,
                "shop_loop_penalty": args.shop_loop_penalty,
                "early_loss_scale": args.early_loss_scale,
                "reroll_penalty": args.reroll_penalty,
                "hoard_death_penalty_scale": args.hoard_death_penalty,
            },
            reward_scale=float(args.reward_scale),
            gamma=float(args.gamma),
            auto_hand_order=bool(args.auto_hand_order),
            n_roots=int(args.macro_ei_roots),
            n_branches=int(args.macro_ei_branches),
            n_rollouts=int(args.macro_ei_rollouts),
            horizon=int(args.macro_ei_horizon),
            z_thresh=float(args.macro_ei_z),
            min_gain=float(args.macro_ei_min_gain),
        )
        print(
            f"[v6.1 Macro-EI] enabled every={args.macro_ei_every} roots={args.macro_ei_roots} "
            f"branches={args.macro_ei_branches} rollouts={args.macro_ei_rollouts} H={args.macro_ei_horizon} "
            f"pool={macro_ei.pool_size} coef={args.macro_ei_coef:.3f} z={args.macro_ei_z:.2f} min_gain={args.macro_ei_min_gain:.3f}",
            flush=True,
        )

    # v6.1: Forced Counterfactual Branch explorer slots (last 2 siblings per G>=4 same-seed group, non-replay only!)
    g_fb = max(1, int(args.seed_group_size))
    is_fb_slot = np.zeros((n,), dtype=np.bool_)
    if float(args.forced_branch_prob) > 0.0 and macro_mc is not None and g_fb >= 4:
        for ei in range(n):
            if (not is_replay_env[ei]) and ((ei % g_fb) >= g_fb - 2):
                is_fb_slot[ei] = True

    # v5.0 Continuous Single-Session state (zero process restarts, zero buffer wipes, in-memory Top-K Soup!)
    ctrl: Optional[ContinuousCtrlState] = None
    eval_model: Optional[BalatroActorCritic] = None
    best_val_sd: Optional[Dict[str, torch.Tensor]] = None
    best_comb_sd: Optional[Dict[str, torch.Tensor]] = None
    win_best_dev_sd: Optional[Dict[str, torch.Tensor]] = None
    win_best_dev_wr = -1.0
    win_best_dev_ante = -1.0
    snap_pool: List[Tuple[float, float, str, Dict[str, torch.Tensor]]] = []
    rare_eps_cont = float(args.rare_macro_eps)
    last_confirm_step = start_step
    win_step_start = start_step
    win_t_start = time.perf_counter()

    def save_weights_only(sd_cpu: Dict[str, torch.Tensor], dst: Path, meta_d: dict) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        torch.save({"model": sd_cpu, "model_cfg": model_cfg, "meta": meta_d}, tmp)
        os.replace(tmp, dst)

    def eval_sd_val(sd_cpu: Dict[str, torch.Tensor], n_seeds: int, s_off: int) -> dict:
        assert eval_model is not None
        eval_model.load_state_dict(sd_cpu)
        eval_model.eval()
        return evaluate_policy(
            eval_model,
            device,
            num_seeds=n_seeds,
            seed_offset=s_off,
            batch_size=min(256, n_seeds),
            num_threads=args.threads,
            deck=args.deck,
            stake=args.stake,
            greedy=True,
            use_bf16=use_bf16,
            auto_hand_order=bool(args.auto_hand_order),
        )

    def audit_sd(sd_cpu: Dict[str, torch.Tensor]) -> dict:
        assert eval_model is not None
        eval_model.load_state_dict(sd_cpu)
        eval_model.eval()
        return audit_policy_behavior(
            eval_model,
            device,
            stake=args.stake,
            deck=args.deck,
            num_seeds=args.audit_seeds,
            seed_offset=args.audit_seed_offset,
            num_threads=args.threads,
            use_bf16=use_bf16,
            auto_hand_order=bool(args.auto_hand_order),
        )

    def update_summary_file(entry: Optional[dict], init_val_ev: Optional[dict] = None, init_aud: Optional[dict] = None) -> None:
        if args.summary_json is None or ctrl is None:
            return
        try:
            sm = json.loads(args.summary_json.read_text()) if args.summary_json.exists() else {"stakes": {}}
            skey = str(args.stake)
            sr = sm.setdefault("stakes", {}).setdefault(
                skey, {"stake": args.stake, "name": f"Stake{args.stake}", "cleared": False, "rounds": []}
            )
            if init_val_ev is not None:
                sr["zero_shot_val"] = init_val_ev
            if init_aud is not None:
                sr["init_audit"] = init_aud
            if entry is not None:
                sr.setdefault("rounds", []).append(entry)
            sr["best_val_wr"] = round(ctrl.best_val_wr, 4)
            sr["best_val_ante"] = round(ctrl.best_val_ante, 3)
            sr["best_audit_wr"] = round(ctrl.best_audit_wr, 4)
            sr["best_combined_wr"] = round(ctrl.best_combined_wr, 4)
            tmp_s = args.summary_json.with_suffix(".json.tmp")
            tmp_s.write_text(json.dumps(sm, indent=2))
            os.replace(tmp_s, args.summary_json)
        except Exception as ex:
            print(f"[v5.0-summary] warn updating {args.summary_json}: {ex}", flush=True)

    def format_audit_short(tag: str, aud: dict) -> str:
        br = aud.get("boss_reroll_scary_take_rate")
        br_s = f"{br:.0%}({aud.get('boss_reroll_scary_opps', 0)})" if br is not None else "-"
        dc = aud.get("dc_take_rate")
        dc_s = f"{dc:.0%}({aud.get('dc_opps', 0)})" if dc is not None else "-"
        al = ",".join(aud.get("structural_alerts") or []) or "none"
        return (
            f"  [AUDIT-{aud.get('num_seeds', 0)} {tag} @{aud.get('seed_offset', 850000)}] "
            f"greedy={aud.get('greedy_wr', 0.0):.2%} sampled={aud.get('sampled_wr', 0.0):.2%} "
            f"gap={aud.get('greedy_gap', 0.0):+.2%} A{aud.get('mean_ante', 0.0):.2f} | "
            f"A5-8_loss={aud.get('late_loss_share', 0.0):.1%} hoard20={aud.get('hoard_death_20_rate', 0.0):.1%} "
            f"emptyJ={aud.get('empty_joker_loss_rate', 0.0):.1%} et(L/W)={aud.get('mean_loss_eternals', 0.0):.2f}/{aud.get('mean_win_eternals', 0.0):.2f} | "
            f"DC={dc_s} bossReroll={br_s} alerts=[{al}]"
        )

    def apply_online_knobs(aud: Optional[dict]) -> dict:
        nonlocal pe_targets, clip_now, rare_eps_cont, sil_late_boost_now, hard_min_ante_now
        assert ctrl is not None
        has_imm_now = False
        with torch.no_grad():
            if model.cand_in.weight.shape[1] > 96:
                has_imm_now = bool((model.cand_in.weight[:, 96:].float().norm(dim=0) < 0.20).any().item())
        knobs = compute_online_knobs(
            ctrl,
            aud,
            has_immature_cols=has_imm_now,
            base_hard_seed_frac=float(args.hard_seed_frac),
            base_sil_late_boost=float(args.sil_late_boost),
        )
        pe_targets = list(knobs["pe_targets"])  # type: ignore[arg-type]
        clip_now = float(knobs["clip_coef"])  # type: ignore[arg-type]
        rare_eps_cont = float(knobs["rare_macro_eps"])  # type: ignore[arg-type]
        sil_late_boost_now = float(knobs["sil_late_boost"])  # type: ignore[arg-type]
        hard_min_ante_now = int(knobs["hard_min_ante"])  # type: ignore[arg-type]
        return knobs

    def run_continuous_confirm(step_now: int, upd_now: int, is_final: bool = False) -> bool:
        nonlocal best_val_sd, best_comb_sd, win_best_dev_sd, win_best_dev_wr, win_best_dev_ante, ema_sd, ema_updates, win_step_start, win_t_start, last_confirm_step
        assert ctrl is not None and eval_model is not None and best_val_sd is not None
        win_mins = (time.perf_counter() - win_t_start) / 60.0
        c_idx = ctrl.confirm_count + 1
        live_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ev_live = eval_sd_val(live_sd, args.val_seeds, args.val_seed_offset)
        swa_sd_cpu = {k: v.detach().cpu().clone() for k, v in ema_sd.items()} if (ema_sd is not None and ema_updates >= 2) else None
        ev_swa = eval_sd_val(swa_sd_cpu, args.val_seeds, args.val_seed_offset) if swa_sd_cpu is not None else None
        ev_wdev = eval_sd_val(win_best_dev_sd, args.val_seeds, args.val_seed_offset) if win_best_dev_sd is not None else None

        raw_cands: List[Tuple[str, Dict[str, torch.Tensor], dict]] = [("live", live_sd, ev_live)]
        if swa_sd_cpu is not None and ev_swa is not None:
            raw_cands.append(("swa", swa_sd_cpu, ev_swa))
        if win_best_dev_sd is not None and ev_wdev is not None:
            raw_cands.append(("wdev", win_best_dev_sd, ev_wdev))
        raw_tag, raw_sd, raw_ev = max(raw_cands, key=lambda x: (x[2]["win_rate"], x[2]["mean_ante"]))

        cand_tag, cand_sd, cand_ev = raw_tag, raw_sd, raw_ev
        # In-memory Multi-Window Greedy Model Soup (ZERO disk I/O!)
        if float(raw_ev["win_rate"]) >= ctrl.best_val_wr - 0.045:
            best_s_ev = cand_ev
            best_s_sd = cand_sd
            best_s_tag = cand_tag
            for a_val in (0.25, 0.45, 0.65):
                bl_sd = blend_state_dicts(best_val_sd, raw_sd, alpha=a_val)
                s_ev = eval_sd_val(bl_sd, args.val_seeds, args.val_seed_offset)
                if (s_ev["win_rate"], s_ev["mean_ante"]) > (best_s_ev["win_rate"], best_s_ev["mean_ante"]):
                    best_s_ev, best_s_sd, best_s_tag = s_ev, bl_sd, f"soup({raw_tag},a={a_val:.2f})"
            if len(snap_pool) >= 2:
                base_sd = best_s_sd if (best_s_ev["win_rate"], best_s_ev["mean_ante"]) >= (ctrl.best_val_wr, ctrl.best_val_ante) else best_val_sd
                base_wr = max(float(best_s_ev["win_rate"]), ctrl.best_val_wr)
                base_an = float(best_s_ev["mean_ante"]) if float(best_s_ev["win_rate"]) >= ctrl.best_val_wr else ctrl.best_val_ante
                for m_wr, _m_an, m_tag, m_sd in snap_pool[:3]:
                    if m_wr < ctrl.best_val_wr - 0.040:
                        break
                    for keep_a in (0.80, 0.90):
                        g_sd = blend_state_dicts(base_sd, m_sd, alpha=keep_a)
                        g_ev = eval_sd_val(g_sd, args.val_seeds, args.val_seed_offset)
                        if (g_ev["win_rate"], g_ev["mean_ante"]) > (base_wr, base_an):
                            base_sd, base_wr, base_an = g_sd, float(g_ev["win_rate"]), float(g_ev["mean_ante"])
                            best_s_ev, best_s_sd, best_s_tag = g_ev, g_sd, f"gsoup({best_s_tag}+{m_tag}@{1.0-keep_a:.2f})"
                            break
            cand_tag, cand_sd, cand_ev = best_s_tag, best_s_sd, best_s_ev

        is_soup = cand_tag.startswith(("soup(", "gsoup("))
        aud = audit_sd(cand_sd) if args.audit_seeds > 0 else {}
        aud_wr = float(aud.get("greedy_wr", cand_ev["win_rate"]))
        gate = evaluate_confirmation_gate(
            ctrl,
            val_wr=float(cand_ev["win_rate"]),
            val_ante=float(cand_ev["mean_ante"]),
            audit_wr=aud_wr,
            val_seeds=args.val_seeds,
            audit_seeds=args.audit_seeds,
            is_soup=is_soup,
            target_wr=args.confirm_target_wr,
        )
        if gate["soup_rejected"]:
            print(
                f"  >>> [SOUP-REJECTED C{c_idx}] {cand_tag} val={cand_ev['win_rate']:.4f} audit={aud_wr:.4f} overfit to val; reverting to {raw_tag}={raw_ev['win_rate']:.4f}",
                flush=True,
            )
            cand_tag, cand_sd, cand_ev = raw_tag, raw_sd, raw_ev
            aud = audit_sd(cand_sd) if args.audit_seeds > 0 else {}
            aud_wr = float(aud.get("greedy_wr", cand_ev["win_rate"]))
            gate = evaluate_confirmation_gate(
                ctrl,
                val_wr=float(cand_ev["win_rate"]),
                val_ante=float(cand_ev["mean_ante"]),
                audit_wr=aud_wr,
                val_seeds=args.val_seeds,
                audit_seeds=args.audit_seeds,
                is_soup=False,
                target_wr=args.confirm_target_wr,
            )

        swa_s = f"{ev_swa['win_rate']:.4f}(A{ev_swa['mean_ante']:.2f})" if ev_swa is not None else "-"
        wdev_s = f"{ev_wdev['win_rate']:.4f}(A{ev_wdev['mean_ante']:.2f})" if ev_wdev is not None else "-"
        print(
            f"\n[CONTINUOUS C{c_idx} @ {step_now:,} in {win_mins:.1f}m] "
            f"val-{args.val_seeds}: live={ev_live['win_rate']:.4f}(A{ev_live['mean_ante']:.2f}) swa={swa_s} wdev={wdev_s} "
            f"-> picked={cand_tag} wr={cand_ev['win_rate']:.4f} (CI={cand_ev['ci95']}) | "
            f"audit-{args.audit_seeds}={aud_wr:.4f} combined={gate['combined_wr']:.4f} "
            f"(best_val={ctrl.best_val_wr:.4f}, best_comb={ctrl.best_combined_wr:.4f}) "
            f"imp={gate['improved_val']} pulse={gate['pulse_triggered']} collapse={gate['collapsed']}",
            flush=True,
        )
        if aud:
            print(format_audit_short(f"S{args.stake} C{c_idx}", aud), flush=True)

        meta_now = {
            "global_step": step_now,
            "upd": upd_now,
            "best_dev_wr": best_dev_wr,
            "best_val_wr": round(ctrl.best_val_wr, 4),
            "best_audit_wr": round(ctrl.best_audit_wr, 4),
            "best_combined_wr": round(ctrl.best_combined_wr, 4),
            "reward_scale": args.reward_scale,
            "cur_scale": round(cur_scale, 3),
            "avg_sps": round(sps_sum / max(1, sps_cnt), 1),
            "hard_pool_size": len(hard_seed_list),
            "continuous_confirm": c_idx,
            "picked": cand_tag,
        }
        if gate["improved_comb"]:
            best_comb_sd = {k: v.clone() for k, v in cand_sd.items()}
            save_weights_only(best_comb_sd, args.out_dir / "best_combined.pt", meta_now)
        if gate["improved_val"]:
            best_val_sd = {k: v.clone() for k, v in cand_sd.items()}
            if args.best_val_out is not None:
                save_weights_only(best_val_sd, args.best_val_out, meta_now)
            if args.top_best_prefix is not None:
                save_weights_only(best_val_sd, Path(f"{args.top_best_prefix}_best.pt"), meta_now)
                save_weights_only(best_val_sd, Path(f"{args.top_best_prefix}_best_w.pt"), meta_now)
            print(f"  >>> [NEW RECORD] Saved best_val={ctrl.best_val_wr:.4f} combined={ctrl.best_combined_wr:.4f} from={cand_tag}", flush=True)

        # Keep diverse raw snapshots in top-6 CPU snap_pool
        if float(raw_ev["win_rate"]) >= ctrl.best_val_wr - 0.045 or gate["improved_comb"]:
            snap_pool.append((float(raw_ev["win_rate"]), float(raw_ev["mean_ante"]), f"c{c_idx}", raw_sd))
            snap_pool.sort(key=lambda x: (x[0], x[1]), reverse=True)
            if len(snap_pool) > 6:
                snap_pool.pop()

        # Catastrophic collapse circuit breaker (ONLY when BOTH disjoint splits drop >5-6%!)
        if gate["collapsed"]:
            restore_sd = best_comb_sd if best_comb_sd is not None else best_val_sd
            print(
                f"  *** [COLLAPSE BREAKER] Restoring best checkpoint (val={ctrl.best_val_wr:.4f}, comb={ctrl.best_combined_wr:.4f}) & reducing lr->{ctrl.lr:.2e}! ***",
                flush=True,
            )
            model.load_state_dict(restore_sd)
            actor_opt.state.clear()
            critic_opt.state.clear()
            if macro_mc is not None:
                macro_mc.reset_all()

        knobs = apply_online_knobs(aud)
        print(
            f"  [ONLINE-CTRL] lr={ctrl.lr:.2e} kl_ema={ctrl.kl_ema:.4f} pe={knobs['pe_targets']} "
            f"clip={knobs['clip_coef']} rare_eps={knobs['rare_macro_eps']} sil_lb={knobs['sil_late_boost']} "
            f"hs_minA={knobs['hard_min_ante']} pulse={knobs['in_pulse']}",
            flush=True,
        )

        # Save latest.pt + ema.pt and update gauntlet_summary.json live for raven_keeper.py
        save_ckpt(args.out_dir / "latest.pt", model, actor_opt, model_cfg, meta_now, critic_opt=critic_opt)
        if swa_sd_cpu is not None:
            save_weights_only(swa_sd_cpu, args.out_dir / "ema.pt", {**meta_now, "is_ema": True, "ema_mode": "window_tail_swa", "ema_updates": ema_updates})
        entry = {
            "round": c_idx,
            "mode": "continuous_pulse" if knobs["in_pulse"] else "continuous",
            "v3": True,
            "continuous_v5": True,
            "picked": cand_tag,
            "gamma": float(args.gamma),
            "win_reward": float(args.win_reward),
            "lr_end": round(ctrl.lr, 7),
            "sil_late_boost": sil_late_boost_now,
            "hard_seed_frac": float(args.hard_seed_frac),
            "obs_sps": round(sps_sum / max(1, sps_cnt), 1),
            "minutes": round(win_mins, 2),
            "global_step": step_now,
            "val": cand_ev,
            "val_live": ev_live,
            "val_swa": ev_swa,
            "audit": aud if aud else None,
            "combined_wr": gate["combined_wr"],
            "improved": bool(gate["improved_val"]),
            "collapsed": bool(gate["collapsed"]),
        }
        update_summary_file(entry)
        log_f.write(json.dumps({"phase": "continuous_confirm", **entry}) + "\n")
        log_f.flush()

        # Reset fresh Window-Tail SWA & Window-Best DEV accumulators for next 24M-step window
        ema_sd = None
        ema_updates = 0
        win_best_dev_sd = None
        win_best_dev_wr = -1.0
        win_best_dev_ante = -1.0
        win_step_start = step_now
        win_t_start = time.perf_counter()
        last_confirm_step = step_now
        return bool(gate["cleared"])

    if continuous_mode:
        eval_model = BalatroActorCritic(**model_cfg).to(device).eval()
        ctrl = ContinuousCtrlState(
            lr=float(args.lr),
            lr_min=float(args.lr_min),
            lr_max=max(float(args.lr), float(args.lr_max)),
            kl_target=float(args.kl_target) if float(args.kl_target) > 0.0 else 0.0085,
        )
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_val_ev = eval_sd_val(init_sd, args.val_seeds, args.val_seed_offset)
        init_aud = audit_sd(init_sd) if args.audit_seeds > 0 else {}
        init_aud_wr = float(init_aud.get("greedy_wr", init_val_ev["win_rate"]))
        ctrl.best_val_wr = float(init_val_ev["win_rate"])
        ctrl.best_val_ante = float(init_val_ev["mean_ante"])
        ctrl.best_audit_wr = init_aud_wr
        tot_init = max(1, args.val_seeds + args.audit_seeds)
        ctrl.best_combined_wr = (
            (ctrl.best_val_wr * args.val_seeds + init_aud_wr * args.audit_seeds) / float(tot_init)
            if args.audit_seeds > 0
            else ctrl.best_val_wr
        )
        best_val_sd = init_sd
        best_comb_sd = init_sd
        snap_pool.append((ctrl.best_val_wr, ctrl.best_val_ante, "init", init_sd))
        init_meta = {"global_step": start_step, "best_val_wr": ctrl.best_val_wr, "best_audit_wr": init_aud_wr, "best_combined_wr": round(ctrl.best_combined_wr, 4), "reward_scale": args.reward_scale}
        if args.best_val_out is not None:
            save_weights_only(best_val_sd, args.best_val_out, init_meta)
        if args.top_best_prefix is not None:
            save_weights_only(best_val_sd, Path(f"{args.top_best_prefix}_best.pt"), init_meta)
            save_weights_only(best_val_sd, Path(f"{args.top_best_prefix}_best_w.pt"), init_meta)
        if args.stake >= 6 and cur_scale == 0.0 and ctrl.best_val_wr < 0.22:
            cur_scale = 2.15
            scale_target = 3.0
            env_stakes, env_scales, is_replay_env = build_curriculum_arrays(
                args.num_envs, args.stake, cur_scale, args.replay_frac, args.seed_group_size
            )
            env.set_env_configs(env_stakes, env_scales)
            print(f"[CONTINUOUS CURRICULUM] Low zero-shot Purple WR ({ctrl.best_val_wr:.2%} < 22%); enabling smooth scale 2.15 -> 3.0", flush=True)
        knobs0 = apply_online_knobs(init_aud)
        update_summary_file(None, init_val_ev=init_val_ev, init_aud=init_aud if init_aud else None)
        print(
            f"[CONTINUOUS INIT S{args.stake}] val-{args.val_seeds}={ctrl.best_val_wr:.4f} (A{ctrl.best_val_ante:.2f}) "
            f"audit-{args.audit_seeds}={init_aud_wr:.4f} combined={ctrl.best_combined_wr:.4f} | "
            f"ctrl: lr={ctrl.lr:.2e} kl_tgt={ctrl.kl_target:.4f} pe={knobs0['pe_targets']} rare_eps={knobs0['rare_macro_eps']} sil_lb={knobs0['sil_late_boost']}",
            flush=True,
        )
        if init_aud:
            print(format_audit_short(f"S{args.stake} INIT", init_aud), flush=True)
        if ctrl.best_val_wr >= args.confirm_target_wr and (args.audit_seeds <= 0 or init_aud_wr >= args.confirm_target_wr - 0.065):
            print(f"*** [ZERO-SHOT CLEARED] Stake {args.stake} already >= {args.confirm_target_wr:.2%}! ***", flush=True)
            log_f.close()
            if macro_ei is not None:
                macro_ei.close()
            env.close()
            return 0

    def save_ema_ckpt(step_now: int, upd_now: int) -> None:
        if ema_sd is None or ema_updates < (2 if use_tail_swa else 5):
            return
        ep = args.out_dir / "ema.pt"
        tmp = ep.with_suffix(".tmp")
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in ema_sd.items()},
                "model_cfg": model_cfg,
                "meta": {
                    "global_step": step_now,
                    "upd": upd_now,
                    "best_dev_wr": best_dev_wr,
                    "reward_scale": args.reward_scale,
                    "cur_scale": round(cur_scale, 3),
                    "is_ema": True,
                    "ema_mode": "window_tail_swa" if continuous_mode else ("cosine_tail_swa" if use_tail_swa else "polyak_ema"),
                    "ema_start_frac": float(args.ema_start_frac),
                    "ema_decay": float(args.ema_decay),
                    "ema_updates": ema_updates,
                    "avg_sps": round(sps_sum / max(1, sps_cnt), 1),
                    "hard_pool_size": len(hard_seed_list),
                },
            },
            tmp,
        )
        tmp.replace(ep)

    print(f"=== PPO Training: {num_updates} updates (target {args.total_steps:,} steps, cap {args.max_minutes:.0f}m) ===", flush=True)
    try:
        for upd in range(1, num_updates + 1):
            # v4.1: wall-clock-aware cosine progress so LR always anneals cleanly to lr_min even when capped by max_minutes!
            step_frac = (upd - 1) / max(1, num_updates)
            elapsed_now_m = (time.perf_counter() - t_start) / 60.0
            time_frac = (elapsed_now_m / max(1e-3, args.max_minutes)) if args.max_minutes > 0.0 else 0.0
            frac = min(1.0, max(step_frac, time_frac))
            if (not continuous_mode) and args.phase_ent and args.phase_ent_end_scale != 1.0:
                pe_prog = max(0.0, (frac - 0.30) / 0.70)
                pe_sc = 1.0 + (args.phase_ent_end_scale - 1.0) * pe_prog
                pe_targets = [t * pe_sc for t in pe_targets_base]
            if ctrl is not None and float(args.kl_target) > 0.0:
                kl_for_ctrl = last_kl if upd > args.critic_warmup_updates + 1 else ctrl.kl_target
                lr_now = step_kl_adaptive_lr(
                    ctrl, kl_for_ctrl, upd, warmup_updates=max(8, int(args.critic_warmup_updates) + 4)
                )
            else:
                lr_now = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))
                if args.keep_optim and args.keep_optim_warmup > 0 and upd <= args.keep_optim_warmup:
                    lr_now *= 0.2 + 0.8 * (upd / float(args.keep_optim_warmup))
            nl_prog = min(1.0, max(0.0, (global_step - start_step) / 120_000_000.0))
            nl_mult_now = 1.0 + (max(1.0, float(args.new_layer_lr_mult)) - 1.0) * (1.0 - nl_prog)
            for pg in actor_opt.param_groups:
                pg["lr"] = lr_now * (nl_mult_now if pg.get("is_v6_new") else 1.0)
            for pg in critic_opt.param_groups:
                pg["lr"] = lr_now * args.critic_lr_mult * (nl_mult_now if pg.get("is_v6_new") else 1.0)

            ent_coef = args.ent_start + (args.ent_end - args.ent_start) * frac
            if args.ent_cap > 0.0 and last_entropy > args.ent_cap:
                overshoot = (last_entropy - args.ent_cap) / max(0.05, args.ent_cap)
                # Zero out positive bonus immediately and apply gentle restoring pull when >10% over cap
                ent_coef = -min(0.004, 0.0025 * max(0.0, overshoot - 0.05)) if overshoot > 0.05 else 0.0
            kl_coef = (
                args.bc_kl_coef * max(0.0, 1.0 - frac / max(1e-4, args.bc_kl_decay_frac))
                if ref_model is not None
                else 0.0
            )
            in_critic_warmup = upd <= args.critic_warmup_updates

            # v4.3/v5.0: online audit-driven rare-macro protection (continuous) or linear decay (single-round)
            if continuous_mode:
                rare_eps_now = rare_eps_cont
            elif args.rare_macro_eps > 0.0:
                if args.rare_macro_decay_frac < 1.0:
                    rm_scale = max(0.0, 1.0 - frac / max(1e-4, float(args.rare_macro_decay_frac)))
                    rare_eps_now = float(args.rare_macro_eps) * rm_scale
                else:
                    rare_eps_now = float(args.rare_macro_eps)
            else:
                rare_eps_now = 0.0

            t_roll = time.perf_counter()
            ep_seg_start = np.zeros((n,), dtype=np.int32)
            model.eval()
            with torch.no_grad():
                for t in range(t_len):
                    buf_sf[t] = env.state_f
                    buf_si[t] = env.state_ids
                    buf_cf[t] = env.cand_f
                    buf_ci[t] = env.cand_ids
                    buf_cm[t] = env.cand_mask
                    buf_hf[t] = env.hand_f
                    buf_hm[t] = env.hand_mask

                    sf_t = torch.from_numpy(env.state_f).to(device, non_blocking=True)
                    si_t = torch.from_numpy(env.state_ids).to(device, non_blocking=True)
                    cf_t = torch.from_numpy(env.cand_f).to(device, non_blocking=True)
                    ci_t = torch.from_numpy(env.cand_ids).to(device, non_blocking=True)
                    cm_t = torch.from_numpy(env.cand_mask).to(device, non_blocking=True)
                    hf_t = torch.from_numpy(env.hand_f).to(device, non_blocking=True)
                    hm_t = torch.from_numpy(env.hand_mask).to(device, non_blocking=True)
                    with amp_ctx:
                        logits, val = fn_roll(sf_t, si_t, cf_t, ci_t, cm_t, hf_t, hm_t)
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()
                    beh_probs = probs
                    if rare_eps_now > 0.0 and cf_t.shape[-1] >= 79:
                        eps_dc = rare_eps_now
                        eps_br = min(0.40, eps_dc * 4.0)
                        valid_m = cm_t > 0
                        # Director's Cut / Retcon when holding >= $25 (sf[21] = money/50 >= 0.50)
                        rich_m = (sf_t[:, 21] >= 0.50).unsqueeze(-1)
                        dc_m = valid_m & rich_m & (cf_t[:, :, 8] > 0.5) & (cf_t[:, :, 72] > 0.5)
                        # RerollBoss when upcoming boss is scary/danger (v41[0] = cf[:, :, 78] > 0.5)
                        br_m = valid_m & (cf_t[:, :, 2] > 0.5) & (cf_t[:, :, 78] > 0.5)
                        boost = dc_m.to(probs.dtype) * eps_dc + br_m.to(probs.dtype) * eps_br
                        # v6.1: Light exploration floor ONLY on safe non-destructive newly-unlocked actions
                        # (Shop BuyAndUse, OpenPack UseConsumable, PreBlind UseConsumable/AutoReorder — NEVER random SellJoker!)
                        if cf_t.shape[-1] >= 92:
                            v61_m = valid_m & (
                                (cf_t[:, :, 84] > 0.5)
                                | (cf_t[:, :, 90] > 0.8)
                                | ((cf_t[:, :, 91] > 0.5) & ((cf_t[:, :, 5] > 0.5) | (cf_t[:, :, 15] > 0.5)))
                            )
                            v61_cnt = v61_m.sum(dim=-1, keepdim=True).clamp_min(1).to(probs.dtype)
                            eps_v61_tot = min(0.015, eps_dc * 0.5)
                            boost = boost + (v61_m.to(probs.dtype) / v61_cnt) * eps_v61_tot
                        bsum = boost.sum(dim=-1, keepdim=True).clamp(max=0.45)
                        has_b = bsum > 0.0
                        beh_probs = torch.where(has_b, probs * (1.0 - bsum) + boost, probs)
                        beh_probs = beh_probs / beh_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    act = torch.multinomial(beh_probs, 1).squeeze(-1)
                    beh_pa = beh_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
                    pi_pa = probs.gather(-1, act.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
                    lp = torch.log(beh_pa)
                    pi_lp = torch.log(pi_pa)
                    beh_mod = (beh_pa - pi_pa).abs() > 1e-4

                    # v4.3: single combined GPU->CPU sync per rollout step instead of separate syncs!
                    packed = torch.stack((act.float(), lp.float(), val.float(), beh_mod.float(), pi_lp.float()), dim=0).cpu().numpy()
                    act_np = packed[0].astype(np.int32)
                    lp_np = packed[1].astype(np.float32)
                    pi_lp_np = packed[4].astype(np.float32)
                    buf_beh_mod[t] = packed[3] > 0.5
                    forced_row = np.zeros((n,), dtype=np.bool_)

                    # v6.1: Forced Counterfactual Branching on explorer siblings (2 of G=8 per seed, max 1/ep!)
                    # Zero off-policy bias: masked out of GAE pg_loss, judged strictly by same-seed Macro-MC GRPO!
                    if (
                        float(args.forced_branch_prob) > 0.0
                        and macro_mc is not None
                        and (not in_critic_warmup)
                        and is_fb_slot.any()
                    ):
                        ph_now = buf_sf[t, :, :4].argmax(axis=-1)
                        cc_now = buf_cm[t].sum(axis=-1)
                        elig_fb = np.flatnonzero(is_fb_slot & (~ep_fb_used) & (ph_now != 1) & (cc_now >= 2))
                        if elig_fb.size > 0:
                            lp_sub = log_probs[elig_fb].float().cpu().numpy()
                            cf_cur = buf_cf[t]
                            cm_cur = buf_cm[t]
                            p_base = float(args.forced_branch_prob)
                            for k_fb, ei_np in enumerate(elig_fb):
                                ei = int(ei_np)
                                ph_e = int(ph_now[ei])
                                trig_p = p_base if ph_e == 0 else (p_base * 0.35)
                                if rng.random() >= trig_p:
                                    continue
                                val_c = np.flatnonzero(cm_cur[ei] > 0)
                                if val_c.size < 2:
                                    continue
                                ord_c = val_c[np.argsort(-lp_sub[k_fb, val_c])]
                                a_g = int(ord_c[0])
                                a_cf = int(ord_c[1])
                                if ph_e == 0:
                                    # PreBlind: contrast SkipBlind <-> SelectBlind directly!
                                    if cf_cur[ei, a_g, 1] > 0.5:
                                        sel_h = [int(c) for c in ord_c if cf_cur[ei, c, 0] > 0.5]
                                        if sel_h:
                                            a_cf = sel_h[0]
                                    elif cf_cur[ei, a_g, 0] > 0.5:
                                        sk_h = [int(c) for c in ord_c if cf_cur[ei, c, 1] > 0.5 or cf_cur[ei, c, 2] > 0.5]
                                        if sk_h:
                                            a_cf = sk_h[0]
                                elif cf_cur.shape[-1] >= 92 and rng.random() < 0.50:
                                    # Shop/Pack: 50% prefer counterfactual newly unlocked safe v6.1 action if available
                                    v61_c = [
                                        int(c) for c in ord_c[1:]
                                        if (cf_cur[ei, c, 84] > 0.5 or cf_cur[ei, c, 85] > 0.5 or cf_cur[ei, c, 90] > 0.8)
                                    ]
                                    if v61_c:
                                        a_cf = v61_c[0]
                                act_np[ei] = a_cf
                                lp_np[ei] = float(lp_sub[k_fb, a_cf])
                                pi_lp_np[ei] = float(lp_sub[k_fb, a_cf])
                                forced_row[ei] = True
                                ep_fb_used[ei] = True

                    buf_act[t] = act_np
                    buf_logp[t] = lp_np
                    buf_val[t] = packed[2]
                    buf_forced[t] = forced_row

                    if ep_frames is not None:
                        pass  # populated in vectorized slices on episode-end / rollout-end below!

                    env.step(act_np)
                    sc_rew = env.rewards * args.reward_scale
                    if macro_mc is not None:
                        macro_mc.record_step_batch(
                            buf_sf[t], buf_si[t], buf_cf[t], buf_ci[t], buf_cm[t],
                            buf_hf[t], buf_hm[t], act_np, pi_lp_np, buf_val[t],
                            sc_rew, env.dones, env.infos, env.done_seeds,
                            is_replay_env, is_hard_env,
                            is_forced=forced_row,
                        )
                    buf_rew[t] = sc_rew
                    d_f = env.dones.astype(np.float32)
                    buf_done[t] = d_f
                    buf_ante[t] = env.infos[:, 0]
                    buf_won[t] = (env.infos[:, 4] > 0.5).astype(np.float32)
                    if env.info_dim >= 10:
                        buf_boss_clr[t] = env.infos[:, 8]
                        buf_play_l10[t] = env.infos[:, 9]
                    buf_seed[t] = env.done_seeds
                    running_ep_ret += sc_rew

                    if env.dones.any():
                        d_idxs = np.nonzero(env.dones)[0]
                        ep_fb_used[d_idxs] = False
                        for ei in d_idxs:
                            inf = env.infos[ei]
                            won_f = 1.0 if float(inf[4]) > 0.5 else 0.0
                            ep_r = float(running_ep_ret[ei])
                            buf_ep_ret_end[t, ei] = ep_r
                            running_ep_ret[ei] = 0.0
                            sid = int(env.done_seeds[ei])
                            ante_end = int(round(float(inf[0])))
                            if is_hard_env[ei]:
                                hard_wins.append(won_f)
                            elif not is_replay_env[ei]:
                                recent_antes.append(float(inf[0]))
                                recent_wins.append(won_f)
                                recent_lens.append(float(inf[5]))
                                recent_truncs.append(1.0 if float(inf[7]) > 0.5 else 0.0)
                                if cur_scale > 0.0:
                                    ep_sc = float(inf[10]) if env.info_dim >= 11 else cur_scale
                                    if abs(ep_sc - cur_scale) < 0.05:
                                        curr_tier_wins.append(won_f)
                                # v4.4/v4.5: Mine fresh training-only Ante >= min_ante failures into Hard-Seed Bank
                                # Prioritize Ante 7-8 & killer Boss losses with 2x bank weight!
                                if (
                                    hard_hi_grp > hard_lo_grp
                                    and won_f < 0.5
                                    and ante_end >= hard_min_ante_now
                                    and sid >= 1_000_000_000
                                    and sid not in hard_seed_set
                                ):
                                    hard_seed_set.add(sid)
                                    hard_seed_list.append(sid)
                                    new_hard_seeds.append(sid)
                                    b_idx = int(round(float(inf[6])))
                                    if ante_end >= 7 or (ante_end >= 5 and b_idx in priority_boss_idxs):
                                        new_hard_seeds.append(sid)
                                    if len(hard_seed_list) > 4096:
                                        old_hs = hard_seed_list.pop(0)
                                        hard_seed_set.discard(old_hs)

                            # Record same-seed outcome (keep replay tagged distinctly via high bit)
                            key_sid = sid if not is_replay_env[ei] else (sid ^ (1 << 62))
                            lst = seed_outcomes.get(key_sid)
                            if lst is None:
                                lst = []
                                seed_outcomes[key_sid] = lst
                            else:
                                seed_outcomes.move_to_end(key_sid)
                            lst.append((won_f, ep_r))
                            while len(seed_outcomes) > 4096:
                                old_k = next(iter(seed_outcomes))
                                # v4.0 fix: flush BEFORE popping so pending_wins can still read seed_outcomes[old_k]!
                                if old_k in pending_wins:
                                    flush_pending_seed(old_k, force=True)
                                seed_outcomes.popitem(last=False)

                            if ep_frames is not None:
                                seg_start = ep_seg_start[ei]
                                ep_seg_start[ei] = t + 1
                                fr = ep_frames[ei]
                                ep_frames[ei] = []
                                if not is_replay_env[ei]:
                                    want_sil = sil_buf is not None and won_f > 0.5
                                    # Exclude hard-seed envs from calibrated outcome_buf so P(win|s) stays unbiased!
                                    want_out = outcome_buf is not None and (not is_hard_env[ei])
                                    if want_sil or want_out:
                                        rem_cap = 450 - len(fr)  # v4.0 fix: preserve Ante 7-8 of rich winning runs (was 260)
                                        if rem_cap > 0 and t >= seg_start:
                                            hi = min(t + 1, seg_start + rem_cap)
                                            s_sf = buf_sf[seg_start:hi, ei].astype(np.float16)
                                            s_si = buf_si[seg_start:hi, ei].copy()
                                            s_cf = buf_cf[seg_start:hi, ei].astype(np.float16)
                                            s_ci = buf_ci[seg_start:hi, ei].copy()
                                            s_cm = buf_cm[seg_start:hi, ei].copy()
                                            s_hf = buf_hf[seg_start:hi, ei].astype(np.float16)
                                            s_hm = buf_hm[seg_start:hi, ei].copy()
                                            s_ac = buf_act[seg_start:hi, ei]
                                            for k in range(hi - seg_start):
                                                fr.append((s_sf[k], s_si[k], s_cf[k], s_ci[k], s_cm[k], s_hf[k], s_hm[k], int(s_ac[k])))
                                        if fr and want_out:
                                            w_lbl = 1 if won_f > 0.5 else 0
                                            o_fr = [(x[0], x[1], x[2], x[3], x[4], x[5], x[6], w_lbl) for x in fr]
                                            outcome_buf.push_episode(o_fr, 1.0, 0.25, rng, is_pivotal=False)
                                        if fr and want_sil:
                                            pending_wins.setdefault(key_sid, []).append(fr)
                                            while len(pending_wins) > 256:
                                                ok, _ = next(iter(pending_wins.items()))
                                                flush_pending_seed(ok, force=True)
                                if key_sid in pending_wins:
                                    flush_pending_seed(key_sid, force=False)

                # v4.4: push newly mined Ante 5-8 hard training seeds once per rollout update
                if new_hard_seeds and hard_hi_grp > hard_lo_grp:
                    env.push_hard_seeds(new_hard_seeds)
                    new_hard_seeds.clear()

                # Carry unfinished non-replay episode tails across rollout boundary in 1 vectorized slice per env
                if ep_frames is not None:
                    for ei in range(n):
                        if is_replay_env[ei]:
                            continue
                        seg_start = ep_seg_start[ei]
                        rem_cap = 450 - len(ep_frames[ei])
                        if rem_cap > 0 and seg_start < t_len:
                            hi = min(t_len, seg_start + rem_cap)
                            s_sf = buf_sf[seg_start:hi, ei].astype(np.float16)
                            s_si = buf_si[seg_start:hi, ei].copy()
                            s_cf = buf_cf[seg_start:hi, ei].astype(np.float16)
                            s_ci = buf_ci[seg_start:hi, ei].copy()
                            s_cm = buf_cm[seg_start:hi, ei].copy()
                            s_hf = buf_hf[seg_start:hi, ei].astype(np.float16)
                            s_hm = buf_hm[seg_start:hi, ei].copy()
                            s_ac = buf_act[seg_start:hi, ei]
                            fr = ep_frames[ei]
                            for k in range(hi - seg_start):
                                fr.append((s_sf[k], s_si[k], s_cf[k], s_ci[k], s_cm[k], s_hf[k], s_hm[k], int(s_ac[k])))

                with amp_ctx:
                    _, last_val = fn_roll(
                        torch.from_numpy(env.state_f).to(device, non_blocking=True),
                        torch.from_numpy(env.state_ids).to(device, non_blocking=True),
                        torch.from_numpy(env.cand_f).to(device, non_blocking=True),
                        torch.from_numpy(env.cand_ids).to(device, non_blocking=True),
                        torch.from_numpy(env.cand_mask).to(device, non_blocking=True),
                        torch.from_numpy(env.hand_f).to(device, non_blocking=True),
                        torch.from_numpy(env.hand_mask).to(device, non_blocking=True),
                    )
            roll_s = time.perf_counter() - t_roll
            global_step += batch_steps

            # P1-4: Online continuous blind-scale promotion check
            if (
                cur_scale > 0.0
                and cur_scale < scale_target - 1e-6
                and len(curr_tier_wins) >= args.scale_min_eps
            ):
                twr = float(np.mean(curr_tier_wins))
                if twr >= args.scale_promote_wr:
                    old_sc = cur_scale
                    cur_scale = min(scale_target, round(cur_scale + args.scale_step, 3))
                    scale_promotions += 1
                    curr_tier_wins.clear()
                    env_stakes, env_scales, is_replay_env = build_curriculum_arrays(
                        args.num_envs, args.stake, cur_scale, args.replay_frac, args.seed_group_size
                    )
                    env.set_env_configs(env_stakes, env_scales)
                    print(
                        f"  *** [CURRICULUM UP @ {global_step:,}] scale {old_sc:.2f} -> {cur_scale:.2f} "
                        f"(target={scale_target:.2f}, rolling tier wr={twr:.3f} >= {args.scale_promote_wr:.2f}) ***",
                        flush=True,
                    )
                    log_f.write(
                        json.dumps({
                            "phase": "curriculum",
                            "upd": upd,
                            "global_step": global_step,
                            "old_scale": old_sc,
                            "new_scale": cur_scale,
                            "tier_wr": round(twr, 4),
                        }) + "\n"
                    )
                    log_f.flush()

            # Backward pass for exact episode/Ante targets (Dual-Critic BCE, Aux heads, RLOO/GRPO)
            win_tgt = np.zeros((t_len, n), dtype=np.float32)
            win_msk = np.zeros((t_len, n), dtype=np.float32)
            ante_tgt = np.zeros((t_len, n), dtype=np.float32)
            boss_tgt = np.zeros((t_len, n), dtype=np.float32)
            boss_msk = np.zeros((t_len, n), dtype=np.float32)
            score_tgt = np.zeros((t_len, n), dtype=np.float32)
            score_msk = np.zeros((t_len, n), dtype=np.float32)
            grpo_adv = np.zeros((t_len, n), dtype=np.float32)
            grpo_msk = np.zeros((t_len, n), dtype=np.float32)

            need_ep_targets = model.use_dual_critic or model.use_aux_heads or (args.grpo_coef > 0.0 and args.seed_group_size > 1)
            if need_ep_targets:
                ep_has_end = np.zeros((n,), dtype=bool)
                ep_won_cur = np.zeros((n,), dtype=np.float32)
                ep_fante_cur = np.zeros((n,), dtype=np.float32)
                ep_rloo_cur = np.zeros((n,), dtype=np.float32)
                ep_has_rloo = np.zeros((n,), dtype=bool)
                ante_has_end = np.zeros((n,), dtype=bool)
                ante_bclr_cur = np.zeros((n,), dtype=np.float32)
                ante_max_l10 = np.zeros((n,), dtype=np.float32)
                for t in reversed(range(t_len)):
                    done_row = buf_done[t] > 0.5
                    if done_row.any():
                        for ei in np.nonzero(done_row)[0]:
                            w_i = buf_won[t, ei]
                            fa_i = buf_ante[t, ei]
                            ep_has_end[ei] = True
                            ep_won_cur[ei] = w_i
                            ep_fante_cur[ei] = fa_i
                            ante_has_end[ei] = True
                            ante_bclr_cur[ei] = 1.0 if (w_i > 0.5 or buf_boss_clr[t, ei] > 0.5) else 0.0
                            ante_max_l10[ei] = buf_play_l10[t, ei]
                            ep_has_rloo[ei] = False
                            if args.grpo_coef > 0.0 and args.seed_group_size > 1:
                                sid = int(buf_seed[t, ei])
                                key_sid = sid if not is_replay_env[ei] else (sid ^ (1 << 62))
                                outs = seed_outcomes.get(key_sid)
                                if outs is not None and len(outs) >= 1:
                                    # v4.0 fix: Empirical-Bayes shrunk LOO baseline so the 1st/fastest early loss isn't dropped!
                                    ema_wr = float(np.mean(recent_wins)) if len(recent_wins) >= 16 else 0.40
                                    prior_k = 2.0
                                    m_other = len(outs) - 1
                                    sw_other = sum(x[0] for x in outs) - w_i
                                    ow = (sw_other + prior_k * ema_wr) / (m_other + prior_k)
                                    ret_term = 0.0
                                    if m_other >= 1:
                                        er = float(buf_ep_ret_end[t, ei])
                                        oret = (sum(x[1] for x in outs) - er) / m_other
                                        ret_term = 0.25 * (er - oret)
                                    ep_rloo_cur[ei] = (w_i - ow) + ret_term
                                    ep_has_rloo[ei] = True

                    bclr_row = (buf_boss_clr[t] > 0.5) & (~done_row)
                    if bclr_row.any():
                        ante_has_end[bclr_row] = True
                        ante_bclr_cur[bclr_row] = 1.0
                        ante_max_l10[bclr_row] = buf_play_l10[t, bclr_row]

                    cont_ante = (~done_row) & (~bclr_row)
                    ante_max_l10[cont_ante] = np.maximum(ante_max_l10[cont_ante], buf_play_l10[t, cont_ante])

                    win_msk[t] = ep_has_end.astype(np.float32)
                    win_tgt[t] = ep_won_cur
                    ante_tgt[t] = np.clip((ep_fante_cur - buf_ante[t]) / 8.0, 0.0, 1.0)
                    boss_msk[t] = ante_has_end.astype(np.float32)
                    boss_tgt[t] = ante_bclr_cur
                    has_sc = ante_has_end & (ante_max_l10 > 0.0)
                    score_msk[t] = has_sc.astype(np.float32)
                    score_tgt[t] = np.clip(ante_max_l10 / 7.0, 0.0, 1.5)
                    grpo_msk[t] = ep_has_rloo.astype(np.float32)
                    grpo_adv[t] = ep_rloo_cur

            # GAE + PPO update
            t_opt = time.perf_counter()
            b_rew = torch.from_numpy(buf_rew).to(device)
            b_done = torch.from_numpy(buf_done).to(device)
            b_val = torch.from_numpy(buf_val).to(device)
            b_adv, b_ret = compute_gae(b_rew, b_done, b_val, last_val, args.gamma, args.gae_lambda)

            f_sf = torch.from_numpy(buf_sf).view(batch_steps, env.state_dim).to(device)
            f_si = torch.from_numpy(buf_si).view(batch_steps, env.state_ids_dim).to(device)
            f_cf = torch.from_numpy(buf_cf).view(batch_steps, env.max_cands, env.cand_dim).to(device)
            f_ci = torch.from_numpy(buf_ci).view(batch_steps, env.max_cands).to(device)
            f_cm = torch.from_numpy(buf_cm).view(batch_steps, env.max_cands).to(device)
            f_hf = torch.from_numpy(buf_hf).view(batch_steps, env.max_hand_tokens, env.hand_feat_dim).to(device)
            f_hm = torch.from_numpy(buf_hm).view(batch_steps, env.max_hand_tokens).to(device)
            f_act = torch.from_numpy(buf_act).view(batch_steps).to(device)
            f_old_lp = torch.from_numpy(buf_logp).view(batch_steps).to(device)
            f_forced = torch.from_numpy(buf_forced).view(batch_steps).to(device)
            f_beh_mod = torch.from_numpy(buf_beh_mod).view(batch_steps).to(device)
            f_old_val = b_val.view(batch_steps)
            f_adv = b_adv.view(batch_steps)
            f_ret = b_ret.view(batch_steps)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

            # Mix same-seed RLOO/GRPO outcome advantages (P1-5)
            grpo_frac = 0.0
            if args.grpo_coef > 0.0 and args.seed_group_size > 1:
                gm_t = torch.from_numpy(grpo_msk).view(batch_steps).to(device)
                n_gm = float(gm_t.sum().item())
                grpo_frac = n_gm / float(batch_steps)
                if n_gm >= 64.0:
                    ga_t = torch.from_numpy(grpo_adv).view(batch_steps).to(device)
                    nz = gm_t > 0.5
                    g_std = ga_t[nz].std()
                    if float(g_std.item()) > 1e-4:
                        g_norm = ((ga_t - ga_t[nz].mean()) / (g_std + 1e-8)).clamp(-3.0, 3.0) * gm_t
                        f_adv = f_adv + args.grpo_coef * g_norm
                        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

            f_win_tgt = torch.from_numpy(win_tgt).view(batch_steps).to(device) if model.use_dual_critic else None
            f_win_msk = torch.from_numpy(win_msk).view(batch_steps).to(device) if (model.use_dual_critic or model.use_aux_heads) else None
            f_ante_tgt = torch.from_numpy(ante_tgt).view(batch_steps).to(device) if model.use_aux_heads else None
            f_boss_tgt = torch.from_numpy(boss_tgt).view(batch_steps).to(device) if model.use_aux_heads else None
            f_boss_msk = torch.from_numpy(boss_msk).view(batch_steps).to(device) if model.use_aux_heads else None
            f_score_tgt = torch.from_numpy(score_tgt).view(batch_steps).to(device) if model.use_aux_heads else None
            f_score_msk = torch.from_numpy(score_msk).view(batch_steps).to(device) if model.use_aux_heads else None

            f_ref_lp = None
            if kl_coef > 0.0 and ref_model is not None:
                f_ref_lp = torch.empty((batch_steps, env.max_cands), dtype=torch.float32, device=device)
                with torch.no_grad():
                    for r_start in range(0, batch_steps, args.minibatch_size):
                        r_end = min(batch_steps, r_start + args.minibatch_size)
                        with amp_ctx:
                            rl, _ = ref_model(
                                f_sf[r_start:r_end], f_si[r_start:r_end], f_cf[r_start:r_end],
                                f_ci[r_start:r_end], f_cm[r_start:r_end], f_hf[r_start:r_end], f_hm[r_start:r_end],
                            )
                        f_ref_lp[r_start:r_end] = F.log_softmax(rl, dim=-1)

            with torch.no_grad():
                y_var = f_ret.var(unbiased=False)
                ret_std = float(y_var.clamp(min=1e-6).sqrt().item())
                ev_val = float(
                    (1.0 - (f_ret - f_old_val).var(unbiased=False) / (y_var + 1e-8))
                    .clamp(-10.0, 1.0)
                    .item()
                )

            model.train()
            mb = args.minibatch_size
            aux_every = max(1, int(args.aux_buf_every))
            # v4.3/v6.1: 0-sync GPU scalar accumulators eliminate CUDA pipeline stalls per PPO update!
            acc = torch.zeros(14, dtype=torch.float32, device=device)
            # indices: 0=pg, 1=vf, 2=wb, 3=aux, 4=sil, 5=ent, 6=kl, 7=clip, 8=bckl, 9=agn, 10=agn_n, 11=cgn, 12=cgn_n, 13=ei
            pe_sum_t = torch.zeros(4, dtype=torch.float32, device=device)
            pe_cnt_t = torch.zeros(4, dtype=torch.float32, device=device)
            n_mb = 0
            wb_n = 0
            sil_n = 0
            ei_n = 0

            for _ in range(args.ppo_epochs):
                perm = torch.randperm(batch_steps, device=device)
                for start in range(0, batch_steps, mb):
                    idx = perm[start : start + mb]
                    do_aux_buf = (n_mb % aux_every) == 0
                    with amp_ctx:
                        out = fn_full(
                            f_sf[idx], f_si[idx], f_cf[idx], f_ci[idx], f_cm[idx], f_hf[idx], f_hm[idx]
                        )
                    logits = out["logits"]
                    new_val = out["value"]
                    win_logit = out["win_logit"]
                    aux_out = out["aux_out"]

                    log_p = F.log_softmax(logits, dim=-1)
                    probs = log_p.exp()
                    new_lp = log_p.gather(-1, f_act[idx].unsqueeze(-1)).squeeze(-1)

                    log_ratio = new_lp - f_old_lp[idx]
                    ratio = log_ratio.exp()
                    nf_m = (~f_forced[idx]).to(ratio.dtype)
                    nf_den = nf_m.sum().clamp_min(1.0)
                    onpol_m = ((~f_forced[idx]) & (~f_beh_mod[idx])).to(ratio.dtype)
                    onpol_den = onpol_m.sum().clamp_min(1.0)
                    with torch.no_grad():
                        approx_kl = (((ratio - 1.0) - log_ratio) * onpol_m).sum() / onpol_den
                        c_frac = (((ratio - 1.0).abs() > clip_now).to(ratio.dtype) * onpol_m).sum() / onpol_den

                    mb_adv = f_adv[idx]
                    s1 = mb_adv * ratio
                    s2 = mb_adv * torch.clamp(ratio, 1.0 - clip_now, 1.0 + clip_now)
                    surr = torch.min(s1, s2)
                    if args.dual_clip > 1.0:
                        surr = torch.where(mb_adv < 0.0, torch.maximum(surr, float(args.dual_clip) * mb_adv), surr)
                    policy_loss = -(surr * nf_m).sum() / nf_den

                    # Value loss: Huber (P0-1) or MSE, with adaptive/disabled clipping
                    ret_mb = f_ret[idx]
                    if args.vf_loss == "huber":
                        v_un = F.smooth_l1_loss(new_val, ret_mb, beta=args.huber_delta, reduction="none")
                        if args.vf_clip > 0.0:
                            band = args.vf_clip * ret_std
                            vc = f_old_val[idx] + torch.clamp(new_val - f_old_val[idx], -band, band)
                            v_cl = F.smooth_l1_loss(vc, ret_mb, beta=args.huber_delta, reduction="none")
                            value_loss = torch.max(v_un, v_cl).mean()
                        else:
                            value_loss = v_un.mean()
                    else:
                        if args.vf_clip == 0.0:
                            value_loss = 0.5 * ((new_val - ret_mb) ** 2).mean()
                        else:
                            band = (args.clip_coef * 4.0) if args.vf_clip < 0.0 else (args.vf_clip * ret_std)
                            vc = f_old_val[idx] + torch.clamp(new_val - f_old_val[idx], -band, band)
                            value_loss = 0.5 * torch.max((new_val - ret_mb) ** 2, (vc - ret_mb) ** 2).mean()

                    # Dual-Critic exact BCE win-probability head (v4.0/v4.3: complete-episode buffer, decimated via --aux-buf-every)
                    critic_loss = value_loss
                    if win_logit is not None and args.win_bce_coef > 0.0:
                        if outcome_buf is not None and outcome_buf.size >= 512:
                            if do_aux_buf:
                                osf, osi, ocf, oci, ocm, ohf, ohm, owon, _ = outcome_buf.sample(args.sil_mb, rng, device)
                                with amp_ctx:
                                    o_wl = fn_win(osf, osi, ocf, oci, ocm, ohf, ohm)
                                if o_wl is not None:
                                    wb = F.binary_cross_entropy_with_logits(o_wl, owon.float())
                                    critic_loss = critic_loss + args.win_bce_coef * wb
                                    acc[2] = acc[2] + wb.detach()
                                    wb_n += 1
                        elif f_win_tgt is not None and f_win_msk is not None:
                            wm_f = (f_win_msk[idx] > 0.5).to(win_logit.dtype)
                            wm_cnt = wm_f.sum()
                            wb_raw = F.binary_cross_entropy_with_logits(win_logit, f_win_tgt[idx], reduction="none")
                            wb = (wb_raw * wm_f).sum() / wm_cnt.clamp_min(1.0)
                            critic_loss = critic_loss + args.win_bce_coef * wb
                            acc[2] = acc[2] + wb.detach()
                            wb_n += 1

                    valid = f_cm[idx].bool()
                    safe_lp = torch.where(valid, log_p, torch.zeros_like(log_p))
                    ent_row = -(probs * safe_lp).sum(dim=-1)
                    entropy = ent_row.mean()
                    is_choice = valid.sum(dim=-1) >= 2
                    ph_id = f_sf[idx, :4].argmax(dim=-1)
                    ent_bonus = ent_coef * entropy
                    if args.phase_ent:
                        ent_bonus = torch.zeros((), dtype=entropy.dtype, device=device)
                    for pid in range(4):
                        pm_f = (is_choice & (ph_id == pid)).to(ent_row.dtype)
                        cnt_f = pm_f.sum()
                        ent_sum_p = (ent_row * pm_f).sum()
                        pe_sum_t[pid] = pe_sum_t[pid] + ent_sum_p.detach()
                        pe_cnt_t[pid] = pe_cnt_t[pid] + cnt_f.detach()
                        if args.phase_ent:
                            mp_ent = ent_sum_p / cnt_f.clamp_min(1.0)
                            wp = (cnt_f / 32.0).clamp(max=1.0) * (0.25 if pid == 0 else 1.0)
                            ent_bonus = ent_bonus + (phase_ent_coef[pid] * wp) * mp_ent

                    actor_loss = policy_loss - ent_bonus
                    if kl_coef > 0.0 and f_ref_lp is not None:
                        safe_ref_lp = torch.where(valid, f_ref_lp[idx], torch.zeros_like(log_p))
                        bc_kl = (probs * (safe_lp - safe_ref_lp)).sum(dim=-1).mean()
                        actor_loss = actor_loss + kl_coef * bc_kl
                        acc[8] = acc[8] + bc_kl.detach()

                    # Dense per-step Actor auxiliary heads (P2-8, branchless 0-sync GPU masks)
                    if aux_out is not None and args.aux_coef > 0.0 and not in_critic_warmup:
                        bm_f = (f_boss_msk[idx] > 0.5).to(aux_out.dtype)
                        am_f = (f_win_msk[idx] > 0.5).to(aux_out.dtype)
                        sm_f = (f_score_msk[idx] > 0.5).to(aux_out.dtype)
                        al_b = (F.binary_cross_entropy_with_logits(aux_out[:, 0], f_boss_tgt[idx], reduction="none") * bm_f).sum() / bm_f.sum().clamp_min(1.0)
                        al_a = (F.smooth_l1_loss(aux_out[:, 1], f_ante_tgt[idx], beta=0.25, reduction="none") * am_f).sum() / am_f.sum().clamp_min(1.0)
                        al_s = (F.smooth_l1_loss(aux_out[:, 2], f_score_tgt[idx], beta=0.25, reduction="none") * sm_f).sum() / sm_f.sum().clamp_min(1.0)
                        hb = (bm_f.sum() > 0).to(aux_out.dtype)
                        ha = (am_f.sum() > 0).to(aux_out.dtype)
                        hs = (sm_f.sum() > 0).to(aux_out.dtype)
                        denom_a = (hb + ha + hs).clamp_min(1.0)
                        al = (al_b * hb + al_a * ha + al_s * hs) / denom_a
                        actor_loss = actor_loss + args.aux_coef * al
                        acc[3] = acc[3] + al.detach()

                    # v4.0/v4.3 fixed Pivotal-Seed ReST / SIL loss (decimated via --aux-buf-every)
                    if do_aux_buf and sil_buf is not None and args.sil_coef > 0.0 and sil_buf.size >= 512 and not in_critic_warmup:
                        ssf, ssi, scf, sci, scm, shf, shm, sact, _ = sil_buf.sample(args.sil_mb, rng, device)
                        with amp_ctx:
                            s_logits = fn_logits(ssf, ssi, scf, sci, scm, shf, shm)
                        s_lp = F.log_softmax(s_logits, dim=-1)
                        s_lpa = s_lp.gather(-1, sact.unsqueeze(-1)).squeeze(-1)
                        s_prob = s_lpa.detach().exp()
                        # v4.1: lower gate to 0.005 (soft_w >= 0.25) so winning rare-macro DC/RerollBoss trajectories enter SIL smoothly
                        tr_gate = ((s_prob >= 0.005) & (s_prob <= 0.78)).to(s_lpa.dtype)
                        soft_w = (s_prob / 0.15).clamp(min=0.25, max=1.0).to(s_lpa.dtype)
                        sl = (tr_gate * soft_w * (-s_lpa).clamp(max=5.5)).sum() / float(max(1, sact.numel()))
                        actor_loss = actor_loss + args.sil_coef * sl
                        acc[4] = acc[4] + sl.detach()
                        sil_n += 1

                    # v6.1: Training-Time Counterfactual Macro-EI override distillation (decimated via --aux-buf-every)
                    if do_aux_buf and macro_ei is not None and float(args.macro_ei_coef) > 0.0 and not in_critic_warmup:
                        ei_l = macro_ei.compute_loss(
                            fn_logits, device, amp_ctx=amp_ctx, rng=rng, mb_size=min(128, int(args.sil_mb))
                        )
                        if ei_l is not None:
                            actor_loss = actor_loss + float(args.macro_ei_coef) * ei_l
                            acc[13] = acc[13] + ei_l.detach()
                            ei_n += 1

                    actor_opt.zero_grad(set_to_none=True)
                    critic_opt.zero_grad(set_to_none=True)
                    total_loss = critic_loss if in_critic_warmup else (actor_loss + (critic_loss if model.decouple_value else args.vf_coef * critic_loss))

                    nc_mult = float(args.new_col_lr_mult)
                    nc_snaps = []
                    if nc_mult > 1.0:
                        with torch.no_grad():
                            if not in_critic_warmup:
                                if new_s_idx is not None:
                                    nc_snaps.append((model.state_in.weight, new_s_idx, model.state_in.weight.index_select(1, new_s_idx).detach().clone()))
                                if new_c_idx is not None:
                                    nc_snaps.append((model.cand_in.weight, new_c_idx, model.cand_in.weight.index_select(1, new_c_idx).detach().clone()))
                                if boost_hsb:
                                    nc_snaps.append((model.hand_sel_bias, None, model.hand_sel_bias.detach().clone()))
                            if new_vs_idx is not None:
                                nc_snaps.append((model.v_state_in.weight, new_vs_idx, model.v_state_in.weight.index_select(1, new_vs_idx).detach().clone()))
                            if new_vc_idx is not None:
                                nc_snaps.append((model.v_cand_enc.weight, new_vc_idx, model.v_cand_enc.weight.index_select(1, new_vc_idx).detach().clone()))

                    if ppo_scaler is not None:
                        ppo_scaler.scale(total_loss).backward()
                        if not in_critic_warmup:
                            ppo_scaler.unscale_(actor_opt)
                            agn = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm)
                            afin = torch.isfinite(agn)
                            acc[9] = acc[9] + torch.where(afin, agn.float(), torch.zeros((), device=device))
                            acc[10] = acc[10] + afin.float()
                            ppo_scaler.step(actor_opt)
                        ppo_scaler.unscale_(critic_opt)
                        cgn = nn.utils.clip_grad_norm_(critic_params, args.critic_max_grad_norm)
                        cfin = torch.isfinite(cgn)
                        acc[11] = acc[11] + torch.where(cfin, cgn.float(), torch.zeros((), device=device))
                        acc[12] = acc[12] + cfin.float()
                        ppo_scaler.step(critic_opt)
                        ppo_scaler.update()
                    else:
                        total_loss.backward()
                        if not in_critic_warmup:
                            agn = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm)
                            afin = torch.isfinite(agn)
                            acc[9] = acc[9] + torch.where(afin, agn.float(), torch.zeros((), device=device))
                            acc[10] = acc[10] + afin.float()
                            actor_opt.step()
                        cgn = nn.utils.clip_grad_norm_(critic_params, args.critic_max_grad_norm)
                        cfin = torch.isfinite(cgn)
                        acc[11] = acc[11] + torch.where(cfin, cgn.float(), torch.zeros((), device=device))
                        acc[12] = acc[12] + cfin.float()
                        critic_opt.step()

                    if nc_snaps:
                        with torch.no_grad():
                            alpha_extra = nc_mult - 1.0
                            for param, cidx, snap in nc_snaps:
                                if cidx is None:
                                    delta = param.data - snap
                                    safe_d = torch.where(torch.isfinite(delta), delta, torch.zeros_like(delta))
                                    param.data.add_(safe_d, alpha=alpha_extra)
                                else:
                                    cur_cols = param.data.index_select(1, cidx)
                                    delta = cur_cols - snap
                                    safe_d = torch.where(torch.isfinite(delta), delta, torch.zeros_like(delta))
                                    param.data.index_copy_(1, cidx, cur_cols + alpha_extra * safe_d)

                    acc[0] = acc[0] + policy_loss.detach()
                    acc[1] = acc[1] + value_loss.detach()
                    acc[5] = acc[5] + entropy.detach()
                    acc[6] = acc[6] + approx_kl.detach()
                    acc[7] = acc[7] + c_frac.detach()
                    n_mb += 1

            # v4.3: Single consolidated GPU->CPU scalar read after all PPO epochs!
            acc_v = acc.cpu().tolist()
            pg_l, vf_l, wb_l, aux_l, sil_l, ent_l, kl_l, clip_f, bc_kl_l, agn_l, agn_n, cgn_l, cgn_n, ei_l_sum = acc_v
            pe_sum = pe_sum_t.cpu().tolist()
            pe_cnt = pe_cnt_t.cpu().tolist()

            # v6.1: Periodically collect verified counterfactual Macro-EI overrides on live training roots!
            if macro_ei is not None and (not in_critic_warmup) and (upd % max(1, int(args.macro_ei_every)) == 0):
                last_ei_stat = macro_ei.collect_overrides(
                    env,
                    model,
                    device,
                    is_replay_env=is_replay_env,
                    amp_ctx=amp_ctx,
                    rng=rng,
                )

            # v5.1/v5.2: Full-Episode Same-Seed Group-Relative Macro-MC GRPO step (strict 1-use on-policy!)
            mc_stat = None
            mc_every = max(1, int(args.macro_mc_every))
            if macro_mc is not None and (not in_critic_warmup) and (upd % mc_every == 0):
                mc_stat = macro_mc.step_update(
                    model,
                    actor_opt,
                    critic_opt,
                    actor_params,
                    critic_params,
                    device,
                    amp_ctx=amp_ctx,
                    ppo_scaler=ppo_scaler,
                    clip=clip_now,
                    dual_clip=float(args.dual_clip) if float(args.dual_clip) > 1.0 else 2.0,
                    vf_coef=float(args.vf_coef),
                    huber_delta=float(args.huber_delta),
                    win_bce_coef=float(args.win_bce_coef),
                    ent_coef=max(0.0, float(ent_coef)),
                    max_grad_norm=float(args.max_grad_norm),
                    critic_max_grad_norm=float(args.critic_max_grad_norm),
                    lr_scale=float(args.macro_mc_lr_scale),
                    min_batch=int(args.macro_mc_min_batch),
                    max_batch=int(args.macro_mc_max_batch),
                    max_steps=int(args.macro_mc_max_steps),
                    rng=rng,
                )
                if mc_stat is not None:
                    last_mc_stat = mc_stat

            # v4.3/v4.5/v5.0: Rolling Window-Tail SWA (continuous) or Cosine-Tail SWA / Polyak EMA
            last_kl = kl_l / max(1, n_mb)
            if (continuous_mode or float(args.ema_decay) > 0.0) and not in_critic_warmup:
                if use_tail_swa:
                    in_swa_tail = (
                        (global_step - win_step_start) >= int(0.50 * args.continuous_confirm_steps)
                        if continuous_mode
                        else (frac >= float(args.ema_start_frac))
                    )
                    if in_swa_tail:
                        with torch.no_grad():
                            if ema_sd is None:
                                ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                                ema_updates = 1
                            else:
                                ema_updates += 1
                                a_swa = 1.0 / float(ema_updates)
                                for k, v in model.state_dict().items():
                                    if v.is_floating_point():
                                        ema_sd[k].mul_(1.0 - a_swa).add_(v.detach().float(), alpha=a_swa)
                                    else:
                                        ema_sd[k].copy_(v)
                elif ema_sd is not None:
                    with torch.no_grad():
                        d_ema = min(float(args.ema_decay), (ema_updates + 1.0) / (ema_updates + 10.0))
                        for k, v in model.state_dict().items():
                            if v.is_floating_point():
                                ema_sd[k].mul_(d_ema).add_(v.detach().float(), alpha=1.0 - d_ema)
                            else:
                                ema_sd[k].copy_(v)
                        ema_updates += 1

            opt_s = time.perf_counter() - t_opt
            last_entropy = ent_l / max(1, n_mb)
            for pid in range(4):
                if pe_cnt[pid] > 0:
                    last_pe[pid] = pe_sum[pid] / pe_cnt[pid]
                    if args.phase_ent and not in_critic_warmup:
                        err_p = (pe_targets[pid] - last_pe[pid]) / max(0.05, pe_targets[pid])
                        step_p = 0.0025 * float(np.clip(err_p, -1.5, 1.5))
                        phase_ent_coef[pid] = float(np.clip(phase_ent_coef[pid] + step_p, pe_lo[pid], pe_hi[pid]))
            elapsed_m = (time.perf_counter() - t_start) / 60.0
            sps = batch_steps / max(1e-6, roll_s + opt_s)
            sps_sum += sps
            sps_cnt += 1
            avg_sps = sps_sum / sps_cnt

            if upd == 1 or upd % args.log_every == 0 or upd == num_updates:
                tr_wr = float(np.mean(recent_wins)) if recent_wins else 0.0
                tr_ante = float(np.mean(recent_antes)) if recent_antes else 0.0
                tr_len = float(np.mean(recent_lens)) if recent_lens else 0.0
                tr_trunc = float(np.mean(recent_truncs)) if recent_truncs else 0.0
                agn_avg = agn_l / max(1.0, agn_n)
                cgn_avg = cgn_l / max(1.0, cgn_n)
                rec = {
                    "phase": "ppo",
                    "upd": upd,
                    "global_step": global_step,
                    "train_wr": round(tr_wr, 4),
                    "train_ante": round(tr_ante, 3),
                    "train_len": round(tr_len, 1),
                    "train_trunc": round(tr_trunc, 4),
                    "pg_loss": round(pg_l / n_mb, 4),
                    "vf_loss": round(vf_l / n_mb, 4),
                    "win_bce": round(wb_l / max(1, wb_n), 4),
                    "aux_loss": round(aux_l / n_mb, 4),
                    "sil_loss": round(sil_l / max(1, sil_n), 4),
                    "sil_size": sil_buf.size if sil_buf is not None else 0,
                    "sil_piv_eps": sil_buf.pivotal_eps if sil_buf is not None else 0,
                    "grpo_frac": round(grpo_frac, 3),
                    "cur_scale": round(cur_scale, 3),
                    "explained_var": round(ev_val, 4),
                    "grad_norm": round(agn_avg, 4),
                    "actor_gn": round(agn_avg, 4),
                    "critic_gn": round(cgn_avg, 4),
                    "entropy": round(ent_l / n_mb, 4),
                    "phase_ent": [round(x, 3) for x in last_pe],
                    "phase_ent_coef": [round(x, 5) for x in phase_ent_coef],
                    "kl": round(kl_l / n_mb, 4),
                    "clip_frac": round(clip_f / n_mb, 4),
                    "bc_kl": round(bc_kl_l / n_mb, 4),
                    "lr": round(lr_now, 7),
                    "ent_coef": round(ent_coef, 6),
                    "sps": round(sps, 1),
                    "avg_sps": round(avg_sps, 1),
                    "hard_pool": len(hard_seed_list),
                    "hard_wr": round(float(np.mean(hard_wins)), 4) if hard_wins else None,
                    "macro_mc": {k: round(v, 4) for k, v in last_mc_stat.items()} if last_mc_stat is not None else None,
                    "macro_ei": {
                        "loss": round(ei_l_sum / max(1, ei_n), 4),
                        "buf": macro_ei.buf.size,
                        "tot_ovr": macro_ei.total_overrides,
                        "pb_ovr": macro_ei.preblind_overrides,
                        "sh_ovr": macro_ei.shop_overrides,
                        "last_ms": round(macro_ei.last_run_ms, 1),
                    } if macro_ei is not None else None,
                    "roll_s": round(roll_s, 2),
                    "opt_s": round(opt_s, 2),
                    "elapsed_m": round(elapsed_m, 2),
                }
                w_tag = "[WU]" if in_critic_warmup else ""
                sc_tag = f" sc={cur_scale:.2f}" if cur_scale > 0.0 else ""
                hs_tag = f" hs={len(hard_seed_list)}({float(np.mean(hard_wins)):.2f})" if (hard_hi_grp > hard_lo_grp and hard_wins) else (f" hs={len(hard_seed_list)}" if hard_hi_grp > hard_lo_grp else "")
                if last_mc_stat is not None:
                    cf_part = f"/cf{int(last_mc_stat.get('cf_beat', 0))}:{int(last_mc_stat.get('cf_eps', 0))}" if last_mc_stat.get("cf_eps", 0) > 0 else ""
                    mc_tag = f" mmc={int(last_mc_stat['groups'])}g/{int(last_mc_stat['mixed'])}m{cf_part}(kl={last_mc_stat['kl']:.4f})"
                else:
                    mc_tag = ""
                ei_tag = f" ei={macro_ei.buf.size}({macro_ei.preblind_overrides}pb/{macro_ei.shop_overrides}sh)" if macro_ei is not None else ""
                print(
                    f"[PPO{w_tag} {upd:4d}/{num_updates}] step={global_step:>10,} | "
                    f"wr={tr_wr:.3f} ante={tr_ante:.2f} len={tr_len:.0f}{sc_tag}{hs_tag}{mc_tag}{ei_tag} | "
                    f"pg={rec['pg_loss']:+.4f} vf={rec['vf_loss']:.4f} wb={rec['win_bce']:.3f} "
                    f"ev={rec['explained_var']:.3f} agn={agn_avg:.2f} cgn={cgn_avg:.2f} "
                    f"aux={rec['aux_loss']:.3f} sil={rec['sil_loss']:.3f}({rec['sil_piv_eps']}) "
                    f"ent={rec['entropy']:.3f} pe={last_pe[0]:.2f}/{last_pe[1]:.2f}/{last_pe[2]:.2f}/{last_pe[3]:.2f} kl={rec['kl']:.4f} | "
                    f"{sps:,.0f} sps (r={roll_s:.2f}s o={opt_s:.2f}s) | {elapsed_m:.1f}m",
                    flush=True,
                )
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()

            dev_trigger_confirm = False
            if args.dev_seeds > 0 and (upd % args.eval_every == 0 or upd == num_updates):
                ev = evaluate_policy(
                    model,
                    device,
                    num_seeds=args.dev_seeds,
                    seed_offset=args.dev_seed_offset,
                    num_threads=args.threads,
                    deck=args.deck,
                    stake=args.stake,
                    greedy=True,
                    use_bf16=use_bf16,
                    auto_hand_order=bool(args.auto_hand_order),
                )
                print(
                    f"  >>> [DEV-{args.dev_seeds} @ {global_step:,}] greedy wr={ev['win_rate']:.4f} "
                    f"({ev['wins']}/{args.dev_seeds}, CI={ev['ci95']}) mean_ante={ev['mean_ante']:.2f} "
                    f"trunc={ev['truncs']}",
                    flush=True,
                )
                log_f.write(json.dumps({"phase": "dev_eval", "upd": upd, "global_step": global_step, "cur_scale": round(cur_scale, 3), **ev}) + "\n")
                log_f.flush()
                if continuous_mode and (
                    ev["win_rate"] > win_best_dev_wr
                    or (ev["win_rate"] == win_best_dev_wr and ev["mean_ante"] >= win_best_dev_ante)
                ):
                    win_best_dev_wr = ev["win_rate"]
                    win_best_dev_ante = ev["mean_ante"]
                    win_best_dev_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if ev["win_rate"] > best_dev_wr or (
                    ev["win_rate"] == best_dev_wr and ev["mean_ante"] >= best_dev_ante
                ):
                    best_dev_wr = ev["win_rate"]
                    best_dev_ante = ev["mean_ante"]
                    save_ckpt(
                        args.out_dir / "best.pt",
                        model,
                        actor_opt,
                        model_cfg,
                        {
                            "global_step": global_step,
                            "upd": upd,
                            "best_dev_wr": best_dev_wr,
                            "best_dev_ante": best_dev_ante,
                            "reward_scale": args.reward_scale,
                            "cur_scale": round(cur_scale, 3),
                            "scale_promotions": scale_promotions,
                            "avg_sps": round(avg_sps, 1),
                            "hard_pool_size": len(hard_seed_list),
                            "dev_eval": ev,
                        },
                        critic_opt=critic_opt,
                    )
                    print(f"  >>> Saved new best.pt (dev wr={best_dev_wr:.4f}, ante={best_dev_ante:.2f})", flush=True)
                if continuous_mode:
                    if ev["win_rate"] >= args.confirm_target_wr + 0.020 and (global_step - last_confirm_step) >= max(4_000_000, args.continuous_confirm_steps // 3):
                        dev_trigger_confirm = True
                elif ev["win_rate"] >= args.target_win_rate and ev["ci95"][0] > 0.55 and frac >= float(args.min_early_stop_frac):
                    print(f"Reached target dev win rate {ev['win_rate']:.4f} >= {args.target_win_rate:.4f} (frac={frac:.2f}); stopping early!", flush=True)
                    save_ckpt(
                        args.out_dir / "latest.pt",
                        model,
                        actor_opt,
                        model_cfg,
                        {"global_step": global_step, "upd": upd, "best_dev_wr": best_dev_wr, "reward_scale": args.reward_scale, "cur_scale": round(cur_scale, 3), "avg_sps": round(avg_sps, 1), "hard_pool_size": len(hard_seed_list)},
                        critic_opt=critic_opt,
                    )
                    save_ema_ckpt(global_step, upd)
                    break

            if continuous_mode:
                due_confirm = (
                    (global_step - last_confirm_step) >= args.continuous_confirm_steps
                    or dev_trigger_confirm
                    or upd == num_updates
                    or elapsed_m >= args.max_minutes
                )
                if due_confirm:
                    cleared_now = run_continuous_confirm(global_step, upd, is_final=(upd == num_updates or elapsed_m >= args.max_minutes))
                    if cleared_now:
                        print(f"*** [STAKE {args.stake} CLEARED @ {global_step:,}] confirmed val={ctrl.best_val_wr:.4f} >= {args.confirm_target_wr:.4f}! ***", flush=True)
                        break
                    if elapsed_m >= args.max_minutes:
                        print(f"Hit time budget {elapsed_m:.1f}m >= {args.max_minutes:.1f}m in continuous mode; finishing cleanly.", flush=True)
                        break
            else:
                if upd % args.save_every == 0 or upd == num_updates:
                    save_ckpt(
                        args.out_dir / "latest.pt",
                        model,
                        actor_opt,
                        model_cfg,
                        {"global_step": global_step, "upd": upd, "best_dev_wr": best_dev_wr, "reward_scale": args.reward_scale, "cur_scale": round(cur_scale, 3), "avg_sps": round(avg_sps, 1), "hard_pool_size": len(hard_seed_list)},
                        critic_opt=critic_opt,
                    )
                    save_ema_ckpt(global_step, upd)

                if elapsed_m >= args.max_minutes:
                    print(f"Hit time budget {elapsed_m:.1f}m >= {args.max_minutes:.1f}m; saving & finishing.", flush=True)
                    save_ckpt(
                        args.out_dir / "latest.pt",
                        model,
                        actor_opt,
                        model_cfg,
                        {"global_step": global_step, "upd": upd, "best_dev_wr": best_dev_wr, "reward_scale": args.reward_scale, "cur_scale": round(cur_scale, 3), "avg_sps": round(avg_sps, 1), "hard_pool_size": len(hard_seed_list)},
                        critic_opt=critic_opt,
                    )
                    save_ema_ckpt(global_step, upd)
                    break
    finally:
        if args.hard_seed_pool_out and hard_seed_list:
            try:
                # Graduate already-mastered seeds (>= 62.5% win rate over >= 4 attempts) out of the hard pool
                kept_hs: List[int] = []
                for s_val in hard_seed_list:
                    if s_val < 1_000_000_000:
                        continue
                    outs = seed_outcomes.get(s_val)
                    if outs and len(outs) >= 4:
                        s_wr = sum(1 for w, _ in outs if w > 0.5) / len(outs)
                        if s_wr >= 0.625:
                            continue
                    kept_hs.append(int(s_val))
                if len(kept_hs) > 4096:
                    kept_hs = kept_hs[-4096:]
                args.hard_seed_pool_out.parent.mkdir(parents=True, exist_ok=True)
                tmp_hp = args.hard_seed_pool_out.with_suffix(".tmp")
                tmp_hp.write_text(
                    json.dumps(
                        {
                            "stake": args.stake,
                            "min_ante": args.hard_seed_min_ante,
                            "count": len(kept_hs),
                            "seeds": kept_hs,
                        }
                    )
                )
                tmp_hp.replace(args.hard_seed_pool_out)
                print(
                    f"[hard-seed] Saved {len(kept_hs)} unsolved training hard seeds (from {len(hard_seed_list)}) -> {args.hard_seed_pool_out.name}",
                    flush=True,
                )
            except Exception as ex:
                print(f"[hard-seed] warn saving {args.hard_seed_pool_out}: {ex}", flush=True)
        if macro_ei is not None:
            macro_ei.close()
        env.close()

    best_path = args.out_dir / "best.pt"
    if not best_path.exists():
        best_path = args.out_dir / "latest.pt"
    if args.test_seeds > 0 and best_path.exists():
        ck = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        test_g = evaluate_policy(
            model, device, num_seeds=args.test_seeds, seed_offset=args.test_seed_offset,
            num_threads=args.threads, deck=args.deck, stake=args.stake, greedy=True,
            use_bf16=use_bf16, auto_hand_order=bool(args.auto_hand_order),
        )
        test_s = evaluate_policy(
            model, device, num_seeds=args.test_seeds, seed_offset=args.test_seed_offset,
            num_threads=args.threads, deck=args.deck, stake=args.stake, greedy=False,
            temperature=1.0, use_bf16=use_bf16, auto_hand_order=bool(args.auto_hand_order),
        )
        test_nodrag = evaluate_policy(
            model, device, num_seeds=args.test_seeds, seed_offset=args.test_seed_offset,
            num_threads=args.threads, deck=args.deck, stake=args.stake, greedy=True,
            use_bf16=use_bf16, auto_hand_order=False,
        )
        summary = {
            "best_ckpt": str(best_path),
            "meta": ck.get("meta", {}),
            "greedy": test_g,
            "sampled": test_s,
            "greedy_no_drag": test_nodrag,
        }
        (args.out_dir / "test_report.json").write_text(json.dumps(summary, indent=2))
        print(
            f"=== FINAL TEST-{args.test_seeds} ({best_path.name}) ===\n"
            f"  GREEDY (drag=1): wr={test_g['win_rate']:.4f} ({test_g['wins']}/{args.test_seeds}, 95% CI {test_g['ci95']}) "
            f"mean_ante={test_g['mean_ante']:.2f} loss_by_ante={test_g['loss_by_ante']}\n"
            f"  SAMPLED(drag=1): wr={test_s['win_rate']:.4f} ({test_s['wins']}/{args.test_seeds}, 95% CI {test_s['ci95']}) "
            f"mean_ante={test_s['mean_ante']:.2f}\n"
            f"  GREEDY (drag=0): wr={test_nodrag['win_rate']:.4f} ({test_nodrag['wins']}/{args.test_seeds}, 95% CI {test_nodrag['ci95']}) "
            f"mean_ante={test_nodrag['mean_ante']:.2f}",
            flush=True,
        )
        log_f.write(json.dumps({"phase": "final_test", "greedy": test_g, "sampled": test_s, "greedy_no_drag": test_nodrag}) + "\n")

    log_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
