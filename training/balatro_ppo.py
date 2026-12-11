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
from training.eval_policy import evaluate_policy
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
    ) -> None:
        self.capacity = max(512, int(capacity))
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

    def push_episode(
        self,
        frames: List[tuple],
        weight: float,
        keep_prob: float,
        rng: np.random.Generator,
        is_pivotal: bool = False,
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
            self.wt[i] = w
            self.pos = (i + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1
            self.total_added += 1
        return len(chosen)

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        w = self.wt[: self.size].astype(np.float64)
        wsum = w.sum()
        if wsum <= 0.0:
            idx = rng.integers(0, self.size, size=batch_size)
        else:
            p = w / wsum
            idx = rng.choice(self.size, size=batch_size, replace=(batch_size > self.size), p=p)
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

    # v4.0/v4.1: Per-phase closed-loop entropy targeting, auto zero-init column boost, rare-macro exploration, & keep-optim warmup
    ap.add_argument("--phase-ent", action="store_true", help="Independent per-phase entropy controllers for PreBlind/Blind/Shop/Pack")
    ap.add_argument("--phase-ent-targets", type=str, default="0.11,0.46,0.40,0.36", help="Comma-separated multi-choice target entropy for PreBlind,Blind,Shop,Pack")
    ap.add_argument("--phase-ent-end-scale", type=float, default=1.0, help="v4.1: linearly anneal phase-ent targets from 1.0x to this scale over frac in [0.3, 1.0]")
    ap.add_argument("--new-col-lr-mult", type=float, default=1.0, help="Effective Actor step multiplier for genuinely near-zero newly expanded tail columns (norm < 1e-3)")
    ap.add_argument("--rare-macro-eps", type=float, default=0.0, help="v4.1: training-only unbiased off-policy IS exploration floor for Director's Cut ($25+) and RerollBoss (scary boss); 0 in polish/eval")
    ap.add_argument("--keep-optim-warmup", type=int, default=8, help="Linear LR warmup updates (0.2x->1.0x) when --keep-optim is set")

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
        need_expand = args.upgrade_v3 and not (
            old_cfg.get("use_joker_self_attn")
            and old_cfg.get("use_hand_attn")
            and old_cfg.get("decouple_value")
            and old_cfg.get("use_dual_critic")
            and old_cfg.get("use_aux_heads")
        )
        if need_expand or old_cfg.get("state_dim") != env.state_dim or old_cfg.get("cand_dim") != env.cand_dim:
            model, model_cfg = expand_checkpoint_to_v3(
                resumed_ck,
                state_dim=env.state_dim,
                cand_dim=env.cand_dim,
                hand_dim=env.hand_feat_dim,
                use_joker_self_attn=bool(args.upgrade_v3 or old_cfg.get("use_joker_self_attn", False)),
                use_hand_attn=bool(args.upgrade_v3 or old_cfg.get("use_hand_attn", False)),
                decouple_value=bool(args.upgrade_v3 or old_cfg.get("decouple_value", False)),
                use_dual_critic=bool(args.upgrade_v3 or old_cfg.get("use_dual_critic", False)),
                use_aux_heads=bool(args.upgrade_v3 or old_cfg.get("use_aux_heads", False)),
                value_scale_factor=val_scale_factor,
            )
            model = model.to(device)
            print(
                f"[v3-expand] Zero-diff expanded checkpoint -> params={model.param_count():,} "
                f"(val_scale={val_scale_factor:.4f}, prev_rs={prev_rs:.4f} -> rs={args.reward_scale:.4f})",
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
        model_cfg = {
            "state_dim": env.state_dim,
            "cand_dim": env.cand_dim,
            "vocab_size": env.vocab_size,
            "d_model": args.d_model,
            "item_emb_dim": args.item_emb_dim,
            "num_heads": args.num_heads,
            "num_attn_layers": args.num_attn_layers,
            "use_joker_cross_attn": bool(args.use_joker_cross_attn or args.upgrade_v3),
            "hand_dim": env.hand_feat_dim,
            "use_joker_self_attn": bool(args.upgrade_v3),
            "use_hand_attn": bool(args.upgrade_v3),
            "decouple_value": bool(args.upgrade_v3),
            "use_dual_critic": bool(args.upgrade_v3),
            "use_aux_heads": bool(args.upgrade_v3),
        }
        model = BalatroActorCritic(**model_cfg).to(device)

    actor_params = list(model.actor_parameters())
    critic_params = list(model.critic_parameters())
    actor_opt = torch.optim.AdamW(actor_params, lr=args.lr, eps=1e-5, weight_decay=1e-4)
    critic_opt = torch.optim.AdamW(critic_params, lr=args.lr * args.critic_lr_mult, eps=1e-5, weight_decay=1e-4)

    if resumed_ck is not None and args.keep_optim:
        try:
            if "optimizer" in resumed_ck and "critic_optimizer" in resumed_ck:
                actor_opt.load_state_dict(resumed_ck["optimizer"])
                critic_opt.load_state_dict(resumed_ck["critic_optimizer"])
                print("[optim] Restored Actor & Critic AdamW state cleanly.", flush=True)
        except Exception as ex:
            print(f"[optim] Skipped restoring AdamW state (arch changed): {ex}", flush=True)

    print(
        f"device={device} amp={amp_label} params={model.param_count():,} "
        f"(actor={sum(p.numel() for p in actor_params):,} critic={sum(p.numel() for p in critic_params):,}) "
        f"v3={{jsa:{model.use_joker_self_attn}, ha:{model.use_hand_attn}, decV:{model.decouple_value}, "
        f"dual:{model.use_dual_critic}, aux:{model.use_aux_heads}}} "
        f"envs={args.num_envs} thr={args.threads} T={args.rollout_len} batch={args.num_envs * args.rollout_len:,} "
        f"rs={args.reward_scale} vf={args.vf_loss} G={args.seed_group_size} grpo={args.grpo_coef} "
        f"sil={args.sil_coef} scale={cur_scale:.2f}->{scale_target:.2f} rep={args.replay_frac:.2f}",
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
        # v4.0: Complete-episode (step 0..done) buffer eliminates T=128 right-censoring on win_prob_head!
        outcome_buf = PivotalSILBuffer(
            24576, env.state_dim, env.state_ids_dim,
            env.max_cands, env.cand_dim, env.max_hand_tokens, env.hand_feat_dim,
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
            sil_buf.push_episode(frames, wt, kp, rng, is_pivotal=piv)

    env.reset()
    recent_wins: deque[float] = deque(maxlen=512)
    recent_antes: deque[float] = deque(maxlen=512)
    recent_lens: deque[float] = deque(maxlen=512)
    recent_truncs: deque[float] = deque(maxlen=512)
    curr_tier_wins: deque[float] = deque(maxlen=max(128, args.scale_min_eps * 2))
    scale_promotions = 0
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
    pe_lo = [-0.005, -0.008, -0.006, -0.006]
    pe_hi = [0.022, 0.012, 0.032, 0.032]
    last_pe = [0.0, 0.0, 0.0, 0.0]

    # v4.2: auto-detect newly expanded OR immature (norm < 0.20) tail columns so v4.1 cols (currently ~0.05) & dormant Stake 4+ sticker cols (0.0) get boosted while matured v3.2/v4.0 cols (>= 0.29) stay at 1.0x LR!
    new_s_idx: Optional[torch.Tensor] = None
    new_c_idx: Optional[torch.Tensor] = None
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
            if getattr(model, "has_hand_sel_bias", False) and float(model.hand_sel_bias.float().norm().item()) < 0.05:
                boost_hsb = True
        print(
            f"[new-col-boost] mult={args.new_col_lr_mult:.2f}x "
            f"state_cols={0 if new_s_idx is None else int(new_s_idx.numel())} "
            f"cand_cols={0 if new_c_idx is None else int(new_c_idx.numel())} "
            f"hand_sel_bias={boost_hsb} rare_macro_eps={args.rare_macro_eps:.3f}",
            flush=True,
        )

    print(f"=== PPO Training: {num_updates} updates (target {args.total_steps:,} steps, cap {args.max_minutes:.0f}m) ===", flush=True)
    try:
        for upd in range(1, num_updates + 1):
            # v4.1: wall-clock-aware cosine progress so LR always anneals cleanly to lr_min even when capped by max_minutes!
            step_frac = (upd - 1) / max(1, num_updates)
            elapsed_now_m = (time.perf_counter() - t_start) / 60.0
            time_frac = (elapsed_now_m / max(1e-3, args.max_minutes)) if args.max_minutes > 0.0 else 0.0
            frac = min(1.0, max(step_frac, time_frac))
            if args.phase_ent and args.phase_ent_end_scale != 1.0:
                pe_prog = max(0.0, (frac - 0.30) / 0.70)
                pe_sc = 1.0 + (args.phase_ent_end_scale - 1.0) * pe_prog
                pe_targets = [t * pe_sc for t in pe_targets_base]
            lr_now = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))
            if args.keep_optim and args.keep_optim_warmup > 0 and upd <= args.keep_optim_warmup:
                lr_now *= 0.2 + 0.8 * (upd / float(args.keep_optim_warmup))
            for pg in actor_opt.param_groups:
                pg["lr"] = lr_now
            for pg in critic_opt.param_groups:
                pg["lr"] = lr_now * args.critic_lr_mult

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
                        logits, val = model(sf_t, si_t, cf_t, ci_t, cm_t, hf_t, hm_t)
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()
                    beh_probs = probs
                    if args.rare_macro_eps > 0.0 and cf_t.shape[-1] >= 79:
                        eps_dc = float(args.rare_macro_eps)
                        eps_br = min(0.40, eps_dc * 4.0)
                        valid_m = cm_t > 0
                        # Director's Cut / Retcon when holding >= $25 (sf[21] = money/50 >= 0.50)
                        rich_m = (sf_t[:, 21] >= 0.50).unsqueeze(-1)
                        dc_m = valid_m & rich_m & (cf_t[:, :, 8] > 0.5) & (cf_t[:, :, 72] > 0.5)
                        # RerollBoss when upcoming boss is scary/danger (v41[0] = cf[:, :, 78] > 0.5)
                        br_m = valid_m & (cf_t[:, :, 2] > 0.5) & (cf_t[:, :, 78] > 0.5)
                        if dc_m.any() or br_m.any():
                            boost = dc_m.to(probs.dtype) * eps_dc + br_m.to(probs.dtype) * eps_br
                            bsum = boost.sum(dim=-1, keepdim=True).clamp(max=0.45)
                            has_b = bsum > 0.0
                            beh_probs = torch.where(has_b, probs * (1.0 - bsum) + boost, probs)
                            beh_probs = beh_probs / beh_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    act = torch.multinomial(beh_probs, 1).squeeze(-1)
                    lp = torch.log(beh_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12))

                    act_np = act.cpu().numpy().astype(np.int32)
                    buf_act[t] = act_np
                    buf_logp[t] = lp.cpu().numpy()
                    buf_val[t] = val.cpu().numpy()

                    if ep_frames is not None:
                        pass  # populated in vectorized slices on episode-end / rollout-end below!

                    env.step(act_np)
                    sc_rew = env.rewards * args.reward_scale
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
                        for ei in d_idxs:
                            inf = env.infos[ei]
                            won_f = 1.0 if float(inf[4]) > 0.5 else 0.0
                            ep_r = float(running_ep_ret[ei])
                            buf_ep_ret_end[t, ei] = ep_r
                            running_ep_ret[ei] = 0.0
                            sid = int(env.done_seeds[ei])
                            if not is_replay_env[ei]:
                                recent_antes.append(float(inf[0]))
                                recent_wins.append(won_f)
                                recent_lens.append(float(inf[5]))
                                recent_truncs.append(1.0 if float(inf[7]) > 0.5 else 0.0)
                                if cur_scale > 0.0:
                                    ep_sc = float(inf[10]) if env.info_dim >= 11 else cur_scale
                                    if abs(ep_sc - cur_scale) < 0.05:
                                        curr_tier_wins.append(won_f)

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
                                    want_out = outcome_buf is not None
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
                    _, last_val = model(
                        torch.from_numpy(env.state_f).to(device),
                        torch.from_numpy(env.state_ids).to(device),
                        torch.from_numpy(env.cand_f).to(device),
                        torch.from_numpy(env.cand_ids).to(device),
                        torch.from_numpy(env.cand_mask).to(device),
                        torch.from_numpy(env.hand_f).to(device),
                        torch.from_numpy(env.hand_mask).to(device),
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
            pg_l, vf_l, wb_l, aux_l, sil_l, ent_l, kl_l, clip_f, bc_kl_l = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            pe_sum = [0.0, 0.0, 0.0, 0.0]
            pe_cnt = [0, 0, 0, 0]
            agn_l, cgn_l, agn_n, cgn_n, n_mb = 0.0, 0.0, 0, 0, 0

            for _ in range(args.ppo_epochs):
                perm = torch.randperm(batch_steps, device=device)
                for start in range(0, batch_steps, mb):
                    idx = perm[start : start + mb]
                    with amp_ctx:
                        out = model.forward_full(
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
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                        c_frac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()

                    mb_adv = f_adv[idx]
                    s1 = mb_adv * ratio
                    s2 = mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    policy_loss = -torch.min(s1, s2).mean()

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

                    # Dual-Critic exact BCE win-probability head (v4.0: unbiased complete-episode buffer avoids T=128 right-censoring!)
                    critic_loss = value_loss
                    wb_val = 0.0
                    if win_logit is not None and args.win_bce_coef > 0.0:
                        if outcome_buf is not None and outcome_buf.size >= 512:
                            osf, osi, ocf, oci, ocm, ohf, ohm, owon, _ = outcome_buf.sample(args.sil_mb, rng, device)
                            with amp_ctx:
                                o_wl = model.forward_win_logit(osf, osi, ocf, oci, ocm, ohf, ohm)
                            if o_wl is not None:
                                wb = F.binary_cross_entropy_with_logits(o_wl, owon.float())
                                critic_loss = critic_loss + args.win_bce_coef * wb
                                wb_val = float(wb.item())
                        elif f_win_tgt is not None and f_win_msk is not None:
                            wm = f_win_msk[idx] > 0.5
                            if wm.any():
                                wb = F.binary_cross_entropy_with_logits(win_logit[wm], f_win_tgt[idx][wm])
                                critic_loss = critic_loss + args.win_bce_coef * wb
                                wb_val = float(wb.item())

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
                        pm = is_choice & (ph_id == pid)
                        cnt_p = int(pm.sum().item())
                        if cnt_p > 0:
                            mp_ent = ent_row[pm].mean()
                            pe_sum[pid] += float(mp_ent.detach().item()) * cnt_p
                            pe_cnt[pid] += cnt_p
                            if args.phase_ent:
                                wp = min(1.0, cnt_p / 32.0) * (0.25 if pid == 0 else 1.0)
                                ent_bonus = ent_bonus + (phase_ent_coef[pid] * wp) * mp_ent

                    actor_loss = policy_loss - ent_bonus
                    if kl_coef > 0.0 and f_ref_lp is not None:
                        safe_ref_lp = torch.where(valid, f_ref_lp[idx], torch.zeros_like(log_p))
                        bc_kl = (probs * (safe_lp - safe_ref_lp)).sum(dim=-1).mean()
                        actor_loss = actor_loss + kl_coef * bc_kl
                        bc_kl_l += float(bc_kl.item())

                    # Dense per-step Actor auxiliary heads (P2-8)
                    aux_val = 0.0
                    if aux_out is not None and args.aux_coef > 0.0 and not in_critic_warmup:
                        a_terms = []
                        bm = f_boss_msk[idx] > 0.5
                        if bm.any():
                            a_terms.append(F.binary_cross_entropy_with_logits(aux_out[bm, 0], f_boss_tgt[idx][bm]))
                        am = f_win_msk[idx] > 0.5
                        if am.any():
                            a_terms.append(F.smooth_l1_loss(aux_out[am, 1], f_ante_tgt[idx][am], beta=0.25))
                        sm = f_score_msk[idx] > 0.5
                        if sm.any():
                            a_terms.append(F.smooth_l1_loss(aux_out[sm, 2], f_score_tgt[idx][sm], beta=0.25))
                        if a_terms:
                            al = sum(a_terms) / len(a_terms)
                            actor_loss = actor_loss + args.aux_coef * al
                            aux_val = float(al.item())

                    # v4.0 fixed Pivotal-Seed ReST / SIL loss:
                    # - Gate p in [0.02, 0.78] with smooth detached weight in [0.25, 1.0] (NO clamp(max=1.5) deadzone at p < 0.223!)
                    # - NO double swt multiplication (sil_buf.sample() already samples proportional to wt!)
                    # - Normalize by full minibatch size sact.numel() so sharpening naturally decays as confident moves pass 0.78!
                    sil_val = 0.0
                    if sil_buf is not None and args.sil_coef > 0.0 and sil_buf.size >= 512 and not in_critic_warmup:
                        ssf, ssi, scf, sci, scm, shf, shm, sact, _ = sil_buf.sample(args.sil_mb, rng, device)
                        with amp_ctx:
                            s_logits = model.forward_logits(ssf, ssi, scf, sci, scm, shf, shm)
                        s_lp = F.log_softmax(s_logits, dim=-1)
                        s_lpa = s_lp.gather(-1, sact.unsqueeze(-1)).squeeze(-1)
                        s_prob = s_lpa.detach().exp()
                        # v4.1: lower gate to 0.005 (soft_w >= 0.25) so winning rare-macro DC/RerollBoss trajectories enter SIL smoothly
                        tr_gate = ((s_prob >= 0.005) & (s_prob <= 0.78)).to(s_lpa.dtype)
                        soft_w = (s_prob / 0.15).clamp(min=0.25, max=1.0).to(s_lpa.dtype)
                        sl = (tr_gate * soft_w * (-s_lpa).clamp(max=5.5)).sum() / float(max(1, sact.numel()))
                        actor_loss = actor_loss + args.sil_coef * sl
                        sil_val = float(sl.item())

                    actor_opt.zero_grad(set_to_none=True)
                    critic_opt.zero_grad(set_to_none=True)
                    total_loss = critic_loss if in_critic_warmup else (actor_loss + (critic_loss if model.decouple_value else args.vf_coef * critic_loss))

                    nc_mult = float(args.new_col_lr_mult)
                    nc_snaps = []
                    if (not in_critic_warmup) and nc_mult > 1.0:
                        with torch.no_grad():
                            if new_s_idx is not None:
                                nc_snaps.append((model.state_in.weight, new_s_idx, model.state_in.weight.index_select(1, new_s_idx).detach().clone()))
                            if new_c_idx is not None:
                                nc_snaps.append((model.cand_in.weight, new_c_idx, model.cand_in.weight.index_select(1, new_c_idx).detach().clone()))
                            if boost_hsb:
                                nc_snaps.append((model.hand_sel_bias, None, model.hand_sel_bias.detach().clone()))

                    if ppo_scaler is not None:
                        ppo_scaler.scale(total_loss).backward()
                        if not in_critic_warmup:
                            ppo_scaler.unscale_(actor_opt)
                            agn = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm)
                            if torch.isfinite(agn):
                                agn_l += float(agn.item())
                                agn_n += 1
                            ppo_scaler.step(actor_opt)
                        ppo_scaler.unscale_(critic_opt)
                        cgn = nn.utils.clip_grad_norm_(critic_params, args.critic_max_grad_norm)
                        if torch.isfinite(cgn):
                            cgn_l += float(cgn.item())
                            cgn_n += 1
                        ppo_scaler.step(critic_opt)
                        ppo_scaler.update()
                    else:
                        total_loss.backward()
                        if not in_critic_warmup:
                            agn = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm)
                            if torch.isfinite(agn):
                                agn_l += float(agn.item())
                                agn_n += 1
                            actor_opt.step()
                        cgn = nn.utils.clip_grad_norm_(critic_params, args.critic_max_grad_norm)
                        if torch.isfinite(cgn):
                            cgn_l += float(cgn.item())
                            cgn_n += 1
                        critic_opt.step()

                    if nc_snaps:
                        with torch.no_grad():
                            alpha_extra = nc_mult - 1.0
                            for param, cidx, snap in nc_snaps:
                                if cidx is None:
                                    delta = param.data - snap
                                    if torch.isfinite(delta).all():
                                        param.data.add_(delta, alpha=alpha_extra)
                                else:
                                    cur_cols = param.data.index_select(1, cidx)
                                    delta = cur_cols - snap
                                    if torch.isfinite(delta).all():
                                        param.data.index_copy_(1, cidx, cur_cols + alpha_extra * delta)

                    pg_l += float(policy_loss.item())
                    vf_l += float(value_loss.item())
                    wb_l += wb_val
                    aux_l += aux_val
                    sil_l += sil_val
                    ent_l += float(entropy.item())
                    kl_l += float(approx_kl.item())
                    clip_f += float(c_frac.item())
                    n_mb += 1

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

            if upd == 1 or upd % args.log_every == 0 or upd == num_updates:
                tr_wr = float(np.mean(recent_wins)) if recent_wins else 0.0
                tr_ante = float(np.mean(recent_antes)) if recent_antes else 0.0
                tr_len = float(np.mean(recent_lens)) if recent_lens else 0.0
                tr_trunc = float(np.mean(recent_truncs)) if recent_truncs else 0.0
                agn_avg = agn_l / max(1, agn_n)
                cgn_avg = cgn_l / max(1, cgn_n)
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
                    "win_bce": round(wb_l / n_mb, 4),
                    "aux_loss": round(aux_l / n_mb, 4),
                    "sil_loss": round(sil_l / n_mb, 4),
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
                    "roll_s": round(roll_s, 2),
                    "opt_s": round(opt_s, 2),
                    "elapsed_m": round(elapsed_m, 2),
                }
                w_tag = "[WU]" if in_critic_warmup else ""
                sc_tag = f" sc={cur_scale:.2f}" if cur_scale > 0.0 else ""
                print(
                    f"[PPO{w_tag} {upd:4d}/{num_updates}] step={global_step:>10,} | "
                    f"wr={tr_wr:.3f} ante={tr_ante:.2f} len={tr_len:.0f}{sc_tag} | "
                    f"pg={rec['pg_loss']:+.4f} vf={rec['vf_loss']:.4f} wb={rec['win_bce']:.3f} "
                    f"ev={rec['explained_var']:.3f} agn={agn_avg:.2f} cgn={cgn_avg:.2f} "
                    f"aux={rec['aux_loss']:.3f} sil={rec['sil_loss']:.3f}({rec['sil_piv_eps']}) "
                    f"ent={rec['entropy']:.3f} pe={last_pe[0]:.2f}/{last_pe[1]:.2f}/{last_pe[2]:.2f}/{last_pe[3]:.2f} kl={rec['kl']:.4f} | "
                    f"{sps:,.0f} sps (r={roll_s:.2f}s o={opt_s:.2f}s) | {elapsed_m:.1f}m",
                    flush=True,
                )
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()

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
                            "dev_eval": ev,
                        },
                        critic_opt=critic_opt,
                    )
                    print(f"  >>> Saved new best.pt (dev wr={best_dev_wr:.4f}, ante={best_dev_ante:.2f})", flush=True)
                if ev["win_rate"] >= args.target_win_rate and ev["ci95"][0] > 0.55:
                    print(f"Reached target dev win rate {ev['win_rate']:.4f} >= {args.target_win_rate:.4f}; stopping early!", flush=True)
                    save_ckpt(
                        args.out_dir / "latest.pt",
                        model,
                        actor_opt,
                        model_cfg,
                        {"global_step": global_step, "upd": upd, "best_dev_wr": best_dev_wr, "reward_scale": args.reward_scale, "cur_scale": round(cur_scale, 3)},
                        critic_opt=critic_opt,
                    )
                    break

            if upd % args.save_every == 0 or upd == num_updates:
                save_ckpt(
                    args.out_dir / "latest.pt",
                    model,
                    actor_opt,
                    model_cfg,
                    {"global_step": global_step, "upd": upd, "best_dev_wr": best_dev_wr, "reward_scale": args.reward_scale, "cur_scale": round(cur_scale, 3)},
                    critic_opt=critic_opt,
                )

            if elapsed_m >= args.max_minutes:
                print(f"Hit time budget {elapsed_m:.1f}m >= {args.max_minutes:.1f}m; saving & finishing.", flush=True)
                save_ckpt(
                    args.out_dir / "latest.pt",
                    model,
                    actor_opt,
                    model_cfg,
                    {"global_step": global_step, "upd": upd, "best_dev_wr": best_dev_wr, "reward_scale": args.reward_scale, "cur_scale": round(cur_scale, 3)},
                    critic_opt=critic_opt,
                )
                break
    finally:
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
