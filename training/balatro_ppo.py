#!/usr/bin/env python3
"""High-throughput Masked Candidate-Action PPO (+ optional BC warm-start) for Balatro."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.balatro_net import BalatroActorCritic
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
    # rewards, dones, values: (T, N) float32 on device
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


def save_ckpt(
    path: Path,
    model: BalatroActorCritic,
    optimizer: torch.optim.Optimizer,
    model_cfg: dict,
    meta: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_cfg": model_cfg,
            "meta": meta,
        },
        tmp,
    )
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
    buf_act = np.zeros((t_len, n), dtype=np.int64)
    buf_rew = np.zeros((t_len, n), dtype=np.float32)
    buf_done = np.zeros((t_len, n), dtype=np.float32)

    t0 = time.perf_counter()
    env.reset()
    total_bc_steps = 0
    print(f"=== BC Warm-Start: {args.bc_updates} updates x {t_len * n} steps ===")
    for upd in range(1, args.bc_updates + 1):
        # Collect heuristic trajectories
        for t in range(t_len):
            buf_sf[t] = env.state_f
            buf_si[t] = env.state_ids
            buf_cf[t] = env.cand_f
            buf_ci[t] = env.cand_ids
            buf_cm[t] = env.cand_mask
            ha = env.heuristic_actions()
            buf_act[t] = ha
            env.step(ha)
            buf_rew[t] = env.rewards
            buf_done[t] = env.dones.astype(np.float32)
        total_bc_steps += t_len * n

        # Move batch to device & compute TD(lambda) value targets with current critic
        b_sf = torch.from_numpy(buf_sf).to(device)
        b_si = torch.from_numpy(buf_si).to(device)
        b_cf = torch.from_numpy(buf_cf).to(device)
        b_ci = torch.from_numpy(buf_ci).to(device)
        b_cm = torch.from_numpy(buf_cm).to(device)
        b_act = torch.from_numpy(buf_act).to(device)
        b_rew = torch.from_numpy(buf_rew).to(device)
        b_done = torch.from_numpy(buf_done).to(device)

        with torch.no_grad(), amp_ctx:
            vals = torch.zeros((t_len, n), dtype=torch.float32, device=device)
            for t in range(t_len):
                _, v_t = model(b_sf[t], b_si[t], b_cf[t], b_ci[t], b_cm[t])
                vals[t] = v_t
            _, last_v = model(
                torch.from_numpy(env.state_f).to(device),
                torch.from_numpy(env.state_ids).to(device),
                torch.from_numpy(env.cand_f).to(device),
                torch.from_numpy(env.cand_ids).to(device),
                torch.from_numpy(env.cand_mask).to(device),
            )
        _, b_ret = compute_gae(b_rew, b_done, vals, last_v, args.gamma, args.gae_lambda)

        flat_n = t_len * n
        f_sf = b_sf.view(flat_n, env.state_dim)
        f_si = b_si.view(flat_n, env.state_ids_dim)
        f_cf = b_cf.view(flat_n, env.max_cands, env.cand_dim)
        f_ci = b_ci.view(flat_n, env.max_cands)
        f_cm = b_cm.view(flat_n, env.max_cands)
        f_act = b_act.view(flat_n)
        f_ret = b_ret.view(flat_n)

        mb = args.minibatch_size
        ce_sum, vf_sum, acc_sum, mb_cnt = 0.0, 0.0, 0.0, 0
        for _ in range(args.bc_epochs):
            perm = torch.randperm(flat_n, device=device)
            for start in range(0, flat_n, mb):
                idx = perm[start : start + mb]
                with amp_ctx:
                    logits, v_pred = model(f_sf[idx], f_si[idx], f_cf[idx], f_ci[idx], f_cm[idx])
                ce = F.cross_entropy(logits, f_act[idx])
                vf = F.smooth_l1_loss(v_pred, f_ret[idx])
                loss = ce + 0.5 * vf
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
                acc_sum += float((logits.argmax(dim=-1) == f_act[idx]).float().mean().item())
                mb_cnt += 1

        if upd == 1 or upd % max(1, args.bc_updates // 5) == 0 or upd == args.bc_updates:
            dt = time.perf_counter() - t0
            rec = {
                "phase": "bc",
                "upd": upd,
                "bc_steps": total_bc_steps,
                "ce": round(ce_sum / mb_cnt, 4),
                "vf": round(vf_sum / mb_cnt, 4),
                "acc": round(acc_sum / mb_cnt, 4),
                "elapsed_s": round(dt, 1),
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

    # Model architecture
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--item-emb-dim", type=int, default=32)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--num-attn-layers", type=int, default=2)
    ap.add_argument("--use-joker-cross-attn", action="store_true")
    ap.add_argument("--auto-hand-order", type=int, default=1, choices=[0, 1])

    # Optional BC warm-start + annealing KL anchor
    ap.add_argument("--bc-updates", type=int, default=0)
    ap.add_argument("--bc-epochs", type=int, default=2)
    ap.add_argument("--bc-lr", type=float, default=6e-4)
    ap.add_argument("--bc-kl-coef", type=float, default=0.05)
    ap.add_argument("--bc-kl-decay-frac", type=float, default=0.25)

    # PPO hyperparams
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-coef", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-start", type=float, default=0.018)
    ap.add_argument("--ent-end", type=float, default=0.004)
    ap.add_argument("--ent-cap", type=float, default=0.0, help="If >0, dampen ent_coef when batch entropy exceeds cap")
    ap.add_argument("--ppo-epochs", type=int, default=3)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--win-reward", type=float, default=12.0)
    ap.add_argument("--loss-reward", type=float, default=-1.0)

    # Eval / checkpointing (strictly disjoint seeds from training 1..500_000!)
    ap.add_argument("--train-seed-base", type=int, default=1)
    ap.add_argument("--dev-seeds", type=int, default=256)
    ap.add_argument("--dev-seed-offset", type=int, default=800_000)
    ap.add_argument("--test-seeds", type=int, default=1024)
    ap.add_argument("--test-seed-offset", type=int, default=900_000)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--resume-weights-only", action="store_true", help="Load model weights & arch from --resume but reset step counter and LR/ent schedule")
    ap.add_argument("--reset-best", action="store_true", help="Reset best_dev_wr when resuming")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--amp", type=str, default="auto", choices=["auto", "bf16", "fp16", "none"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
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
    env.set_rewards(win_reward=args.win_reward, loss_reward=args.loss_reward)
    env.set_auto_hand_order(bool(args.auto_hand_order))

    model_cfg = {
        "state_dim": env.state_dim,
        "cand_dim": env.cand_dim,
        "vocab_size": env.vocab_size,
        "d_model": args.d_model,
        "item_emb_dim": args.item_emb_dim,
        "num_heads": args.num_heads,
        "num_attn_layers": args.num_attn_layers,
        "use_joker_cross_attn": bool(args.use_joker_cross_attn),
    }
    resumed_ck = None
    if args.resume and args.resume.exists():
        resumed_ck = torch.load(args.resume, map_location=device, weights_only=False)
        if "model_cfg" in resumed_ck:
            model_cfg = dict(resumed_ck["model_cfg"])
    model = BalatroActorCritic(**model_cfg).to(device)
    print(
        f"device={device} amp={amp_label} params={model.param_count():,} "
        f"cross_attn={model_cfg.get('use_joker_cross_attn', False)} drag={args.auto_hand_order} "
        f"envs={args.num_envs} threads={args.threads} rollout={args.rollout_len} "
        f"batch={args.num_envs * args.rollout_len:,}",
        flush=True,
    )

    start_step = 0
    best_dev_wr = -1.0
    best_dev_ante = -1.0
    if resumed_ck is not None:
        model.load_state_dict(resumed_ck["model"])
        if not args.resume_weights_only:
            start_step = int(resumed_ck.get("meta", {}).get("global_step", 0))
        if not args.reset_best:
            best_dev_wr = float(resumed_ck.get("meta", {}).get("best_dev_wr", -1.0))
            best_dev_ante = float(resumed_ck.get("meta", {}).get("best_dev_ante", -1.0))
        print(
            f"Resumed from {args.resume} (weights_only={args.resume_weights_only}) "
            f"at start_step={start_step:,}, best_dev_wr={best_dev_wr:.4f}",
            flush=True,
        )
        # Seed best.pt in new out_dir when starting Stage-2 polish so best.pt always exists
        if args.resume_weights_only and not (args.out_dir / "best.pt").exists():
            tmp_opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
            save_ckpt(
                args.out_dir / "best.pt",
                model,
                tmp_opt,
                model_cfg,
                {"global_step": 0, "best_dev_wr": best_dev_wr, "best_dev_ante": best_dev_ante, "from": str(args.resume)},
            )

    log_f = open(args.out_dir / "metrics.jsonl", "a", encoding="utf-8")

    # Optional BC warm-start (uses disjoint seeds starting at 500_000 so PPO sees fresh seeds!)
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
        bc_env.set_rewards(win_reward=args.win_reward, loss_reward=args.loss_reward)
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
                f"[BC-EVAL] dev-{args.dev_seeds} greedy wr={ev['win_rate']:.4f} "
                f"CI={ev['ci95']} mean_ante={ev['mean_ante']:.2f}",
                flush=True,
            )
            log_f.write(json.dumps({"phase": "bc_eval", **ev}) + "\n")
            log_f.flush()
            best_dev_wr = ev["win_rate"]
            best_dev_ante = ev["mean_ante"]
            tmp_opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
            save_ckpt(
                args.out_dir / "bc_init.pt",
                model,
                tmp_opt,
                model_cfg,
                {"global_step": 0, "best_dev_wr": best_dev_wr, "best_dev_ante": best_dev_ante, "dev_eval": ev},
            )
            save_ckpt(
                args.out_dir / "best.pt",
                model,
                tmp_opt,
                model_cfg,
                {"global_step": 0, "best_dev_wr": best_dev_wr, "best_dev_ante": best_dev_ante, "dev_eval": ev},
            )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)
    n = args.num_envs
    t_len = args.rollout_len
    batch_steps = n * t_len
    num_updates = max(1, math.ceil((args.total_steps - start_step) / batch_steps))

    # Preallocate rollout buffers on CPU numpy -> transfer once per update
    buf_sf = np.zeros((t_len, n, env.state_dim), dtype=np.float32)
    buf_si = np.zeros((t_len, n, env.state_ids_dim), dtype=np.int32)
    buf_cf = np.zeros((t_len, n, env.max_cands, env.cand_dim), dtype=np.float32)
    buf_ci = np.zeros((t_len, n, env.max_cands), dtype=np.int32)
    buf_cm = np.zeros((t_len, n, env.max_cands), dtype=np.uint8)
    buf_act = np.zeros((t_len, n), dtype=np.int64)
    buf_logp = np.zeros((t_len, n), dtype=np.float32)
    buf_val = np.zeros((t_len, n), dtype=np.float32)
    buf_rew = np.zeros((t_len, n), dtype=np.float32)
    buf_done = np.zeros((t_len, n), dtype=np.float32)

    # amp_ctx & ppo_scaler resolved via resolve_amp above

    env.reset()
    recent_wins: deque[float] = deque(maxlen=512)
    recent_antes: deque[float] = deque(maxlen=512)
    recent_lens: deque[float] = deque(maxlen=512)
    recent_truncs: deque[float] = deque(maxlen=512)
    global_step = start_step
    t_start = time.perf_counter()
    last_entropy = 0.0

    print(f"=== PPO Training: {num_updates} updates (target {args.total_steps:,} steps, cap {args.max_minutes:.0f}m) ===", flush=True)
    try:
        for upd in range(1, num_updates + 1):
            frac = (upd - 1) / max(1, num_updates)
            # Cosine LR schedule
            lr_now = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            ent_coef = args.ent_start + (args.ent_end - args.ent_start) * frac
            if args.ent_cap > 0.0 and last_entropy > args.ent_cap:
                overshoot = (last_entropy - args.ent_cap) / max(0.05, args.ent_cap)
                ent_coef = ent_coef * max(0.05, math.exp(-3.0 * overshoot))
            kl_coef = (
                args.bc_kl_coef * max(0.0, 1.0 - frac / max(1e-4, args.bc_kl_decay_frac))
                if ref_model is not None
                else 0.0
            )

            t_roll = time.perf_counter()
            model.eval()
            with torch.no_grad():
                for t in range(t_len):
                    buf_sf[t] = env.state_f
                    buf_si[t] = env.state_ids
                    buf_cf[t] = env.cand_f
                    buf_ci[t] = env.cand_ids
                    buf_cm[t] = env.cand_mask

                    sf_t = torch.from_numpy(env.state_f).to(device, non_blocking=True)
                    si_t = torch.from_numpy(env.state_ids).to(device, non_blocking=True)
                    cf_t = torch.from_numpy(env.cand_f).to(device, non_blocking=True)
                    ci_t = torch.from_numpy(env.cand_ids).to(device, non_blocking=True)
                    cm_t = torch.from_numpy(env.cand_mask).to(device, non_blocking=True)
                    with amp_ctx:
                        logits, val = model(sf_t, si_t, cf_t, ci_t, cm_t)
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()
                    act = torch.multinomial(probs, 1).squeeze(-1)
                    lp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)

                    act_np = act.cpu().numpy().astype(np.int32)
                    buf_act[t] = act_np
                    buf_logp[t] = lp.cpu().numpy()
                    buf_val[t] = val.cpu().numpy()

                    env.step(act_np)
                    buf_rew[t] = env.rewards
                    buf_done[t] = env.dones.astype(np.float32)

                    if env.dones.any():
                        d_idxs = np.nonzero(env.dones)[0]
                        for ei in d_idxs:
                            inf = env.infos[ei]
                            recent_antes.append(float(inf[0]))
                            recent_wins.append(1.0 if float(inf[4]) > 0.5 else 0.0)
                            recent_lens.append(float(inf[5]))
                            recent_truncs.append(1.0 if float(inf[7]) > 0.5 else 0.0)

                # Bootstrap value
                with amp_ctx:
                    _, last_val = model(
                        torch.from_numpy(env.state_f).to(device),
                        torch.from_numpy(env.state_ids).to(device),
                        torch.from_numpy(env.cand_f).to(device),
                        torch.from_numpy(env.cand_ids).to(device),
                        torch.from_numpy(env.cand_mask).to(device),
                    )
            roll_s = time.perf_counter() - t_roll
            global_step += batch_steps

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
            f_act = torch.from_numpy(buf_act).view(batch_steps).to(device)
            f_old_lp = torch.from_numpy(buf_logp).view(batch_steps).to(device)
            f_old_val = b_val.view(batch_steps)
            f_adv = b_adv.view(batch_steps)
            f_ret = b_ret.view(batch_steps)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

            # Pre-compute reference policy log-probs once per rollout instead of every PPO epoch
            f_ref_lp = None
            if kl_coef > 0.0 and ref_model is not None:
                f_ref_lp = torch.empty((batch_steps, env.max_cands), dtype=torch.float32, device=device)
                with torch.no_grad():
                    for r_start in range(0, batch_steps, args.minibatch_size):
                        r_end = min(batch_steps, r_start + args.minibatch_size)
                        with amp_ctx:
                            rl, _ = ref_model(
                                f_sf[r_start:r_end],
                                f_si[r_start:r_end],
                                f_cf[r_start:r_end],
                                f_ci[r_start:r_end],
                                f_cm[r_start:r_end],
                            )
                        f_ref_lp[r_start:r_end] = F.log_softmax(rl, dim=-1)

            with torch.no_grad():
                y_var = f_ret.var(unbiased=False)
                ev_val = float(
                    (1.0 - (f_ret - f_old_val).var(unbiased=False) / (y_var + 1e-8))
                    .clamp(-10.0, 1.0)
                    .item()
                )

            model.train()
            mb = args.minibatch_size
            pg_l, vf_l, ent_l, kl_l, clip_f, bc_kl_l, gn_l = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            n_mb, gn_n = 0, 0
            for _ in range(args.ppo_epochs):
                perm = torch.randperm(batch_steps, device=device)
                for start in range(0, batch_steps, mb):
                    idx = perm[start : start + mb]
                    with amp_ctx:
                        logits, new_val = model(f_sf[idx], f_si[idx], f_cf[idx], f_ci[idx], f_cm[idx])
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

                    # Clipped value loss
                    v_clipped = f_old_val[idx] + torch.clamp(
                        new_val - f_old_val[idx], -args.clip_coef * 4.0, args.clip_coef * 4.0
                    )
                    v_loss_un = (new_val - f_ret[idx]) ** 2
                    v_loss_cl = (v_clipped - f_ret[idx]) ** 2
                    value_loss = 0.5 * torch.max(v_loss_un, v_loss_cl).mean()

                    # Masked entropy (safe against -1e9 log_p on masked actions)
                    valid = f_cm[idx].bool()
                    safe_lp = torch.where(valid, log_p, torch.zeros_like(log_p))
                    entropy = -(probs * safe_lp).sum(dim=-1).mean()

                    loss = policy_loss + args.vf_coef * value_loss - ent_coef * entropy
                    if kl_coef > 0.0 and f_ref_lp is not None:
                        safe_ref_lp = torch.where(valid, f_ref_lp[idx], torch.zeros_like(log_p))
                        bc_kl = (probs * (safe_lp - safe_ref_lp)).sum(dim=-1).mean()
                        loss = loss + kl_coef * bc_kl
                        bc_kl_l += float(bc_kl.item())

                    optimizer.zero_grad(set_to_none=True)
                    if ppo_scaler is not None:
                        ppo_scaler.scale(loss).backward()
                        ppo_scaler.unscale_(optimizer)
                        gn = nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        ppo_scaler.step(optimizer)
                        ppo_scaler.update()
                    else:
                        loss.backward()
                        gn = nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        optimizer.step()

                    if torch.isfinite(gn):
                        gn_l += float(gn.item())
                        gn_n += 1
                    pg_l += float(policy_loss.item())
                    vf_l += float(value_loss.item())
                    ent_l += float(entropy.item())
                    kl_l += float(approx_kl.item())
                    clip_f += float(c_frac.item())
                    n_mb += 1

            opt_s = time.perf_counter() - t_opt
            last_entropy = ent_l / max(1, n_mb)
            elapsed_m = (time.perf_counter() - t_start) / 60.0
            sps = batch_steps / max(1e-6, roll_s + opt_s)

            if upd == 1 or upd % args.log_every == 0 or upd == num_updates:
                tr_wr = float(np.mean(recent_wins)) if recent_wins else 0.0
                tr_ante = float(np.mean(recent_antes)) if recent_antes else 0.0
                tr_len = float(np.mean(recent_lens)) if recent_lens else 0.0
                tr_trunc = float(np.mean(recent_truncs)) if recent_truncs else 0.0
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
                    "explained_var": round(ev_val, 4),
                    "grad_norm": round(gn_l / max(1, gn_n), 4),
                    "entropy": round(ent_l / n_mb, 4),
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
                print(
                    f"[PPO {upd:4d}/{num_updates}] step={global_step:>10,} | "
                    f"wr={tr_wr:.3f} ante={tr_ante:.2f} len={tr_len:.0f} | "
                    f"pg={rec['pg_loss']:+.4f} vf={rec['vf_loss']:.3f} ev={rec['explained_var']:.3f} "
                    f"gn={rec['grad_norm']:.2f} ent={rec['entropy']:.3f} kl={rec['kl']:.4f} | "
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
                )
                print(
                    f"  >>> [DEV-{args.dev_seeds} @ {global_step:,}] greedy wr={ev['win_rate']:.4f} "
                    f"({ev['wins']}/{args.dev_seeds}, CI={ev['ci95']}) mean_ante={ev['mean_ante']:.2f} "
                    f"trunc={ev['truncs']}",
                    flush=True,
                )
                log_f.write(json.dumps({"phase": "dev_eval", "upd": upd, "global_step": global_step, **ev}) + "\n")
                log_f.flush()
                if ev["win_rate"] > best_dev_wr or (
                    ev["win_rate"] == best_dev_wr and ev["mean_ante"] >= best_dev_ante
                ):
                    best_dev_wr = ev["win_rate"]
                    best_dev_ante = ev["mean_ante"]
                    save_ckpt(
                        args.out_dir / "best.pt",
                        model,
                        optimizer,
                        model_cfg,
                        {
                            "global_step": global_step,
                            "upd": upd,
                            "best_dev_wr": best_dev_wr,
                            "best_dev_ante": best_dev_ante,
                            "dev_eval": ev,
                        },
                    )
                    print(f"  >>> Saved new best.pt (dev wr={best_dev_wr:.4f}, ante={best_dev_ante:.2f})", flush=True)
                if ev["win_rate"] >= args.target_win_rate and ev["ci95"][0] > 0.55:
                    print(f"Reached target dev win rate {ev['win_rate']:.4f} >= {args.target_win_rate:.4f}; stopping early!", flush=True)
                    break

            if upd % args.save_every == 0 or upd == num_updates:
                save_ckpt(
                    args.out_dir / "latest.pt",
                    model,
                    optimizer,
                    model_cfg,
                    {"global_step": global_step, "upd": upd, "best_dev_wr": best_dev_wr},
                )

            if elapsed_m >= args.max_minutes:
                print(f"Hit time budget {elapsed_m:.1f}m >= {args.max_minutes:.1f}m; saving & finishing.", flush=True)
                save_ckpt(
                    args.out_dir / "latest.pt",
                    model,
                    optimizer,
                    model_cfg,
                    {"global_step": global_step, "upd": upd, "best_dev_wr": best_dev_wr},
                )
                break
    finally:
        env.close()

    # Final unbiased held-out test evaluation on best.pt
    best_path = args.out_dir / "best.pt"
    if not best_path.exists():
        best_path = args.out_dir / "latest.pt"
    if args.test_seeds > 0 and best_path.exists():
        ck = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        test_g = evaluate_policy(
            model,
            device,
            num_seeds=args.test_seeds,
            seed_offset=args.test_seed_offset,
            num_threads=args.threads,
            deck=args.deck,
            stake=args.stake,
            greedy=True,
            use_bf16=use_bf16,
            auto_hand_order=bool(args.auto_hand_order),
        )
        test_s = evaluate_policy(
            model,
            device,
            num_seeds=args.test_seeds,
            seed_offset=args.test_seed_offset,
            num_threads=args.threads,
            deck=args.deck,
            stake=args.stake,
            greedy=False,
            temperature=1.0,
            use_bf16=use_bf16,
            auto_hand_order=bool(args.auto_hand_order),
        )
        test_nodrag = evaluate_policy(
            model,
            device,
            num_seeds=args.test_seeds,
            seed_offset=args.test_seed_offset,
            num_threads=args.threads,
            deck=args.deck,
            stake=args.stake,
            greedy=True,
            use_bf16=use_bf16,
            auto_hand_order=False,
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
        log_f.write(
            json.dumps(
                {"phase": "final_test", "greedy": test_g, "sampled": test_s, "greedy_no_drag": test_nodrag}
            )
            + "\n"
        )

    log_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
