#!/usr/bin/env python3
"""Automated Balatro Stake 1 -> 8 Curriculum Gauntlet (Red Deck, strict Sim2Real v2).

Rule:
  Starting from `--start-stake` (default 1 = White Stake) and `--init-ckpt`,
  at each stake k in 1..=8:
    1. Evaluate current champion on `val-512` (seeds 800,000..800,511, greedy, drag=1).
    2. While `val-512 < --target-wr` (default 0.60) and time budget remains:
       Run a PPO stage on stake k (fresh disjoint seeds per stake/round!),
       automatically saving `best.pt` strictly on `dev-256` (800,000..800,255),
       stopping early as soon as `dev-256 >= --dev-stop-wr` (default 0.615),
       then re-checking confirmation gate `val-512 >= --target-wr`.
       (Switches into low-entropy polish mode whenever `dev-256 >= target - 0.08`.)
    3. Once `val-512 >= --target-wr`, run ONE read-only unbiased `test-1024`
       evaluation (seeds 900,000..901,023: greedy drag=1, sampled drag=1, greedy drag=0),
       archive `stake{k}_champion.pt` + `stake{k}_test1024.json`, update
       `gauntlet_summary.json`, mirror to Google Drive, and PROMOTE to stake k + 1!

Google Drive auto-mirroring:
  A lightweight daemon thread checks every 20s whether `--drive-dir` parent
  (`/content/drive/MyDrive`) is mounted. Even if Drive is mounted AFTER training
  starts, all summaries, metrics, logs, and checkpoints are mirrored atomically.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from training.balatro_net import BalatroActorCritic, expand_checkpoint_to_v3
from training.eval_policy import evaluate_policy

STAKE_NAMES = {
    1: "White",
    2: "Red",
    3: "Green",
    4: "Black",
    5: "Blue",
    6: "Purple",
    7: "Orange",
    8: "Gold",
}


def save_weights_only_copy(src: Path, dst: Path) -> None:
    """Save compact (~41 MB) weights-only companion checkpoint for reliable Colab upload."""
    ck = torch.load(src, map_location="cpu", weights_only=False)
    slim = {"model": ck["model"], "model_cfg": ck["model_cfg"], "meta": ck.get("meta", {})}
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(slim, tmp)
    os.replace(tmp, dst)


def has_immature_tail_cols(ckpt_path: Path, thresh: float = 0.20) -> bool:
    """Return True if cand_in[:, 96:] has immature columns (norm < thresh) needing warm-adapt."""
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cw = ck["model"].get("cand_in.weight")
        if cw is not None and cw.shape[1] > 96:
            return bool((cw[:, 96:].float().norm(dim=0) < thresh).any().item())
    except Exception:
        pass
    return False


def build_weight_soup(ckpt_a: Path, ckpt_b: Path, dst: Path, alpha: float = 0.5) -> bool:
    """Average two same-architecture checkpoints (alpha * A + (1-alpha) * B) for variance-reduced polish soup."""
    try:
        ca = torch.load(ckpt_a, map_location="cpu", weights_only=False)
        cb = torch.load(ckpt_b, map_location="cpu", weights_only=False)
        if ca.get("model_cfg") != cb.get("model_cfg"):
            return False
        sa, sb = ca["model"], cb["model"]
        out_sd = {}
        with torch.no_grad():
            for k, va in sa.items():
                vb = sb.get(k)
                if vb is None or va.shape != vb.shape:
                    return False
                if va.is_floating_point():
                    out_sd[k] = (alpha * va.float() + (1.0 - alpha) * vb.float()).to(va.dtype)
                else:
                    out_sd[k] = va.clone()
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        torch.save(
            {
                "model": out_sd,
                "model_cfg": ca["model_cfg"],
                "meta": {**ca.get("meta", {}), "soup_alpha": alpha, "soup_a": ckpt_a.name, "soup_b": ckpt_b.name},
            },
            tmp,
        )
        os.replace(tmp, dst)
        return True
    except Exception:
        return False


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def sync_tree_to_drive(out_dir: Path, drive_dir: Path, extra_log: Path | None, mtimes: dict[str, float]) -> int:
    parent = drive_dir.parent
    if not parent.exists() or not parent.is_dir():
        return 0
    copied = 0
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
        files = []
        for p in out_dir.rglob("*"):
            if not p.is_file():
                continue
            if p.name.endswith((".tmp", ".part")):
                continue
            if p.suffix in (".json", ".jsonl", ".txt", ".pt", ".log"):
                files.append((p, drive_dir / p.relative_to(out_dir)))
        if extra_log is not None and extra_log.exists():
            files.append((extra_log, drive_dir / extra_log.name))
        for src, dst in files:
            try:
                mt = src.stat().st_mtime
                key = str(src)
                if mtimes.get(key) != mt:
                    atomic_copy(src, dst)
                    mtimes[key] = mt
                    copied += 1
            except Exception as e:
                print(f"[drive-sync] warn copying {src.name}: {e}", flush=True)
    except Exception as e:
        print(f"[drive-sync] warn: {e}", flush=True)
    return copied


def expand_ckpt_if_needed(src: Path, dst: Path, env_state_dim: int, env_cand_dim: int) -> Path:
    ck = torch.load(src, map_location="cpu", weights_only=False)
    cfg = dict(ck["model_cfg"])
    old_sd = int(cfg.get("state_dim", 224))
    old_cd = int(cfg.get("cand_dim", 42))
    if old_sd == env_state_dim and old_cd == env_cand_dim:
        return src
    print(
        f"[gauntlet] Expanding checkpoint dims ({old_sd}/{old_cd}) -> ({env_state_dim}/{env_cand_dim}) "
        f"with exact zero-init new sticker columns...",
        flush=True,
    )
    new_cfg = {**cfg, "state_dim": env_state_dim, "cand_dim": env_cand_dim}
    m_new = BalatroActorCritic(**new_cfg).eval()
    sd_new = m_new.state_dict()
    sd_old = ck["model"]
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
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": sd_new,
            "model_cfg": new_cfg,
            "meta": {**ck.get("meta", {}), "expanded_from": str(src)},
        },
        dst,
    )
    print(f"[gauntlet] Saved expanded weights to {dst} (params={m_new.param_count():,})", flush=True)
    return dst


def eval_ckpt(
    ckpt_path: Path,
    device: torch.device,
    stake: int,
    deck: str,
    num_seeds: int,
    seed_offset: int,
    threads: int,
    greedy: bool = True,
    auto_hand_order: bool = True,
) -> dict:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = BalatroActorCritic(**ck["model_cfg"]).to(device).eval()
    model.load_state_dict(ck["model"])
    use_amp = device.type in ("cuda", "mps")
    return evaluate_policy(
        model,
        device,
        num_seeds=num_seeds,
        seed_offset=seed_offset,
        batch_size=min(256, num_seeds),
        num_threads=threads,
        deck=deck,
        stake=stake,
        greedy=greedy,
        use_bf16=use_amp,
        auto_hand_order=auto_hand_order,
    )


def ckpt_meta(ckpt_path: Path) -> dict:
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        return dict(ck.get("meta", {}))
    except Exception:
        return {}


def ckpt_step(ckpt_path: Path) -> int | None:
    st = ckpt_meta(ckpt_path).get("global_step")
    return int(st) if st is not None else None


def save_summary(path: Path, summary: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stake 1 -> 8 Curriculum Gauntlet (>=60% promotion gate)")
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("results/rl_runs/stake_gauntlet"))
    ap.add_argument("--drive-dir", type=Path, default=Path("/content/drive/MyDrive/hack-balatro-gauntlet"))
    ap.add_argument("--extra-log", type=Path, default=Path("/content/train_v2.log"))
    ap.add_argument("--deck", type=str, default="red")
    ap.add_argument("--start-stake", type=int, default=1)
    ap.add_argument("--max-stake", type=int, default=8)
    ap.add_argument("--target-wr", type=float, default=0.60, help="Confirmation val-512 win rate to advance")
    ap.add_argument("--dev-stop-wr", type=float, default=0.61, help="Early-stop dev threshold inside PPO round")
    ap.add_argument("--dev-seeds", type=int, default=512, help="Intra-round dev eval seeds (512 halves noise vs 256)")
    ap.add_argument("--eval-every", type=int, default=30, help="PPO updates between intra-round dev evals")
    ap.add_argument("--save-every", type=int, default=30, help="PPO updates between latest.pt saves")
    ap.add_argument("--val-seeds", type=int, default=1024)
    ap.add_argument("--val-seed-offset", type=int, default=820_000, help="v4.0: disjoint confirmation split separate from dev (800k) and read-only test (900k)")
    ap.add_argument("--test-seeds", type=int, default=1024)
    ap.add_argument("--total-minutes", type=float, default=355.0, help="Total gauntlet wall-clock budget")
    ap.add_argument("--round-minutes", type=float, default=180.0, help="Max minutes per PPO stage before re-checking val")
    ap.add_argument("--seed-epoch", type=int, default=0, help="Disjoint training seed epoch offset (200M per epoch)")
    ap.add_argument("--rollback-tol", type=float, default=0.045, help="Continue from latest.pt unless val drops below best - tol")
    ap.add_argument("--win-reward-s3", type=float, default=40.0, help="Terminal win reward for Stake 3-8 (constant across modes in v3!)")
    ap.add_argument("--v3", action="store_true", help="Enable full v3/v4 stack (zero-diff net expansion, decoupled Dual-Critic, per-phase entropy, fixed GRPO/ReST-SIL, long-horizon GAE, continuous scale curriculum)")
    ap.add_argument("--rollout-len", type=int, default=128)
    ap.add_argument("--reward-scale", type=float, default=0.025)
    ap.add_argument("--early-loss-scale", type=float, default=1.25)
    ap.add_argument("--interest-scale", type=float, default=0.0, help="v3.2/v4.0: 0.0 eliminates cash hoarding bias")
    ap.add_argument("--hoard-death-penalty", type=float, default=0.20, help="v4.0: 5x stronger loss-only cash + A1-4 empty-slot death penalty (0.25x Bull/Bootstraps)")
    ap.add_argument("--seed-group-size", type=int, default=8, help="v3.2/v4.0: G=8 same-seed parallel runs")
    ap.add_argument("--grpo-coef", type=float, default=0.15)
    ap.add_argument("--sil-coef", type=float, default=0.014)
    ap.add_argument("--sil-cap", type=int, default=36864)
    ap.add_argument("--replay-frac", type=float, default=0.08)
    ap.add_argument("--phase-ent", action="store_true", default=True, help="v4.0: independent per-phase entropy targeting (PreBlind/Blind/Shop/Pack)")
    ap.add_argument("--no-phase-ent", dest="phase_ent", action="store_false")
    ap.add_argument("--new-col-lr-mult", type=float, default=4.0, help="v4.1: effective Actor LR multiplier on genuinely new near-zero tail columns")
    ap.add_argument("--rare-macro-eps", type=float, default=0.08, help="v4.1: training-only unbiased IS exploration floor for Director's Cut & RerollBoss in explore/adapt (0 in polish/eval)")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--minibatch-size", type=int, default=4096)
    ap.add_argument("--aux-buf-every", type=int, default=2, help="v4.3: run SIL/outcome auxiliary forwards every K minibatches")
    ap.add_argument("--sil-late-boost", type=float, default=1.8, help="v4.3: Ante 5-8 weighting multiplier inside Pivotal SIL buffer")
    ap.add_argument("--ema-decay", type=float, default=0.992, help="v4.3: Polyak EMA decay in polish rounds (0 disables)")
    ap.add_argument("--min-early-stop-frac", type=float, default=0.50, help="v4.3: require at least this round frac before DEV early-stop")
    ap.add_argument("--compile", action="store_true", default=True, help="v4.3: enable torch.compile on CUDA")
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--amp", type=str, default="auto")
    ap.add_argument("--est-sps", type=int, default=2200, help="Used to size cosine LR/ent total-steps per round")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "gauntlet_summary.json"
    t_global = time.perf_counter()

    # Check if we are resuming from existing Google Drive or local state
    state_mtimes: dict[str, float] = {}
    stop_evt = threading.Event()
    drive_announced = [False]

    def sync_loop() -> None:
        while not stop_evt.is_set():
            if args.drive_dir.parent.exists():
                if not drive_announced[0]:
                    print(f"[drive-sync] DETECTED Google Drive mount! Mirroring to {args.drive_dir}", flush=True)
                    drive_announced[0] = True
                n = sync_tree_to_drive(out_dir, args.drive_dir, args.extra_log, state_mtimes)
                if n > 0:
                    print(f"[drive-sync] synced {n} updated file(s) -> {args.drive_dir}", flush=True)
            stop_evt.wait(20.0)

    sync_thr = threading.Thread(target=sync_loop, daemon=True)
    sync_thr.start()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    from training.vec_ctypes import BalatroVecEnv
    probe_env = BalatroVecEnv(num_envs=1, num_threads=1, base_seed=1, deck=args.deck, stake=1, auto_reset=False)
    env_sd, env_cd = probe_env.state_dim, probe_env.cand_dim
    probe_env.close()
    print(f"=== STAKE GAUNTLET START device={device} dims=({env_sd},{env_cd}) target={args.target_wr:.2%} budget={args.total_minutes:.0f}m ===", flush=True)

    cur_ckpt = expand_ckpt_if_needed(args.init_ckpt, out_dir / "init_expanded.pt", env_sd, env_cd)
    expanded_this_run = cur_ckpt != args.init_ckpt
    if args.v3:
        ck0 = torch.load(cur_ckpt, map_location="cpu", weights_only=False)
        ocfg = ck0.get("model_cfg", {})
        if not (
            ocfg.get("use_joker_self_attn")
            and ocfg.get("use_hand_attn")
            and ocfg.get("decouple_value")
            and ocfg.get("use_dual_critic")
            and ocfg.get("use_aux_heads")
        ):
            prev_rs = float(ck0.get("meta", {}).get("reward_scale", 1.0))
            vsf = float(args.reward_scale) / max(1e-8, prev_rs)
            m_v3, cfg_v3 = expand_checkpoint_to_v3(
                ck0,
                state_dim=env_sd,
                cand_dim=env_cd,
                hand_dim=24,
                value_scale_factor=vsf,
            )
            v3_init = out_dir / "init_v3.pt"
            torch.save(
                {
                    "model": m_v3.state_dict(),
                    "model_cfg": cfg_v3,
                    "meta": {**ck0.get("meta", {}), "reward_scale": args.reward_scale, "expanded_to_v3_from": str(cur_ckpt)},
                },
                v3_init,
            )
            print(
                f"[gauntlet] Zero-diff expanded {cur_ckpt.name} -> v3.0 ({v3_init.name}, "
                f"params={m_v3.param_count():,}, val_scale={vsf:.4f})",
                flush=True,
            )
            cur_ckpt = v3_init

    summary = {
        "deck": args.deck,
        "target_wr": args.target_wr,
        "dev_stop_wr": args.dev_stop_wr,
        "dev_seeds": args.dev_seeds,
        "seed_epoch": args.seed_epoch,
        "rollback_tol": args.rollback_tol,
        "win_reward_s3": args.win_reward_s3,
        "val_seeds": args.val_seeds,
        "test_seeds": args.test_seeds,
        "total_minutes_budget": args.total_minutes,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "current_stake": args.start_stake,
        "highest_cleared_stake": 0,
        "stakes": {},
    }
    if summary_path.exists():
        try:
            old = json.loads(summary_path.read_text())
            if "stakes" in old:
                summary.update(old)
        except Exception:
            pass
    save_summary(summary_path, summary)

    def rem_minutes() -> float:
        return args.total_minutes - (time.perf_counter() - t_global) / 60.0

    try:
        for stake in range(args.start_stake, args.max_stake + 1):
            sname = STAKE_NAMES[stake]
            skey = str(stake)
            if rem_minutes() < 3.0:
                print(f"[gauntlet] Time budget exhausted before Stake {stake} ({sname}).", flush=True)
                break

            s_dir = out_dir / f"stake{stake}_{sname.lower()}"
            s_dir.mkdir(parents=True, exist_ok=True)
            summary["current_stake"] = stake
            s_rec = summary["stakes"].setdefault(
                skey,
                {
                    "stake": stake,
                    "name": sname,
                    "cleared": False,
                    "init_ckpt": str(cur_ckpt),
                    "rounds": [],
                },
            )

            print(f"\n============================================================", flush=True)
            print(f"=== STAKE {stake}/8: {sname.upper()} STAKE (rem={rem_minutes():.1f}m) ===", flush=True)
            print(f"============================================================", flush=True)

            # 1. Zero-shot entry evaluation on disjoint confirmation val split (default 820,000+)
            ev_init = eval_ckpt(cur_ckpt, device, stake, args.deck, args.val_seeds, args.val_seed_offset, args.threads, True, True)
            print(
                f"[Stake {stake} {sname} INIT] val-{args.val_seeds} greedy drag=1: "
                f"wr={ev_init['win_rate']:.4f} ({ev_init['wins']}/{args.val_seeds}, CI={ev_init['ci95']}) "
                f"ante={ev_init['mean_ante']:.2f} trunc={ev_init['truncs']}",
                flush=True,
            )
            s_rec["zero_shot_val"] = ev_init
            best_val_wr = float(ev_init["win_rate"])
            s_rec["best_val_wr"] = best_val_wr
            s_rec["best_val_ante"] = float(ev_init["mean_ante"])
            best_val_ckpt = s_dir / "best_val.pt"
            train_ckpt = s_dir / "train_cur.pt"
            top_best_ckpt = out_dir / f"stake{stake}_{sname.lower()}_best.pt"
            atomic_copy(cur_ckpt, best_val_ckpt)
            atomic_copy(cur_ckpt, train_ckpt)
            save_summary(summary_path, summary)

            rnd = 0
            no_improve_streak = 0
            polish_streak = 0
            last_mode = ""
            need_warm_adapt = expanded_this_run or has_immature_tail_cols(cur_ckpt, thresh=0.10)
            # P1-4 continuous blind-scale curriculum state (only active when zero-shot WR is low!)
            vanilla_scale = 3.0 if stake >= 6 else (2.0 if stake >= 3 else 1.0)
            if args.v3 and stake >= 6 and best_val_wr < 0.25:
                cur_scale_lvl = 2.15
            elif args.v3 and stake >= 3 and best_val_wr < 0.22:
                cur_scale_lvl = 1.60
            else:
                cur_scale_lvl = 0.0  # exact vanilla stake scaling

            while best_val_wr < args.target_wr and rem_minutes() >= 6.0:
                rnd += 1
                # Leave ~4m at the very end for final snapshot test eval + Drive sync
                r_mins = min(args.round_minutes, max(5.0, rem_minutes() - 4.0))
                r_dir = s_dir / f"round{rnd}"
                r_dir.mkdir(parents=True, exist_ok=True)

                gap = args.target_wr - best_val_wr
                # In v3/v4, keep gamma & win_reward STRICTLY CONSTANT across explore/adapt/polish
                # so the Critic never gets re-shocked on mode transitions!
                win_base = args.win_reward_s3 if args.v3 else (25.0 if stake <= 2 else (args.win_reward_s3 if stake <= 5 else max(args.win_reward_s3 + 6.0, 46.0)))
                # v4.2: run 1 gentle warm_adapt round when immature tail columns exist (norm < 0.20),
                # then hand off DIRECTLY from warm_adapt's train_cur into progressive multi-stage polish (no re-heating!).
                run_warm_adapt = bool(args.v3 and rnd == 1 and need_warm_adapt and gap <= 0.11)
                # After 3 consecutive non-improving polish rounds, do 1 adapt bounce to escape local basin
                polish_stuck = (polish_streak >= 3 and no_improve_streak >= 3)
                trigger_polish = (not run_warm_adapt) and (not polish_stuck) and (
                    (gap <= 0.075)
                    or (
                        no_improve_streak >= 2
                        and last_mode != "polish"
                        and (cur_scale_lvl == 0.0 or cur_scale_lvl >= vanilla_scale - 0.05)
                    )
                )
                if trigger_polish:
                    mode_tag = "polish"
                    # Progressive cooling across consecutive polish rounds (eliminates 10x LR & +35% entropy re-heat shock!)
                    if not args.v3:
                        lr, lr_min = ("4.5e-5", "4.0e-6")
                        ent_s, ent_e, ent_cap = ("0.0014", "0.00015", "0.34")
                        pe_targets = "0.035,0.32,0.22,0.20"
                        pe_end_scale = 0.72
                    elif polish_streak == 0:
                        lr, lr_min = ("2.6e-5", "3.0e-6")
                        ent_s, ent_e, ent_cap = ("0.0005", "0.0001", "0.32")
                        pe_targets = "0.035,0.30,0.21,0.19"
                        pe_end_scale = 0.72
                    elif polish_streak == 1:
                        lr, lr_min = ("1.6e-5", "2.0e-6")
                        ent_s, ent_e, ent_cap = ("0.0003", "0.00005", "0.26")
                        pe_targets = "0.026,0.23,0.16,0.145"
                        pe_end_scale = 0.80
                    else:
                        lr, lr_min = ("1.0e-5", "1.5e-6")
                        ent_s, ent_e, ent_cap = ("0.0002", "0.00005", "0.22")
                        pe_targets = "0.022,0.19,0.135,0.125"
                        pe_end_scale = 0.85
                    has_imm = bool(args.v3 and has_immature_tail_cols(train_ckpt if last_mode == "warm_adapt" else best_val_ckpt, 0.20))
                    # v4.3: gentle decaying rare-macro exploration in first 25% of polish if Boss/Seal cols are still <0.20, then 0.0 for final 75%!
                    r_rare_eps = 0.025 if has_imm else 0.0
                    r_rare_decay = 0.25 if has_imm else 1.0
                    # If tail cols are still immature, allow gentle 2.5x boost ONLY on immature (<0.20) Actor & Critic cols
                    nc_mult = 2.5 if has_imm else 1.0
                    r_ema_decay = float(args.ema_decay) if args.v3 else 0.0
                    clip = "0.12" if (args.v3 and polish_streak >= 1) else ("0.13" if args.v3 else "0.14")
                    gamma = "0.999" if args.v3 else ("0.9988" if stake >= 3 else "0.998")
                    win_r = f"{win_base:.1f}" if args.v3 else f"{win_base + 4.0:.1f}"
                    # CRITICAL v4.2 fix: if coming right out of warm_adapt, carry forward its trained v4.1 tail cols instead of reverting to 0-init best_val!
                    if last_mode == "warm_adapt" and train_ckpt.exists():
                        resume_src = train_ckpt
                        resume_src_tag = "train_cur"
                    else:
                        resume_src = best_val_ckpt
                        resume_src_tag = "best_val"
                elif run_warm_adapt:
                    mode_tag = "warm_adapt"
                    lr, lr_min = ("3.5e-5", "8.0e-6")
                    ent_s, ent_e, ent_cap = ("0.0012", "0.0003", "0.40")
                    pe_targets = "0.060,0.36,0.28,0.25"
                    pe_end_scale = 0.85
                    r_rare_eps = min(0.06, float(args.rare_macro_eps))
                    r_rare_decay = 1.0
                    nc_mult = args.new_col_lr_mult
                    r_ema_decay = 0.0
                    clip = "0.14"
                    gamma = "0.999"
                    win_r = f"{win_base:.1f}"
                    resume_src = train_ckpt
                    resume_src_tag = "train_cur"
                elif gap <= 0.11 or polish_stuck:
                    mode_tag = "adapt"
                    lr, lr_min = ("5.5e-5", "1.0e-5") if args.v3 else ("8.0e-5", "1.8e-5")
                    ent_s, ent_e, ent_cap = ("0.0018", "0.0004", "0.46") if args.v3 else ("0.0038", "0.0010", "0.52")
                    pe_targets = "0.075,0.42,0.34,0.30"
                    pe_end_scale = 0.90
                    r_rare_eps = float(args.rare_macro_eps)
                    r_rare_decay = 1.0
                    nc_mult = args.new_col_lr_mult if (rnd == 1 and need_warm_adapt) else max(1.0, args.new_col_lr_mult * 0.625)
                    r_ema_decay = 0.0
                    clip = "0.15" if args.v3 else "0.16"
                    gamma = "0.999" if args.v3 else ("0.9985" if stake >= 3 else "0.9975")
                    win_r = f"{win_base:.1f}"
                    resume_src = train_ckpt
                    resume_src_tag = "train_cur"
                else:
                    mode_tag = "explore"
                    lr, lr_min = ("7.0e-5", "1.5e-5") if args.v3 else ("1.1e-4", "2.5e-5")
                    ent_s, ent_e, ent_cap = ("0.0025", "0.0007", "0.54") if args.v3 else ("0.0058", "0.0018", "0.64")
                    pe_targets = "0.11,0.46,0.40,0.36"
                    pe_end_scale = 1.0
                    r_rare_eps = float(args.rare_macro_eps)
                    r_rare_decay = 1.0
                    nc_mult = args.new_col_lr_mult
                    r_ema_decay = 0.0
                    clip = "0.16" if args.v3 else "0.18"
                    gamma = "0.999" if args.v3 else ("0.9985" if stake >= 3 else "0.997")
                    win_r = f"{win_base:.1f}"
                    resume_src = train_ckpt
                    resume_src_tag = "train_cur"

                # Strictly disjoint training seed ranges per (seed_epoch, stake, round)
                seed_base = args.seed_epoch * 200_000_000 + stake * 20_000_000 + rnd * 2_000_000
                r_steps = max(2_000_000, int(round(args.est_sps * r_mins * 60 / 500_000) * 500_000))
                r_len = args.rollout_len if args.v3 else 64
                ev_every = max(8, int(round(args.eval_every * 64 / r_len)))
                sv_every = max(8, int(round(args.save_every * 64 / r_len)))
                r_scale_start = 0.0 if (not args.v3 or mode_tag == "polish") else cur_scale_lvl
                r_scale_target = vanilla_scale if r_scale_start > 0.0 else 0.0
                r_sil = (args.sil_coef * 0.45) if mode_tag == "polish" else args.sil_coef
                r_grpo = (args.grpo_coef * 0.75) if mode_tag == "polish" else args.grpo_coef
                r_rep = (args.replay_frac * 0.5) if mode_tag == "polish" else args.replay_frac
                c_warmup = 4 if (args.v3 and rnd == 1) else 0
                keep_opt = bool(args.v3 and rnd > 1 and resume_src_tag == "train_cur")
                # v4.3: prevent premature 8-24m DEV-512 noise early-stops from chopping cosine cooling!
                r_dev_stop = max(args.dev_stop_wr, best_val_wr + 0.045, args.target_wr + 0.035) if args.v3 else args.dev_stop_wr
                r_min_es_frac = float(args.min_early_stop_frac) if args.v3 else 0.0
                r_sil_mb = 384 if args.minibatch_size >= 4096 else 256

                print(
                    f"\n--- [Stake {stake} {sname} Round {rnd} ({mode_tag}, v3={args.v3}, from={resume_src_tag}, streak={no_improve_streak})] "
                    f"cur_val={best_val_wr:.4f} target={args.target_wr:.4f} dev_stop={r_dev_stop:.4f}(@{r_min_es_frac:.2f}) "
                    f"gamma={gamma} win_r={win_r} T={r_len} mb={args.minibatch_size} "
                    f"scale={r_scale_start:.2f}->{r_scale_target:.2f} keep_opt={keep_opt} ema={r_ema_decay} "
                    f"cap={r_mins:.1f}m steps={r_steps:,} seeds={seed_base:,}+ ---",
                    flush=True,
                )
                cmd = [
                    sys.executable,
                    str(REPO_ROOT / "training" / "balatro_ppo.py"),
                    "--out-dir", str(r_dir),
                    "--resume", str(resume_src),
                    "--resume-weights-only",
                    "--reset-best",
                    "--amp", args.amp,
                    "--deck", args.deck,
                    "--stake", str(stake),
                    "--num-envs", str(args.num_envs),
                    "--threads", str(args.threads),
                    "--rollout-len", str(r_len),
                    "--total-steps", str(r_steps),
                    "--max-minutes", f"{r_mins:.1f}",
                    "--target-win-rate", f"{r_dev_stop:.4f}",
                    "--min-early-stop-frac", f"{r_min_es_frac:.3f}",
                    "--auto-hand-order", "1",
                    "--lr", lr,
                    "--lr-min", lr_min,
                    "--gamma", gamma,
                    "--gae-lambda", "0.975" if args.v3 else "0.95",
                    "--clip-coef", clip,
                    "--vf-coef", "0.15" if args.v3 else "0.5",
                    "--ent-start", ent_s,
                    "--ent-end", ent_e,
                    "--ent-cap", ent_cap,
                    "--ppo-epochs", "3",
                    "--minibatch-size", str(args.minibatch_size),
                    "--max-grad-norm", "0.5",
                    "--win-reward", win_r,
                    "--loss-reward", "-1.0",
                    "--train-seed-base", str(seed_base),
                    "--dev-seeds", str(args.dev_seeds),
                    "--dev-seed-offset", "800000",
                    "--test-seeds", "0",
                    "--eval-every", str(ev_every),
                    "--save-every", str(sv_every),
                    "--log-every", "3" if r_len >= 128 else "5",
                    "--seed", str(5000 + args.seed_epoch * 1000 + stake * 100 + rnd),
                ]
                if args.compile and device.type == "cuda":
                    cmd.append("--compile")
                if args.v3:
                    cmd.extend([
                        "--upgrade-v3",
                        "--reward-scale", f"{args.reward_scale:.6f}",
                        "--early-loss-scale", f"{args.early_loss_scale:.3f}",
                        "--interest-scale", f"{args.interest_scale:.4f}",
                        "--hoard-death-penalty", f"{args.hoard_death_penalty:.4f}",
                        "--reroll-penalty", "0.0",
                        "--shop-loop-penalty", "-0.002",
                        "--unused-hand-bonus", "0.015",
                        "--vf-loss", "huber",
                        "--huber-delta", "0.5",
                        "--vf-clip", "0.0",
                        "--win-bce-coef", "0.30",
                        "--aux-coef", "0.05",
                        "--critic-lr-mult", "1.5",
                        "--critic-max-grad-norm", "1.0",
                        "--critic-warmup-updates", str(c_warmup),
                        "--seed-group-size", str(args.seed_group_size),
                        "--grpo-coef", f"{r_grpo:.4f}",
                        "--sil-coef", f"{r_sil:.4f}",
                        "--sil-cap", str(args.sil_cap),
                        "--sil-mb", str(r_sil_mb),
                        "--sil-late-boost", f"{args.sil_late_boost:.2f}",
                        "--aux-buf-every", str(max(1, int(args.aux_buf_every))),
                        "--ema-decay", f"{r_ema_decay:.4f}",
                        "--scale-start", f"{r_scale_start:.3f}",
                        "--scale-target", f"{r_scale_target:.3f}",
                        "--scale-step", "0.17",
                        "--scale-promote-wr", "0.44",
                        "--scale-min-eps", "128",
                        "--replay-frac", f"{r_rep:.3f}",
                        "--new-col-lr-mult", f"{nc_mult:.2f}",
                        "--rare-macro-eps", f"{r_rare_eps:.4f}",
                        "--rare-macro-decay-frac", f"{r_rare_decay:.3f}",
                    ])
                    if args.phase_ent:
                        cmd.extend([
                            "--phase-ent",
                            "--phase-ent-targets", pe_targets,
                            "--phase-ent-end-scale", f"{pe_end_scale:.3f}",
                        ])
                    if keep_opt:
                        cmd.append("--keep-optim")
                t_r = time.perf_counter()
                rc = subprocess.call(cmd, cwd=str(REPO_ROOT))
                dt_r = (time.perf_counter() - t_r) / 60.0
                if rc != 0:
                    raise RuntimeError(f"PPO failed on stake {stake} round {rnd} rc={rc}")

                # Evaluate best.pt, latest.pt, AND ema.pt (v4.3 Polyak EMA) on disjoint val-1024
                best_ck = r_dir / "best.pt"
                latest_ck = r_dir / "latest.pt"
                ema_ck = r_dir / "ema.pt"
                ev_best = (
                    eval_ckpt(best_ck, device, stake, args.deck, args.val_seeds, args.val_seed_offset, args.threads, True, True)
                    if best_ck.exists()
                    else None
                )
                b_step = ckpt_step(best_ck) if best_ck.exists() else None
                l_step = ckpt_step(latest_ck) if latest_ck.exists() else None
                if latest_ck.exists():
                    if ev_best is not None and b_step is not None and l_step == b_step:
                        ev_latest = ev_best
                    else:
                        ev_latest = eval_ckpt(
                            latest_ck, device, stake, args.deck, args.val_seeds, args.val_seed_offset, args.threads, True, True
                        )
                else:
                    ev_latest = None
                ev_ema = (
                    eval_ckpt(ema_ck, device, stake, args.deck, args.val_seeds, args.val_seed_offset, args.threads, True, True)
                    if ema_ck.exists() and rem_minutes() >= 3.0
                    else None
                )

                cands: list[tuple[str, Path, dict]] = []
                if ev_best is not None:
                    cands.append(("best", best_ck, ev_best))
                if ev_latest is not None:
                    cands.append(("latest", latest_ck, ev_latest))
                if ev_ema is not None:
                    cands.append(("ema", ema_ck, ev_ema))
                if not cands:
                    raise RuntimeError(f"Neither best.pt nor latest.pt produced in {r_dir}")
                picked, cand_ck, ev_r = max(cands, key=lambda x: (x[2]["win_rate"], x[2]["mean_ante"]))

                b_str = f"{ev_best['win_rate']:.4f}(A{ev_best['mean_ante']:.2f})" if ev_best else "-"
                l_str = f"{ev_latest['win_rate']:.4f}(A{ev_latest['mean_ante']:.2f})" if ev_latest else "-"
                e_str = f" ema={ev_ema['win_rate']:.4f}(A{ev_ema['mean_ante']:.2f})" if ev_ema else ""
                print(
                    f"[Stake {stake} {sname} R{rnd} DONE in {dt_r:.1f}m] "
                    f"val-{args.val_seeds}: best={b_str} latest={l_str}{e_str} -> picked={picked} "
                    f"wr={ev_r['win_rate']:.4f} ({ev_r['wins']}/{args.val_seeds}, CI={ev_r['ci95']}) "
                    f"ante={ev_r['mean_ante']:.2f}",
                    flush=True,
                )
                # v4.3: Multi-Alpha Greedy Checkpoint Soup (sweep alpha in {0.20, 0.35, 0.50, 0.65}) on disjoint val-1024!
                soup_ck = r_dir / "soup.pt"
                if (
                    mode_tag == "polish"
                    and best_val_ckpt.exists()
                    and cand_ck.exists()
                    and rem_minutes() >= 4.0
                    and float(ev_r["win_rate"]) >= best_val_wr - 0.045
                ):
                    alphas = (0.20, 0.35, 0.50, 0.65) if rem_minutes() >= 9.0 else (0.35, 0.50)
                    best_soup_ev = None
                    best_soup_alpha = None
                    best_soup_tmp = r_dir / "soup_best.pt"
                    for a_val in alphas:
                        if rem_minutes() < 3.0:
                            break
                        if not build_weight_soup(best_val_ckpt, cand_ck, soup_ck, alpha=a_val):
                            break
                        s_ev = eval_ckpt(soup_ck, device, stake, args.deck, args.val_seeds, args.val_seed_offset, args.threads, True, True)
                        print(
                            f"  >>> [SOUP a={a_val:.2f}] val-{args.val_seeds}: wr={s_ev['win_rate']:.4f} "
                            f"({s_ev['wins']}/{args.val_seeds}, CI={s_ev['ci95']}) ante={s_ev['mean_ante']:.2f} "
                            f"(vs prev_best={best_val_wr:.4f}, round={ev_r['win_rate']:.4f})",
                            flush=True,
                        )
                        if best_soup_ev is None or (s_ev["win_rate"], s_ev["mean_ante"]) > (
                            best_soup_ev["win_rate"],
                            best_soup_ev["mean_ante"],
                        ):
                            best_soup_ev = s_ev
                            best_soup_alpha = a_val
                            atomic_copy(soup_ck, best_soup_tmp)
                    if best_soup_ev is not None and (best_soup_ev["win_rate"], best_soup_ev["mean_ante"]) > (
                        ev_r["win_rate"],
                        ev_r["mean_ante"],
                    ):
                        atomic_copy(best_soup_tmp, soup_ck)
                        ev_r = best_soup_ev
                        cand_ck = soup_ck
                        picked = f"soup({picked},a={best_soup_alpha:.2f})"
                    if best_soup_tmp.exists():
                        try:
                            best_soup_tmp.unlink()
                        except Exception:
                            pass

                improved = float(ev_r["win_rate"]) > best_val_wr or (
                    float(ev_r["win_rate"]) == best_val_wr
                    and float(ev_r["mean_ante"]) > float(s_rec.get("best_val_ante", -1.0))
                )
                if improved:
                    best_val_wr = float(ev_r["win_rate"])
                    s_rec["best_val_ante"] = float(ev_r["mean_ante"])
                    atomic_copy(cand_ck, best_val_ckpt)
                    atomic_copy(cand_ck, top_best_ckpt)
                    save_weights_only_copy(cand_ck, out_dir / f"stake{stake}_{sname.lower()}_best_w.pt")
                    no_improve_streak = 0
                    print(
                        f"  >>> Updated Stake {stake} best_val.pt + {top_best_ckpt.name} "
                        f"(wr={best_val_wr:.4f}, ante={ev_r['mean_ante']:.2f}, from={picked})",
                        flush=True,
                    )
                else:
                    no_improve_streak += 1

                # Continuation cursor: keep latest.pt unless genuine >rollback_tol collapse, late-round drift >1.8%, or failed polish
                late_drift = (
                    ev_best is not None
                    and ev_latest is not None
                    and float(ev_best["win_rate"]) - float(ev_latest["win_rate"]) > 0.018
                )
                if (
                    ev_latest is not None
                    and latest_ck.exists()
                    and not (mode_tag == "polish" and not improved)
                    and not late_drift
                    and float(ev_latest["win_rate"]) >= best_val_wr - args.rollback_tol
                ):
                    atomic_copy(latest_ck, train_ckpt)
                    continued_from = "latest"
                elif mode_tag == "warm_adapt" and cand_ck.exists() and float(ev_r["win_rate"]) >= best_val_wr - args.rollback_tol:
                    atomic_copy(cand_ck, train_ckpt)
                    continued_from = f"warm_adapt_{picked}"
                else:
                    atomic_copy(best_val_ckpt, train_ckpt)
                    continued_from = "rollback_best"
                print(f"  >>> Next-round continuation cursor: {continued_from} (no_improve_streak={no_improve_streak}, polish_streak={polish_streak})", flush=True)
                if mode_tag == "polish":
                    polish_streak += 1
                else:
                    polish_streak = 0
                last_mode = mode_tag

                # Carry forward continuous blind-scale curriculum progress across rounds
                if r_scale_start > 0.0 and latest_ck.exists():
                    end_sc = float(ckpt_meta(latest_ck).get("cur_scale", r_scale_start))
                    cur_scale_lvl = 0.0 if end_sc >= vanilla_scale - 1e-4 else max(cur_scale_lvl, end_sc)

                s_rec["rounds"].append(
                    {
                        "round": rnd,
                        "mode": mode_tag,
                        "v3": bool(args.v3),
                        "scale_start": round(r_scale_start, 3),
                        "scale_end": round(cur_scale_lvl if cur_scale_lvl > 0 else vanilla_scale, 3),
                        "resume_src": resume_src_tag,
                        "continued_from": continued_from,
                        "picked": picked,
                        "gamma": float(gamma),
                        "win_reward": float(win_r),
                        "minutes": round(dt_r, 2),
                        "seed_base": seed_base,
                        "val": ev_r,
                        "val_best": ev_best,
                        "val_latest": ev_latest,
                        "improved": improved,
                    }
                )
                s_rec["best_val_wr"] = best_val_wr
                save_summary(summary_path, summary)
                sync_tree_to_drive(out_dir, args.drive_dir, args.extra_log, state_mtimes)

            # Save final stake champion/latest + run unbiased read-only test-1024 certificate!
            champ_path = out_dir / f"stake{stake}_{sname.lower()}_{'champion' if best_val_wr >= args.target_wr else 'best'}.pt"
            atomic_copy(best_val_ckpt, champ_path)
            if args.test_seeds > 0:
                print(f"[Stake {stake} {sname}] Running unbiased test-{args.test_seeds} certificate...", flush=True)
                t_gd1 = eval_ckpt(champ_path, device, stake, args.deck, args.test_seeds, 900_000, args.threads, True, True)
                t_sd1 = eval_ckpt(champ_path, device, stake, args.deck, args.test_seeds, 900_000, args.threads, False, True)
                t_gd0 = eval_ckpt(champ_path, device, stake, args.deck, args.test_seeds, 900_000, args.threads, True, False)
                cert = {
                    "stake": stake,
                    "name": sname,
                    "ckpt": str(champ_path),
                    "cleared_val_gate": best_val_wr >= args.target_wr,
                    "best_val_wr": best_val_wr,
                    "test_greedy_drag": t_gd1,
                    "test_sampled_drag": t_sd1,
                    "test_greedy_no_drag": t_gd0,
                }
                (out_dir / f"stake{stake}_{sname.lower()}_test{args.test_seeds}.json").write_text(json.dumps(cert, indent=2))
                s_rec["test_certificate"] = {
                    "greedy_drag_wr": t_gd1["win_rate"],
                    "greedy_drag_ci95": t_gd1["ci95"],
                    "greedy_drag_ante": t_gd1["mean_ante"],
                    "sampled_drag_wr": t_sd1["win_rate"],
                    "greedy_no_drag_wr": t_gd0["win_rate"],
                    "drag_gain": round(t_gd1["win_rate"] - t_gd0["win_rate"], 4),
                }
                print(
                    f"*** [STAKE {stake} {sname} TEST-{args.test_seeds}] "
                    f"GREEDY drag=1: {t_gd1['win_rate']:.4f} ({t_gd1['wins']}/{args.test_seeds}, CI={t_gd1['ci95']}) "
                    f"ante={t_gd1['mean_ante']:.2f} | "
                    f"SAMPLED: {t_sd1['win_rate']:.4f} | "
                    f"drag=0: {t_gd0['win_rate']:.4f} ***",
                    flush=True,
                )

            if best_val_wr >= args.target_wr:
                s_rec["cleared"] = True
                s_rec["champion_ckpt"] = str(champ_path)
                summary["highest_cleared_stake"] = stake
                cur_ckpt = champ_path
                save_summary(summary_path, summary)
                sync_tree_to_drive(out_dir, args.drive_dir, args.extra_log, state_mtimes)
                print(f">>> PROMOTED! Cleared Stake {stake} ({sname}) with val-{args.val_seeds}={best_val_wr:.4f} >= {args.target_wr:.4f}!", flush=True)
            else:
                s_rec["cleared"] = False
                s_rec["best_ckpt"] = str(champ_path)
                save_summary(summary_path, summary)
                sync_tree_to_drive(out_dir, args.drive_dir, args.extra_log, state_mtimes)
                print(f">>> Time cap reached on Stake {stake} ({sname}) at best val-{args.val_seeds}={best_val_wr:.4f}. Ready to resume!", flush=True)
                break

        summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        summary["elapsed_minutes"] = round((time.perf_counter() - t_global) / 60.0, 2)
        save_summary(summary_path, summary)
        sync_tree_to_drive(out_dir, args.drive_dir, args.extra_log, state_mtimes)
        print(f"\n=== STAKE GAUNTLET COMPLETE highest_cleared={summary['highest_cleared_stake']} elapsed={summary['elapsed_minutes']:.1f}m ===", flush=True)
    finally:
        stop_evt.set()
        sync_thr.join(timeout=5.0)
        sync_tree_to_drive(out_dir, args.drive_dir, args.extra_log, state_mtimes)


if __name__ == "__main__":
    main()
