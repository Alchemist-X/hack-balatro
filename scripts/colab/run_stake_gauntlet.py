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
from training.eval_policy import audit_policy_behavior, evaluate_policy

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


def audit_ckpt(
    ckpt_path: Path,
    device: torch.device,
    stake: int,
    deck: str,
    num_seeds: int,
    seed_offset: int,
    threads: int,
    auto_hand_order: bool = True,
) -> dict:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = BalatroActorCritic(**ck["model_cfg"]).to(device).eval()
    model.load_state_dict(ck["model"])
    use_amp = device.type in ("cuda", "mps")
    return audit_policy_behavior(
        model,
        device,
        stake=stake,
        deck=deck,
        num_seeds=num_seeds,
        seed_offset=seed_offset,
        num_threads=threads,
        use_bf16=use_amp,
        auto_hand_order=auto_hand_order,
    )


def format_audit_lines(tag: str, aud: dict) -> str:
    br = aud.get("boss_reroll_scary_take_rate")
    br_s = f"{br:.0%}({aud.get('boss_reroll_scary_opps', 0)})" if br is not None else "-"
    dc = aud.get("dc_take_rate")
    dc_s = f"{dc:.0%}({aud.get('dc_opps', 0)})" if dc is not None else "-"
    alerts = aud.get("structural_alerts") or []
    al_s = ",".join(alerts) if alerts else "none"
    return (
        f"  [AUDIT-{aud.get('num_seeds', 0)} {tag} @{aud.get('seed_offset', 850000)}] "
        f"greedy={aud.get('greedy_wr', 0.0):.2%} sampled={aud.get('sampled_wr', 0.0):.2%} "
        f"gap={aud.get('greedy_gap', 0.0):+.2%} A{aud.get('mean_ante', 0.0):.2f} | "
        f"A5-8_loss={aud.get('late_loss_share', 0.0):.1%} hoard20={aud.get('hoard_death_20_rate', 0.0):.1%} "
        f"emptyJ={aud.get('empty_joker_loss_rate', 0.0):.1%} et(L/W)={aud.get('mean_loss_eternals', 0.0):.2f}/{aud.get('mean_win_eternals', 0.0):.2f}\n"
        f"    macros/run: reroll={aud.get('shop_reroll_per_run', 0.0):.2f} sell={aud.get('sell_joker_per_run', 0.0):.2f} "
        f"skip={aud.get('skip_blind_per_run', 0.0):.2f} buyEt={aud.get('buy_eternal_joker_per_run', 0.0):.2f} "
        f"DC={dc_s} bossReroll={br_s} | alerts=[{al_s}]"
    )


def select_v44_round_schedule(
    *,
    v3: bool,
    rnd: int,
    stake: int,
    best_val_wr: float,
    target_wr: float,
    win_reward_s3: float,
    has_imm: bool,
    need_warm_adapt: bool,
    no_improve_streak: int,
    polish_streak: int,
    last_mode: str,
    cur_scale_lvl: float,
    vanilla_scale: float,
    base_rare_eps: float,
    base_new_col_mult: float,
    base_sil_late_boost: float,
    base_hard_seed_frac: float,
    base_ema_decay: float,
    audit: dict | None = None,
) -> dict:
    """Safe closed-loop v4.4 round scheduler.

    Strictly holds `gamma=0.999` and `win_reward=win_reward_s3` constant across modes in v3/v4
    (zero auto-reward hacking!) while using diagnostic audit telemetry (`greedy_gap`,
    `late_loss_share`, `early_loss_share`) + immature-column detection to prevent destructive
    re-heating into `explore` once a checkpoint is already strong (>= 44%).
    """
    gap = target_wr - best_val_wr
    aud = audit or {}
    greedy_gap = float(aud.get("greedy_gap", 0.0))
    late_loss_share = float(aud.get("late_loss_share", 0.68))
    early_loss_share = float(aud.get("early_loss_share", 0.32))
    br_opps = int(aud.get("boss_reroll_scary_opps") or 0)
    br_rate = aud.get("boss_reroll_scary_take_rate")
    dc_opps = int(aud.get("dc_opps") or 0)
    dc_rate = aud.get("dc_take_rate")
    # v4.5: detect polish-induced RerollBoss / Director's Cut forgetting from live audit
    macro_forgetting = bool(
        (br_opps >= 5 and br_rate is not None and float(br_rate) < 0.45)
        or (dc_opps >= 20 and dc_rate is not None and float(dc_rate) < 0.22)
    )

    win_base = (
        win_reward_s3
        if v3
        else (25.0 if stake <= 2 else (win_reward_s3 if stake <= 5 else max(win_reward_s3 + 6.0, 46.0)))
    )
    scale_ready = cur_scale_lvl == 0.0 or cur_scale_lvl >= vanilla_scale - 0.05

    run_warm_adapt = bool(v3 and rnd == 1 and need_warm_adapt and gap <= 0.14)
    # v4.5: escape stalled ultra-cold polish after 2 consecutive non-improving polish rounds
    # (prevents spinning in stage 2-3 low-entropy drift regardless of 256-seed greedy_gap noise!)
    polish_stuck = (polish_streak >= 3 and no_improve_streak >= 3) or (
        v3 and polish_streak >= 2 and no_improve_streak >= 2
    )
    trigger_polish = (not run_warm_adapt) and (not polish_stuck) and scale_ready and (
        (gap <= 0.095)
        or (v3 and best_val_wr >= 0.46 and greedy_gap >= 0.035)
        or (v3 and best_val_wr >= 0.44 and no_improve_streak >= 1 and last_mode in ("explore", "adapt"))
        or (no_improve_streak >= 2 and last_mode != "polish")
    )

    if trigger_polish:
        mode_tag = "polish"
        if not v3:
            lr, lr_min = ("4.5e-5", "4.0e-6")
            ent_s, ent_e, ent_cap = ("0.0014", "0.00015", "0.34")
            pe_targets = "0.050,0.32,0.22,0.20"
            pe_end_scale = 0.75
            step_cap_mult = 1.0
        elif polish_streak == 0:
            lr, lr_min = ("3.0e-5", "4.5e-6")
            ent_s, ent_e, ent_cap = ("0.0005", "0.0001", "0.32")
            # v4.5/v4.6: raise PreBlind floor (0.035 -> 0.055) so RerollBoss never collapses in polish!
            pe_targets = "0.055,0.30,0.21,0.19"
            pe_end_scale = 0.76
            step_cap_mult = 1.0
        elif polish_streak == 1:
            lr, lr_min = ("2.0e-5", "3.0e-6")
            ent_s, ent_e, ent_cap = ("0.0003", "0.00005", "0.27")
            pe_targets = "0.048,0.24,0.17,0.155"
            pe_end_scale = 0.82
            step_cap_mult = 0.72  # ~24M steps (38m on G4): avoids late-round over-sharpening drift!
        else:
            lr, lr_min = ("1.5e-5", "2.5e-6")
            ent_s, ent_e, ent_cap = ("0.0002", "0.00005", "0.24")
            pe_targets = "0.045,0.21,0.15,0.14"
            pe_end_scale = 0.85
            step_cap_mult = 0.60  # ~20M steps (32m on G4)
        # v4.5: audit-triggered RerollBoss/DC protection during first 30% of polish, 0.0 for final 70% cooling!
        if has_imm:
            r_rare_eps, r_rare_decay = 0.025, 0.25
        elif v3 and macro_forgetting:
            r_rare_eps, r_rare_decay = 0.035, 0.30
        else:
            r_rare_eps, r_rare_decay = 0.0, 1.0
        nc_mult = 2.5 if has_imm else 1.0
        r_ema_decay = float(base_ema_decay) if v3 else 0.0
        r_ema_start_frac = 0.50 if (v3 and r_ema_decay > 0.0) else 0.0
        clip = "0.12" if (v3 and polish_streak >= 2) else ("0.13" if (v3 and polish_streak >= 1) else ("0.14" if v3 else "0.14"))
        gamma = "0.999" if v3 else ("0.9988" if stake >= 3 else "0.998")
        win_r = f"{win_base:.1f}" if v3 else f"{win_base + 4.0:.1f}"
        # v4.6 CRITICAL FIX: NEVER throw away adapt/explore/polish weights by resetting to best_val!
        # Always continue cumulatively from train_cur (with keep_optim=True) once rnd > 1!
        prefer_train_cur = (last_mode in ("warm_adapt", "adapt", "explore", "polish"))
    elif run_warm_adapt:
        mode_tag = "warm_adapt"
        lr, lr_min = ("3.5e-5", "8.0e-6")
        ent_s, ent_e, ent_cap = ("0.0012", "0.0003", "0.40")
        pe_targets = "0.065,0.36,0.28,0.25"
        pe_end_scale = 0.85
        r_rare_eps = min(0.06, float(base_rare_eps))
        r_rare_decay = 0.60
        nc_mult = base_new_col_mult
        r_ema_decay = float(base_ema_decay) if v3 else 0.0
        r_ema_start_frac = 0.50 if (v3 and r_ema_decay > 0.0) else 0.0
        step_cap_mult = 1.0
        clip = "0.14"
        gamma = "0.999"
        win_r = f"{win_base:.1f}"
        prefer_train_cur = True
    elif polish_stuck or (v3 and (best_val_wr >= 0.42 or gap <= 0.18 or (not has_imm and best_val_wr >= 0.38))) or (not v3 and gap <= 0.11):
        mode_tag = "adapt"
        # v4.4/v4.5: calmer controlled adapt prevents Wave 8's 6h over-heated explore trap!
        lr, lr_min = ("4.5e-5", "8.0e-6") if v3 else ("8.0e-5", "1.8e-5")
        ent_s, ent_e, ent_cap = ("0.0012", "0.0003", "0.42") if v3 else ("0.0038", "0.0010", "0.52")
        pe_targets = "0.070,0.38,0.30,0.27"
        pe_end_scale = 0.82
        r_rare_eps = min(0.055, float(base_rare_eps)) if (has_imm or macro_forgetting or best_val_wr < 0.48) else 0.030
        r_rare_decay = 0.50
        nc_mult = base_new_col_mult if (rnd == 1 and need_warm_adapt) else (max(1.0, base_new_col_mult * 0.625) if has_imm else 1.0)
        r_ema_decay = float(base_ema_decay) if v3 else 0.0
        r_ema_start_frac = 0.55 if (v3 and r_ema_decay > 0.0) else 0.0
        step_cap_mult = 1.0
        clip = "0.14" if v3 else "0.16"
        gamma = "0.999" if v3 else ("0.9985" if stake >= 3 else "0.9975")
        win_r = f"{win_base:.1f}"
        # v4.6: continue cumulatively from train_cur (only round 1 starts from best_val)
        prefer_train_cur = (last_mode != "")
    else:
        mode_tag = "explore"
        lr, lr_min = ("6.5e-5", "1.2e-5") if v3 else ("1.1e-4", "2.5e-5")
        ent_s, ent_e, ent_cap = ("0.0020", "0.0005", "0.50") if v3 else ("0.0058", "0.0018", "0.64")
        pe_targets = "0.095,0.44,0.36,0.33"
        pe_end_scale = 0.90
        r_rare_eps = float(base_rare_eps)
        r_rare_decay = 0.70
        nc_mult = base_new_col_mult
        r_ema_decay = 0.0
        r_ema_start_frac = 0.0
        step_cap_mult = 1.0
        clip = "0.16" if v3 else "0.18"
        gamma = "0.999" if v3 else ("0.9985" if stake >= 3 else "0.997")
        win_r = f"{win_base:.1f}"
        prefer_train_cur = True

    # Safe dynamic auxiliary focus (never modifies reward/gamma!)
    if late_loss_share >= 0.76:
        r_sil_late_boost = max(float(base_sil_late_boost), 2.4)
    elif late_loss_share >= 0.70:
        r_sil_late_boost = max(float(base_sil_late_boost), 2.2)
    elif early_loss_share >= 0.40:
        r_sil_late_boost = min(float(base_sil_late_boost), 1.3)
    else:
        r_sil_late_boost = float(base_sil_late_boost)

    if base_hard_seed_frac > 0.0 and v3:
        if mode_tag == "polish":
            # v4.5: bump polish hard-seed floor to 18.75% when A5-8 losses dominate (>=68%)
            r_hard_frac = min(0.1875, base_hard_seed_frac) if late_loss_share >= 0.68 else min(0.125, base_hard_seed_frac)
        else:
            r_hard_frac = min(0.25, max(base_hard_seed_frac, 0.25 if late_loss_share >= 0.68 else 0.1875))
    else:
        r_hard_frac = 0.0
    r_hard_min_ante = 4 if early_loss_share >= 0.38 else 5

    return {
        "mode_tag": mode_tag,
        "lr": lr,
        "lr_min": lr_min,
        "ent_s": ent_s,
        "ent_e": ent_e,
        "ent_cap": ent_cap,
        "pe_targets": pe_targets,
        "pe_end_scale": pe_end_scale,
        "r_rare_eps": r_rare_eps,
        "r_rare_decay": r_rare_decay,
        "nc_mult": nc_mult,
        "r_ema_decay": r_ema_decay,
        "r_ema_start_frac": r_ema_start_frac,
        "step_cap_mult": step_cap_mult,
        "clip": clip,
        "gamma": gamma,
        "win_r": win_r,
        "prefer_train_cur": prefer_train_cur,
        "sil_late_boost": round(r_sil_late_boost, 2),
        "hard_seed_frac": round(r_hard_frac, 4),
        "hard_seed_min_ante": r_hard_min_ante,
        "macro_forgetting": macro_forgetting,
    }


def compute_aligned_round_budget(
    obs_sps: float,
    rem_round_mins: float,
    max_round_steps: int = 34_000_000,
    min_round_steps: int = 2_000_000,
) -> tuple[int, float]:
    """Align PPO `total_steps` and `max_minutes` to empirically measured `obs_sps`.

    Ensures 100% clean cosine annealing on both fast (G4 ~10.8k sps) and slow (L4 ~1.95k sps)
    GPUs without truncating at 70% on A100 or running giant 113M-step / tiny 4M-step rounds on G4.
    """
    sps_safe = max(300.0, float(obs_sps))
    raw_steps = int(round(sps_safe * rem_round_mins * 60.0 / 500_000.0) * 500_000)
    r_steps = max(min_round_steps, min(int(max_round_steps), raw_steps))
    if raw_steps > max_round_steps:
        # On very fast GPUs (G4/H100), cap wall-clock tightly around target steps (+15% cushion)
        est_mins = (r_steps / sps_safe) / 60.0
        eff_mins = min(rem_round_mins, max(12.0, round(est_mins * 1.15, 1)))
    else:
        eff_mins = rem_round_mins
    return r_steps, eff_mins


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
    ap.add_argument("--est-sps", type=int, default=2200, help="Initial sps estimate; auto-calibrated from observed round avg_sps in v4.4")
    ap.add_argument("--max-round-steps", type=int, default=34_000_000, help="v4.4: cap steps per round so fast GPUs (G4/H100) checkpoint/soup every ~50m")
    ap.add_argument("--audit-seeds", type=int, default=256, help="v4.4: per-round diagnostic trajectory audit seeds (0 disables)")
    ap.add_argument("--audit-seed-offset", type=int, default=850_000, help="v4.4: disjoint diagnostic audit split (separate from 800k dev, 820k val, 900k test)")
    ap.add_argument("--hard-seed-frac", type=float, default=0.20, help="v4.4: base fraction of env groups replaying hard Ante 5-8 training seeds (0 disables)")
    ap.add_argument("--continuous", action="store_true", help="v5.0: run single continuous self-regulating PPO session per Stake (zero restarts, zero buffer wipes, KL-adaptive LR, in-loop val+audit+Soup)")
    ap.add_argument("--confirm-steps", type=int, default=24_000_000, help="v5.0: env steps between in-loop dual-split val+audit confirmations in --continuous mode")
    ap.add_argument("--kl-target", type=float, default=0.0080, help="v6.0: target approx KL for continuous adaptive LR controller")
    ap.add_argument("--upgrade-v6", action="store_true", help="v6.0: zero-diff deep plastic expansion (4 ResBlocks, 6 Cand attn layers, 2-hop Joker attn, Shop-ID-aware Critic)")
    ap.add_argument("--new-layer-lr-mult", type=float, default=4.0, help="v6.0: two-speed plasticity LR multiplier for newly added v6.0 residual layers")
    ap.add_argument("--macro-mc", action="store_true", help="v5.1: enable full-episode same-seed Macro-MC GRPO credit assignment")
    ap.add_argument("--macro-mc-grpo-weight", type=float, default=0.65, help="v5.1: blend weight on within-seed group counterfactual advantage in Macro-MC")
    ap.add_argument("--macro-mc-lr-scale", type=float, default=0.10, help="v5.2: gentle LR scale for eager Macro-MC updates")
    ap.add_argument("--macro-mc-max-steps", type=int, default=1, help="v5.2: max eager Macro-MC steps per fired update")
    ap.add_argument("--macro-mc-every", type=int, default=2, help="v5.2: fire Macro-MC every K PPO updates")
    ap.add_argument("--dual-clip", type=float, default=2.0, help="v5.1: Dual-Clip PPO lower bound on negative advantages")
    ap.add_argument("--forced-branch-prob", type=float, default=0.35, help="v6.1: forced counterfactual G=8 branch probability on explorer siblings")
    ap.add_argument("--macro-ei", action="store_true", help="v6.1: enable training-time Counterfactual Macro-EI branch distillation")
    ap.add_argument("--macro-ei-every", type=int, default=12, help="v6.1: collect Macro-EI overrides every K PPO updates")
    ap.add_argument("--macro-ei-coef", type=float, default=0.035, help="v6.1: Macro-EI auxiliary distillation loss weight")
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

    obs_sps = float(args.est_sps)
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

            best_val_ckpt = s_dir / "best_val.pt"
            train_ckpt = s_dir / "train_cur.pt"
            top_best_ckpt = out_dir / f"stake{stake}_{sname.lower()}_best.pt"
            hard_pool_path = s_dir / "hard_seeds.json"

            # v5.0 Continuous Single-Session Mode: ZERO process restarts, ZERO buffer/optimizer/compile wipes!
            if args.continuous and args.v3:
                atomic_copy(cur_ckpt, best_val_ckpt)
                save_summary(summary_path, summary)
                r_dir = s_dir / "round1"
                r_dir.mkdir(parents=True, exist_ok=True)
                seed_base = 1_000_000_000 + args.seed_epoch * 200_000_000 + stake * 20_000_000 + 2_000_000
                r_len = args.rollout_len
                ev_every = max(16, int(round(1_500_000 / max(1, args.num_envs * r_len))))
                r_mins = max(10.0, rem_minutes() - 5.0)
                r_sil_mb = 512 if args.minibatch_size >= 8192 else (384 if args.minibatch_size >= 4096 else 256)
                vanilla_scale = 3.0 if stake >= 6 else (2.0 if stake >= 3 else 1.0)
                cmd_c = [
                    sys.executable,
                    str(REPO_ROOT / "training" / "balatro_ppo.py"),
                    "--out-dir", str(r_dir),
                    "--resume", str(cur_ckpt),
                    "--resume-weights-only",
                    "--reset-best",
                    "--amp", args.amp,
                    "--deck", args.deck,
                    "--stake", str(stake),
                    "--num-envs", str(args.num_envs),
                    "--threads", str(args.threads),
                    "--rollout-len", str(r_len),
                    "--total-steps", "600000000",
                    "--max-minutes", f"{r_mins:.1f}",
                    "--target-win-rate", f"{max(args.dev_stop_wr, args.target_wr + 0.035):.4f}",
                    "--auto-hand-order", "1",
                    "--lr", "7.5e-6" if args.upgrade_v6 else "1.6e-5",
                    "--lr-min", "2.5e-6" if args.upgrade_v6 else "3.0e-6",
                    "--lr-max", "2.2e-5" if args.upgrade_v6 else "3.5e-5",
                    "--kl-target", f"{args.kl_target:.5f}",
                    "--gamma", "0.999",
                    "--gae-lambda", "0.982" if r_len >= 256 else "0.975",
                    "--clip-coef", "0.14",
                    "--dual-clip", f"{args.dual_clip:.2f}",
                    "--vf-coef", "0.15",
                    "--ent-start", "0.0005",
                    "--ent-end", "0.0001",
                    "--ent-cap", "0.35",
                    "--ppo-epochs", "3",
                    "--minibatch-size", str(args.minibatch_size),
                    "--max-grad-norm", "0.5",
                    "--win-reward", f"{args.win_reward_s3:.1f}",
                    "--loss-reward", "-1.0",
                    "--train-seed-base", str(seed_base),
                    "--dev-seeds", str(args.dev_seeds),
                    "--dev-seed-offset", "800000",
                    "--test-seeds", "0",
                    "--eval-every", str(ev_every),
                    "--save-every", str(ev_every),
                    "--log-every", "3",
                    "--seed", str(5000 + args.seed_epoch * 1000 + stake * 100 + 1),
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
                    "--critic-warmup-updates", "4",
                    "--seed-group-size", str(args.seed_group_size),
                    "--grpo-coef", f"{args.grpo_coef:.4f}",
                    "--sil-coef", f"{args.sil_coef:.4f}",
                    "--sil-cap", str(args.sil_cap),
                    "--sil-mb", str(r_sil_mb),
                    "--sil-late-boost", f"{args.sil_late_boost:.2f}",
                    "--aux-buf-every", str(max(1, int(args.aux_buf_every))),
                    "--ema-decay", f"{args.ema_decay:.4f}",
                    "--replay-frac", f"{args.replay_frac:.3f}",
                    "--new-col-lr-mult", f"{args.new_col_lr_mult:.2f}",
                    "--rare-macro-eps", "0.032",
                    "--phase-ent",
                    "--phase-ent-targets", "0.055,0.28,0.21,0.19",
                    "--hard-seed-frac", f"{args.hard_seed_frac:.4f}",
                    "--hard-seed-min-ante", "5",
                    "--hard-seed-pool-out", str(hard_pool_path),
                    "--continuous-confirm-steps", str(args.confirm_steps),
                    "--val-seeds", str(args.val_seeds),
                    "--val-seed-offset", str(args.val_seed_offset),
                    "--audit-seeds", str(args.audit_seeds),
                    "--audit-seed-offset", str(args.audit_seed_offset),
                    "--confirm-target-wr", f"{args.target_wr:.4f}",
                    "--summary-json", str(summary_path),
                    "--top-best-prefix", str(out_dir / f"stake{stake}_{sname.lower()}"),
                    "--best-val-out", str(best_val_ckpt),
                ]
                if args.upgrade_v6:
                    cmd_c.extend([
                        "--upgrade-v6",
                        "--new-layer-lr-mult", f"{args.new_layer_lr_mult:.2f}",
                    ])
                if args.macro_mc:
                    cmd_c.extend([
                        "--macro-mc",
                        "--macro-mc-grpo-weight", f"{args.macro_mc_grpo_weight:.2f}",
                        "--macro-mc-lr-scale", f"{args.macro_mc_lr_scale:.2f}",
                        "--macro-mc-max-steps", str(args.macro_mc_max_steps),
                        "--macro-mc-every", str(args.macro_mc_every),
                    ])
                if float(args.forced_branch_prob) > 0.0:
                    cmd_c.extend(["--forced-branch-prob", f"{args.forced_branch_prob:.3f}"])
                if args.macro_ei:
                    cmd_c.extend([
                        "--macro-ei",
                        "--macro-ei-every", str(args.macro_ei_every),
                        "--macro-ei-coef", f"{args.macro_ei_coef:.4f}",
                    ])
                if hard_pool_path.exists():
                    cmd_c.extend(["--hard-seed-pool-in", str(hard_pool_path)])
                if args.compile and device.type == "cuda":
                    cmd_c.append("--compile")
                print(
                    f"--- [v6.1 CONTINUOUS Stake {stake} {sname}] T={r_len} mb={args.minibatch_size} "
                    f"confirm_every={args.confirm_steps:,} kl_tgt={args.kl_target} hs={args.hard_seed_frac} "
                    f"macro_mc={args.macro_mc}(gw={args.macro_mc_grpo_weight:.2f},fb={args.forced_branch_prob:.2f}) "
                    f"macro_ei={args.macro_ei}(ev={args.macro_ei_every},c={args.macro_ei_coef:.3f}) "
                    f"dual_clip={args.dual_clip:.1f} cap={r_mins:.1f}m seeds={seed_base:,}+ ---",
                    flush=True,
                )
                rc = subprocess.call(cmd_c, cwd=str(REPO_ROOT))
                if rc != 0:
                    raise RuntimeError(f"Continuous PPO failed on stake {stake} rc={rc}")
                if summary_path.exists():
                    summary = json.loads(summary_path.read_text())
                    s_rec = summary.setdefault("stakes", {}).setdefault(skey, s_rec)
                if not best_val_ckpt.exists():
                    atomic_copy(cur_ckpt, best_val_ckpt)
                best_val_wr = float(s_rec.get("best_val_wr", 0.0))
                sync_tree_to_drive(out_dir, args.drive_dir, args.extra_log, state_mtimes)
            else:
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
                atomic_copy(cur_ckpt, best_val_ckpt)
                atomic_copy(cur_ckpt, train_ckpt)

                # v4.4: Per-stake Multi-Round Greedy Soup pool + hard-seed bank + initial diagnostic audit
                soup_dir = s_dir / "soup_pool"
                soup_dir.mkdir(parents=True, exist_ok=True)
                init_pool_ck = soup_dir / "init_w.pt"
                save_weights_only_copy(best_val_ckpt, init_pool_ck)
                soup_pool: list[tuple[float, float, str, Path]] = [
                    (best_val_wr, float(ev_init["mean_ante"]), "init", init_pool_ck)
                ]
                best_val_src_snap: Path | None = init_pool_ck
                last_audit: dict | None = None
                best_audit_wr = best_val_wr
                best_combined_wr = best_val_wr
                if args.v3 and args.audit_seeds > 0 and best_val_wr < args.target_wr and rem_minutes() >= 8.0:
                    last_audit = audit_ckpt(
                        best_val_ckpt, device, stake, args.deck, args.audit_seeds, args.audit_seed_offset, args.threads, True
                    )
                    s_rec["init_audit"] = last_audit
                    best_audit_wr = float(last_audit["greedy_wr"])
                    best_combined_wr = (
                        best_val_wr * args.val_seeds + best_audit_wr * args.audit_seeds
                    ) / float(args.val_seeds + args.audit_seeds)
                    print(format_audit_lines(f"S{stake} INIT", last_audit), flush=True)
                    print(
                        f"  [TRUE-STRENGTH S{stake} INIT] val-{args.val_seeds}={best_val_wr:.4f} "
                        f"audit-{args.audit_seeds}={best_audit_wr:.4f} combined-{args.val_seeds + args.audit_seeds}={best_combined_wr:.4f}",
                        flush=True,
                    )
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
                    rem_round_mins = min(args.round_minutes, max(5.0, rem_minutes() - 4.0))
                    r_dir = s_dir / f"round{rnd}"
                    r_dir.mkdir(parents=True, exist_ok=True)

                    probe_ck = train_ckpt if (last_mode == "warm_adapt" and train_ckpt.exists()) else best_val_ckpt
                    has_imm = bool(args.v3 and has_immature_tail_cols(probe_ck, 0.20))
                    sched = select_v44_round_schedule(
                        v3=bool(args.v3),
                        rnd=rnd,
                        stake=stake,
                        best_val_wr=best_val_wr,
                        target_wr=args.target_wr,
                        win_reward_s3=args.win_reward_s3,
                        has_imm=has_imm,
                        need_warm_adapt=need_warm_adapt,
                        no_improve_streak=no_improve_streak,
                        polish_streak=polish_streak,
                        last_mode=last_mode,
                        cur_scale_lvl=cur_scale_lvl,
                        vanilla_scale=vanilla_scale,
                        base_rare_eps=float(args.rare_macro_eps),
                        base_new_col_mult=float(args.new_col_lr_mult),
                        base_sil_late_boost=float(args.sil_late_boost),
                        base_hard_seed_frac=float(args.hard_seed_frac),
                        base_ema_decay=float(args.ema_decay),
                        audit=last_audit,
                    )
                    mode_tag = sched["mode_tag"]
                    lr, lr_min = sched["lr"], sched["lr_min"]
                    ent_s, ent_e, ent_cap = sched["ent_s"], sched["ent_e"], sched["ent_cap"]
                    pe_targets = sched["pe_targets"]
                    pe_end_scale = sched["pe_end_scale"]
                    r_rare_eps = sched["r_rare_eps"]
                    r_rare_decay = sched["r_rare_decay"]
                    nc_mult = sched["nc_mult"]
                    r_ema_decay = sched["r_ema_decay"]
                    r_ema_start_frac = sched["r_ema_start_frac"]
                    step_cap_mult = float(sched.get("step_cap_mult", 1.0))
                    clip = sched["clip"]
                    gamma = sched["gamma"]
                    win_r = sched["win_r"]
                    r_sil_late_boost = sched["sil_late_boost"]
                    r_hard_frac = sched["hard_seed_frac"]
                    r_hard_min_ante = sched["hard_seed_min_ante"]
                    if sched["prefer_train_cur"] and train_ckpt.exists():
                        resume_src = train_ckpt
                        resume_src_tag = "train_cur"
                    else:
                        resume_src = best_val_ckpt
                        resume_src_tag = "best_val"

                    # Strictly disjoint training seed ranges per (seed_epoch, stake, round)
                    seed_base = args.seed_epoch * 200_000_000 + stake * 20_000_000 + rnd * 2_000_000
                    eff_max_steps = max(8_000_000, int(round(args.max_round_steps * step_cap_mult / 500_000) * 500_000))
                    r_steps, r_mins = compute_aligned_round_budget(
                        obs_sps=obs_sps,
                        rem_round_mins=rem_round_mins,
                        max_round_steps=eff_max_steps,
                        min_round_steps=2_000_000,
                    )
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
                        f"gamma={gamma} win_r={win_r} lr={lr}->{lr_min} sil_lb={r_sil_late_boost:.1f} hs={r_hard_frac:.3f}(A{r_hard_min_ante}+) "
                        f"scale={r_scale_start:.2f}->{r_scale_target:.2f} keep_opt={keep_opt} ema={r_ema_decay} "
                        f"obs_sps={obs_sps:,.0f} cap={r_mins:.1f}m steps={r_steps:,} seeds={seed_base:,}+ ---",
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
                        "--gae-lambda", ("0.982" if r_len >= 256 else "0.975") if args.v3 else "0.95",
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
                            "--sil-late-boost", f"{r_sil_late_boost:.2f}",
                            "--aux-buf-every", str(max(1, int(args.aux_buf_every))),
                            "--ema-decay", f"{r_ema_decay:.4f}",
                            "--ema-start-frac", f"{r_ema_start_frac:.3f}",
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
                        if r_hard_frac > 0.0:
                            cmd.extend([
                                "--hard-seed-frac", f"{r_hard_frac:.4f}",
                                "--hard-seed-min-ante", str(r_hard_min_ante),
                                "--hard-seed-pool-out", str(hard_pool_path),
                            ])
                            if hard_pool_path.exists():
                                cmd.extend(["--hard-seed-pool-in", str(hard_pool_path)])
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
                    # v4.4: calibrate observed sps EMA from actual PPO round metadata
                    round_meta = ckpt_meta(latest_ck) if latest_ck.exists() else {}
                    round_sps = float(round_meta.get("avg_sps") or 0.0)
                    if round_sps > 100.0:
                        obs_sps = round_sps if rnd == 1 else (0.7 * round_sps + 0.3 * obs_sps)

                    # v4.4: Multi-Round Greedy Model Soup (2-point multi-alpha + iterative pool extension) on disjoint val-1024!
                    soup_ck = r_dir / "soup.pt"
                    raw_picked, raw_cand_ck, raw_ev_r = picked, cand_ck, ev_r
                    round_snap_ck = soup_dir / f"r{rnd}_{picked}_w.pt"
                    if float(raw_ev_r["win_rate"]) >= best_val_wr - 0.045:
                        save_weights_only_copy(cand_ck, round_snap_ck)

                    allow_soup = (
                        (mode_tag == "polish" or (mode_tag == "adapt" and best_val_wr >= 0.46))
                        and best_val_ckpt.exists()
                        and cand_ck.exists()
                        and rem_minutes() >= 4.0
                        and float(ev_r["win_rate"]) >= best_val_wr - 0.045
                    )
                    if allow_soup:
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

                        # Stage 2: Greedily blend additional top historical same-stake checkpoints from soup_pool
                        min_greedy_rem = 7.0 if obs_sps >= 4000.0 else 10.0
                        max_extra_members = 3 if obs_sps >= 4000.0 else 2
                        if rem_minutes() >= min_greedy_rem and len(soup_pool) >= 2:
                            # Start from whichever is stronger: current cand_ck/soup or best_val_ckpt
                            cur_base_wr = float(ev_r["win_rate"])
                            cur_base_ante = float(ev_r["mean_ante"])
                            cur_base_ck = cand_ck
                            if (best_val_wr, float(s_rec.get("best_val_ante", -1.0))) > (cur_base_wr, cur_base_ante):
                                cur_base_wr = best_val_wr
                                cur_base_ante = float(s_rec.get("best_val_ante", -1.0))
                                cur_base_ck = best_val_ckpt
                            # Skip checkpoints already represented in best_val_ckpt or just blended from this round
                            extra_members = [
                                m for m in soup_pool
                                if m[3].exists() and m[3] != round_snap_ck and m[3] != best_val_src_snap
                            ][:max_extra_members]
                            gs_tmp = r_dir / "soup_greedy.pt"
                            gs_base = r_dir / "soup_greedy_base.pt"
                            atomic_copy(cur_base_ck, gs_base)
                            for m_wr, _m_ante, m_tag, m_path in extra_members:
                                if rem_minutes() < 4.5 or m_wr < best_val_wr - 0.04:
                                    break
                                for keep_a in (0.78, 0.88):
                                    if rem_minutes() < 4.0:
                                        break
                                    if not build_weight_soup(gs_base, m_path, gs_tmp, alpha=keep_a):
                                        continue
                                    g_ev = eval_ckpt(
                                        gs_tmp, device, stake, args.deck, args.val_seeds, args.val_seed_offset, args.threads, True, True
                                    )
                                    if (g_ev["win_rate"], g_ev["mean_ante"]) > (cur_base_wr, cur_base_ante):
                                        cur_base_wr = float(g_ev["win_rate"])
                                        cur_base_ante = float(g_ev["mean_ante"])
                                        atomic_copy(gs_tmp, gs_base)
                                        atomic_copy(gs_tmp, soup_ck)
                                        ev_r = g_ev
                                        cand_ck = soup_ck
                                        picked = f"gsoup({picked}+{m_tag}@{1.0-keep_a:.2f})"
                                        print(
                                            f"  >>> [GREEDY-SOUP +{m_tag} w={1.0-keep_a:.2f}] NEW PEAK val-{args.val_seeds}: "
                                            f"wr={g_ev['win_rate']:.4f} ({g_ev['wins']}/{args.val_seeds}) ante={g_ev['mean_ante']:.2f}",
                                            flush=True,
                                        )
                                        break
                            for tp in (gs_tmp, gs_base):
                                if tp.exists():
                                    try:
                                        tp.unlink()
                                    except Exception:
                                        pass

                    # Update top-5 same-stake soup_pool with this round's raw (unblended) snapshot for diversity
                    if round_snap_ck.exists():
                        soup_pool.append((float(raw_ev_r["win_rate"]), float(raw_ev_r["mean_ante"]), f"r{rnd}", round_snap_ck))
                        soup_pool.sort(key=lambda x: (x[0], x[1]), reverse=True)
                        while len(soup_pool) > 5:
                            _, _, _, dropped_p = soup_pool.pop()
                            if dropped_p.exists() and dropped_p != init_pool_ck:
                                try:
                                    dropped_p.unlink()
                                except Exception:
                                    pass

                    # v4.6: Anti-Winner's-Curse confirmation guard for Soup on disjoint 850k+ audit split!
                    # Prevents multi-candidate soup selection from inflating best_val_wr on 820k+ noise and locking out future rounds.
                    soup_rejected = False
                    if (
                        picked.startswith(("soup(", "gsoup("))
                        and float(ev_r["win_rate"]) > best_val_wr
                        and args.v3
                        and args.audit_seeds > 0
                        and rem_minutes() >= 4.0
                    ):
                        s_conf = eval_ckpt(
                            cand_ck, device, stake, args.deck, args.audit_seeds, args.audit_seed_offset, args.threads, True, True
                        )
                        s_aud_wr = float(s_conf["win_rate"])
                        s_comb = (
                            float(ev_r["win_rate"]) * args.val_seeds + s_aud_wr * args.audit_seeds
                        ) / float(args.val_seeds + args.audit_seeds)
                        print(
                            f"  >>> [SOUP-CONFIRM @{args.audit_seed_offset}] audit-{args.audit_seeds}={s_aud_wr:.4f} "
                            f"combined-{args.val_seeds + args.audit_seeds}={s_comb:.4f} "
                            f"(vs prev audit={best_audit_wr:.4f}, comb={best_combined_wr:.4f})",
                            flush=True,
                        )
                        if s_aud_wr < best_audit_wr - 0.015 or s_comb < best_combined_wr - 0.002:
                            print(
                                f"  >>> [SOUP-REJECTED] Overfit to val-{args.val_seeds} (audit dropped/flat); reverting to raw {raw_picked}={raw_ev_r['win_rate']:.4f}",
                                flush=True,
                            )
                            picked, cand_ck, ev_r = raw_picked, raw_cand_ck, raw_ev_r
                            soup_rejected = True

                    improved = float(ev_r["win_rate"]) > best_val_wr or (
                        float(ev_r["win_rate"]) == best_val_wr
                        and float(ev_r["mean_ante"]) > float(s_rec.get("best_val_ante", -1.0))
                    )
                    if improved:
                        best_val_wr = float(ev_r["win_rate"])
                        s_rec["best_val_ante"] = float(ev_r["mean_ante"])
                        best_val_src_snap = None if picked.startswith(("soup(", "gsoup(")) else (round_snap_ck if round_snap_ck.exists() else None)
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

                    # v4.6 CRITICAL FIX: Continuous cumulative training cursor!
                    # NEVER discard a healthy round (or adapt escape!) just because it didn't beat a noisy best_val ceiling.
                    # Preserves Actor+Critic AdamW momentum (keep_opt=True) across rounds; only roll back on true collapse!
                    tol_eff = max(args.rollback_tol, 0.065) if mode_tag in ("adapt", "explore") else args.rollback_tol
                    late_drift = (
                        ev_best is not None
                        and ev_latest is not None
                        and float(ev_best["win_rate"]) - float(ev_latest["win_rate"]) > 0.030
                    )
                    huge_ema_jump = (
                        improved
                        and picked != "latest"
                        and ev_latest is not None
                        and (float(ev_r["win_rate"]) - float(ev_latest["win_rate"])) >= 0.025
                    )
                    if huge_ema_jump:
                        atomic_copy(best_val_ckpt, train_ckpt)
                        continued_from = f"jump_{picked}"
                    elif (
                        ev_latest is not None
                        and latest_ck.exists()
                        and not late_drift
                        and float(ev_latest["win_rate"]) >= best_val_wr - tol_eff
                    ):
                        atomic_copy(latest_ck, train_ckpt)
                        continued_from = "latest"
                    elif (
                        ev_best is not None
                        and best_ck.exists()
                        and float(ev_best["win_rate"]) >= best_val_wr - tol_eff
                    ):
                        atomic_copy(best_ck, train_ckpt)
                        continued_from = "round_best"
                    elif mode_tag == "warm_adapt" and cand_ck.exists() and float(ev_r["win_rate"]) >= best_val_wr - tol_eff:
                        atomic_copy(cand_ck, train_ckpt)
                        continued_from = f"warm_adapt_{picked}"
                    else:
                        atomic_copy(best_val_ckpt, train_ckpt)
                        continued_from = "rollback_best"
                    print(
                        f"  >>> Next-round continuation cursor: {continued_from} "
                        f"(tol={tol_eff:.3f}, no_improve_streak={no_improve_streak}, polish_streak={polish_streak}, soup_rej={soup_rejected})",
                        flush=True,
                    )
                    if mode_tag == "polish":
                        polish_streak += 1
                    else:
                        polish_streak = 0
                    last_mode = mode_tag

                    # Carry forward continuous blind-scale curriculum progress across rounds
                    if r_scale_start > 0.0 and latest_ck.exists():
                        end_sc = float(ckpt_meta(latest_ck).get("cur_scale", r_scale_start))
                        cur_scale_lvl = 0.0 if end_sc >= vanilla_scale - 1e-4 else max(cur_scale_lvl, end_sc)

                    # v4.4/v4.6: Automated per-round behavioral trajectory audit on disjoint 850k+ split
                    round_audit = None
                    if args.v3 and args.audit_seeds > 0 and best_val_wr < args.target_wr and rem_minutes() >= 5.0:
                        audit_src = best_val_ckpt if improved else train_ckpt
                        round_audit = audit_ckpt(
                            audit_src, device, stake, args.deck, args.audit_seeds, args.audit_seed_offset, args.threads, True
                        )
                        last_audit = round_audit
                        cur_aud_wr = float(round_audit["greedy_wr"])
                        cur_val_for_comb = float(ev_r["win_rate"]) if improved else float((ev_latest or ev_r)["win_rate"])
                        cur_comb = (
                            cur_val_for_comb * args.val_seeds + cur_aud_wr * args.audit_seeds
                        ) / float(args.val_seeds + args.audit_seeds)
                        if improved:
                            best_audit_wr = cur_aud_wr
                            best_combined_wr = max(best_combined_wr, cur_comb)
                        print(format_audit_lines(f"S{stake} R{rnd}", round_audit), flush=True)
                        print(
                            f"  [TRUE-STRENGTH S{stake} R{rnd}] val-{args.val_seeds}={cur_val_for_comb:.4f} "
                            f"audit-{args.audit_seeds}={cur_aud_wr:.4f} combined-{args.val_seeds + args.audit_seeds}={cur_comb:.4f} "
                            f"(best_comb={best_combined_wr:.4f})",
                            flush=True,
                        )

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
                            "sil_late_boost": r_sil_late_boost,
                            "hard_seed_frac": r_hard_frac,
                            "obs_sps": round(obs_sps, 1),
                            "minutes": round(dt_r, 2),
                            "seed_base": seed_base,
                            "val": ev_r,
                            "val_best": ev_best,
                            "val_latest": ev_latest,
                            "val_ema": ev_ema,
                            "audit": round_audit,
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
