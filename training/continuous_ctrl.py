"""v5.0 Continuous Self-Regulating RL Controller for single-session Stake training.

Eliminates the entire class of multi-round subprocess restart bugs (Groundhog-Day rollbacks,
discarded adapt escapes, hourly buffer/optimizer/compile wipes, cosine sawtooth shocks, and
val-1024 Winner's Curse) via clean, deterministic, unit-testable online controllers:
  - KL-target adaptive LR controller (never explodes, never freezes)
  - Smooth true-strength phase-entropy targets with PreBlind >= 0.052 RerollBoss floor
  - Audit-driven online RerollBoss / Director's Cut protection & SIL late-boost
  - Anti-overfit dual-split (`val-1024` + `audit-512`) Soup confirmation gate
  - Dual-split catastrophic collapse circuit breaker (ignores normal ±2-3% eval noise)
  - Anti-plateau micro-pulse (smooth exploration pulse without restarting or wiping buffers)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class ContinuousCtrlState:
    lr: float = 1.6e-5
    lr_min: float = 3.0e-6
    lr_max: float = 3.5e-5
    kl_target: float = 0.0065
    kl_ema: float = 0.0065
    best_val_wr: float = -1.0
    best_val_ante: float = -1.0
    best_audit_wr: float = -1.0
    best_combined_wr: float = -1.0
    no_improve_windows: int = 0
    pulse_remaining: int = 0
    confirm_count: int = 0


def step_kl_adaptive_lr(
    state: ContinuousCtrlState,
    kl_upd: float,
    upd: int,
    warmup_updates: int = 8,
) -> float:
    """Update and return the KL-target adaptive learning rate for one PPO update."""
    kl_val = max(0.0, float(kl_upd))
    if upd <= 1:
        state.kl_ema = kl_val if kl_val > 0.0 else state.kl_target
    else:
        state.kl_ema = 0.80 * state.kl_ema + 0.20 * kl_val

    if upd <= warmup_updates:
        scale = 0.25 + 0.75 * (upd / float(max(1, warmup_updates)))
        return state.lr * scale

    if state.kl_ema > 2.0 * state.kl_target:
        state.lr = max(state.lr_min, state.lr * 0.88)
    elif state.kl_ema > 1.35 * state.kl_target:
        state.lr = max(state.lr_min, state.lr * 0.96)
    elif state.kl_ema < 0.65 * state.kl_target:
        state.lr = min(state.lr_max, state.lr * 1.02)
    return state.lr


def compute_online_knobs(
    state: ContinuousCtrlState,
    audit: Optional[Dict],
    *,
    has_immature_cols: bool = False,
    base_hard_seed_frac: float = 0.20,
    base_sil_late_boost: float = 1.8,
) -> Dict[str, object]:
    """Compute smooth online entropy targets & safe auxiliary knobs from live audit telemetry.

    Strictly NEVER modifies reward shaping or gamma (gamma=0.999, win_reward=40.0 stay constant).
    """
    aud = audit or {}
    comb = state.best_combined_wr if state.best_combined_wr > 0.0 else max(0.0, state.best_val_wr)
    late_loss = float(aud.get("late_loss_share", 0.70))
    early_loss = float(aud.get("early_loss_share", 0.30))
    greedy_gap = float(aud.get("greedy_gap", 0.015))
    br_opps = int(aud.get("boss_reroll_scary_opps") or 0)
    br_rate = aud.get("boss_reroll_scary_take_rate")
    dc_opps = int(aud.get("dc_opps") or 0)
    dc_rate = aud.get("dc_take_rate")

    # Smooth strength-based phase entropy targets (PreBlind ALWAYS >= 0.052 so RerollBoss never collapses!)
    # v5.2: calibrated to empirical Wave 9 winning zone (Blind ~0.18, Shop ~0.145, Pack ~0.125 at >=52% WR)
    if comb < 0.44:
        pe_targets = [0.080, 0.36, 0.28, 0.25]
        clip_coef = 0.16
    elif comb < 0.52:
        pe_targets = [0.058, 0.24, 0.19, 0.16]
        clip_coef = 0.14
    else:
        pe_targets = [0.052, 0.18, 0.145, 0.125]
        clip_coef = 0.13

    # If a large unharvested greedy dividend is present at >=48%, tighten slightly to harvest it
    if comb >= 0.48 and greedy_gap >= 0.035 and state.pulse_remaining <= 0:
        pe_targets = [max(0.052, pe_targets[0] * 0.96), max(0.15, pe_targets[1] * 0.90), max(0.125, pe_targets[2] * 0.90), max(0.11, pe_targets[3] * 0.90)]

    # Anti-plateau micro-pulse (1 window of gentle +22% entropy to escape local basin without process restart!)
    if state.pulse_remaining > 0:
        pe_targets = [min(0.090, pe_targets[0] * 1.22), min(0.36, pe_targets[1] * 1.22), min(0.28, pe_targets[2] * 1.22), min(0.24, pe_targets[3] * 1.22)]
        clip_coef = min(0.15, clip_coef + 0.015)

    # Audit-triggered RerollBoss / Director's Cut protection (dc_rate is per shop-step; <8% signals true forgetting)
    macro_forgetting = bool(
        (br_opps >= 5 and br_rate is not None and float(br_rate) < 0.45)
        or (dc_opps >= 20 and dc_rate is not None and float(dc_rate) < 0.08)
    )
    if has_immature_cols:
        rare_eps = 0.035
    elif macro_forgetting or state.pulse_remaining > 0:
        rare_eps = 0.020
    elif comb < 0.46:
        rare_eps = 0.030
    else:
        rare_eps = 0.0

    # Safe dynamic Ante 5-8 focus
    if late_loss >= 0.76:
        sil_late_boost = max(base_sil_late_boost, 2.4)
    elif late_loss >= 0.70:
        sil_late_boost = max(base_sil_late_boost, 2.2)
    elif early_loss >= 0.40:
        sil_late_boost = min(base_sil_late_boost, 1.3)
    else:
        sil_late_boost = base_sil_late_boost

    hard_min_ante = 4 if early_loss >= 0.38 else 5
    return {
        "pe_targets": [round(x, 4) for x in pe_targets],
        "clip_coef": round(clip_coef, 3),
        "rare_macro_eps": round(rare_eps, 4),
        "sil_late_boost": round(sil_late_boost, 2),
        "hard_min_ante": hard_min_ante,
        "macro_forgetting": macro_forgetting,
        "in_pulse": state.pulse_remaining > 0,
    }


def evaluate_confirmation_gate(
    state: ContinuousCtrlState,
    val_wr: float,
    val_ante: float,
    audit_wr: float,
    val_seeds: int,
    audit_seeds: int,
    *,
    is_soup: bool = False,
    target_wr: float = 0.60,
    collapse_val_tol: float = 0.045,
    collapse_aud_tol: float = 0.035,
    plateau_trigger: int = 3,
) -> Dict[str, object]:
    """Unified dual-split confirmation, anti-overfit Soup guard, plateau pulse, and collapse circuit breaker."""
    tot_n = max(1, val_seeds + audit_seeds)
    comb_wr = (val_wr * val_seeds + audit_wr * audit_seeds) / float(tot_n) if audit_seeds > 0 else val_wr

    # 1. Anti-overfit guard for Soups (must not drop >1.5% on disjoint audit split or regress combined score)
    soup_rejected = False
    if is_soup and state.best_audit_wr > 0.0 and audit_seeds > 0:
        if audit_wr < state.best_audit_wr - 0.015 or comb_wr < state.best_combined_wr - 0.002:
            soup_rejected = True
    if soup_rejected:
        # Pure rejection with ZERO state side effects so caller can immediately re-evaluate raw candidate
        return {
            "combined_wr": round(comb_wr, 4),
            "soup_rejected": True,
            "improved_val": False,
            "improved_comb": False,
            "pulse_triggered": False,
            "collapsed": False,
            "cleared": False,
        }

    # 2. Check genuine improvement (on primary val-1024 AND not rejected by audit confirmation!)
    improved_val = (not soup_rejected) and (
        val_wr > state.best_val_wr or (val_wr == state.best_val_wr and val_ante > state.best_val_ante)
    )
    improved_comb = (not soup_rejected) and (comb_wr > state.best_combined_wr + 1e-6)

    if improved_val:
        state.best_val_wr = val_wr
        state.best_val_ante = val_ante
    if improved_comb:
        state.best_combined_wr = comb_wr
        state.best_audit_wr = max(state.best_audit_wr, audit_wr) if improved_val else audit_wr
    elif improved_val and state.best_audit_wr < 0.0:
        state.best_audit_wr = audit_wr
        state.best_combined_wr = comb_wr

    # 3. Plateau counter tracks combined-1536 (or val improvement) to trigger smooth in-place micro-pulse
    pulse_triggered = False
    if improved_val or improved_comb:
        state.no_improve_windows = 0
        if state.pulse_remaining > 0:
            state.pulse_remaining = 0
    else:
        if state.pulse_remaining > 0:
            state.pulse_remaining -= 1
            if state.pulse_remaining == 0:
                # Cool back down smoothly after pulse window finishes
                state.lr = max(state.lr_min, state.lr * 0.75)
        else:
            state.no_improve_windows += 1
            if state.no_improve_windows >= plateau_trigger:
                state.pulse_remaining = 1
                state.no_improve_windows = 0
                state.lr = min(state.lr_max, max(state.lr * 1.35, 1.8e-5))
                pulse_triggered = True

    # 4. Catastrophic Collapse Circuit Breaker (ONLY fires when BOTH disjoint splits drop severely!)
    collapsed = bool(
        state.best_val_wr > 0.0
        and val_wr < state.best_val_wr - collapse_val_tol
        and (audit_seeds <= 0 or state.best_audit_wr <= 0.0 or audit_wr < state.best_audit_wr - collapse_aud_tol)
    )
    if collapsed:
        state.lr = max(state.lr_min, state.lr * 0.65)
        state.pulse_remaining = 0

    # 5. Clean Stake promotion check: val-1024 >= target_wr AND disjoint audit confirms (not a 10%-off fluke)
    cleared = bool(
        (not soup_rejected)
        and val_wr >= target_wr
        and (audit_seeds <= 0 or audit_wr >= target_wr - 0.065)
    )

    state.confirm_count += 1
    return {
        "combined_wr": round(comb_wr, 4),
        "soup_rejected": soup_rejected,
        "improved_val": improved_val,
        "improved_comb": improved_comb,
        "pulse_triggered": pulse_triggered,
        "collapsed": collapsed,
        "cleared": cleared,
    }


def blend_state_dicts(sd_a: Dict, sd_b: Dict, alpha: float) -> Dict:
    """In-memory linear interpolation `alpha * sd_a + (1 - alpha) * sd_b` (CPU float32/orig dtype)."""
    out = {}
    for k, va in sd_a.items():
        vb = sd_b.get(k)
        if vb is None or va.shape != vb.shape:
            out[k] = va.clone()
        elif va.is_floating_point():
            out[k] = (alpha * va.float() + (1.0 - alpha) * vb.float()).to(va.dtype)
        else:
            out[k] = va.clone()
    return out
