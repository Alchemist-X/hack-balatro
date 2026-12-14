"""Unit tests for v4.4 closed-loop upgrades (Hard-Seed Replay, Auto-Audit, Cooling Scheduler, sps Alignment, Greedy Soup)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "colab"))

from scripts.colab.raven_keeper import filter_candidates  # noqa: E402
from scripts.colab.run_stake_gauntlet import (  # noqa: E402
    build_weight_soup,
    compute_aligned_round_budget,
    select_v44_round_schedule,
)
from training.balatro_net import BalatroActorCritic  # noqa: E402
from training.balatro_ppo import build_curriculum_arrays, build_hard_seed_mask  # noqa: E402
from training.eval_policy import audit_policy_behavior  # noqa: E402
from training.vec_ctypes import BalatroVecEnv  # noqa: E402


def test_hard_seed_mask_and_rust_isolation() -> None:
    # 256 envs, G=8 -> 32 groups; replay_frac=0.08 -> 3 tail groups [29, 32)
    _, _, is_rep = build_curriculum_arrays(256, stake=4, cur_scale=0.0, replay_frac=0.08, group_size=8)
    is_hard, lo_g, hi_g = build_hard_seed_mask(256, is_rep, hard_seed_frac=0.25, group_size=8)
    assert (lo_g, hi_g) == (21, 29)
    assert int(is_hard.sum()) == 64
    assert not (is_hard & is_rep).any(), "hard groups and replay groups must be strictly disjoint"
    assert int((~is_hard & ~is_rep).sum()) == 168  # > 65% pure uniform fresh training envs

    # Live Rust ABI test: rejects <1e9 seeds, aligns all G=4 envs in group 1 to identical hard seed
    env = BalatroVecEnv(num_envs=8, num_threads=2, base_seed=5_000_000_000, deck="red", stake=4, auto_reset=True)
    try:
        env.set_seed_group_size(5_000_000_000, 4)
        env.set_hard_seed_groups(1, 2)
        added = env.push_hard_seeds([800_001, 820_002, 850_003, 900_004, 5_600_000_111, 5_600_000_222])
        assert added == 2
        env.reset()
        assert list(env.step_seeds[:4]) == [5_000_000_000] * 4
        assert list(env.step_seeds[4:8]) == [5_600_000_111] * 4
    finally:
        env.close()


def test_audit_policy_behavior_disjoint_split() -> None:
    env = BalatroVecEnv(num_envs=1, num_threads=1, base_seed=1, deck="red", stake=4, auto_reset=False)
    sd, cd, vs, hd = env.state_dim, env.cand_dim, env.vocab_size, env.hand_feat_dim
    env.close()
    model = BalatroActorCritic(
        state_dim=sd,
        cand_dim=cd,
        vocab_size=vs,
        d_model=64,
        item_emb_dim=16,
        num_heads=2,
        num_attn_layers=1,
        use_joker_cross_attn=True,
        hand_dim=hd,
        use_joker_self_attn=True,
        use_hand_attn=True,
        decouple_value=True,
        use_dual_critic=True,
        use_aux_heads=True,
    )
    aud = audit_policy_behavior(
        model,
        torch.device("cpu"),
        stake=4,
        deck="red",
        num_seeds=8,
        seed_offset=850_000,
        num_threads=2,
        use_bf16=False,
    )
    assert aud["seed_offset"] == 850_000
    assert aud["num_seeds"] == 8
    for key in (
        "greedy_wr",
        "sampled_wr",
        "greedy_gap",
        "late_loss_share",
        "early_loss_share",
        "hoard_death_20_rate",
        "empty_joker_loss_rate",
        "mean_loss_eternals",
        "shop_reroll_per_run",
        "structural_alerts",
    ):
        assert key in aud


def test_v44_closed_loop_scheduler() -> None:
    base_kw = dict(
        v3=True,
        stake=4,
        target_wr=0.60,
        win_reward_s3=40.0,
        need_warm_adapt=False,
        cur_scale_lvl=0.0,
        vanilla_scale=2.0,
        base_rare_eps=0.08,
        base_new_col_mult=4.0,
        base_sil_late_boost=1.8,
        base_hard_seed_frac=0.20,
        base_ema_decay=0.992,
    )
    # 1. Wave 9 entry on Stake 4 Black (53.81% val, 77.2% A5-8 losses) -> straight into polish, boosted SIL & hard-seed
    s1 = select_v44_round_schedule(
        rnd=1,
        best_val_wr=0.5381,
        has_imm=False,
        no_improve_streak=0,
        polish_streak=0,
        last_mode="",
        audit={"greedy_gap": 0.015, "late_loss_share": 0.772, "early_loss_share": 0.228},
        **base_kw,
    )
    assert s1["mode_tag"] == "polish"
    assert s1["gamma"] == "0.999" and s1["win_r"] == "40.0"
    assert s1["sil_late_boost"] == 2.4
    assert s1["hard_seed_frac"] == 0.1875
    assert s1["hard_seed_min_ante"] == 5
    assert float(s1["pe_targets"].split(",")[0]) >= 0.045
    assert s1["r_ema_start_frac"] == 0.50

    # 1b. v4.5 audit-triggered RerollBoss forgetting protection + shorter stage-1 polish (step_cap_mult=0.72)
    s1b = select_v44_round_schedule(
        rnd=2,
        best_val_wr=0.5576,
        has_imm=False,
        no_improve_streak=0,
        polish_streak=1,
        last_mode="polish",
        audit={
            "greedy_gap": 0.005,
            "late_loss_share": 0.707,
            "early_loss_share": 0.293,
            "boss_reroll_scary_opps": 12,
            "boss_reroll_scary_take_rate": 0.28,
            "dc_opps": 100,
            "dc_take_rate": 0.14,
        },
        **base_kw,
    )
    assert s1b["mode_tag"] == "polish"
    assert s1b["macro_forgetting"] is True
    assert s1b["r_rare_eps"] == 0.035 and s1b["r_rare_decay"] == 0.30
    assert s1b["step_cap_mult"] == 0.72
    assert float(s1b["pe_targets"].split(",")[0]) >= 0.045
    assert s1b["hard_seed_frac"] == 0.1875

    # 2. Wave 8 regression guard: strong 48.44% checkpoint with mature cols must NEVER regress into explore!
    s2 = select_v44_round_schedule(
        rnd=1,
        best_val_wr=0.4844,
        has_imm=False,
        no_improve_streak=0,
        polish_streak=0,
        last_mode="",
        audit={"greedy_gap": 0.020, "late_loss_share": 0.73, "early_loss_share": 0.27},
        **base_kw,
    )
    assert s2["mode_tag"] == "adapt"
    assert s2["r_rare_decay"] == 0.50
    assert s2["r_ema_decay"] == 0.992

    # 3. Large unharvested greedy dividend at 48% -> cool immediately into polish!
    s3 = select_v44_round_schedule(
        rnd=2,
        best_val_wr=0.4844,
        has_imm=False,
        no_improve_streak=0,
        polish_streak=0,
        last_mode="adapt",
        audit={"greedy_gap": 0.042, "late_loss_share": 0.74, "early_loss_share": 0.26},
        **base_kw,
    )
    assert s3["mode_tag"] == "polish"

    # 4. Stalled polish with tiny greedy_gap -> bounce to 1 calm adapt round (v4.6: continues cumulatively from train_cur!)
    s4 = select_v44_round_schedule(
        rnd=4,
        best_val_wr=0.5600,
        has_imm=False,
        no_improve_streak=2,
        polish_streak=2,
        last_mode="polish",
        audit={"greedy_gap": 0.008, "late_loss_share": 0.78, "early_loss_share": 0.22},
        **base_kw,
    )
    assert s4["mode_tag"] == "adapt"
    assert s4["prefer_train_cur"] is True

    # 4b. v4.6 CRITICAL regression guard: polish AFTER adapt MUST resume from train_cur (NEVER discard adapt to best_val!)
    s4b = select_v44_round_schedule(
        rnd=5,
        best_val_wr=0.5600,
        has_imm=False,
        no_improve_streak=3,
        polish_streak=0,
        last_mode="adapt",
        audit={"greedy_gap": 0.025, "late_loss_share": 0.75, "early_loss_share": 0.25},
        **base_kw,
    )
    assert s4b["mode_tag"] == "polish"
    assert s4b["prefer_train_cur"] is True

    # 5. Low zero-shot Stake 6 Purple (32%) -> explore with decaying rare_macro_eps & 25% hard seeds
    s5 = select_v44_round_schedule(
        rnd=1,
        best_val_wr=0.3200,
        has_imm=False,
        no_improve_streak=0,
        polish_streak=0,
        last_mode="",
        audit={"greedy_gap": 0.01, "late_loss_share": 0.55, "early_loss_share": 0.45},
        **{**base_kw, "stake": 6, "vanilla_scale": 3.0},
    )
    assert s5["mode_tag"] == "explore"
    assert s5["hard_seed_min_ante"] == 4
    assert s5["sil_late_boost"] == 1.3


def test_aligned_round_budget() -> None:
    # G4 (10.8k sps) with 180m cap -> capped at 34M steps, wall-clock tightened to ~60m!
    steps_g4, mins_g4 = compute_aligned_round_budget(10800.0, 180.0, max_round_steps=34_000_000)
    assert steps_g4 == 34_000_000
    assert 55.0 <= mins_g4 <= 65.0

    # A100 (3.05k sps) with 180m cap -> 33M steps, full 180m
    steps_a100, mins_a100 = compute_aligned_round_budget(3050.0, 180.0, max_round_steps=34_000_000)
    assert steps_a100 == 33_000_000
    assert mins_a100 == 180.0

    # G4 short 20m tail -> 13M steps (not tiny 4M!)
    steps_tail, mins_tail = compute_aligned_round_budget(10800.0, 20.0, max_round_steps=34_000_000)
    assert steps_tail == 13_000_000
    assert mins_tail == 20.0


def test_weight_soup_blending(tmp_path: Path) -> None:
    cfg = {"state_dim": 4, "cand_dim": 4}
    pa = tmp_path / "a.pt"
    pb = tmp_path / "b.pt"
    pd = tmp_path / "soup.pt"
    torch.save({"model": {"w": torch.full((2, 2), 2.0)}, "model_cfg": cfg, "meta": {}}, pa)
    torch.save({"model": {"w": torch.full((2, 2), 6.0)}, "model_cfg": cfg, "meta": {}}, pb)
    assert build_weight_soup(pa, pb, pd, alpha=0.75)
    out = torch.load(pd, map_location="cpu", weights_only=False)
    assert torch.allclose(out["model"]["w"], torch.full((2, 2), 3.0))


def test_keeper_gpu_whitelist_g4_only() -> None:
    g4 = filter_candidates("G4")
    assert len(g4) == 1
    assert g4[0][0] == "G4" and g4[0][2] == "balatro-g4-v4"
    assert len(filter_candidates("")) >= 5
