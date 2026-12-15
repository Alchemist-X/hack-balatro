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
from training.balatro_net import BalatroActorCritic, expand_checkpoint_to_v3  # noqa: E402
from training.balatro_ppo import build_curriculum_arrays, build_hard_seed_mask  # noqa: E402
from training.continuous_ctrl import (  # noqa: E402
    ContinuousCtrlState,
    blend_state_dicts,
    compute_online_knobs,
    evaluate_confirmation_gate,
    step_kl_adaptive_lr,
)
from training.eval_policy import audit_policy_behavior  # noqa: E402
from training.macro_mc import BalatroMacroMCTracker  # noqa: E402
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


def test_v50_kl_adaptive_lr() -> None:
    st = ContinuousCtrlState(lr=3.2e-5, lr_min=1.2e-5, lr_max=6.0e-5, kl_target=0.0085)
    # Warmup scales smoothly without mutating base lr
    lr1 = step_kl_adaptive_lr(st, 0.0085, upd=1, warmup_updates=4)
    assert lr1 < st.lr
    assert st.lr == 3.2e-5
    lr4 = step_kl_adaptive_lr(st, 0.0085, upd=4, warmup_updates=4)
    assert abs(lr4 - 3.2e-5) < 1e-12

    # Spike KL (> 2.0x target) decays LR sharply by 0.88 and clamps at lr_min
    st.kl_ema = 0.025
    lr_drop = step_kl_adaptive_lr(st, 0.025, upd=5, warmup_updates=4)
    assert abs(lr_drop - 3.2e-5 * 0.88) < 1e-12
    for u in range(6, 50):
        step_kl_adaptive_lr(st, 0.030, upd=u, warmup_updates=4)
    assert st.lr == st.lr_min

    # Very low KL (< 0.65x target) raises LR smoothly up to lr_max
    st.kl_ema = 0.002
    for u in range(50, 200):
        step_kl_adaptive_lr(st, 0.002, upd=u, warmup_updates=4)
    assert st.lr == st.lr_max


def test_v50_online_knobs() -> None:
    # High strength (>=52%) + large greedy gap + macro forgetting -> PreBlind floor >=0.052 & rare_eps=0.020
    st = ContinuousCtrlState(best_val_wr=0.56, best_combined_wr=0.54)
    kn = compute_online_knobs(
        st,
        {
            "late_loss_share": 0.78,
            "early_loss_share": 0.22,
            "greedy_gap": 0.04,
            "boss_reroll_scary_opps": 12,
            "boss_reroll_scary_take_rate": 0.25,
        },
    )
    assert kn["pe_targets"][0] >= 0.052  # type: ignore[index]
    assert kn["macro_forgetting"] is True
    assert kn["rare_macro_eps"] == 0.020
    assert kn["sil_late_boost"] == 2.4
    assert kn["hard_min_ante"] == 5

    # Healthy DC=17% + bossReroll=100% -> NOT macro_forgetting, rare_eps turns off cleanly!
    kn_ok = compute_online_knobs(
        st,
        {
            "late_loss_share": 0.75,
            "early_loss_share": 0.25,
            "dc_opps": 700,
            "dc_take_rate": 0.17,
            "boss_reroll_scary_opps": 160,
            "boss_reroll_scary_take_rate": 1.0,
        },
    )
    assert kn_ok["macro_forgetting"] is False
    assert kn_ok["rare_macro_eps"] == 0.0

    # Anti-plateau pulse lifts entropy targets +22% and enables rare_eps
    st.pulse_remaining = 1
    kn_p = compute_online_knobs(st, {"late_loss_share": 0.72, "early_loss_share": 0.28})
    assert kn_p["in_pulse"] is True
    assert kn_p["pe_targets"][1] > kn["pe_targets"][1]  # type: ignore[index]
    assert kn_p["rare_macro_eps"] == 0.020

    # Low strength (<44%) with high early loss -> hard_min_ante=4, higher exploration
    st_lo = ContinuousCtrlState(best_val_wr=0.35, best_combined_wr=0.34)
    kn_lo = compute_online_knobs(st_lo, {"late_loss_share": 0.55, "early_loss_share": 0.45})
    assert kn_lo["hard_min_ante"] == 4
    assert kn_lo["sil_late_boost"] == 1.3
    assert kn_lo["pe_targets"][0] == 0.080  # type: ignore[index]


def test_v50_confirmation_gate_soup_plateau_collapse() -> None:
    st = ContinuousCtrlState(
        lr=1.5e-5,
        best_val_wr=0.56,
        best_val_ante=6.9,
        best_audit_wr=0.54,
        best_combined_wr=(0.56 * 1024 + 0.54 * 512) / 1536,
    )

    # 1. Overfit Soup (higher val=0.575, dropped audit=0.51) -> rejected with ZERO side effects on state!
    g_rej = evaluate_confirmation_gate(
        st, val_wr=0.575, val_ante=7.1, audit_wr=0.51, val_seeds=1024, audit_seeds=512, is_soup=True
    )
    assert g_rej["soup_rejected"] is True
    assert g_rej["improved_val"] is False
    assert st.confirm_count == 0
    assert st.no_improve_windows == 0
    assert st.best_val_wr == 0.56

    # 2. Genuine dual-split improvement -> updates best_val & best_combined
    g_imp = evaluate_confirmation_gate(
        st, val_wr=0.575, val_ante=7.0, audit_wr=0.555, val_seeds=1024, audit_seeds=512, is_soup=True
    )
    assert g_imp["soup_rejected"] is False
    assert g_imp["improved_val"] is True
    assert g_imp["improved_comb"] is True
    assert st.best_val_wr == 0.575
    assert st.confirm_count == 1

    # 3. 3 non-improving normal-noise windows -> NEVER collapses, triggers 1-window micro-pulse on 3rd!
    for idx in range(3):
        g = evaluate_confirmation_gate(
            st, val_wr=0.555, val_ante=6.8, audit_wr=0.545, val_seeds=1024, audit_seeds=512
        )
        assert g["collapsed"] is False
        assert g["pulse_triggered"] is (idx == 2)
    assert st.pulse_remaining == 1
    assert st.lr >= 1.8e-5

    # 4. Single-split drop (val drops -7%, audit stays strong 0.55) -> NOT a collapse!
    g_one = evaluate_confirmation_gate(
        st, val_wr=0.500, val_ante=6.5, audit_wr=0.550, val_seeds=1024, audit_seeds=512
    )
    assert g_one["collapsed"] is False

    # 5. Dual-split catastrophic collapse (BOTH val -8% AND audit -7%) -> fires circuit breaker & cuts LR!
    lr_before = st.lr
    g_col = evaluate_confirmation_gate(
        st, val_wr=0.490, val_ante=6.2, audit_wr=0.480, val_seeds=1024, audit_seeds=512
    )
    assert g_col["collapsed"] is True
    assert st.lr < lr_before

    # 6. Clean Stake promotion (>=60% val AND confirmed audit >=53.5%)
    g_clr = evaluate_confirmation_gate(
        st, val_wr=0.605, val_ante=7.2, audit_wr=0.585, val_seeds=1024, audit_seeds=512, target_wr=0.60
    )
    assert g_clr["cleared"] is True


def test_v50_blend_state_dicts() -> None:
    a = {"w": torch.full((2, 2), 2.0), "idx": torch.tensor([1, 2])}
    b = {"w": torch.full((2, 2), 6.0), "idx": torch.tensor([9, 9])}
    bl = blend_state_dicts(a, b, alpha=0.75)
    assert torch.allclose(bl["w"], torch.full((2, 2), 3.0))
    assert torch.equal(bl["idx"], a["idx"])


def test_v51_macro_mc_exact_gamma_and_counterfactual_groups() -> None:
    # 8 envs, G=4 -> group 0 = uniform fresh (envs 0..3), group 1 = hard-seed (envs 4..7)
    n, sd, sid_d, mc, cd, mht, hfd = 8, 8, 2, 4, 4, 2, 4
    tr = BalatroMacroMCTracker(n, gamma=0.99, group_size=4, grpo_weight=0.65, max_group_wait=3)
    is_rep = np.zeros(n, dtype=bool)
    is_hard = np.array([False, False, False, False, True, True, True, True], dtype=bool)

    def make_obs(phase_id: int, n_valid: int) -> tuple:
        sf = np.zeros((n, sd), dtype=np.float32)
        sf[:, phase_id] = 1.0
        si = np.zeros((n, sid_d), dtype=np.int32)
        cf = np.zeros((n, mc, cd), dtype=np.float32)
        ci = np.zeros((n, mc), dtype=np.int32)
        cm = np.zeros((n, mc), dtype=np.uint8)
        cm[:, :n_valid] = 1
        hf = np.zeros((n, mht, hfd), dtype=np.float32)
        hm = np.zeros((n, mht), dtype=np.uint8)
        return sf, si, cf, ci, cm, hf, hm

    act = np.zeros(n, dtype=np.int32)
    lp = np.full(n, -0.5, dtype=np.float32)
    val = np.full(n, 0.5, dtype=np.float32)
    zeros_d = np.zeros(n, dtype=np.uint8)
    zeros_i = np.zeros((n, 10), dtype=np.float32)
    seeds = np.array([1001, 1001, 1001, 1001, 2002, 2002, 2002, 2002], dtype=np.uint64)

    # Step 0: Shop (phase=2) with 3 choices -> RECORDED as macro step!
    sf, si, cf, ci, cm, hf, hm = make_obs(2, 3)
    tr.record_step_batch(sf, si, cf, ci, cm, hf, hm, act, lp, val, np.full(n, 0.1, dtype=np.float32), zeros_d, zeros_i, seeds, is_rep, is_hard)
    # Step 1: Blind (phase=1) with 4 choices -> NOT recorded as macro, but reward counts in exact G_t!
    sf, si, cf, ci, cm, hf, hm = make_obs(1, 4)
    tr.record_step_batch(sf, si, cf, ci, cm, hf, hm, act, lp, val, np.full(n, 0.2, dtype=np.float32), zeros_d, zeros_i, seeds, is_rep, is_hard)
    # Step 2: Shop (phase=2) with only 1 choice -> NOT branching, NOT recorded!
    sf, si, cf, ci, cm, hf, hm = make_obs(2, 1)
    tr.record_step_batch(sf, si, cf, ci, cm, hf, hm, act, lp, val, np.full(n, 0.0, dtype=np.float32), zeros_d, zeros_i, seeds, is_rep, is_hard)

    # Step 3: Pack (phase=3) with 2 choices, terminal: envs 0,1,4 win (+1.0), envs 2,3,5,6,7 lose (0.0)
    sf, si, cf, ci, cm, hf, hm = make_obs(3, 2)
    rew3 = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    dones = np.ones(n, dtype=np.uint8)
    infos = np.zeros((n, 10), dtype=np.float32)
    infos[[0, 1, 4], 4] = 1.0  # won flag
    tr.record_step_batch(sf, si, cf, ci, cm, hf, hm, act, lp, val, rew3, dones, infos, seeds, is_rep, is_hard)

    # Both G=4 groups completed -> immediately flushed (2 macro steps per env * 8 envs = 16 ready items!)
    assert len(tr.ready) == 16
    assert tr._grpo_groups_win == 2
    assert tr._grpo_mixed_win == 2
    assert tr._hard_groups_win == 1

    # Check exact gamma=0.99 discounted G_t at step 0 for winning env 0: 0.1 + 0.99*0.2 + 0.99^2*0.0 + 0.99^3*1.0
    exp_g0_win = 0.1 + 0.99 * 0.2 + (0.99 ** 3) * 1.0
    exp_g0_loss = 0.1 + 0.99 * 0.2
    items = list(tr.ready)
    cal_items = [x for x in items if x.cal_ok]
    hard_items = [x for x in items if not x.cal_ok]
    assert len(cal_items) == 8 and len(hard_items) == 8
    assert abs(cal_items[0].g_true - exp_g0_win) < 1e-5
    assert abs(cal_items[4].g_true - exp_g0_loss) < 1e-5
    # Winners strictly outrank losers in counterfactual adv_mc in BOTH uniform & hard groups!
    assert cal_items[0].adv_mc > 0.0 and cal_items[4].adv_mc < 0.0
    # Hard group: pure adv_grpo = R_i - mean(R_group), zero Critic bias (cal_ok=False)
    r_bar_hard = (exp_g0_win + 3.0 * exp_g0_loss) / 4.0
    assert abs(hard_items[0].adv_mc - (exp_g0_win - r_bar_hard)) < 1e-5
    assert abs(hard_items[2].adv_mc - (exp_g0_loss - r_bar_hard)) < 1e-5


def test_v51_macro_mc_step_update_restores_lr_and_excludes_hard_from_critic() -> None:
    env = BalatroVecEnv(num_envs=4, num_threads=1, base_seed=1_000_000_100, deck="Red", stake=4, auto_reset=True)
    try:
        env.set_seed_group_size(1_000_000_100, 4)
        env.reset()
        model = BalatroActorCritic(
            state_dim=env.state_dim,
            cand_dim=env.cand_dim,
            hand_dim=env.hand_feat_dim,
            d_model=64,
            num_attn_layers=1,
            num_heads=2,
            use_joker_self_attn=True,
            use_hand_attn=True,
            decouple_value=True,
            use_dual_critic=True,
            use_aux_heads=True,
        )
        a_params = [p for n, p in model.named_parameters() if not n.startswith(("v_", "value_", "win_"))]
        c_params = [p for n, p in model.named_parameters() if n.startswith(("v_", "value_", "win_"))]
        a_opt = torch.optim.AdamW(a_params, lr=1e-4)
        c_opt = torch.optim.AdamW(c_params, lr=1.5e-4)
        tr = BalatroMacroMCTracker(4, gamma=0.999, group_size=4, grpo_weight=0.65, max_group_wait=2)
        is_rep = np.zeros(4, dtype=bool)
        is_hard = np.zeros(4, dtype=bool)
        for _ in range(80):
            sf, si, cf, ci, cm = env.state_f.copy(), env.state_ids.copy(), env.cand_f.copy(), env.cand_ids.copy(), env.cand_mask.copy()
            hf, hm = env.hand_f.copy(), env.hand_mask.copy()
            act = np.array([int(np.flatnonzero(cm[i])[0]) for i in range(4)], dtype=np.int32)
            env.step(act)
            tr.record_step_batch(
                sf, si, cf, ci, cm, hf, hm, act,
                np.full(4, -0.7, dtype=np.float32), np.zeros(4, dtype=np.float32),
                env.rewards * 0.025, env.dones, env.infos, env.done_seeds, is_rep, is_hard,
            )
        from contextlib import nullcontext
        st = tr.step_update(
            model, a_opt, c_opt, a_params, c_params, torch.device("cpu"),
            amp_ctx=nullcontext(), ppo_scaler=None,
            lr_scale=0.25, min_batch=4, max_batch=64, max_steps=2,
        )
        assert st is not None and st["n"] >= 4
        assert abs(a_opt.param_groups[0]["lr"] - 1e-4) < 1e-12
        assert abs(c_opt.param_groups[0]["lr"] - 1.5e-4) < 1e-12
    finally:
        env.close()


def test_v60_zero_diff_deep_plastic_expansion() -> None:
    torch.manual_seed(0)
    v3_cfg = {
        "state_dim": 276,
        "cand_dim": 84,
        "vocab_size": 324,
        "d_model": 64,
        "item_emb_dim": 16,
        "num_heads": 4,
        "num_attn_layers": 2,
        "use_joker_cross_attn": True,
        "hand_dim": 24,
        "use_joker_self_attn": True,
        "use_hand_attn": True,
        "decouple_value": True,
        "use_dual_critic": True,
        "use_aux_heads": True,
    }
    m_v3 = BalatroActorCritic(**v3_cfg).eval()
    ck = {"model": {k: v.detach().clone() for k, v in m_v3.state_dict().items()}, "model_cfg": v3_cfg, "meta": {}}
    m_v6, cfg_v6 = expand_checkpoint_to_v3(
        ck,
        state_dim=276,
        cand_dim=84,
        hand_dim=24,
        num_state_blocks=4,
        num_attn_layers=6,
        use_mid_joker_attn=True,
        use_critic_cand_ids=True,
    )
    assert cfg_v6["num_state_blocks"] == 4
    assert cfg_v6["num_attn_layers"] == 6
    assert cfg_v6["use_mid_joker_attn"] is True
    assert cfg_v6["use_critic_cand_ids"] is True
    assert m_v6.param_count() > m_v3.param_count()

    # Exact 0.000000 function-preserving parity across logits, value, win_logit, and aux_out!
    B, K, M = 4, 16, 12
    sf = torch.randn(B, 276)
    si = torch.randint(0, 50, (B, 12))
    cf = torch.randn(B, K, 84)
    ci = torch.randint(0, 50, (B, K))
    cm = torch.ones(B, K, dtype=torch.uint8)
    cm[:, -3:] = 0
    hf = torch.randn(B, M, 24)
    hm = torch.ones(B, M, dtype=torch.uint8)
    with torch.no_grad():
        o3 = m_v3.forward_full(sf, si, cf, ci, cm, hf, hm)
        o6 = m_v6.forward_full(sf, si, cf, ci, cm, hf, hm)
    for k in ("logits", "value", "win_logit", "aux_out"):
        diff = (o3[k] - o6[k]).abs().max().item()
        assert diff < 1e-5, f"v6.0 expansion broke 0-diff parity on {k}: max_diff={diff}"

    # Verify non-zero gradients wake up newly added v6.0 actor & critic layers on step 1!
    m_v6.train()
    out = m_v6.forward_full(sf, si, cf, ci, cm, hf, hm)
    loss = out["logits"][:, :5].sum() + out["value"].sum() + out["win_logit"].sum()
    loss.backward()
    assert m_v6.attn_layers[2].proj.weight.grad.abs().max().item() > 0.0
    assert m_v6.state_blocks[2].fc2.weight.grad.abs().max().item() > 0.0
    assert m_v6.joker_cross_attn_2.out_proj.weight.grad.abs().max().item() > 0.0
    assert m_v6.v_state_blocks[2].fc2.weight.grad.abs().max().item() > 0.0
    assert m_v6.v_cand_id_mlp[-1].weight.grad.abs().max().item() > 0.0
