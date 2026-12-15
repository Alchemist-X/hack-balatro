"""Unit & integration tests for v6.1:
  1. Zero-diff v6.0 (cand_dim=84) -> v6.1 (cand_dim=92, max_cands=64) checkpoint expansion & wake-up gradients.
  2. Forced Counterfactual G=8 Branching in BalatroMacroMCTracker (control baseline + Critic isolation).
  3. Training-Time Counterfactual Macro-EI (`BalatroMacroEI`) end-to-end with Rust `bvec_clone_from`.
"""
from __future__ import annotations

import numpy as np
import torch

from training.balatro_net import BalatroActorCritic, expand_checkpoint_to_v3
from training.macro_ei import BalatroMacroEI
from training.macro_mc import BalatroMacroMCTracker
from training.vec_ctypes import BalatroVecEnv


def test_v60_to_v61_zero_diff_cand_expansion_and_wakeup() -> None:
    torch.manual_seed(123)
    cfg_v60 = dict(
        state_dim=276,
        cand_dim=84,
        vocab_size=324,
        d_model=128,
        item_emb_dim=32,
        num_heads=4,
        num_attn_layers=6,
        use_joker_cross_attn=True,
        hand_dim=24,
        use_joker_self_attn=True,
        use_hand_attn=True,
        decouple_value=True,
        use_dual_critic=True,
        use_aux_heads=True,
        num_state_blocks=4,
        use_mid_joker_attn=True,
        use_critic_cand_ids=True,
    )
    m_old = BalatroActorCritic(**cfg_v60).eval()
    ckpt = {"model": m_old.state_dict(), "model_cfg": cfg_v60, "meta": {"reward_scale": 0.025}}

    m_new, cfg_new = expand_checkpoint_to_v3(
        ckpt,
        state_dim=276,
        cand_dim=92,
        hand_dim=24,
        num_state_blocks=4,
        num_attn_layers=6,
        use_mid_joker_attn=True,
        use_critic_cand_ids=True,
    )
    m_new.eval()
    assert cfg_new["cand_dim"] == 92

    # Build batch with K=64 candidates and arbitrary non-zero values in the 8 brand-new columns [84..92]!
    b, k = 4, 64
    sf = torch.randn(b, 276)
    si = torch.randint(0, 30, (b, 12), dtype=torch.int32)
    cf92 = torch.randn(b, k, 92)
    cf84 = cf92[:, :, :84].clone()
    ci = torch.randint(0, 30, (b, k), dtype=torch.int32)
    cm = torch.ones(b, k, dtype=torch.uint8)
    cm[:, 40:] = 0
    hf = torch.randn(b, 12, 24)
    hm = torch.ones(b, 12, dtype=torch.uint8)

    with torch.no_grad():
        o_old = m_old.forward_full(sf, si, cf84, ci, cm, hf, hm)
        o_new = m_new.forward_full(sf, si, cf92, ci, cm, hf, hm)

    for key in ("logits", "value", "win_logit", "aux_out"):
        diff = (o_old[key] - o_new[key]).abs().max().item()
        assert diff < 1e-5, f"v6.0->v6.1 zero-diff failed on {key}: max_diff={diff}"

    # Verify the 8 newly padded columns wake up cleanly on step 1!
    m_new.train()
    o_tr = m_new.forward_full(sf, si, cf92, ci, cm, hf, hm)
    loss = o_tr["logits"][:, :40].mean() + o_tr["value"].mean()
    loss.backward()
    assert m_new.cand_in.weight.grad[:, -8:].abs().sum().item() > 0.0
    assert m_new.v_cand_enc.weight.grad[:, -8:].abs().sum().item() > 0.0


def test_macro_mc_forced_counterfactual_branch_control_baseline() -> None:
    g = 8
    trk = BalatroMacroMCTracker(num_envs=g, gamma=0.999, group_size=g, grpo_weight=0.65)
    sf = np.zeros((g, 276), dtype=np.float32)
    sf[:, 0] = 1.0  # PreBlind
    si = np.zeros((g, 12), dtype=np.int32)
    cf = np.zeros((g, 64, 92), dtype=np.float32)
    ci = np.zeros((g, 64), dtype=np.int32)
    cm = np.zeros((g, 64), dtype=np.uint8)
    cm[:, :2] = 1
    hf = np.zeros((g, 12, 24), dtype=np.float32)
    hm = np.zeros((g, 12), dtype=np.uint8)
    act = np.array([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int32)  # 6 controls Skip, 2 forced Select!
    lp = np.full(g, -0.5, dtype=np.float32)
    val = np.zeros(g, dtype=np.float32)
    # Controls lose (rew=0.0), Forced counterfactual siblings WIN (rew=1.0)!
    rew = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    dones = np.ones(g, dtype=np.uint8)
    infos = np.zeros((g, 11), dtype=np.float32)
    infos[6:, 4] = 1.0  # won
    done_seeds = np.full(g, 1_234_567_890, dtype=np.uint64)
    is_rep = np.zeros(g, dtype=bool)
    is_hard = np.zeros(g, dtype=bool)
    is_forced = np.array([False, False, False, False, False, False, True, True], dtype=bool)

    trk.record_step_batch(
        sf, si, cf, ci, cm, hf, hm, act, lp, val, rew, dones, infos, done_seeds, is_rep, is_hard, is_forced=is_forced
    )
    assert len(trk.ready) == g
    assert trk._cf_eps_win == 2
    assert trk._cf_beat_win == 2
    items = list(trk.ready)
    # Controls must have cal_ok=True and adv_mc ~ 0.0 (unbiased by forced siblings!)
    for r in items[:6]:
        assert r.cal_ok is True
        assert abs(r.adv_mc) < 1e-5
    # Forced siblings must have cal_ok=False (zero Critic bias!) and adv_mc == +1.0!
    for r in items[6:]:
        assert r.cal_ok is False
        assert abs(r.adv_mc - 1.0) < 1e-5


def test_macro_ei_end_to_end_rust_clone_and_loss() -> None:
    env = BalatroVecEnv(num_envs=8, num_threads=2, base_seed=1_200_000_000, deck="red", stake=4, auto_reset=True)
    try:
        assert env.max_cands == 64
        assert env.cand_dim == 92
        env.reset()
        device = torch.device("cpu")
        model = BalatroActorCritic(
            state_dim=env.state_dim,
            cand_dim=env.cand_dim,
            vocab_size=env.vocab_size,
            d_model=64,
            item_emb_dim=16,
            num_heads=4,
            num_attn_layers=2,
            use_joker_cross_attn=True,
            hand_dim=env.hand_feat_dim,
            use_joker_self_attn=True,
            use_hand_attn=True,
            decouple_value=True,
            use_dual_critic=True,
            use_aux_heads=True,
        ).to(device)
        ei = BalatroMacroEI(
            env,
            deck="red",
            stake=4,
            num_threads=2,
            n_roots=2,
            n_branches=2,
            n_rollouts=3,
            horizon=12,
            z_thresh=-1e9,
            min_gain=-1e9,  # force acceptance to exercise buffer + compute_loss deterministically
        )
        try:
            rng = np.random.default_rng(7)
            amp_ctx = torch.autocast(device_type="cpu", enabled=False)
            stat = ei.collect_overrides(
                env,
                model,
                device,
                is_replay_env=np.zeros(8, dtype=bool),
                amp_ctx=amp_ctx,
                rng=rng,
            )
            assert stat["roots"] >= 1.0
            assert stat["overrides"] >= 1.0
            assert ei.buf.size >= 1
            model.train()
            loss = ei.compute_loss(model.forward_logits, device, amp_ctx=amp_ctx, rng=rng, mb_size=8, min_buf=1)
            assert loss is not None and torch.isfinite(loss)
            loss.backward()
        finally:
            ei.close()
    finally:
        env.close()
