"""v6.1 Training-Time Counterfactual Macro Expert Iteration (Macro-EI) for Balatro PPO.

Breaks multi-step local-optimum habits (e.g., excessive PreBlind skipping, passive Shop exits,
ignoring newly unlocked Buy & Use / Sell-to-Afford / OpenPack consumables) WITHOUT any test-time search:

  1. Samples high-leverage live training macro roots (strictly training seeds >= 1_000_000_000,
     never eval/audit/test seeds!) in PreBlind, Shop, or OpenPack with >= 2 legal candidates.
  2. Clones the exact deterministic Rust `Engine` state into a lightweight parallel branch-evaluation
     pool (`bvec_clone_from`), assigning Branch 0 = policy's greedy habit `a_greedy` and Branches
     1..K-1 = top counterfactual alternatives (e.g., SelectBlind vs SkipBlind, BuyAndUse, ReplaceJoker,
     BuyVoucher, RerollShop).
  3. Rolls all `M * K * R` branches forward on GPU using the current policy for `H` steps (or episode
     termination), evaluating exact gamma-discounted return + calibrated Critic tail `gamma^H * V(s_H)`.
  4. Strict statistical gate: accepts an override `a* != a_greedy` into `MacroEIBuffer` ONLY when
     `mean(a*) - mean(a_greedy) > z_thresh * SE_diff` AND `gain > min_gain`.
  5. Distills verified overrides into the Actor via a trust-region-gated, gain-weighted auxiliary
     cross-entropy loss during PPO updates (evaluation remains 100% pure single-forward-pass NN!).
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.vec_ctypes import BalatroVecEnv

MIN_TRAIN_SEED = 1_000_000_000


class MacroEIBuffer:
    """Compact fixed-capacity ring buffer of statistically verified counterfactual macro overrides."""

    def __init__(
        self,
        cap: int,
        state_dim: int,
        state_ids_dim: int,
        max_cands: int,
        cand_dim: int,
        max_hand_tokens: int,
        hand_feat_dim: int,
    ) -> None:
        self.cap = int(cap)
        self.size = 0
        self.pos = 0
        self.total_added = 0
        self.sf = np.zeros((self.cap, state_dim), dtype=np.float16)
        self.si = np.zeros((self.cap, state_ids_dim), dtype=np.int32)
        self.cf = np.zeros((self.cap, max_cands, cand_dim), dtype=np.float16)
        self.ci = np.zeros((self.cap, max_cands), dtype=np.int32)
        self.cm = np.zeros((self.cap, max_cands), dtype=np.uint8)
        self.hf = np.zeros((self.cap, max_hand_tokens, hand_feat_dim), dtype=np.float16)
        self.hm = np.zeros((self.cap, max_hand_tokens), dtype=np.uint8)
        self.act = np.zeros((self.cap,), dtype=np.int64)
        self.weight = np.zeros((self.cap,), dtype=np.float32)

    def add(
        self,
        sf: np.ndarray,
        si: np.ndarray,
        cf: np.ndarray,
        ci: np.ndarray,
        cm: np.ndarray,
        hf: np.ndarray,
        hm: np.ndarray,
        act: int,
        weight: float,
    ) -> None:
        idx = self.pos
        self.sf[idx] = sf.astype(np.float16, copy=False)
        self.si[idx] = si
        self.cf[idx] = cf.astype(np.float16, copy=False)
        self.ci[idx] = ci
        self.cm[idx] = cm
        self.hf[idx] = hf.astype(np.float16, copy=False)
        self.hm[idx] = hm
        self.act[idx] = int(act)
        self.weight[idx] = float(weight)
        self.pos = (idx + 1) % self.cap
        if self.size < self.cap:
            self.size += 1
        self.total_added += 1

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> Tuple[torch.Tensor, ...]:
        k = min(int(batch_size), self.size)
        idxs = rng.integers(0, self.size, size=k)
        return (
            torch.from_numpy(self.sf[idxs].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(self.si[idxs]).to(device, non_blocking=True),
            torch.from_numpy(self.cf[idxs].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(self.ci[idxs]).to(device, non_blocking=True),
            torch.from_numpy(self.cm[idxs]).to(device, non_blocking=True),
            torch.from_numpy(self.hf[idxs].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(self.hm[idxs]).to(device, non_blocking=True),
            torch.from_numpy(self.act[idxs]).to(device, non_blocking=True),
            torch.from_numpy(self.weight[idxs]).to(device, non_blocking=True),
        )


def _select_branch_candidates(
    ph_id: int,
    cf_row: np.ndarray,
    cm_row: np.ndarray,
    logits_row: np.ndarray,
    max_branches: int,
) -> List[int]:
    """Build `[a_greedy, alt_1, alt_2, ...]` distinct valid candidate indices for one root."""
    valid = np.flatnonzero(cm_row > 0)
    if valid.size < 2:
        return []
    # Sort valid candidates by descending policy logit
    order = valid[np.argsort(-logits_row[valid])]
    a_greedy = int(order[0])
    chosen: List[int] = [a_greedy]

    def try_add(c_idx: int) -> None:
        if len(chosen) < max_branches and c_idx not in chosen:
            chosen.append(c_idx)

    # Phase-aware high-leverage counterfactual prioritization
    if ph_id == 0:
        # PreBlind: ALWAYS contrast SelectBlind (kind 0), SkipBlind (kind 1), RerollBoss (kind 2), and prep actions!
        for k_col in (0, 1, 2):
            hits = [int(i) for i in order if cf_row[i, k_col] > 0.5]
            if hits:
                try_add(hits[0])
        if cf_row.shape[1] >= 92:
            prep_hits = [int(i) for i in order if cf_row[i, 91] > 0.5]
            if prep_hits:
                try_add(prep_hits[0])
    elif ph_id == 2:
        # Shop: prioritize newly unlocked BuyAndUse / Sell-to-Afford / BuyVoucher / ReplaceJoker / NextRound / Reroll!
        if cf_row.shape[1] >= 92:
            for col in (84, 85, 87):  # BuyAndUse, Sell-to-Afford ReplaceJoker, Sell unblocks shop item
                hits = [int(i) for i in order if cf_row[i, col] > 0.5]
                if hits:
                    try_add(hits[0])
        for k_col in (8, 16, 9, 12, 13):  # BuyVoucher, ReplaceJoker, BuyPack, RerollShop, NextRound
            hits = [int(i) for i in order if cf_row[i, k_col] > 0.5]
            if hits:
                try_add(hits[0])
    elif ph_id == 3:
        # OpenPack: prioritize newly unlocked UseConsumable inside pack + top alternative picks / SkipPack
        if cf_row.shape[1] >= 92:
            use_hits = [int(i) for i in order if cf_row[i, 90] > 0.8]
            if use_hits:
                try_add(use_hits[0])

    # Fill remaining branch slots with highest-logit runner-ups
    for i in order:
        if len(chosen) >= max_branches:
            break
        try_add(int(i))

    return chosen if len(chosen) >= 2 else []


class BalatroMacroEI:
    """Training-time counterfactual Macro Expert Iteration engine backed by `bvec_clone_from`."""

    def __init__(
        self,
        train_env: BalatroVecEnv,
        *,
        deck: str = "red",
        stake: int = 1,
        num_threads: int = 8,
        reward_kwargs: Optional[Dict[str, float]] = None,
        reward_scale: float = 1.0 / 40.0,
        gamma: float = 0.999,
        auto_hand_order: bool = True,
        n_roots: int = 8,
        n_branches: int = 4,
        n_rollouts: int = 6,
        horizon: int = 80,
        z_thresh: float = 1.5,
        min_gain: float = 0.035,
        buf_cap: int = 4096,
    ) -> None:
        self.n_roots = max(1, int(n_roots))
        self.n_branches = max(2, int(n_branches))
        self.n_rollouts = max(2, int(n_rollouts))
        self.horizon = max(8, int(horizon))
        self.z_thresh = float(z_thresh)
        self.min_gain = float(min_gain)
        self.reward_scale = float(reward_scale)
        self.gamma = float(gamma)

        self.pool_size = self.n_roots * self.n_branches * self.n_rollouts
        self.ei_env = BalatroVecEnv(
            num_envs=self.pool_size,
            num_threads=min(max(1, int(num_threads)), self.pool_size, 32),
            base_seed=1_500_000_000,
            deck=deck,
            stake=stake,
            auto_reset=False,
            lib_path=train_env.lib_path,
            ruleset_path=train_env.ruleset_path,
        )
        if reward_kwargs:
            self.ei_env.set_rewards(**reward_kwargs)
        self.ei_env.set_auto_hand_order(bool(auto_hand_order))

        self.buf = MacroEIBuffer(
            cap=buf_cap,
            state_dim=train_env.state_dim,
            state_ids_dim=train_env.state_ids_dim,
            max_cands=train_env.max_cands,
            cand_dim=train_env.cand_dim,
            max_hand_tokens=train_env.max_hand_tokens,
            hand_feat_dim=train_env.hand_feat_dim,
        )

        # Telemetry
        self.total_roots = 0
        self.total_overrides = 0
        self.preblind_overrides = 0
        self.shop_overrides = 0
        self.last_run_ms = 0.0

    @torch.no_grad()
    def collect_overrides(
        self,
        train_env: BalatroVecEnv,
        model: nn.Module,
        device: torch.device,
        *,
        is_replay_env: np.ndarray,
        amp_ctx: Any,
        rng: np.random.Generator,
        temperature: float = 1.0,
    ) -> Dict[str, float]:
        """Pick live training macro roots, evaluate K branches x R paired rollouts, and store verified overrides."""
        t0 = time.perf_counter()
        sf = train_env.state_f
        cm = train_env.cand_mask
        seeds = train_env.step_seeds

        ph_ids = sf[:, :4].argmax(axis=-1)
        cand_cnts = cm.sum(axis=-1)
        # Strict isolation: ONLY live training seeds (>= 1e9) and non-replay envs!
        elig = (~is_replay_env) & (seeds >= MIN_TRAIN_SEED) & (ph_ids != 1) & (cand_cnts >= 2)
        elig_idxs = np.flatnonzero(elig)
        if elig_idxs.size == 0:
            return {"roots": 0.0, "overrides": 0.0, "ms": 0.0}

        # Deduplicate by (seed, phase, ante_bucket) so identical G=8 siblings aren't evaluated twice!
        pb_cands: List[int] = []
        sh_cands: List[int] = []
        seen_keys = set()
        perm = rng.permutation(elig_idxs)
        for ei_np in perm:
            ei = int(ei_np)
            ph = int(ph_ids[ei])
            key = (int(seeds[ei]), ph, int(round(float(sf[ei, 4]) * 10)))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            if ph == 0:
                pb_cands.append(ei)
            elif cand_cnts[ei] >= 2:
                sh_cands.append(ei)

        # Balanced mix: up to half PreBlind (breaks Skip habits!), rest Shop/OpenPack (breaks Shop habits!)
        n_pb = min(len(pb_cands), max(1, self.n_roots // 2))
        n_sh = min(len(sh_cands), self.n_roots - n_pb)
        roots = pb_cands[:n_pb] + sh_cands[:n_sh]
        if len(roots) < self.n_roots:
            rem = self.n_roots - len(roots)
            extra = pb_cands[n_pb : n_pb + rem] + sh_cands[n_sh : n_sh + rem]
            roots.extend(extra[:rem])
        if not roots:
            return {"roots": 0.0, "overrides": 0.0, "ms": 0.0}

        # Single forward pass on selected roots to obtain policy logits & greedy choice
        was_training = model.training
        model.eval()
        r_idx = np.array(roots, dtype=np.int64)
        sf_r = torch.from_numpy(train_env.state_f[r_idx]).to(device, non_blocking=True)
        si_r = torch.from_numpy(train_env.state_ids[r_idx]).to(device, non_blocking=True)
        cf_r = torch.from_numpy(train_env.cand_f[r_idx]).to(device, non_blocking=True)
        ci_r = torch.from_numpy(train_env.cand_ids[r_idx]).to(device, non_blocking=True)
        cm_r = torch.from_numpy(train_env.cand_mask[r_idx]).to(device, non_blocking=True)
        hf_r = torch.from_numpy(train_env.hand_f[r_idx]).to(device, non_blocking=True)
        hm_r = torch.from_numpy(train_env.hand_mask[r_idx]).to(device, non_blocking=True)
        with amp_ctx:
            logits_r = model.forward_logits(sf_r, si_r, cf_r, ci_r, cm_r, hf_r, hm_r)
        logits_np = logits_r.float().cpu().numpy()

        # Build branch plan across ei_env slots
        root_specs: List[Tuple[int, int, List[int], int]] = []  # (src_ei, ph_id, branch_acts, slot_start)
        src_map = np.full((self.pool_size,), roots[0], dtype=np.int32)
        first_acts = np.zeros((self.pool_size,), dtype=np.int32)
        active_mask = np.zeros((self.pool_size,), dtype=bool)
        cursor = 0
        for j, src_ei in enumerate(roots):
            ph = int(ph_ids[src_ei])
            branches = _select_branch_candidates(
                ph,
                train_env.cand_f[src_ei],
                train_env.cand_mask[src_ei],
                logits_np[j],
                self.n_branches,
            )
            if len(branches) < 2:
                continue
            need = len(branches) * self.n_rollouts
            if cursor + need > self.pool_size:
                break
            root_specs.append((src_ei, ph, branches, cursor))
            for bi, act_idx in enumerate(branches):
                lo = cursor + bi * self.n_rollouts
                hi = lo + self.n_rollouts
                src_map[lo:hi] = src_ei
                first_acts[lo:hi] = act_idx
                active_mask[lo:hi] = True
            cursor += need

        if not root_specs:
            if was_training:
                model.train()
            return {"roots": 0.0, "overrides": 0.0, "ms": 0.0}

        # Snapshot root observations BEFORE cloning/stepping!
        root_obs = [
            (
                train_env.state_f[src_ei].copy(),
                train_env.state_ids[src_ei].copy(),
                train_env.cand_f[src_ei].copy(),
                train_env.cand_ids[src_ei].copy(),
                train_env.cand_mask[src_ei].copy(),
                train_env.hand_f[src_ei].copy(),
                train_env.hand_mask[src_ei].copy(),
            )
            for (src_ei, _, _, _) in root_specs
        ]

        # Clone all chosen root engines into ei_env (~30 microseconds!)
        self.ei_env.clone_from(train_env, src_map)

        # Roll forward H steps (step 0 = forced counterfactual branch action; steps 1..H-1 = on-policy)
        alive = active_mask.copy()
        returns = np.zeros((self.pool_size,), dtype=np.float64)
        gamma_pow = 1.0
        temp = max(0.05, float(temperature))

        self.ei_env.step(first_acts)
        r0 = self.ei_env.rewards.astype(np.float64) * self.reward_scale
        returns[alive] += r0[alive]
        alive &= self.ei_env.dones == 0
        gamma_pow *= self.gamma

        step_acts = np.zeros((self.pool_size,), dtype=np.int32)
        for _ in range(1, self.horizon):
            if not alive.any():
                break
            al_idx = np.flatnonzero(alive)
            sf_t = torch.from_numpy(self.ei_env.state_f[al_idx]).to(device, non_blocking=True)
            si_t = torch.from_numpy(self.ei_env.state_ids[al_idx]).to(device, non_blocking=True)
            cf_t = torch.from_numpy(self.ei_env.cand_f[al_idx]).to(device, non_blocking=True)
            ci_t = torch.from_numpy(self.ei_env.cand_ids[al_idx]).to(device, non_blocking=True)
            cm_t = torch.from_numpy(self.ei_env.cand_mask[al_idx]).to(device, non_blocking=True)
            hf_t = torch.from_numpy(self.ei_env.hand_f[al_idx]).to(device, non_blocking=True)
            hm_t = torch.from_numpy(self.ei_env.hand_mask[al_idx]).to(device, non_blocking=True)
            with amp_ctx:
                lg = model.forward_logits(sf_t, si_t, cf_t, ci_t, cm_t, hf_t, hm_t)
            probs = F.softmax(lg.float() / temp, dim=-1)
            acts_al = torch.multinomial(probs, 1).squeeze(-1).cpu().numpy().astype(np.int32)
            step_acts.fill(0)
            step_acts[al_idx] = acts_al
            self.ei_env.step(step_acts)
            rw = self.ei_env.rewards.astype(np.float64) * self.reward_scale
            returns[alive] += gamma_pow * rw[alive]
            alive &= self.ei_env.dones == 0
            gamma_pow *= self.gamma

        # Bootstrap surviving rollouts with calibrated decoupled Critic V(s_H)
        if alive.any():
            al_idx = np.flatnonzero(alive)
            sf_t = torch.from_numpy(self.ei_env.state_f[al_idx]).to(device, non_blocking=True)
            si_t = torch.from_numpy(self.ei_env.state_ids[al_idx]).to(device, non_blocking=True)
            cf_t = torch.from_numpy(self.ei_env.cand_f[al_idx]).to(device, non_blocking=True)
            ci_t = torch.from_numpy(self.ei_env.cand_ids[al_idx]).to(device, non_blocking=True)
            cm_t = torch.from_numpy(self.ei_env.cand_mask[al_idx]).to(device, non_blocking=True)
            hf_t = torch.from_numpy(self.ei_env.hand_f[al_idx]).to(device, non_blocking=True)
            hm_t = torch.from_numpy(self.ei_env.hand_mask[al_idx]).to(device, non_blocking=True)
            with amp_ctx:
                _, v_tail = model(sf_t, si_t, cf_t, ci_t, cm_t, hf_t, hm_t)
            returns[al_idx] += gamma_pow * v_tail.float().cpu().numpy().astype(np.float64)

        if was_training:
            model.train()

        # Statistical significance filter per root: only distill proven counterfactual wins over greedy!
        overrides_now = 0
        mean_gain_sum = 0.0
        for (src_ei, ph, branches, slot_start), obs in zip(root_specs, root_obs):
            r_mat = returns[slot_start : slot_start + len(branches) * self.n_rollouts].reshape(
                len(branches), self.n_rollouts
            )
            means = r_mat.mean(axis=1)
            ses = r_mat.std(axis=1, ddof=1) / math.sqrt(float(self.n_rollouts))
            mu0, se0 = float(means[0]), float(ses[0])
            best_k = 1 + int(np.argmax(means[1:]))
            gain = float(means[best_k]) - mu0
            se_diff = math.sqrt(float(ses[best_k]) ** 2 + se0 ** 2 + 1e-10)
            if gain > self.min_gain and gain > self.z_thresh * se_diff:
                w = float(np.clip(gain / 0.10, 0.5, 2.0))
                self.buf.add(*obs, act=int(branches[best_k]), weight=w)
                overrides_now += 1
                mean_gain_sum += gain
                if ph == 0:
                    self.preblind_overrides += 1
                elif ph == 2:
                    self.shop_overrides += 1

        self.total_roots += len(root_specs)
        self.total_overrides += overrides_now
        self.last_run_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "roots": float(len(root_specs)),
            "overrides": float(overrides_now),
            "buf_size": float(self.buf.size),
            "mean_gain": mean_gain_sum / max(1, overrides_now),
            "ms": self.last_run_ms,
        }

    def compute_loss(
        self,
        fn_logits: Callable[..., torch.Tensor],
        device: torch.device,
        *,
        amp_ctx: Any,
        rng: np.random.Generator,
        mb_size: int = 128,
        min_buf: int = 32,
        prob_cap: float = 0.72,
    ) -> Optional[torch.Tensor]:
        """Compute trust-region-gated counterfactual override distillation loss on a minibatch."""
        if self.buf.size < min_buf:
            return None
        sf, si, cf, ci, cm, hf, hm, act, w = self.buf.sample(mb_size, rng, device)
        with amp_ctx:
            logits = fn_logits(sf, si, cf, ci, cm, hf, hm)
        lp = F.log_softmax(logits.float(), dim=-1)
        lpa = lp.gather(-1, act.unsqueeze(-1)).squeeze(-1)
        pa = lpa.detach().exp()
        # Only pull up verified overrides that policy hasn't already mastered (`p < prob_cap`)!
        gate = (pa < float(prob_cap)).to(lpa.dtype)
        loss = (gate * w * (-lpa).clamp(max=4.0)).sum() / float(max(1, act.numel()))
        return loss

    def close(self) -> None:
        if getattr(self, "ei_env", None) is not None:
            self.ei_env.close()
            self.ei_env = None  # type: ignore[assignment]
