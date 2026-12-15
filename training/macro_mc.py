"""v5.1 Full-Episode Same-Seed Group-Relative Macro Credit Assignment (Macro-MC GRPO) for Balatro PPO.

Inspired by STS2 v6.5-v6.9 MacroMCTracker, tailored specifically for Balatro's deterministic
seed groups (G=8), discounted returns (gamma=0.999), decoupled Actor/Critic optimizers, and
Ante 5-8 Hard-Seed Bank:

  1. Tracks ONLY non-replay episodes across rollout boundaries (step 0 -> real Win/Loss,
     never truncations), recording ONLY non-combat branching macro decisions:
     `phase != Blind` (PreBlind / Shop / Pack) AND `valid_cands > 1` (~45-65 steps per run).
  2. Computes EXACT unbootstrapped discounted remaining returns
     `G_t = sum_{k=t}^{L-1} gamma^{k-t} * r_k` (zero bootstrap washout across 260-340 step runs!).
  3. Waits for same-seed G=8 siblings (`_pending_groups[(is_hard, grp_id, seed)]`) to finish
     (with a freshness timeout `max_group_wait` updates) before computing pure seed-luck-free
     counterfactual group advantage `adv_grpo = R_i - mean(R_group)`:
       - All-win god-seeds / all-loss dead-seeds automatically cancel toward 0!
       - Mixed-outcome groups (e.g. 3 wins / 5 losses on the exact same Ante 1-8 shops & bosses)
         strongly amplify the exact divergent Shop/Pack/PreBlind choices!
  4. Hard-Seed Bank isolation (zero Critic bias):
       - Hard-seed groups participate ONLY in pure counterfactual policy advantage (`adv_grpo`,
         requiring `m >= 2` completed siblings) with `cal_ok = False` (`val_weight = 0.0`),
         keeping Critic `V(s)` and `win_logit` 100% calibrated on uniform Stake distribution!
       - Uniform fresh groups anchor BOTH policy (`(1-w)*(G_t - V_old) + w*adv_grpo`) AND
         unbootstrapped Critic `V(s) -> G_t` + `win_logit -> won` using exact stratified
         importance weights `w_cal`.
  5. Strict 1-use on-policy gentle eager update (`lr_scale=0.25`, tight `clip <= 0.14`,
     `dual_clip=2.0`, `0.25x` gentle entropy) so macro policies sharpen rapidly without
     triggering torch.compile recompiles or collapsing rare macro actions.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(slots=True)
class _PendingMacro:
    sf: np.ndarray      # float16 (state_dim,)
    si: np.ndarray      # int32   (state_ids_dim,)
    cf: np.ndarray      # float16 (max_cands, cand_dim)
    ci: np.ndarray      # int32   (max_cands,)
    cm: np.ndarray      # uint8   (max_cands,)
    hf: np.ndarray      # float16 (max_hand_tokens, hand_feat_dim)
    hm: np.ndarray      # uint8   (max_hand_tokens,)
    act: int
    old_logp: float
    old_val: float
    ep_step: int        # index into episode's reward trajectory for exact gamma-discounted G_t
    is_forced: bool = False  # True if this step was a Forced Counterfactual Branch root


@dataclass(slots=True)
class _FinishedEp:
    r_tot: float
    won: float
    is_hard: bool
    has_forced: bool
    recs: List[Tuple[_PendingMacro, float]]  # (rec, exact discounted g_true)


@dataclass(slots=True)
class _ReadyMacro:
    sf: np.ndarray
    si: np.ndarray
    cf: np.ndarray
    ci: np.ndarray
    cm: np.ndarray
    hf: np.ndarray
    hm: np.ndarray
    act: int
    old_logp: float
    old_val: float
    g_true: float
    adv_mc: float
    won: float
    cal_ok: bool        # True for uniform fresh seeds; False for Hard-Seed Bank (val_weight=0)
    is_forced: bool = False  # True on forced counterfactual branch root step


class BalatroMacroMCTracker:
    """Full-episode same-seed group-relative Macro-MC GRPO tracker & updater for BalatroActorCritic."""

    def __init__(
        self,
        num_envs: int,
        *,
        gamma: float = 0.999,
        group_size: int = 8,
        grpo_weight: float = 0.65,
        max_per_ep: int = 96,
        max_ep_rews: int = 640,
        max_ready: int = 16384,
        max_group_wait: int = 4,
    ) -> None:
        self.num_envs = int(num_envs)
        self.gamma = float(gamma)
        self.group_size = max(1, int(group_size))
        self.grpo_weight = float(np.clip(grpo_weight, 0.0, 1.0))
        self.max_per_ep = int(max_per_ep)
        self.max_ep_rews = int(max_ep_rews)
        self.max_group_wait = max(2, int(max_group_wait))

        self.ep_macros: List[List[_PendingMacro]] = [[] for _ in range(self.num_envs)]
        self.ep_rews: List[List[float]] = [[] for _ in range(self.num_envs)]
        self.ready: deque[_ReadyMacro] = deque(maxlen=int(max_ready))

        self._upd_idx = 0
        self._pending_groups: Dict[Tuple[int, int, int], List[_FinishedEp]] = {}
        self._group_first_upd: Dict[Tuple[int, int, int], int] = {}

        # Window telemetry (drained per step_update)
        self._ep_done_win = 0
        self._ep_wins_win = 0
        self._grpo_groups_win = 0
        self._grpo_mixed_win = 0
        self._grpo_spread_sum = 0.0
        self._hard_groups_win = 0
        self._cf_eps_win = 0
        self._cf_beat_win = 0

    def reset_all(self) -> None:
        for b in self.ep_macros:
            b.clear()
        for r in self.ep_rews:
            r.clear()
        self.ready.clear()
        self._pending_groups.clear()
        self._group_first_upd.clear()

    def record_step_batch(
        self,
        sf: np.ndarray,
        si: np.ndarray,
        cf: np.ndarray,
        ci: np.ndarray,
        cm: np.ndarray,
        hf: np.ndarray,
        hm: np.ndarray,
        act: np.ndarray,
        logp: np.ndarray,
        val: np.ndarray,
        sc_rew: np.ndarray,
        dones: np.ndarray,
        infos: np.ndarray,
        done_seeds: np.ndarray,
        is_replay: np.ndarray,
        is_hard: np.ndarray,
        is_forced: Optional[np.ndarray] = None,
    ) -> None:
        """Record one vectorized env step across all `num_envs` slots (call immediately after `env.step`)."""
        non_rep = ~is_replay
        # Non-combat branching macro decisions: phase != Blind (ph_id != 1) and >= 2 legal candidates
        ph_ids = sf[:, :4].argmax(axis=-1)
        cand_cnts = cm.sum(axis=-1)
        forced_arr = is_forced if is_forced is not None else np.zeros(self.num_envs, dtype=bool)
        macro_idxs = np.flatnonzero(non_rep & (((ph_ids != 1) & (cand_cnts > 1)) | forced_arr))
        for i in macro_idxs:
            ii = int(i)
            slot_m = self.ep_macros[ii]
            ep_step = len(self.ep_rews[ii])
            if len(slot_m) < self.max_per_ep and ep_step < self.max_ep_rews:
                slot_m.append(
                    _PendingMacro(
                        sf=sf[ii].astype(np.float16, copy=True),
                        si=si[ii].copy(),
                        cf=cf[ii].astype(np.float16, copy=True),
                        ci=ci[ii].copy(),
                        cm=cm[ii].copy(),
                        hf=hf[ii].astype(np.float16, copy=True),
                        hm=hm[ii].copy(),
                        act=int(act[ii]),
                        old_logp=float(logp[ii]),
                        old_val=float(val[ii]),
                        ep_step=ep_step,
                        is_forced=bool(forced_arr[ii]),
                    )
                )

        # Track step rewards for exact gamma-discounted remaining returns on every non-replay slot
        nr_idxs = np.flatnonzero(non_rep)
        for i in nr_idxs:
            ii = int(i)
            rlist = self.ep_rews[ii]
            if len(rlist) < self.max_ep_rews:
                rlist.append(float(sc_rew[ii]))

        if not dones.any():
            return
        done_idxs = np.flatnonzero(dones)
        g_sz = self.group_size
        gamma = self.gamma
        for i in done_idxs:
            ii = int(i)
            slot_m = self.ep_macros[ii]
            rlist = self.ep_rews[ii]
            is_trunc = float(infos[ii, 7]) > 0.5
            if non_rep[ii] and (not is_trunc) and slot_m and rlist:
                # Exact backward discounted return G_t = sum_{k=t}^{L-1} gamma^{k-t} r_k
                n_r = len(rlist)
                g_arr = np.empty(n_r, dtype=np.float32)
                run_g = 0.0
                for k in range(n_r - 1, -1, -1):
                    run_g = rlist[k] + gamma * run_g
                    g_arr[k] = run_g
                r_tot = float(g_arr[0])
                won_f = 1.0 if float(infos[ii, 4]) > 0.5 else 0.0
                hard_f = bool(is_hard[ii])
                recs_with_g = [(rec, float(g_arr[rec.ep_step])) for rec in slot_m if rec.ep_step < n_r]
                if recs_with_g:
                    sid = int(done_seeds[ii])
                    has_forced_ep = any(rec.is_forced for rec, _ in recs_with_g)
                    if g_sz > 1:
                        gkey = (1 if hard_f else 0, ii // g_sz, sid)
                        grp = self._pending_groups.setdefault(gkey, [])
                        if len(grp) == 0:
                            self._group_first_upd[gkey] = self._upd_idx
                        grp.append(
                            _FinishedEp(
                                r_tot=r_tot,
                                won=won_f,
                                is_hard=hard_f,
                                has_forced=has_forced_ep,
                                recs=recs_with_g,
                            )
                        )
                        if len(grp) >= g_sz:
                            self._flush_group(gkey)
                    elif (not hard_f) and (not has_forced_ep):
                        for rec, g_true in recs_with_g:
                            adv_mc = g_true - rec.old_val
                            self._push_ready(rec, g_true, adv_mc, won_f, cal_ok=True)
                        self._ep_done_win += 1
                        self._ep_wins_win += int(won_f > 0.5)
            slot_m.clear()
            rlist.clear()

    def _push_ready(self, rec: _PendingMacro, g_true: float, adv_mc: float, won: float, cal_ok: bool) -> None:
        self.ready.append(
            _ReadyMacro(
                sf=rec.sf,
                si=rec.si,
                cf=rec.cf,
                ci=rec.ci,
                cm=rec.cm,
                hf=rec.hf,
                hm=rec.hm,
                act=rec.act,
                old_logp=rec.old_logp,
                old_val=rec.old_val,
                g_true=g_true,
                adv_mc=adv_mc,
                won=won,
                cal_ok=cal_ok,
                is_forced=rec.is_forced,
            )
        )

    def _flush_group(self, gkey: Tuple[int, int, int]) -> None:
        """Compute seed-luck-free within-group counterfactual advantage and push to ready queue."""
        eps = self._pending_groups.pop(gkey, None)
        self._group_first_upd.pop(gkey, None)
        if not eps:
            return
        m = len(eps)
        has_group = m >= 2
        is_hard_grp = eps[0].is_hard
        # Hard-seed episodes ONLY enter with a valid >=2-sibling counterfactual group (zero uncalibrated critic leak!)
        if is_hard_grp and not has_group:
            return

        if has_group:
            ctrl_eps = [ep for ep in eps if not ep.has_forced]
            r_vals = [ep.r_tot for ep in (ctrl_eps if ctrl_eps else eps)]
            r_bar = float(np.mean(r_vals))
            r_std = float(np.std([ep.r_tot for ep in eps]))
            self._grpo_groups_win += 1
            self._grpo_spread_sum += r_std
            if is_hard_grp:
                self._hard_groups_win += 1
            if any(ep.won > 0.5 for ep in eps) and any(ep.won <= 0.5 for ep in eps):
                self._grpo_mixed_win += 1
        else:
            ctrl_eps = [ep for ep in eps if not ep.has_forced]
            r_bar = eps[0].r_tot

        gw_norm = 1.0 if is_hard_grp else (self.grpo_weight if has_group else 0.0)
        cw_norm = 1.0 - gw_norm
        for ep in eps:
            adv_grpo = ep.r_tot - r_bar
            if ep.has_forced:
                # Forced counterfactual branch episode: ONLY train with matched same-seed unforced baseline!
                # Never enters Critic calibration (`cal_ok=False`), and requires >=1 unforced control sibling!
                if not ctrl_eps:
                    continue
                self._cf_eps_win += 1
                if adv_grpo > 0.02:
                    self._cf_beat_win += 1
                for rec, g_true in ep.recs:
                    self._push_ready(rec, g_true, adv_grpo, ep.won, cal_ok=False)
                self._ep_done_win += 1
                self._ep_wins_win += int(ep.won > 0.5)
            else:
                cal_ok = not is_hard_grp
                for rec, g_true in ep.recs:
                    adv_mc = adv_grpo if is_hard_grp else (cw_norm * (g_true - rec.old_val) + gw_norm * adv_grpo)
                    self._push_ready(rec, g_true, adv_mc, ep.won, cal_ok=cal_ok)
                self._ep_done_win += 1
                self._ep_wins_win += int(ep.won > 0.5)

    def _flush_aged_groups(self) -> None:
        if not self._group_first_upd:
            return
        cutoff = self._upd_idx - self.max_group_wait
        stale = [k for k, u0 in self._group_first_upd.items() if u0 <= cutoff]
        for k in stale:
            self._flush_group(k)

    def step_update(
        self,
        model: nn.Module,
        actor_opt: torch.optim.Optimizer,
        critic_opt: torch.optim.Optimizer,
        actor_params: List[nn.Parameter],
        critic_params: List[nn.Parameter],
        device: torch.device,
        *,
        amp_ctx: Any,
        ppo_scaler: Optional[torch.amp.GradScaler],
        clip: float = 0.14,
        dual_clip: float = 2.0,
        vf_coef: float = 0.15,
        huber_delta: float = 0.5,
        win_bce_coef: float = 0.30,
        ent_coef: float = 0.0005,
        max_grad_norm: float = 0.5,
        critic_max_grad_norm: float = 1.0,
        lr_scale: float = 0.25,
        min_batch: int = 512,
        max_batch: int = 2048,
        max_steps: int = 2,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[Dict[str, float]]:
        """Execute 1-2 gentle eager on-policy full-horizon Macro-MC GRPO + Value + WinProb updates."""
        self._upd_idx += 1
        if self.group_size > 1:
            self._flush_aged_groups()
        if lr_scale <= 0.0 or len(self.ready) < min_batch:
            return None

        items = list(self.ready)
        self.ready.clear()  # strictly fresh 1-use on-policy!
        ep_cnt = self._ep_done_win
        win_cnt = self._ep_wins_win
        grp_cnt = self._grpo_groups_win
        mix_cnt = self._grpo_mixed_win
        hard_grp_cnt = self._hard_groups_win
        cf_eps_cnt = self._cf_eps_win
        cf_beat_cnt = self._cf_beat_win
        spread_mean = (self._grpo_spread_sum / float(grp_cnt)) if grp_cnt > 0 else 0.0
        self._ep_done_win = 0
        self._ep_wins_win = 0
        self._grpo_groups_win = 0
        self._grpo_mixed_win = 0
        self._grpo_spread_sum = 0.0
        self._hard_groups_win = 0
        self._cf_eps_win = 0
        self._cf_beat_win = 0

        if rng is None:
            rng = np.random.default_rng()

        # Standardize advantages across ALL newly completed fresh episodes BEFORE subsampling!
        all_adv = np.array([r.adv_mc for r in items], dtype=np.float32)
        adv_mean = float(all_adv.mean())
        adv_std = max(float(all_adv.std()), 1e-6)

        # v5.2: Zero-bias subsampling! Only preserve rare wins (up to 25%) when p_win_pop < 0.25
        # (e.g. Purple early zero-shot). At >=25% WR, pure uniform sampling eliminates the +10%
        # win-oversampling advantage bias (v5.1 mmc_pg=-0.14 / mmc_kl=0.015)!
        cap = min(len(items), int(max_batch) * max(1, int(max_steps)))
        win_idxs = [idx for idx, r in enumerate(items) if r.won > 0.5]
        loss_idxs = [idx for idx, r in enumerate(items) if r.won <= 0.5]
        p_win_pop = len(win_idxs) / max(1.0, float(len(items)))
        stratified = p_win_pop < 0.25 and len(win_idxs) > 0 and len(loss_idxs) > 0
        if stratified:
            win_cap = max(1, int(round(cap * 0.25)))
            if len(win_idxs) > win_cap:
                win_sel = [win_idxs[int(i)] for i in rng.permutation(len(win_idxs))[:win_cap]]
            else:
                win_sel = list(win_idxs)
            rem_cap = max(0, cap - len(win_sel))
            if len(loss_idxs) > rem_cap:
                loss_sel = [loss_idxs[int(i)] for i in rng.permutation(len(loss_idxs))[:rem_cap]]
            else:
                loss_sel = list(loss_idxs)
            comb = win_sel + loss_sel
            rng.shuffle(comb)
            n_all = float(len(items))
            n_sel = float(len(comb))
            w_pg_win = (len(win_idxs) / n_all) / max(1e-6, len(win_sel) / n_sel) if win_sel else 1.0
            w_pg_loss = (len(loss_idxs) / n_all) / max(1e-6, len(loss_sel) / n_sel) if loss_sel else 1.0
        else:
            if len(items) > cap:
                comb = [int(i) for i in rng.permutation(len(items))[:cap]]
            else:
                comb = list(range(len(items)))
                rng.shuffle(comb)
            w_pg_win = 1.0
            w_pg_loss = 1.0

        # Exact importance weights on cal_ok (uniform fresh non-hard) transitions keep V(s) & win_logit 100% unbiased!
        cal_pop_w = sum(1 for r in items if r.cal_ok and r.won > 0.5)
        cal_pop_l = sum(1 for r in items if r.cal_ok and r.won <= 0.5)
        cal_pop_n = float(max(1, cal_pop_w + cal_pop_l))
        cal_sel_w = sum(1 for idx in comb if items[idx].cal_ok and items[idx].won > 0.5)
        cal_sel_l = sum(1 for idx in comb if items[idx].cal_ok and items[idx].won <= 0.5)
        cal_sel_n = float(max(1, cal_sel_w + cal_sel_l))
        w_win_val = (cal_pop_w / cal_pop_n) / max(1e-6, cal_sel_w / cal_sel_n) if cal_sel_w > 0 else 1.0
        w_loss_val = (cal_pop_l / cal_pop_n) / max(1e-6, cal_sel_l / cal_sel_n) if cal_sel_l > 0 else 1.0

        sel = [items[i] for i in comb]
        chunks = [
            sel[k : k + int(max_batch)]
            for k in range(0, len(sel), int(max_batch))
            if len(sel[k : k + int(max_batch)]) >= min_batch
        ]
        if not chunks:
            return None

        mc_clip = min(float(clip), 0.10)
        orig_a_lrs = [pg["lr"] for pg in actor_opt.param_groups]
        orig_c_lrs = [pg["lr"] for pg in critic_opt.param_groups]
        decouple_v = bool(getattr(model, "decouple_value", False))

        pg_sum = vl_sum = wb_sum = kl_sum = g_sum = v_sum = wf_sum = 0.0
        n_tot = 0
        n_done = 0
        model.train()
        try:
            for pg, base_lr in zip(actor_opt.param_groups, orig_a_lrs):
                pg["lr"] = base_lr * float(lr_scale)
            for pg, base_lr in zip(critic_opt.param_groups, orig_c_lrs):
                pg["lr"] = base_lr * float(lr_scale)

            for batch in chunks:
                sf_t = torch.from_numpy(np.stack([r.sf for r in batch], axis=0)).float().to(device, non_blocking=True)
                si_t = torch.from_numpy(np.stack([r.si for r in batch], axis=0)).to(device, non_blocking=True)
                cf_t = torch.from_numpy(np.stack([r.cf for r in batch], axis=0)).float().to(device, non_blocking=True)
                ci_t = torch.from_numpy(np.stack([r.ci for r in batch], axis=0)).to(device, non_blocking=True)
                cm_t = torch.from_numpy(np.stack([r.cm for r in batch], axis=0)).to(device, non_blocking=True)
                hf_t = torch.from_numpy(np.stack([r.hf for r in batch], axis=0)).float().to(device, non_blocking=True)
                hm_t = torch.from_numpy(np.stack([r.hm for r in batch], axis=0)).to(device, non_blocking=True)

                act = torch.tensor([r.act for r in batch], dtype=torch.long, device=device)
                old_logp = torch.tensor([r.old_logp for r in batch], dtype=torch.float32, device=device)
                g_true = torch.tensor([r.g_true for r in batch], dtype=torch.float32, device=device)
                adv_raw = torch.tensor([r.adv_mc for r in batch], dtype=torch.float32, device=device)
                won = torch.tensor([r.won for r in batch], dtype=torch.float32, device=device)
                cal_m = torch.tensor([1.0 if r.cal_ok else 0.0 for r in batch], dtype=torch.float32, device=device)
                onpol_m = torch.tensor([0.0 if r.is_forced else 1.0 for r in batch], dtype=torch.float32, device=device)

                # v5.2: Exact zero-mean batch standardization (+ importance weight when stratified at <25% WR)
                # guarantees E[adv] == 0.0 so Macro-MC NEVER injects net positive logit drift!
                w_pg = torch.where(won > 0.5, torch.full_like(won, w_pg_win), torch.full_like(won, w_pg_loss))
                w_pg_sum = w_pg.sum().clamp_min(1.0)
                b_mean = (w_pg * adv_raw).sum() / w_pg_sum
                b_std = (((w_pg * ((adv_raw - b_mean) ** 2)).sum() / w_pg_sum).sqrt()).clamp_min(1e-5)
                adv = ((adv_raw - b_mean) / b_std).clamp(-3.5, 3.5)

                actor_opt.zero_grad(set_to_none=True)
                critic_opt.zero_grad(set_to_none=True)
                with amp_ctx:
                    out = model.forward_full(sf_t, si_t, cf_t, ci_t, cm_t, hf_t, hm_t)
                logits = out["logits"].float()
                v_f = out["value"].float()
                win_logit = out.get("win_logit")

                log_p = F.log_softmax(logits, dim=-1)
                new_lp = log_p.gather(-1, act.unsqueeze(-1)).squeeze(-1)

                logr = (new_lp - old_logp).clamp(-20.0, 20.0)
                ratio = logr.exp()
                with torch.no_grad():
                    kl_vec = ((ratio - 1.0) - logr).clamp(min=0.0, max=5.0)
                    kl_den = onpol_m.sum().clamp_min(1.0)
                    kl_pre = float(((kl_vec * onpol_m).sum() / kl_den).item())
                s1 = ratio * adv
                s2 = ratio.clamp(1.0 - mc_clip, 1.0 + mc_clip) * adv
                surr = torch.minimum(s1, s2)
                if dual_clip > 1.0:
                    surr = torch.where(adv < 0.0, torch.maximum(surr, float(dual_clip) * adv), surr)
                # Stale-batch KL guard on pure on-policy macro transitions (allow <= 0.06 for multi-update G=8 groups)
                do_actor = kl_pre <= 0.06
                pg_loss = -((w_pg * surr).sum() / w_pg_sum) if do_actor else torch.zeros((), dtype=torch.float32, device=device)
                # Zero entropy bonus inside Macro-MC so high-branching Shop menus NEVER get entropy-inflated!
                actor_loss = pg_loss

                # Unbiased Critic anchoring strictly on cal_ok (uniform fresh non-hard) transitions!
                w_cal = torch.where(won > 0.5, torch.full_like(won, w_win_val), torch.full_like(won, w_loss_val)) * cal_m
                w_den = w_cal.sum()
                has_cal = float(w_den.item()) > 1e-6
                if has_cal:
                    vl_vec = F.smooth_l1_loss(v_f, g_true, beta=float(huber_delta), reduction="none")
                    vl = (w_cal * vl_vec).sum() / w_den
                    critic_loss = vl
                    wb_val = 0.0
                    if win_logit is not None and win_bce_coef > 0.0:
                        wb_vec = F.binary_cross_entropy_with_logits(win_logit.float(), won, reduction="none")
                        wb = (w_cal * wb_vec).sum() / w_den
                        critic_loss = critic_loss + float(win_bce_coef) * wb
                        wb_val = float(wb.detach().item())
                else:
                    vl = torch.zeros((), dtype=torch.float32, device=device)
                    critic_loss = vl
                    wb_val = 0.0

                if (not do_actor) and (not has_cal):
                    continue
                total_loss = (actor_loss if do_actor else 0.0) + (critic_loss if decouple_v else float(vf_coef) * critic_loss)
                if not torch.isfinite(total_loss):
                    actor_opt.zero_grad(set_to_none=True)
                    critic_opt.zero_grad(set_to_none=True)
                    continue

                if ppo_scaler is not None:
                    ppo_scaler.scale(total_loss).backward()
                    if do_actor:
                        ppo_scaler.unscale_(actor_opt)
                        nn.utils.clip_grad_norm_(actor_params, float(max_grad_norm))
                        ppo_scaler.step(actor_opt)
                    if has_cal:
                        ppo_scaler.unscale_(critic_opt)
                        nn.utils.clip_grad_norm_(critic_params, float(critic_max_grad_norm))
                        ppo_scaler.step(critic_opt)
                    ppo_scaler.update()
                else:
                    total_loss.backward()
                    if do_actor:
                        nn.utils.clip_grad_norm_(actor_params, float(max_grad_norm))
                        actor_opt.step()
                    if has_cal:
                        nn.utils.clip_grad_norm_(critic_params, float(critic_max_grad_norm))
                        critic_opt.step()

                kl = kl_pre
                n_tot += len(batch)
                n_done += 1
                pg_sum += float(pg_loss.detach().item())
                vl_sum += float(vl.detach().item())
                wb_sum += wb_val
                kl_sum += kl
                g_sum += float(g_true.mean().item())
                v_sum += float(v_f.detach().mean().item())
                wf_sum += float(won.mean().item())
        finally:
            for pg, base_lr in zip(actor_opt.param_groups, orig_a_lrs):
                pg["lr"] = base_lr
            for pg, base_lr in zip(critic_opt.param_groups, orig_c_lrs):
                pg["lr"] = base_lr

        if n_done == 0:
            return None
        inv = 1.0 / float(n_done)
        return {
            "n": float(n_tot),
            "eps": float(ep_cnt),
            "wins": float(win_cnt),
            "groups": float(grp_cnt),
            "hard_groups": float(hard_grp_cnt),
            "cf_eps": float(cf_eps_cnt),
            "cf_beat": float(cf_beat_cnt),
            "mixed": float(mix_cnt),
            "spread": float(spread_mean),
            "pg": pg_sum * inv,
            "vl": vl_sum * inv,
            "wb": wb_sum * inv,
            "kl": kl_sum * inv,
            "g_mean": g_sum * inv,
            "v_mean": v_sum * inv,
            "win_frac": wf_sum * inv,
        }
