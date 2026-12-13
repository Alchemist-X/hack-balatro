#!/usr/bin/env python3
"""Evaluate a trained BalatroActorCritic checkpoint on held-out seeds (greedy & sampled)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.balatro_net import BalatroActorCritic
from training.vec_ctypes import BalatroVecEnv

BOSS_NAMES = [
    "None",
    "The Goad", "The Head", "The Club", "The Window", "The Plant", "The Psychic",
    "The Needle", "The Water", "The Wall", "The Flint", "The Eye", "The Mouth",
    "The Hook", "The Ox", "The Tooth", "The Manacle", "The Arm", "The Serpent",
    "The Pillar", "The Wheel", "The House", "The Mark", "The Fish", "Violet Vessel",
    "Cerulean Bell", "Amber Acorn", "Verdant Leaf", "Crimson Heart",
]


def wilson_ci(wins: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


@torch.inference_mode()
def evaluate_policy(
    model: BalatroActorCritic,
    device: torch.device,
    num_seeds: int = 256,
    seed_offset: int = 800_000,
    batch_size: int = 256,
    num_threads: int = 8,
    deck: str = "red",
    stake: int = 1,
    greedy: bool = True,
    temperature: float = 1.0,
    use_bf16: bool = False,
    auto_hand_order: bool = True,
    lib_path: Path | None = None,
    ruleset_path: Path | None = None,
    collect_audit: bool = False,
) -> Dict:
    was_training = model.training
    model.eval()
    bsz = min(batch_size, num_seeds)
    env = BalatroVecEnv(
        num_envs=bsz,
        num_threads=num_threads,
        base_seed=seed_offset,
        deck=deck,
        stake=stake,
        auto_reset=False,
        lib_path=lib_path,
        ruleset_path=ruleset_path,
    )
    env.set_auto_hand_order(auto_hand_order)
    wins = 0
    truncs = 0
    ante_sum = 0.0
    round_sum = 0.0
    steps_sum = 0
    ante_loss_hist = [0] * 9  # 1..8
    boss_losses: Counter[str] = Counter()
    winning_seeds: list[int] = []
    # Optional lightweight behavioral audit accumulators (zero cost when collect_audit=False)
    aud_shop_steps = 0
    aud_reroll_shop = 0
    aud_sell_joker = 0
    aud_replace_joker = 0
    aud_skip_blind = 0
    aud_buy_voucher = 0
    aud_buy_dc_opps = 0
    aud_buy_dc_taken = 0
    aud_br_opps = 0
    aud_br_taken = 0
    aud_br_scary_opps = 0
    aud_br_scary_taken = 0
    aud_buy_joker = 0
    aud_buy_et_joker = 0
    aud_et_offer_steps = 0
    aud_loss_cnt = 0
    aud_hoard20 = 0
    aud_hoard35 = 0
    aud_loss_money_sum = 0.0
    aud_loss_jfill_sum = 0.0
    aud_loss_empty_aff = 0
    aud_loss_et_sum = 0.0
    aud_loss_et_share_sum = 0.0
    aud_win_money_sum = 0.0
    aud_win_jfill_sum = 0.0
    aud_win_et_sum = 0.0

    t0 = time.perf_counter()
    completed = 0
    if use_bf16 and device.type == "cuda":
        has_native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16
        amp_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype)
    elif use_bf16 and device.type == "mps":
        amp_ctx = torch.autocast(device_type="mps", dtype=torch.bfloat16)
    else:
        amp_ctx = torch.autocast(device_type="cpu", enabled=False)

    try:
        while completed < num_seeds:
            cur_n = min(bsz, num_seeds - completed)
            seeds = np.array(
                [seed_offset + completed + min(i, cur_n - 1) for i in range(bsz)],
                dtype=np.uint64,
            )
            env.reset(seeds)
            finished = np.zeros(bsz, dtype=bool)
            finished[cur_n:] = True
            active = cur_n

            use_fast_logits = hasattr(model, "forward_logits")
            acts_buf = np.zeros(bsz, dtype=np.int32)
            while active > 0:
                if active < (bsz * 3) // 4:
                    act_idx = np.nonzero(~finished)[0]
                    sf = torch.from_numpy(env.state_f[act_idx]).to(device, non_blocking=True)
                    si = torch.from_numpy(env.state_ids[act_idx]).to(device, non_blocking=True)
                    cf = torch.from_numpy(env.cand_f[act_idx]).to(device, non_blocking=True)
                    ci = torch.from_numpy(env.cand_ids[act_idx]).to(device, non_blocking=True)
                    cm = torch.from_numpy(env.cand_mask[act_idx]).to(device, non_blocking=True)
                    hf = torch.from_numpy(env.hand_f[act_idx]).to(device, non_blocking=True)
                    hm = torch.from_numpy(env.hand_mask[act_idx]).to(device, non_blocking=True)
                    with amp_ctx:
                        logits = (
                            model.forward_logits(sf, si, cf, ci, cm, hf, hm)
                            if use_fast_logits
                            else model(sf, si, cf, ci, cm, hf, hm)[0]
                        )
                    if greedy:
                        sub_acts = logits.argmax(dim=-1).cpu().numpy().astype(np.int32)
                    else:
                        probs = torch.softmax(logits / max(1e-3, temperature), dim=-1)
                        sub_acts = torch.multinomial(probs, 1).squeeze(-1).cpu().numpy().astype(np.int32)
                    acts_buf.fill(0)
                    acts_buf[act_idx] = sub_acts
                    acts = acts_buf
                else:
                    sf = torch.from_numpy(env.state_f).to(device, non_blocking=True)
                    si = torch.from_numpy(env.state_ids).to(device, non_blocking=True)
                    cf = torch.from_numpy(env.cand_f).to(device, non_blocking=True)
                    ci = torch.from_numpy(env.cand_ids).to(device, non_blocking=True)
                    cm = torch.from_numpy(env.cand_mask).to(device, non_blocking=True)
                    hf = torch.from_numpy(env.hand_f).to(device, non_blocking=True)
                    hm = torch.from_numpy(env.hand_mask).to(device, non_blocking=True)
                    with amp_ctx:
                        logits = (
                            model.forward_logits(sf, si, cf, ci, cm, hf, hm)
                            if use_fast_logits
                            else model(sf, si, cf, ci, cm, hf, hm)[0]
                        )
                    if greedy:
                        acts = logits.argmax(dim=-1).cpu().numpy().astype(np.int32)
                    else:
                        probs = torch.softmax(logits / max(1e-3, temperature), dim=-1)
                        acts = torch.multinomial(probs, 1).squeeze(-1).cpu().numpy().astype(np.int32)
                if collect_audit:
                    # Inspect pre-step active state & chosen candidate features (exact features.rs indices)
                    a_idx = np.nonzero(~finished)[0]
                    sf_pre = env.state_f[a_idx]
                    cf_pre = env.cand_f[a_idx]
                    cm_pre = env.cand_mask[a_idx] > 0
                    chosen_a = acts[a_idx]
                    row_i = np.arange(len(a_idx))
                    ch_cf = cf_pre[row_i, chosen_a]
                    ch_kind = ch_cf[:, :17].argmax(axis=-1)
                    aud_shop_steps += int((sf_pre[:, 2] > 0.5).sum())
                    aud_reroll_shop += int((ch_kind == 12).sum())
                    aud_sell_joker += int((ch_kind == 14).sum())
                    aud_replace_joker += int((ch_kind == 16).sum())
                    aud_skip_blind += int((ch_kind == 1).sum())
                    aud_buy_voucher += int((ch_kind == 8).sum())
                    is_buy_j = (ch_kind == 7) & (ch_cf[:, 22] > 0.8)
                    aud_buy_joker += int(is_buy_j.sum())
                    if cf_pre.shape[-1] > 42:
                        aud_buy_et_joker += int((is_buy_j & (ch_cf[:, 42] > 0.5)).sum())
                        et_offered = (cm_pre & (cf_pre[:, :, 7] > 0.5) & (cf_pre[:, :, 22] > 0.8) & (cf_pre[:, :, 42] > 0.5)).any(axis=-1)
                        aud_et_offer_steps += int(et_offered.sum())
                    if cf_pre.shape[-1] > 72:
                        dc_avail = (cm_pre & (cf_pre[:, :, 8] > 0.5) & (cf_pre[:, :, 72] > 0.5)).any(axis=-1)
                        aud_buy_dc_opps += int(dc_avail.sum())
                        aud_buy_dc_taken += int((dc_avail & (ch_kind == 8) & (ch_cf[:, 72] > 0.5)).sum())
                    br_avail = (cm_pre & (cf_pre[:, :, 2] > 0.5)).any(axis=-1)
                    aud_br_opps += int(br_avail.sum())
                    aud_br_taken += int((br_avail & (ch_kind == 2)).sum())
                    if sf_pre.shape[-1] > 262:
                        br_scary = br_avail & (sf_pre[:, 262] > 0.5)
                        aud_br_scary_opps += int(br_scary.sum())
                        aud_br_scary_taken += int((br_scary & (ch_kind == 2)).sum())
                    # Snapshot terminal-step joker/eternal/scaler counts before env.step mutates state_f
                    term_j_len = np.rint(env.state_f[:, 26] * 8.0)
                    term_j_lim = np.maximum(1.0, np.rint(env.state_f[:, 27] * 8.0))
                    term_n_et = np.rint(env.state_f[:, 226] * 8.0) if env.state_f.shape[-1] > 226 else np.zeros(bsz, dtype=np.float32)
                    term_cash_sc = (env.state_f[:, 267] > 0.5) if env.state_f.shape[-1] > 267 else np.zeros(bsz, dtype=bool)
                env.step(acts)

                just_done = (env.dones != 0) & (~finished)
                steps_sum += int((~finished).sum())
                if just_done.any():
                    idxs = np.nonzero(just_done)[0]
                    for e in idxs:
                        finished[e] = True
                        active -= 1
                        inf = env.infos[e]
                        ante = int(round(float(inf[0])))
                        rnd = float(inf[1])
                        money_end = float(inf[2])
                        won = float(inf[4]) > 0.5
                        trunc = float(inf[7]) > 0.5
                        bidx = int(round(float(inf[6])))
                        bname = BOSS_NAMES[bidx] if 0 <= bidx < len(BOSS_NAMES) else f"Boss#{bidx}"
                        ante_sum += float(inf[0])
                        round_sum += rnd
                        if trunc:
                            truncs += 1
                        if won:
                            wins += 1
                            if len(winning_seeds) < 32:
                                winning_seeds.append(int(seeds[e]))
                            if collect_audit:
                                aud_win_money_sum += money_end
                                aud_win_jfill_sum += float(term_j_len[e]) / float(term_j_lim[e])
                                aud_win_et_sum += float(term_n_et[e])
                        else:
                            if 1 <= ante <= 8:
                                ante_loss_hist[ante] += 1
                            boss_losses[bname] += 1
                            if collect_audit:
                                aud_loss_cnt += 1
                                aud_loss_money_sum += money_end
                                jlen_e = float(term_j_len[e])
                                jlim_e = float(term_j_lim[e])
                                net_e = float(term_n_et[e])
                                aud_loss_jfill_sum += jlen_e / jlim_e
                                aud_loss_et_sum += net_e
                                aud_loss_et_share_sum += net_e / max(1.0, jlen_e)
                                if not bool(term_cash_sc[e]):
                                    if money_end >= 20.0:
                                        aud_hoard20 += 1
                                    if money_end >= 35.0:
                                        aud_hoard35 += 1
                                if jlen_e < jlim_e and money_end >= 6.0:
                                    aud_loss_empty_aff += 1
            completed += cur_n
    finally:
        env.close()

    if was_training:
        model.train()

    dt = max(1e-6, time.perf_counter() - t0)
    ci_lo, ci_hi = wilson_ci(wins, num_seeds)
    # Survival rate: fraction reaching >= Ante a
    survival = {}
    lost_before = 0
    for a in range(1, 9):
        survival[f"A{a}"] = round((num_seeds - lost_before) / num_seeds, 4)
        lost_before += ante_loss_hist[a]
    survival["WIN"] = round(wins / num_seeds, 4)

    res = {
        "mode": "greedy" if greedy else f"sampled_t{temperature}",
        "auto_hand_order": auto_hand_order,
        "num_seeds": num_seeds,
        "seed_offset": seed_offset,
        "deck": deck,
        "stake": stake,
        "wins": wins,
        "win_rate": round(wins / num_seeds, 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "mean_ante": round(ante_sum / num_seeds, 3),
        "mean_round": round(round_sum / num_seeds, 3),
        "truncs": truncs,
        "loss_by_ante": {f"A{a}": ante_loss_hist[a] for a in range(1, 9)},
        "survival_by_ante": survival,
        "top_loss_bosses": boss_losses.most_common(8),
        "sample_winning_seeds": winning_seeds[:12],
        "macro_steps": steps_sum,
        "seconds": round(dt, 2),
        "steps_per_sec": round(steps_sum / dt, 1),
    }
    if collect_audit:
        n_loss = max(1, aud_loss_cnt)
        n_win = max(1, wins)
        late_losses = sum(ante_loss_hist[a] for a in range(5, 9))
        early_losses = sum(ante_loss_hist[a] for a in range(1, 5))
        mean_loss_et = aud_loss_et_sum / n_loss if aud_loss_cnt > 0 else 0.0
        mean_win_et = aud_win_et_sum / n_win if wins > 0 else 0.0
        res["audit"] = {
            "losses": aud_loss_cnt,
            "late_loss_share": round(late_losses / n_loss, 4) if aud_loss_cnt > 0 else 0.0,
            "early_loss_share": round(early_losses / n_loss, 4) if aud_loss_cnt > 0 else 0.0,
            "hoard_death_20_rate": round(aud_hoard20 / n_loss, 4) if aud_loss_cnt > 0 else 0.0,
            "hoard_death_35_rate": round(aud_hoard35 / n_loss, 4) if aud_loss_cnt > 0 else 0.0,
            "empty_joker_loss_rate": round(aud_loss_empty_aff / n_loss, 4) if aud_loss_cnt > 0 else 0.0,
            "mean_loss_money": round(aud_loss_money_sum / n_loss, 2) if aud_loss_cnt > 0 else 0.0,
            "mean_win_money": round(aud_win_money_sum / n_win, 2) if wins > 0 else 0.0,
            "mean_loss_joker_fill": round(aud_loss_jfill_sum / n_loss, 3) if aud_loss_cnt > 0 else 0.0,
            "mean_win_joker_fill": round(aud_win_jfill_sum / n_win, 3) if wins > 0 else 0.0,
            "mean_loss_eternals": round(mean_loss_et, 3),
            "mean_win_eternals": round(mean_win_et, 3),
            "eternal_trap_delta": round(mean_loss_et - mean_win_et, 3),
            "loss_eternal_share": round(aud_loss_et_share_sum / n_loss, 3) if aud_loss_cnt > 0 else 0.0,
            "shop_reroll_per_run": round(aud_reroll_shop / num_seeds, 2),
            "sell_joker_per_run": round(aud_sell_joker / num_seeds, 2),
            "replace_joker_per_run": round(aud_replace_joker / num_seeds, 2),
            "skip_blind_per_run": round(aud_skip_blind / num_seeds, 2),
            "buy_voucher_per_run": round(aud_buy_voucher / num_seeds, 2),
            "buy_joker_per_run": round(aud_buy_joker / num_seeds, 2),
            "buy_eternal_joker_per_run": round(aud_buy_et_joker / num_seeds, 2),
            "eternal_offer_steps": aud_et_offer_steps,
            "dc_opps": aud_buy_dc_opps,
            "dc_take_rate": round(aud_buy_dc_taken / aud_buy_dc_opps, 3) if aud_buy_dc_opps > 0 else None,
            "boss_reroll_opps": aud_br_opps,
            "boss_reroll_take_rate": round(aud_br_taken / aud_br_opps, 3) if aud_br_opps > 0 else None,
            "boss_reroll_scary_opps": aud_br_scary_opps,
            "boss_reroll_scary_take_rate": round(aud_br_scary_taken / aud_br_scary_opps, 3) if aud_br_scary_opps > 0 else None,
            "shop_steps_per_run": round(aud_shop_steps / num_seeds, 2),
        }
    return res


def audit_policy_behavior(
    model: BalatroActorCritic,
    device: torch.device,
    stake: int,
    deck: str = "red",
    num_seeds: int = 256,
    seed_offset: int = 850_000,
    num_threads: int = 8,
    use_bf16: bool = False,
    auto_hand_order: bool = True,
    lib_path: Path | None = None,
    ruleset_path: Path | None = None,
) -> Dict:
    """Fast per-round trajectory autopsy on a strictly disjoint diagnostic split (default 850k+).

    Never touches dev (800k), val (820k), or test (900k). Measures greedy-vs-sampled gap,
    Ante 5-8 bottleneck share, cash hoarding deaths, Eternal Joker fill traps, and macro action
    utilization to drive safe closed-loop scheduling and emit structural alerts.
    """
    ev_g = evaluate_policy(
        model,
        device,
        num_seeds=num_seeds,
        seed_offset=seed_offset,
        batch_size=min(256, num_seeds),
        num_threads=num_threads,
        deck=deck,
        stake=stake,
        greedy=True,
        use_bf16=use_bf16,
        auto_hand_order=auto_hand_order,
        lib_path=lib_path,
        ruleset_path=ruleset_path,
        collect_audit=True,
    )
    ev_s = evaluate_policy(
        model,
        device,
        num_seeds=num_seeds,
        seed_offset=seed_offset,
        batch_size=min(256, num_seeds),
        num_threads=num_threads,
        deck=deck,
        stake=stake,
        greedy=False,
        temperature=1.0,
        use_bf16=use_bf16,
        auto_hand_order=auto_hand_order,
        lib_path=lib_path,
        ruleset_path=ruleset_path,
        collect_audit=False,
    )
    aud = dict(ev_g.get("audit", {}))
    greedy_wr = float(ev_g["win_rate"])
    sampled_wr = float(ev_s["win_rate"])
    greedy_gap = round(greedy_wr - sampled_wr, 4)

    alerts: list[str] = []
    if aud.get("hoard_death_20_rate", 0.0) >= 0.30:
        alerts.append(f"HOARD_DEATH_HIGH({aud['hoard_death_20_rate']:.1%})")
    if aud.get("empty_joker_loss_rate", 0.0) >= 0.25:
        alerts.append(f"EMPTY_JOKER_LOSS({aud['empty_joker_loss_rate']:.1%})")
    if aud.get("late_loss_share", 0.0) >= 0.72:
        alerts.append(f"LATE_A5_A8_BOTTLENECK({aud['late_loss_share']:.1%})")
    if aud.get("early_loss_share", 0.0) >= 0.35:
        alerts.append(f"EARLY_A1_A4_COLLAPSE({aud['early_loss_share']:.1%})")
    if stake >= 4 and aud.get("eternal_trap_delta", 0.0) >= 0.45:
        alerts.append(f"ETERNAL_TRAP(loss={aud['mean_loss_eternals']:.2f},win={aud['mean_win_eternals']:.2f})")
    br_opps = int(aud.get("boss_reroll_scary_opps") or 0)
    br_rate = aud.get("boss_reroll_scary_take_rate")
    if br_opps >= 8 and br_rate is not None and br_rate < 0.15:
        alerts.append(f"BOSS_REROLL_UNDERUSED({br_rate:.1%}/{br_opps})")
    if greedy_gap >= 0.035:
        alerts.append(f"LARGE_GREEDY_GAP({greedy_gap:+.1%})")

    return {
        "num_seeds": num_seeds,
        "seed_offset": seed_offset,
        "stake": stake,
        "greedy_wr": greedy_wr,
        "sampled_wr": sampled_wr,
        "greedy_gap": greedy_gap,
        "mean_ante": float(ev_g["mean_ante"]),
        "loss_by_ante": ev_g["loss_by_ante"],
        "top_loss_bosses": ev_g["top_loss_bosses"][:5],
        "seconds": round(float(ev_g["seconds"]) + float(ev_s["seconds"]), 2),
        **aud,
        "structural_alerts": alerts,
    }


def load_checkpoint(ckpt_path: Path, device: torch.device) -> Tuple[BalatroActorCritic, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ckpt["model_cfg"]
    model = BalatroActorCritic(**mcfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--num-seeds", type=int, default=1024)
    ap.add_argument("--seed-offset", type=int, default=900_000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 8))
    ap.add_argument("--deck", type=str, default="red")
    ap.add_argument("--stake", type=int, default=1)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--auto-hand-order", type=int, default=1, choices=[0, 1])
    ap.add_argument("--also-sampled", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(args.device)

    model, ckpt = load_checkpoint(args.ckpt, dev)
    res_greedy = evaluate_policy(
        model,
        dev,
        num_seeds=args.num_seeds,
        seed_offset=args.seed_offset,
        batch_size=args.batch_size,
        num_threads=args.threads,
        deck=args.deck,
        stake=args.stake,
        greedy=True,
        use_bf16=(dev.type == "cuda"),
        auto_hand_order=bool(args.auto_hand_order),
    )
    print(
        f"[GREEDY  drag={args.auto_hand_order}] wr={res_greedy['win_rate']:.4f} ({res_greedy['wins']}/{res_greedy['num_seeds']}, "
        f"95% CI {res_greedy['ci95']}) | mean_ante={res_greedy['mean_ante']:.2f} "
        f"mean_round={res_greedy['mean_round']:.2f} | trunc={res_greedy['truncs']} | "
        f"{res_greedy['steps_per_sec']:.0f} steps/s ({res_greedy['seconds']:.1f}s)"
    )
    print("  loss_by_ante:", res_greedy["loss_by_ante"])
    print("  top_loss_bosses:", res_greedy["top_loss_bosses"])

    payload = {"ckpt": str(args.ckpt), "meta": ckpt.get("meta", {}), "greedy": res_greedy}
    if args.also_sampled:
        res_samp = evaluate_policy(
            model,
            dev,
            num_seeds=args.num_seeds,
            seed_offset=args.seed_offset,
            batch_size=args.batch_size,
            num_threads=args.threads,
            deck=args.deck,
            stake=args.stake,
            greedy=False,
            temperature=1.0,
            use_bf16=(dev.type == "cuda"),
            auto_hand_order=bool(args.auto_hand_order),
        )
        print(
            f"[SAMPLED] wr={res_samp['win_rate']:.4f} ({res_samp['wins']}/{res_samp['num_seeds']}, "
            f"95% CI {res_samp['ci95']}) | mean_ante={res_samp['mean_ante']:.2f} "
            f"mean_round={res_samp['mean_round']:.2f}"
        )
        payload["sampled"] = res_samp

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2))
        print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
