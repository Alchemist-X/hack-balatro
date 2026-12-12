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
                        else:
                            if 1 <= ante <= 8:
                                ante_loss_hist[ante] += 1
                            boss_losses[bname] += 1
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

    return {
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
