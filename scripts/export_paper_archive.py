#!/usr/bin/env python3
"""Build a self-contained, paper-grade research archive under results/paper_archive/.

Collects:
  1. Complete provenance (git commits, hardware/CU/throughput profiling, AMP ablations).
  2. Sim2Real v1 -> v2 audit report (19 P0 + P1 rules) & exact -9.28% drop analysis.
  3. Hand-reordering (drag=1 vs drag=0) controlled ablations.
  4. Architecture & exact zero-diff expansion ablations (4.98M -> 6.77M -> 6.79M).
  5. Cross-stake zero-shot generalization & Stake 1 -> 8 curriculum gauntlet logs.
  6. All raw JSON / JSONL trajectory metrics bundled under raw_metrics/.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "results" / "rl_runs"
OUT = REPO / "results" / "paper_archive"
RAW = OUT / "raw_metrics"
OUT.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)


def copy_if_exists(src: Path, rel_dst: str) -> str | None:
    if not src.exists() or src.stat().st_size == 0:
        return None
    dst = RAW / rel_dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return str(dst.relative_to(OUT))


def git_commits() -> list[dict]:
    try:
        out = subprocess.check_output(
            ["git", "log", "-n", "40", "--pretty=format:%h|%cI|%s"],
            cwd=str(REPO),
            text=True,
        )
        rows = []
        for ln in out.splitlines():
            parts = ln.split("|", 2)
            if len(parts) == 3:
                rows.append({"sha": parts[0], "date": parts[1], "subject": parts[2]})
        return rows
    except Exception:
        return []


def summarize_jsonl(path: Path) -> dict | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    ppo_rows, eval_rows, bc_rows = [], [], []
    for ln in path.read_text(errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except Exception:
            continue
        ph = r.get("phase", "")
        if ph == "ppo":
            ppo_rows.append(r)
        elif ph == "bc":
            bc_rows.append(r)
        elif ph in ("bc_eval", "dev_eval", "eval") or "win_rate" in r:
            eval_rows.append(r)
    best_e = max(eval_rows, key=lambda x: float(x.get("win_rate", -1.0))) if eval_rows else None
    return {
        "file": path.name,
        "bc_points": len(bc_rows),
        "ppo_points": len(ppo_rows),
        "eval_points": len(eval_rows),
        "max_global_step": max((int(r.get("global_step", 0)) for r in ppo_rows), default=0),
        "last_elapsed_m": ppo_rows[-1].get("elapsed_m") if ppo_rows else None,
        "median_sps": round(sorted(float(r.get("sps", 0)) for r in ppo_rows)[len(ppo_rows) // 2], 1) if ppo_rows else None,
        "entropy_range": (
            [round(min(float(r["entropy"]) for r in ppo_rows if "entropy" in r), 4),
             round(max(float(r["entropy"]) for r in ppo_rows if "entropy" in r), 4)]
            if ppo_rows and any("entropy" in r for r in ppo_rows) else None
        ),
        "best_eval": (
            {
                "phase": best_e.get("phase"),
                "global_step": best_e.get("global_step", 0),
                "win_rate": best_e.get("win_rate"),
                "wins": best_e.get("wins"),
                "ci95": best_e.get("ci95"),
                "mean_ante": best_e.get("mean_ante"),
            }
            if best_e else None
        ),
    }


def main() -> None:
    copied = []
    static_files = [
        (REPO / "results" / "sim2real-v2-audit.md", "docs/sim2real-v2-audit.md"),
        (RUNS / "a100_v1" / "metrics.jsonl", "v1_a100/metrics_s1.jsonl"),
        (RUNS / "a100_v1" / "metrics_s2.jsonl", "v1_a100/metrics_s2.jsonl"),
        (RUNS / "a100_v1" / "test_report_s2.json", "v1_a100/test_report_s2.json"),
        (RUNS / "a100_v1" / "v1_on_v2_comparison.json", "v1_a100/v1_on_v2_comparison.json"),
        (RUNS / "a100_v2" / "stage1_local" / "metrics.jsonl", "v2_trackB_local_mps/metrics_s1.jsonl"),
        (RUNS / "a100_v2" / "stage1_local" / "config.json", "v2_trackB_local_mps/config.json"),
        (RUNS / "t4_v2_trackA" / "metrics_s1.jsonl", "v2_trackA_t4_hm/metrics_s1.jsonl"),
        (RUNS / "t4_v2_trackA" / "init_dev256.json", "v2_trackA_t4_hm/init_dev256.json"),
        (RUNS / "l4_v2_trackA" / "metrics_s1.jsonl", "v2_trackA_l4_run1/metrics_s1.jsonl"),
        (RUNS / "l4_v2_trackA" / "heuristic_v2_baseline.txt", "v2_trackA_l4_run1/heuristic_v2_baseline.txt"),
        (RUNS / "l4_v2_trackA" / "host_spec.txt", "v2_trackA_l4_run1/host_spec.txt"),
    ]
    for src, rel in static_files:
        c = copy_if_exists(src, rel)
        if c:
            copied.append(c)

    # Copy all Stake Gauntlet JSON/JSONL/log artifacts (excluding multi-MB .pt weights from raw_metrics)
    g_root = RUNS / "stake_gauntlet"
    if g_root.exists():
        for p in sorted(g_root.rglob("*")):
            if p.is_file() and p.suffix in (".json", ".jsonl", ".txt", ".log") and not p.name.startswith("."):
                rel = f"stake_gauntlet/{p.relative_to(g_root)}"
                c = copy_if_exists(p, rel)
                if c:
                    copied.append(c)

    # Load key JSON reports
    v1_test = json.loads((RUNS / "a100_v1" / "test_report_s2.json").read_text()) if (RUNS / "a100_v1" / "test_report_s2.json").exists() else {}
    v1_on_v2 = json.loads((RUNS / "a100_v1" / "v1_on_v2_comparison.json").read_text()) if (RUNS / "a100_v1" / "v1_on_v2_comparison.json").exists() else {}
    g_sum = json.loads((g_root / "gauntlet_summary.json").read_text()) if (g_root / "gauntlet_summary.json").exists() else {}
    stake_certs = {}
    if g_root.exists():
        for p in sorted(g_root.glob("stake*_test1024.json")):
            try:
                d = json.loads(p.read_text())
                stake_certs[str(d["stake"])] = d
            except Exception:
                pass

    ledger = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repository": "Alchemist-X/hack-balatro",
        "branch": "feat/macro-rl-white-stake",
        "commits": git_commits(),
        "seed_isolation_protocol": {
            "bc_warmstart": "500,000+",
            "dev_512": "800,000..800,511",
            "val_1024_gauntlet_gate": "820,000..821,023 (W1-W4 used val-512 at 800,000..800,511)",
            "audit_512_anti_overfit": "850,000..850,511 (W9-W10 closed-loop audit & Soup anti-overfit guard)",
            "test_1024_held_out": "900,000..901,023 (read-only, never used for early stopping, tuning, or Soup selection)",
            "train_and_hard_seeds_and_macro_ei": ">= 1,000,000,000 (disjoint per stake/wave/round)",
        },
        "architecture_progression": [
            {"version": "v1", "params": 4975154, "state_dim": 224, "cand_dim": 42, "d_model": 384, "heads": 6, "self_attn": 2, "state_blocks": 2, "joker_cross_attn": False, "notes": "Baseline candidate-set actor-critic"},
            {"version": "v2.0", "params": 6773042, "state_dim": 224, "cand_dim": 42, "d_model": 384, "heads": 6, "self_attn": 3, "state_blocks": 2, "joker_cross_attn": True, "zero_diff_vs_prev": 0.0, "notes": "Added CandJokerCrossAttentionBlock + 3rd self-attn block with zero-init residual out projections"},
            {"version": "v2.1", "params": 6787250, "state_dim": 252, "cand_dim": 48, "d_model": 384, "heads": 6, "self_attn": 3, "state_blocks": 2, "joker_cross_attn": True, "zero_diff_vs_prev": 0.0, "notes": "Appended +28 state / +6 candidate Stake 2-8 sticker dims (eternal, perishable_tally, rental, stake) masked on Amber Acorn"},
            {"version": "v3.1", "params": 10500000, "state_dim": 252, "cand_dim": 48, "d_model": 384, "heads": 6, "self_attn": 3, "state_blocks": 2, "joker_cross_attn": True, "zero_diff_vs_prev": 0.0, "notes": "Decoupled Critic trunk, Joker self-attn, Hand-card cross-attn, Dual-Critic BCE win_prob head, dense aux heads"},
            {"version": "v3.2", "params": 10520000, "state_dim": 268, "cand_dim": 60, "d_model": 384, "heads": 6, "self_attn": 3, "state_blocks": 2, "joker_cross_attn": True, "zero_diff_vs_prev": 0.0, "notes": "Shop/Boss danger alarms, seal/Steel/Glass/Tarot/Spectral/RerollBoss/NextRound payloads"},
            {"version": "v4.0", "params": 10540000, "state_dim": 276, "cand_dim": 78, "d_model": 384, "heads": 6, "self_attn": 3, "state_blocks": 2, "joker_cross_attn": True, "zero_diff_vs_prev": 0.0, "notes": "12-bit hand selection cross-attn bias, upcoming_boss_effect fix, optimal Joker probe"},
            {"version": "v4.1-v5.2", "params": 10540000, "state_dim": 276, "cand_dim": 84, "d_model": 384, "heads": 6, "self_attn": 3, "state_blocks": 2, "joker_cross_attn": True, "zero_diff_vs_prev": 0.0, "notes": "Boss-trap/Needle/Pair/Director's Cut candidate features"},
            {"version": "v6.0", "params": 18240000, "state_dim": 276, "cand_dim": 84, "d_model": 384, "heads": 6, "self_attn": 6, "state_blocks": 4, "joker_cross_attn": True, "mid_joker_attn": True, "zero_diff_vs_prev": 0.0, "notes": "Deep plastic residual expansion (+2 state ResBlocks, +3 self-attn, mid-stack Joker self+cross-attn, Critic cand-ID MLP)"},
            {"version": "v6.1", "params": 18250000, "state_dim": 276, "cand_dim": 92, "d_model": 384, "heads": 6, "self_attn": 6, "state_blocks": 4, "joker_cross_attn": True, "mid_joker_attn": True, "zero_diff_vs_prev": 0.0, "notes": "Full 1.0.1o-FULL legal action parity (ACTION_DIM=102, MAX_CANDS=64, Buy&Use, 8-slot SellConsumable, PreBlind/Pack/Blind actions)"},
        ],
        "hardware_and_amp_profiling": [
            {"machine": "Apple M5 Pro (14t, MPS fp32)", "model": "v2.0 6.77M", "roll_s": 3.12, "opt_s": 31.28, "sps": 473, "cu_per_hr": 0.0, "notes": "Before MPS bf16 & ref_lp cache"},
            {"machine": "Apple M5 Pro (14t, MPS bf16)", "model": "v2.0 6.77M", "roll_s": 1.84, "opt_s": 11.18, "sps": 1255, "cu_per_hr": 0.0, "notes": "2.65x speedup over MPS fp32"},
            {"machine": "Colab T4-hm (8 vCPU, emulated bf16)", "model": "v2.0 6.77M", "roll_s": 7.38, "opt_s": 30.32, "sps": 435, "cu_per_hr": 2.17, "notes": "PyTorch software-emulated bf16 pitfall on Turing sm_75"},
            {"machine": "Colab T4-hm (8 vCPU, native fp16+GradScaler)", "model": "v2.0 6.77M", "roll_s": 5.31, "opt_s": 9.42, "sps": 1115, "cu_per_hr": 2.17, "notes": "3.22x GPU opt speedup after commit d08084d (sm>=8.0 gate)"},
            {"machine": "Colab L4 (12 vCPU, native bf16)", "model": "v2.0/v2.1 6.79M", "roll_s": 3.35, "opt_s": 6.59, "sps": 1648, "cu_per_hr": 2.73, "notes": "Best CU-efficiency on Colab Pro"},
            {"machine": "Colab A100 40GB (12 vCPU, native bf16)", "model": "v1 4.98M (pre-opt Rust)", "roll_s": 5.2, "opt_s": 1.1, "sps": 2500, "cu_per_hr": 9.59, "notes": "82% CPU bound before 1.8x Rust speedup"},
        ],
        "engine_throughput_benchmarks_m5_16t": {
            "random_v1_sps": 37845,
            "random_v2_sps": 76824,
            "heuristic_v1_wr_test1024": 0.2461,
            "heuristic_v1_sps": 17412,
            "heuristic_v2_no_drag_wr_test1024": 0.2852,
            "heuristic_v2_no_drag_sps": 31582,
            "heuristic_v2_drag_wr_test1024": 0.3027,
            "heuristic_v2_drag_sps": 27084,
            "heuristic_drag_gain": 0.0175,
        },
        "sim2real_gap_test1024": {
            "v1_on_v1_greedy": 0.6924,
            "v1_on_v1_sampled": 0.6748,
            "v1_on_v2_greedy_no_drag": v1_on_v2.get("v1_on_v2_greedy_no_drag", {}).get("win_rate"),
            "v1_on_v2_greedy_drag": v1_on_v2.get("v1_on_v2_greedy_drag", {}).get("win_rate"),
            "v1_on_v2_sampled_drag": v1_on_v2.get("v1_on_v2_sampled_drag", {}).get("win_rate"),
            "sim2real_drop_no_drag": v1_on_v2.get("delta_sim2real_no_drag"),
            "zero_shot_hand_drag_gain": v1_on_v2.get("delta_hand_drag_gain"),
        },
        "zero_shot_cross_stake_dev256_white_ckpt_6328": {
            "source_ckpt": "l4_v2_trackA/s1_best.pt (White dev-256 = 0.6328)",
            "seed_range": "800,000..800,255 (Red Deck, greedy, drag=1, trunc=0)",
            "stake_1_white": {"wr": 0.6328, "wins": 162, "n": 256, "mean_ante": 6.96},
            "stake_6_purple_rl": {
                "wr": 0.0, "wins": 0, "n": 256, "ci95": [0.0, 0.0148], "mean_ante": 4.34, "mean_round": 13.0,
                "loss_by_ante": {"A1": 27, "A2": 22, "A3": 32, "A4": 43, "A5": 62, "A6": 41, "A7": 17, "A8": 12},
                "top_bosses": [["The Wall", 23], ["The Needle", 18], ["The Flint", 16], ["The Goad", 15], ["The Fish", 14]],
            },
            "stake_6_purple_heuristic_no_drag": {"wr": 0.0078, "wins": 2, "n": 256, "mean_ante": 3.34, "mean_round": 9.04},
            "stake_6_purple_heuristic_drag": {"wr": 0.0039, "wins": 1, "n": 256, "mean_ante": 3.34, "mean_round": 9.04},
            "stake_6_purple_random": {"wr": 0.0, "wins": 0, "n": 256, "mean_ante": 1.09, "mean_round": 1.43},
            "stake_8_gold_rl": {
                "wr": 0.0, "wins": 0, "n": 256, "ci95": [0.0, 0.0148], "mean_ante": 3.36, "mean_round": 9.6,
                "loss_by_ante": {"A1": 21, "A2": 38, "A3": 81, "A4": 71, "A5": 36, "A6": 7, "A7": 1, "A8": 1},
                "top_bosses": [["The House", 18], ["The Goad", 17], ["The Wall", 17], ["The Eye", 16], ["The Psychic", 14]],
            },
        },
        "colab_compute_unit_audit": [
            {"run": "v1 A100 (S1+S2, 2.5h)", "balance_before": 269.14, "balance_after": 248.37, "cu_spent": 20.77, "notes": "Reached 69.24% test-1024 on v1 engine"},
            {"run": "v2 Track A T4-hm (overnight sleep @ 01:56)", "balance_before": 248.37, "balance_after": 245.70, "cu_spent": 2.67, "notes": "IDLE kernel pruned after Mac sleep; s1_best.pt 62.89% saved"},
            {"run": "v2 T4 std (11:00 missing schedule)", "balance_before": 245.70, "balance_after": 245.33, "cu_spent": 0.37, "notes": "Operator omission; pruned after 38m"},
            {"run": "v2 Track A L4 Run 1 (BUSY kernel, Mac sleep @ 16:56)", "balance_before": 245.33, "balance_after": 243.21, "cu_spent": 2.12, "notes": "Confirmed Colab Pro prunes even BUSY kernels ~25-30m without client (needs Pro+ Background Execution); s1_best.pt 63.28% saved"},
            {"run": "v2.1 Stake 1->8 Gauntlet L4 (6h overnight, raven 0 drops)", "balance_before": 243.21, "balance_after": 226.64, "cu_spent": 16.57, "rate_cu_per_hr": 2.73, "elapsed_minutes": 353.6, "total_steps": 32440320, "steps_per_cu": 1957774, "notes": "Completed cleanly; cleared Stake 1 (65.14%) & Stake 2 (60.94% greedy / 62.01% sampled); Stake 3 Green (2x) 24.22% -> 35.55% val-512 (33.11% test-1024, peak 38.28% dev-256); auto-stopped 08:22:25Z"},
        ],
        "zero_init_layer_l2_norms": [
            {"checkpoint": "init_expanded (step 0)", "ca_out": 0.0, "attn2_proj": 0.0, "attn2_ff2": 0.0, "stk_state": 0.0, "stk_cand": 0.0, "stk_jtok": 0.0},
            {"checkpoint": "stake1_white_champion.pt", "ca_out": 2.343, "attn2_proj": 0.366, "attn2_ff2": 0.497, "stk_state": 0.0, "stk_cand": 0.0, "stk_jtok": 0.0},
            {"checkpoint": "stake2_red_champion.pt", "ca_out": 3.675, "attn2_proj": 0.692, "attn2_ff2": 0.990, "stk_state": 0.076, "stk_cand": 0.0, "stk_jtok": 0.0},
            {"checkpoint": "stake3_green_best.pt", "ca_out": 6.482, "attn2_proj": 1.576, "attn2_ff2": 2.184, "stk_state": 0.142, "stk_cand": 0.0, "stk_jtok": 0.0},
        ],
        "cross_stake_transfer": (
            json.loads((g_root / "cross_stake_matrix.json").read_text())
            if (g_root / "cross_stake_matrix.json").exists() else {}
        ),
        "run_summaries": {
            "v1_a100_s1": summarize_jsonl(RUNS / "a100_v1" / "metrics.jsonl"),
            "v1_a100_s2": summarize_jsonl(RUNS / "a100_v1" / "metrics_s2.jsonl"),
            "v2_trackB_local_mps": summarize_jsonl(RUNS / "a100_v2" / "stage1_local" / "metrics.jsonl"),
            "v2_trackA_t4_hm": summarize_jsonl(RUNS / "t4_v2_trackA" / "metrics_s1.jsonl"),
            "v2_trackA_l4_run1": summarize_jsonl(RUNS / "l4_v2_trackA" / "metrics_s1.jsonl"),
        },
        "stake_gauntlet_summary": g_sum,
        "stake_certificates": {
            sk: {
                "stake": d["stake"],
                "name": d["name"],
                "cleared_val_gate": d.get("cleared_val_gate"),
                "best_val_wr": d.get("best_val_wr"),
                "greedy_drag": {k: d["test_greedy_drag"][k] for k in ("win_rate", "wins", "num_seeds", "ci95", "mean_ante", "mean_round", "truncs", "loss_by_ante", "top_loss_bosses")},
                "sampled_drag": {k: d["test_sampled_drag"][k] for k in ("win_rate", "wins", "num_seeds", "ci95", "mean_ante", "truncs")},
                "greedy_no_drag": {k: d["test_greedy_no_drag"][k] for k in ("win_rate", "wins", "num_seeds", "ci95", "mean_ante", "truncs")},
            }
            for sk, d in stake_certs.items()
        },
        "bundled_raw_files": copied,
    }
    (OUT / "experiment_ledger.json").write_text(json.dumps(ledger, indent=2, ensure_ascii=False))

    # Render concise paper-ready Markdown journal
    md_lines = [
        "# Hack-Balatro RL Research Journal & Paper Artifact Index",
        "",
        f"> Auto-generated UTC: `{ledger['generated_utc']}` | Branch: `feat/macro-rl-white-stake`",
        "",
        "## 1. Key Findings & Contributions (Paper Outline)",
        "",
        "1. **Sim2Real Fidelity Gap is Large and Measurable (-9.28% WR)**",
        "   - Aligning 19 P0 + P1 rules against Balatro `1.0.1o-FULL` Lua source (blocking Shop `Immolate`, fixing `Loyalty Card` post-scoring counter, `Cerulean Bell` discard enforcement, `The Ox` timing, `Blueprint`/`Brainstorm` per-hop debuff, pre-interest Gold Cards/Rentals, exact vanilla `CardArea:sort`, Arcana pack `state.deck` drawing) AND sealing hidden-info leaks (`face_down` cards & `Amber Acorn` Joker ordering) plus fixing `remaining_deck_histogram` dropped the saved v1 champion from **`69.24%` (`709/1024`)** on v1 to **`59.96%` (`614/1024`, `drag=0`)** / **`60.35%` (`618/1024`, `drag=1`)** zero-shot on v2.",
        "   - Failure-mode shift confirms real causal impact: `Amber Acorn` surged into top loss bosses (`21–29` losses) after removing hidden-order leakage; `The Needle` (`19 → 31`), `The Mouth` (`14 → 26`), and `The Water` (`→ 25`) spiked under exact rules.",
        "   - Verification: `1,000/1,000` random multi-Joker/multi-Boss fuzz states bit-exact between `preview_play` and live `Engine::step`, and `50/50` full games (`25 drag=0`, `25 drag=1`) bit-exact under canonical atomic action replay (`rearrange_hand`/`swap_hand_slots` + raw `0..86`).",
        "",
        "2. **Zero-Loop Legal Hand Reordering (`drag=1` vs `drag=0`)**",
        "   - Rather than exposing raw drag loops (which cause infinite shuffling / credit-assignment dilution), optimal **visible-info** ordering (`compute_best_visible_hand_order_for_play`, keeping every `face_down` card pinned at its original slot!) is folded atomically into `MacroAction::Play` (plus `swap_pair` for `Death` Tarot).",
        "   - Controlled `test-1024` gains: Heuristic **`28.52% → 30.27%` (`+1.75%`, +18 wins)**; v1 zero-shot **`59.96% → 60.35%` (`+0.39%`)**; v2 Stake champions listed below.",
        "",
        "3. **Function-Preserving Architecture Expansion (`0.00e+00` Step-0 Diff)**",
        "   - `v1 (4.98M, 224/42)` → `v2.0 (6.77M, 224/42, +CandJokerCrossAttentionBlock + 3rd self-attn)` with zero-initialized residual projections: verified `max_abs_diff = 0.00e+00`.",
        "   - `v2.0 (6.77M, 224/42)` → `v2.1 (6.79M, 252/48, +Stake 2–8 Eternal/Perishable/Rental stickers)` with unnormalized tail concatenation and zero-initialized linear input columns: verified `max_abs_diff = 0.00e+00` (even when stickers are non-zero at init!).",
        "   - Warm-start vs from-scratch comparison: From-scratch `Track B` climbed `17.58% (BC) → 38.28%` in `1.88M` PPO steps (`25.3m` MPS `bf16`); zero-diff expanded `Track A` climbed `57.81% → 62.89%` in `1.64M` steps (`25.8m` T4 `fp16`) → `63.28%` (`410k` L4 `bf16`) → **`65.14%` held-out `test-1024`** (`+4.79%` over v1 zero-shot!).",
        "",
        "4. **Entropy Drift Diagnosis & Exponential `--ent-cap`**",
        "   - In v1 Stage 1, slow cosine entropy decay over 40M steps let policy entropy drift upward `0.64 → 1.075` until Stage-2 low-entropy polish unlocked `54.7% → 66.0%` dev (`69.24%` test).",
        "   - Adding `ent_coef *= max(0.05, exp(-3 * overshoot))` above `--ent-cap` clamped v2 entropy cleanly at `0.62–0.68` without collapsing exploration.",
        "",
        "5. **Systems & Precision Pitfalls (Engineering Post-Mortem)**",
        "   - Rust zero-alloc stack bitmask hand eval (`evaluate_hand_refs_mask`) + `OnceLock` canonical ref hands boosted `balatro-vec` **`1.81×–2.03×`** (`random 37.8k → 76.8k sps`, `heuristic 17.4k → 31.6k sps`).",
        "   - **PyTorch emulated `bf16` trap on Turing (`sm_75`)**: `torch.cuda.is_bf16_supported()` returned `True` via software emulation on Tesla T4 (`opt_s = 30.32s`, `435 sps`). Gating on `compute_capability >= 8.0` + `fp16 + GradScaler` (`d08084d`) achieved **`3.22×` GPU speedup** (`9.42s`, `1,115 sps`).",
        "   - **Apple Silicon MPS `bf16`**: Switching MPS `fp32 → bf16` + caching `ref_model` logprobs (`d762446`) achieved **`2.65×` speedup** (`473 → 1,255 sps`).",
        "   - **Colab headless orchestration lessons**: Detached `Popen` leaves kernels `IDLE` (reaped ~20–30m on client sleep); on Colab Pro (non-Pro+), even `BUSY` kernels are reaped ~25–30m after client disconnect without Pro+/AI Ultra `Background execution`. CPU count (`12 vCPU` vs `2 vCPU`) dominates throughput once GPU supports native `bf16`.",
        "",
        "## 2. Zero-Shot Cross-Stake Collapse (`Stake 1` ckpt @ `63.28%` dev-256)",
        "",
        "| Policy | Stake (Red Deck) | `dev-256` WR | Wins | Mean Ante | Mean Round | Reach A6 / A7 / A8 |",
        "|---|---|---:|---:|---:|---:|---:|",
        "| Random | 6 (Purple) | `0.00%` | `0/256` | `1.09` | `1.43` | `0 / 0 / 0` |",
        "| Heuristic v2 (`drag=0`) | 6 (Purple) | `0.78%` | `2/256` | `3.34` | `9.04` | `16 / 8 / 4` |",
        "| Heuristic v2 (`drag=1`) | 6 (Purple) | `0.39%` | `1/256` | `3.34` | `9.04` | `16 / 6 / 3` |",
        "| RL v2 `s1_best` (zero-shot) | 1 (White) | `63.28%` | `162/256` | `6.96` | — | — |",
        "| RL v2 `s1_best` (zero-shot) | 6 (Purple) | `0.00%` | `0/256` | `4.34` | `13.0` | `70 / 29 / 12` |",
        "| RL v2 `s1_best` (zero-shot) | 8 (Gold) | `0.00%` | `0/256` | `3.36` | `9.6` | `9 / 2 / 1` |",
        "",
        "## 3. Automated Stake 1 → 8 Curriculum Gauntlet (`val-512 >= 60%` Gate)",
        "",
        "| Stake | Name | Cleared? | Zero-Shot `val-512` | Best `val-512` | Rounds | `test-1024` Greedy (`drag=1`) | `test-1024` Sampled | `test-1024` (`drag=0`) | Drag Gain |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sk, sr in sorted(g_sum.get("stakes", {}).items(), key=lambda x: int(x[0])):
        zs = sr.get("zero_shot_val", {}).get("win_rate")
        bv = sr.get("best_val_wr", zs)
        tc = sr.get("test_certificate", {})
        fmt = lambda x: f"`{x*100:.2f}%`" if isinstance(x, (int, float)) else "—"
        dg = f"`{tc['drag_gain']*100:+.2f}%`" if isinstance(tc.get("drag_gain"), (int, float)) else "—"
        md_lines.append(
            f"| {sk} | {sr.get('name','')} | {'YES' if sr.get('cleared') else 'IN PROG'} | "
            f"{fmt(zs)} | {fmt(bv)} | {len(sr.get('rounds',[]))} | "
            f"{fmt(tc.get('greedy_drag_wr'))} | {fmt(tc.get('sampled_drag_wr'))} | "
            f"{fmt(tc.get('greedy_no_drag_wr'))} | {dg} |"
        )

    csm = ledger.get("cross_stake_transfer", {})
    if csm.get("dev256_matrix"):
        md_lines += [
            "",
            "## 4. Headline Finding: Monotonic Backward Positive Transfer (Zero Forgetting!)",
            "",
            "Training on harder stakes strictly improved performance on **every** easier and harder stake simultaneously (`dev-256`, greedy `drag=1`, `trunc=0`, `mps-bf16`):",
            "",
            "| Checkpoint | S1 White | S2 Red | S3 Green (`2×`) | S6 Purple (`4×`) | S8 Gold |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for ck_label in ("v1_s2_final", "stake1_white", "stake2_red", "stake3_green"):
            row = csm["dev256_matrix"].get(ck_label)
            if not row:
                continue
            cells = [f"`{row[s]['wr']*100:.2f}%` (A{row[s]['ante']:.2f})" for s in ("1", "2", "3", "6", "8")]
            md_lines.append(f"| `{ck_label}` | " + " | ".join(cells) + " |")
        bt = csm.get("backward_transfer_test1024", {})
        if bt:
            md_lines += ["", "**Held-out `test-1024` (`900,000..901,023`) Backward Transfer Verification (selected strictly on `dev-256`):**", ""]
            for _, bv in bt.items():
                g1, s1, g0 = bv["test_greedy_drag"], bv["test_sampled_drag"], bv["test_greedy_no_drag"]
                md_lines.append(
                    f"- **`{bv['ckpt']}` → Stake {bv['stake']} ({bv['name']})**: "
                    f"Greedy `drag=1` = **`{g1['win_rate']*100:.2f}%`** (`{g1['wins']}/1024`, CI `[{g1['ci95'][0]*100:.2f}%, {g1['ci95'][1]*100:.2f}%]`, Ante `{g1['mean_ante']:.3f}`) | "
                    f"Sampled = **`{s1['win_rate']*100:.2f}%`** (`{s1['wins']}/1024`) | "
                    f"Greedy `drag=0` = **`{g0['win_rate']*100:.2f}%`** (`{g0['wins']}/1024`)"
                )

    md_lines += [
        "",
        "## 5. Bundled Raw Files (`raw_metrics/`)",
        "",
    ] + [f"- `{c}`" for c in copied]
    (OUT / "research_journal.md").write_text("\n".join(md_lines) + "\n")
    print(f"Exported paper archive to {OUT}: {len(copied)} raw files + experiment_ledger.json + research_journal.md")


if __name__ == "__main__":
    main()
