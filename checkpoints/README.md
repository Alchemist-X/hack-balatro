# Pretrained Macro-RL Checkpoints (`v2.1` → `v6.1`, Strict Sim2Real `1.0.1o-FULL`)

All checkpoints are **exact FP32 weights-only PyTorch checkpoints** (`model`, `model_cfg`, `meta`; optimizer states stripped for compact distribution) hosted via GitHub Release [`v6.1-stake4-black`](https://github.com/Alchemist-X/hack-balatro/releases/tag/v6.1-stake4-black) to avoid bloating Git history.

All evaluations below are **100% pure single-forward-pass greedy NN** on strict `1.0.1o-FULL` Red Deck (`zero test-time search`, `zero hidden-info leakage`, `trunc = 0`), certified on strictly held-out `test-1024` seeds (`900,000..901,023`).

## Quick Download

```bash
# Download the 4 Stake milestone champions / best models (~170 MB total)
bash scripts/download_checkpoints.sh

# Download all 11 historical + milestone checkpoints + raw_metrics_bundle.tar.gz (~500 MB total)
bash scripts/download_checkpoints.sh --all
```

Verify integrity after downloading:

```bash
cd checkpoints && shasum -a 256 -c SHA256SUMS.txt
```

## Primary Stake Milestone Models

| File | Stake | Version | Arch (`state,cand` / `L` / `sb`) | Params | Size | Peak `val` | Unbiased `test-1024` (`drag=1`) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| `stake1_white_champion_w.pt` | **1 (White)** | `v2.1` (W1) | `(252,48) / L=3 / sb=2` | `6.79M` | `27.2 MB` | `62.11%` | **`65.14%`** (`667/1024`, A7.19) | Cleared Stake 1 White (`+1.08 pp` drag) |
| `stake2_red_champion_w.pt` | **2 (Red)** | `v2.1` (W1) | `(252,48) / L=3 / sb=2` | `6.79M` | `27.2 MB` | `61.13%` | **`60.94%`** (`624/1024`, sampled `62.01%`) | Cleared Stake 2 Red; `74.22%` White transfer |
| `stake3_green_champion_w.pt` | **3 (Green `2×`)** | `v4.3` (W8) | `(276,84) / L=3 / sb=2` | `10.54M` | `42.2 MB` | **`60.45%`** | **`61.13%`** (`626/1024`, A7.14) | Cleared Stake 3 Green (`CI=[58.11%, 64.07%]`) |
| `stake4_black_best_v61_w.pt` | **4 (Black)** | **`v6.1`** (W10 C8) | `(276,92) / L=6 / sb=4 / mid` | **`18.25M`** | `73.1 MB` | **`58.89%`** (`comb=57.49%`) | **`56.35%`** (`577/1024`, A7.02) | All-time peak (`audit-512=54.69%`, `+1.37 pp` drag) |

## Intermediate Wave Peak Checkpoints (`W5 → W10`)

| File | Wave / Version | Stake | Params | Size | Peak `val-1024` | `test-1024` | Milestone |
|---|---|---|---:|---:|---:|---:|---|
| `w5_v40_s3_val5322_test5488_w.pt` | W5 (`v4.0`) | 3 Green | `10.54M` | `42.2 MB` | `53.22%` | `54.88%` | Per-phase entropy + boss alarm fix breakout |
| `w6_v41_s3_val5547_test5850_w.pt` | W6 (`v4.1`) | 3 Green | `10.54M` | `42.2 MB` | `55.47%` | `58.50%` | Boss-trap / Needle / Director's Cut features (`+1.86 pp` drag) |
| `w7_v42_s3_val5957_test5947_w.pt` | W7 (`v4.2`) | 3 Green | `10.54M` | `42.2 MB` | `59.57%` | `59.47%` | Warm-adapt → polish cooling + 50/50 Soup |
| `w8_v43_s4_val5381_test5166_w.pt` | W8 (`v4.3`) | 4 Black | `10.54M` | `42.2 MB` | `53.81%` | `51.66%` | First Stake 4 Black push (`39.75% → 53.81%`) |
| `w9_v45_s4_val5684_w.pt` | W9 (`v4.5`) | 4 Black | `10.54M` | `42.2 MB` | `56.84%` | — | Closed-loop audit + Ante 5–8 hard-seed replay (`R5 EMA`) |
| `w10_v52_s4_val5654_w.pt` | W10 (`v5.2`) | 4 Black | `10.54M` | `42.2 MB` | `56.54%` | — | Continuous single-session RL + `Macro-MC GRPO` (`audit=55.08%`) |
| `w10_v60_s4_val5723_w.pt` | W10 (`v6.0`) | 4 Black | `18.24M` | `73.0 MB` | `57.23%` | — | Zero-diff deep plastic residual expansion (`comb=56.06%`) |

## Usage Example (Evaluate Locally)

```bash
cargo build --release -p balatro-vec
.venv/bin/python -m training.eval_policy \
  --ckpt checkpoints/stake4_black_best_v61_w.pt \
  --stake 4 --deck red --num-seeds 1024 --seed-offset 900000 --auto-hand-order 1 --also-sampled
```

> **Note on engine compatibility**: `stake4_black_best_v61_w.pt` uses the `v6.1` `1.0.1o-FULL` action & candidate schema (`ACTION_DIM=102`, `MAX_CANDS=64`, `CAND_DIM=92`). Earlier checkpoints (`CAND_DIM=48/78/84`) automatically zero-pad / slice or can be loaded directly via `BalatroActorCritic.load_with_zero_diff()` in `training/balatro_net.py`.
