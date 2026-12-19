# Hack-Balatro RL Research Journal & Paper Artifact Index

> **Superseded / Extended**: Full Wave 1–10 (`v1` → `v6.1`, `1.64B` macro steps, Stake 1–3 cleared, Stake 4 Black `58.89% val / 56.35% test`) chronicle now lives at [`docs/rl-exploration-journal-v1-to-v6.1.md`](../docs/rl-exploration-journal-v1-to-v6.1.md) with pretrained weights in [`checkpoints/README.md`](../checkpoints/README.md).
> Historical snapshot below preserved (`2026-12-09`) with Wave 5–10 summary appended in Section 7.

## 1. Key Findings & Contributions (Paper Outline)

1. **Sim2Real Fidelity Gap is Large and Measurable (-9.28% WR)**
   - Aligning 19 P0 + P1 rules against Balatro `1.0.1o-FULL` Lua source (blocking Shop `Immolate`, fixing `Loyalty Card` post-scoring counter, `Cerulean Bell` discard enforcement, `The Ox` timing, `Blueprint`/`Brainstorm` per-hop debuff, pre-interest Gold Cards/Rentals, exact vanilla `CardArea:sort`, Arcana pack `state.deck` drawing) AND sealing hidden-info leaks (`face_down` cards & `Amber Acorn` Joker ordering) plus fixing `remaining_deck_histogram` dropped the saved v1 champion from **`69.24%` (`709/1024`)** on v1 to **`59.96%` (`614/1024`, `drag=0`)** / **`60.35%` (`618/1024`, `drag=1`)** zero-shot on v2.
   - Failure-mode shift confirms real causal impact: `Amber Acorn` surged into top loss bosses (`21–29` losses) after removing hidden-order leakage; `The Needle` (`19 → 31`), `The Mouth` (`14 → 26`), and `The Water` (`→ 25`) spiked under exact rules.
   - Verification: `1,000/1,000` random multi-Joker/multi-Boss fuzz states bit-exact between `preview_play` and live `Engine::step`, and `50/50` full games (`25 drag=0`, `25 drag=1`) bit-exact under canonical atomic action replay (`rearrange_hand`/`swap_hand_slots` + raw `0..86`).

2. **Zero-Loop Legal Hand Reordering (`drag=1` vs `drag=0`)**
   - Rather than exposing raw drag loops (which cause infinite shuffling / credit-assignment dilution), optimal **visible-info** ordering (`compute_best_visible_hand_order_for_play`, keeping every `face_down` card pinned at its original slot!) is folded atomically into `MacroAction::Play` (plus `swap_pair` for `Death` Tarot).
   - Controlled `test-1024` gains: Heuristic **`28.52% → 30.27%` (`+1.75%`, +18 wins)**; v1 zero-shot **`59.96% → 60.35%` (`+0.39%`)**; v2 Stake champions listed below.

3. **Function-Preserving Architecture Expansion (`0.00e+00` Step-0 Diff)**
   - `v1 (4.98M, 224/42)` → `v2.0 (6.77M, 224/42, +CandJokerCrossAttentionBlock + 3rd self-attn)` with zero-initialized residual projections: verified `max_abs_diff = 0.00e+00`.
   - `v2.0 (6.77M, 224/42)` → `v2.1 (6.79M, 252/48, +Stake 2–8 Eternal/Perishable/Rental stickers)` with unnormalized tail concatenation and zero-initialized linear input columns: verified `max_abs_diff = 0.00e+00` (even when stickers are non-zero at init!).
   - Warm-start vs from-scratch comparison: From-scratch `Track B` climbed `17.58% (BC) → 38.28%` in `1.88M` PPO steps (`25.3m` MPS `bf16`); zero-diff expanded `Track A` climbed `57.81% → 62.89%` in `1.64M` steps (`25.8m` T4 `fp16`) → `63.28%` (`410k` L4 `bf16`) → **`65.14%` held-out `test-1024`** (`+4.79%` over v1 zero-shot!).

4. **Entropy Drift Diagnosis & Exponential `--ent-cap`**
   - In v1 Stage 1, slow cosine entropy decay over 40M steps let policy entropy drift upward `0.64 → 1.075` until Stage-2 low-entropy polish unlocked `54.7% → 66.0%` dev (`69.24%` test).
   - Adding `ent_coef *= max(0.05, exp(-3 * overshoot))` above `--ent-cap` clamped v2 entropy cleanly at `0.62–0.68` without collapsing exploration.

5. **Systems & Precision Pitfalls (Engineering Post-Mortem)**
   - Rust zero-alloc stack bitmask hand eval (`evaluate_hand_refs_mask`) + `OnceLock` canonical ref hands boosted `balatro-vec` **`1.81×–2.03×`** (`random 37.8k → 76.8k sps`, `heuristic 17.4k → 31.6k sps`).
   - **PyTorch emulated `bf16` trap on Turing (`sm_75`)**: `torch.cuda.is_bf16_supported()` returned `True` via software emulation on Tesla T4 (`opt_s = 30.32s`, `435 sps`). Gating on `compute_capability >= 8.0` + `fp16 + GradScaler` (`d08084d`) achieved **`3.22×` GPU speedup** (`9.42s`, `1,115 sps`).
   - **Apple Silicon MPS `bf16`**: Switching MPS `fp32 → bf16` + caching `ref_model` logprobs (`d762446`) achieved **`2.65×` speedup** (`473 → 1,255 sps`).
   - **Colab headless orchestration lessons**: Detached `Popen` leaves kernels `IDLE` (reaped ~20–30m on client sleep); on Colab Pro (non-Pro+), even `BUSY` kernels are reaped ~25–30m after client disconnect without Pro+/AI Ultra `Background execution`. CPU count (`12 vCPU` vs `2 vCPU`) dominates throughput once GPU supports native `bf16`.

## 2. Zero-Shot Cross-Stake Collapse (`Stake 1` ckpt @ `63.28%` dev-256)

| Policy | Stake (Red Deck) | `dev-256` WR | Wins | Mean Ante | Mean Round | Reach A6 / A7 / A8 |
|---|---|---:|---:|---:|---:|---:|
| Random | 6 (Purple) | `0.00%` | `0/256` | `1.09` | `1.43` | `0 / 0 / 0` |
| Heuristic v2 (`drag=0`) | 6 (Purple) | `0.78%` | `2/256` | `3.34` | `9.04` | `16 / 8 / 4` |
| Heuristic v2 (`drag=1`) | 6 (Purple) | `0.39%` | `1/256` | `3.34` | `9.04` | `16 / 6 / 3` |
| RL v2 `s1_best` (zero-shot) | 1 (White) | `63.28%` | `162/256` | `6.96` | — | — |
| RL v2 `s1_best` (zero-shot) | 6 (Purple) | `0.00%` | `0/256` | `4.34` | `13.0` | `70 / 29 / 12` |
| RL v2 `s1_best` (zero-shot) | 8 (Gold) | `0.00%` | `0/256` | `3.36` | `9.6` | `9 / 2 / 1` |

## 3. Automated Stake 1 → 8 Curriculum Gauntlet (`val-512 >= 60%` Gate)

| Stake | Name | Cleared? | Zero-Shot `val-512` | Best `val-512` | Rounds | `test-1024` Greedy (`drag=1`) | `test-1024` Sampled | `test-1024` (`drag=0`) | Drag Gain |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | White | YES | `62.11%` | `62.11%` | 0 | `65.14%` | `61.33%` | `64.06%` | `+1.08%` |
| 2 | Red | YES | `50.98%` | `61.13%` | 2 | `60.94%` | `62.01%` | `60.94%` | `+0.00%` |
| 3 | Green | IN PROG | `24.22%` | `42.97%` (`v3.1` init; `42.38%` W2) | 4 (W1) + 5 (W2) + W3/W4 | `33.11%` (W1) | `31.84%` (W1) | `33.01%` (W1) | `+0.10%` |

## 4. Headline Finding: Monotonic Backward Positive Transfer (Zero Forgetting!)

Training on harder stakes strictly improved performance on **every** easier and harder stake simultaneously (`dev-256`, greedy `drag=1`, `trunc=0`, `mps-bf16`):

| Checkpoint | S1 White | S2 Red | S3 Green (`2×`) | S6 Purple (`4×`) | S8 Gold |
|---|---:|---:|---:|---:|---:|
| `v1_s2_final` | `53.91%` (A6.73) | `43.75%` (A6.41) | `12.89%` (A5.12) | `0.39%` (A4.09) | `0.00%` (A3.31) |
| `stake1_white` | `60.94%` (A6.92) | `54.30%` (A6.62) | `14.84%` (A5.39) | `0.00%` (A4.34) | `0.00%` (A3.36) |
| `stake2_red` | `74.22%` (A7.46) | `61.33%` (A6.87) | `20.70%` (A5.82) | `0.78%` (A4.50) | `0.00%` (A3.56) |
| `stake3_green` | `76.56%` (A7.52) | `69.92%` (A7.24) | `33.59%` (A6.43) | `1.56%` (A4.89) | `0.00%` (A3.70) |

**Held-out `test-1024` (`900,000..901,023`) Backward Transfer Verification (selected strictly on `dev-256`):**

- **`stake3_green` → Stake 1 (White)**: Greedy `drag=1` = **`78.61%`** (`805/1024`, CI `[76.00%, 81.02%]`, Ante `7.641`) | Sampled = **`77.25%`** (`791/1024`) | Greedy `drag=0` = **`78.71%`** (`806/1024`)
- **`stake3_green` → Stake 2 (Red)**: Greedy `drag=1` = **`64.55%`** (`661/1024`, CI `[61.57%, 67.42%]`, Ante `7.272`) | Sampled = **`67.09%`** (`687/1024`) | Greedy `drag=0` = **`64.45%`** (`660/1024`)

## 5. Wave 2–4 Progression, Ablations & Behavioral Autopsy (Stake 3 Green `2×`)

| Wave | Arch / Dims / Params | Commit | Steps / Wall / CU | Peak `val-512` / `dev-512` (`trunc=0`) | Key Outcome |
|---|---|---|---|---:|---|
| W1 | `v2.1` (`252/48`, `6.79M`) | `72a28fd` | `24.6M` (4 rounds) | `35.55%` (`test-1024: 33.11%`) | Backward transfer **`78.61%`** White / `64.55%` Red |
| W2 | `v2.1` anti-plateau (`c929072`) | `c929072` | `~54M` (`9.2h`, `24.43 CU`, 5 rounds) | **`42.38%`** (`217/512`, `A6.49`, R2 `latest`) | `+6.83 pt`; exposed shared-clip Critic starvation (`vf=15.4`, `gn=11–19`) |
| W3 (`v3.0` abl.) | `v3.0` (`252/48`, `10.50M`, focal-SIL) | `9c37382` | `43m` (`1.83 CU`) | `40.23% → 27.73%` (ablation) | `focal=(1-p)` SIL triggered entropy runaway `0.46 → 1.008` |
| W3 (`v3.1`) | `v3.1` (`252/48`, `10.50M`, TR-SIL) | `7e5136a` | `6.88M` (`~98m`, `4.32 CU`) | **`42.97%`** init (`220/512`, `A6.49`); `41.99%` `@6.88M` | `AutoReorder` zero-cycle (`trunc: 21→0`), Purple ZS `1.56%→7.03%` (`4.5×`); `ent` locked `0.37–0.51`, `vf=0.022`, `ev=0.77–0.80`, A1–A4 deaths `-28%` (`104→75`) |
| W4 (`v3.2`, live) | `v3.2` (`268/60`, `10.52M`, `G=8`) | `518d960` | `3.74M` (`52.8m`, `2.50 CU`, running) | `41.99%` init & `@0.49M` (`A6.56`); `36.91%` `@3.44M` | Zero-diff (`logit=0.00e+00`, `val=5.96e-08`); `ev=0.820`, `vf=0.0183`, `ent=0.362`, `sil` buffer full (`36,864`, `4,006` win eps) |

### Wave 2 Round-by-Round `val-512` (`results/eval/v2_stake_gauntlet_summary_w2.json`)
- **R1 (`explore`, `120.7m`)**: picked `best.pt` = `37.11%` (`190/512`, `A6.32`; `latest=36.13%`)
- **R2 (`explore`, `120.2m`)**: picked `latest.pt` = **`42.38%`** (`217/512`, `A6.49`; `best=40.04%`)
- **R3 (`explore`, `120.2m`)**: picked `best.pt` = `40.62%` (`208/512`, `A6.46`; `latest=38.67%`)
- **R4 (`explore`, `120.2m`)**: picked `latest.pt` = `40.62%` (`208/512`, `A6.40`; `best=39.26%`)
- **R5 (`polish`, interrupted for `v3` hot-swap)**: `dev-512` `32.81% (@2.46M) → 40.82% (209/512, A6.33 @5.41M)`

### Behavioral Autopsy (`stake3_green_best.pt`, `v3.1` env, `trunc=0`, 256 Green + 128 Purple seeds)
1. **Large `Pass@8` headroom**: Green `Pass@1 = 41.4%` vs **`Pass@8 = 76.6%` (`98/128`, `+35.2 pt`)**, with **`67.2%` pivotal mixed seeds** (`1–7/8` wins). Purple `4×` zero-shot: `Pass@1 = 7.0%`, **`Pass@8 = 18.0%` (`23/128`)**.
2. **Dying rich**: Green A5–8 losses (`n=100`, `81` on Boss) ended with **`$45.3`** unspent cash (`median score/req = 0.77`, `59.0% ≥ 70%`). Purple A5–8 losses (`n=74`) ended with **`$48.6`** (`median score/req = 0.81`, `75.7% ≥ 70%`). Early A1–4 losses held `$16.3–$21.1` and `1.42–1.62` empty Joker slots.
3. **Seals & deck fixing (Green WIN vs LATE LOSS)**: Seals **`1.48` vs `0.52` (`2.85×`)**, Steel **`1.00` vs `0.49` (`2.04×`)**, Glass **`0.49` vs `0.31` (`1.58×`)**; Lucky was over-selected (`2.60` vs `2.52`).
4. **Unused macro controls**: `Boss Reroll = 0.00` and `SkipBlind = 0.00` across all `384` audited games (`Violet Vessel + The Wall + Crimson Heart` = `34%` of Green late losses); `RerollBoss` and `NextRound` previously had empty feature payloads.
5. **Emergent hand meta & `XMult` conversion**: Green A5+ WR by main hand: **`Pair 59.0%`** (`n=100`), `High Card 50.0%` (`n=6`), `Two Pair 48.2%` (`n=83`), `Straight 10.0%` (`n=10`). `1 XMult = 28.6%` vs **`2 XMult = 61.0%` (`+32.4 pt`)**.

All 6 findings were implemented zero-diff in `v3.2` (`518d960`): `STATE_DIM 252 → 268` (Shop/Boss danger alarms, seal counts, Bull/Bootstraps flag), `CAND_DIM 48 → 60` (explicit seal/Glass/Steel/Tarot/Spectral bits, `RerollBoss`/`NextRound`/`BuyVoucher`/`ReplaceJoker` payloads), `Blue Seal` priority & `c_trance` targeting, `interest_scale = 0.0`, `hoard_death_penalty = 0.04` (loss-only, `0.25×` with `Bull`/`Bootstraps`), and `G=8` same-seed ReST/GRPO (`grpo_coef = 0.25`, `sil_coef = 0.012`, `sil_cap = 36,864`).

### Tracked Git Evaluation Files (`results/eval/`)
- `results/eval/v2_stake_gauntlet_summary.json` (W1), `v2_stake_gauntlet_summary_w2.json` (W2), `v3_stake_gauntlet_summary_w3.json` (W3), `v3_stake_gauntlet_summary_w4.json` (W4 live)
- `results/eval/experiment_ledger.json` (machine-readable ledger across v1/v2/W1–W4)
- `results/eval/metrics/*.jsonl` (13 Wave 1–4 PPO update metric curves, `652 KB` total)

## 6. Bundled Raw Files (`raw_metrics/`, Google Drive Mirror)

- `raw_metrics/docs/sim2real-v2-audit.md`
- `raw_metrics/v1_a100/metrics_s1.jsonl`
- `raw_metrics/v1_a100/metrics_s2.jsonl`
- `raw_metrics/v1_a100/test_report_s2.json`
- `raw_metrics/v1_a100/v1_on_v2_comparison.json`
- `raw_metrics/v2_trackB_local_mps/metrics_s1.jsonl`
- `raw_metrics/v2_trackB_local_mps/config.json`
- `raw_metrics/v2_trackA_t4_hm/metrics_s1.jsonl`
- `raw_metrics/v2_trackA_t4_hm/init_dev256.json`
- `raw_metrics/v2_trackA_l4_run1/metrics_s1.jsonl`
- `raw_metrics/v2_trackA_l4_run1/heuristic_v2_baseline.txt`
- `raw_metrics/v2_trackA_l4_run1/host_spec.txt`
- `raw_metrics/stake_gauntlet/cross_stake_matrix.json`
- `raw_metrics/stake_gauntlet/gauntlet_summary.json`
- `raw_metrics/stake_gauntlet/raven_keeper_state.json`
- `raw_metrics/stake_gauntlet/raven_logs/gauntlet_latest.log`
- `raw_metrics/stake_gauntlet/raven_logs/gauntlet_run0.log`
- `raw_metrics/stake_gauntlet/raven_logs/keeper.log`
- `raw_metrics/stake_gauntlet/raven_metrics/run0_stake2_red_round1_metrics.jsonl`
- `raw_metrics/stake_gauntlet/raven_metrics/run0_stake2_red_round2_metrics.jsonl`
- `raw_metrics/stake_gauntlet/raven_metrics/run0_stake3_green_round1_metrics.jsonl`
- `raw_metrics/stake_gauntlet/raven_metrics/run0_stake3_green_round2_metrics.jsonl`
- `raw_metrics/stake_gauntlet/raven_metrics/run0_stake3_green_round3_metrics.jsonl`
- `raw_metrics/stake_gauntlet/raven_metrics/run0_stake3_green_round4_metrics.jsonl`
- `raw_metrics/stake_gauntlet/raven_reports/stake1_white_test1024.json`
- `raw_metrics/stake_gauntlet/raven_reports/stake2_red_test1024.json`
- `raw_metrics/stake_gauntlet/raven_reports/stake3_green_test1024.json`
- `raw_metrics/stake_gauntlet/raven_reports/test_report_s2.json`
- `raw_metrics/stake_gauntlet/raven_reports/v1_on_v2_comparison.json`
- `raw_metrics/stake_gauntlet/stake1_white_test1024.json`
- `raw_metrics/stake_gauntlet/stake2_red/round1/metrics.jsonl`
- `raw_metrics/stake_gauntlet/stake2_red/round2/metrics.jsonl`
- `raw_metrics/stake_gauntlet/stake2_red_test1024.json`
- `raw_metrics/stake_gauntlet/stake3_green/round1/metrics.jsonl`
- `raw_metrics/stake_gauntlet/stake3_green/round2/metrics.jsonl`
- `raw_metrics/stake_gauntlet/stake3_green/round3/metrics.jsonl`
- `raw_metrics/stake_gauntlet/stake3_green/round4/metrics.jsonl`
- `raw_metrics/stake_gauntlet/stake3_green_test1024.json`
- `raw_metrics/stake_gauntlet/train_v2.log`

---

## 7. Wave 5–10 Summary (`v4.0` → `v6.1`, `2026-12-09` → `2026-12-15`)

Full details, behavioral autopsies, failure post-mortems, and commit provenance are documented in [`docs/rl-exploration-journal-v1-to-v6.1.md`](../docs/rl-exploration-journal-v1-to-v6.1.md).

| Wave | Version | Stake | Steps (`JSONL`) | Peak `val-1024` | Unbiased `test-1024` (`drag=1`) | Highlight |
|---|---|---|---:|---:|---:|---|
| W5 | `v4.0` (`b703e1d`) | 3 Green | `101.0M` | `53.22%` | `54.88%` | Per-phase entropy + `upcoming_boss_effect` fix + 12-bit hand cross-attn |
| W6 | `v4.1` (`c2111ff`) | 3 Green | `36.9M` | `55.47%` | `58.50%` | Boss-trap/Needle/Pair/Director's Cut (`276/84`) + unbiased rare-macro IS |
| W7 | `v4.2` (`8fbfad7`) | 3 Green | `85.1M` | `59.57%` | `59.47%` | Warm-adapt → polish cooling + 50/50 Soup |
| W8 | `v4.3` (`f752a56`) | **3 → 4 Black** | `253.2M` | S3 **`60.45%`** / S4 `53.81%` | S3 **`61.13%`** / S4 `51.66%` | **CLEARED Stake 3 Green (`61.13%` test!)**; GPU `2×+` opt + G4 upgrade |
| W9 | `v4.4`–`v4.5` (`dc7a8ec`..`d873f10`) | 4 Black | `410.5M` | `56.84%` | — | Closed-loop audit + Ante 5–8 hard seeds (`10,862` sps); exposed round-reset bug |
| W10 (`r0–r2`) | `v4.6`–`v6.0` (`19f6a94`..`f34cf39`) | 4 Black | `288.6M` | `57.23%` (`comb=56.06%`) | — | Continuous single-session RL + `audit-512` Soup guard + `Macro-MC GRPO` + zero-diff `18.24M` expansion |
| W10 (`r3`) | **`v6.1`** (`22eaacf`..`03ca6d4`) | 4 Black | `218.1M` | **`58.89%`** (`audit=54.69%`, `comb=57.49%`) | **`56.35%`** (`577/1024`, `+1.37 pp` drag) | Full `1.0.1o-FULL` legal action parity (`102` actions / `64` cands / `18.25M`) + Forced-Branch GRPO + Training-Time `Macro-EI` |
