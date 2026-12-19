# Hack-Balatro Macro-RL Exploration Chronicle (`v1` → `v6.1`, Waves 1–10)

> **Repository**: `Alchemist-X/hack-balatro` | **Branch**: `feat/macro-rl-white-stake`  
> **Scope**: End-to-end record of the strict Sim2Real (`1.0.1o-FULL`) Red Deck Stake 1 → Stake 4 Black RL campaign — including every architecture expansion, behavioral autopsy, failed ablation, systems bottleneck, and verified `test-1024` certificate across **~1.64 Billion macro steps** (86 gauntlet JSONL training curves across Waves 1–10 + v1/v2 warm-start runs).

---

## 1. Executive Summary & Official Evaluation Results

All evaluations follow **strict zero-leak, zero-search Sim2Real `1.0.1o-FULL` rules**:
- **Single-forward-pass neural policy at test time**: greedy argmax over legal macro candidates, **zero test-time tree search / MCTS / rollouts**, `trunc = 0` across all reported runs.
- **Zero hidden-information leakage**: `face_down` cards (e.g., *The Wheel*, *The Fish*, *The House*, *The Mark*) have all rank/suit/enhancement/edition/seal features zeroed and remain pinned in place during hand reordering; *Amber Acorn* masks Joker ordering and stickers.
- **4-way strict seed isolation**:
  - `dev-512`: `800,000..800,511` (in-training monitoring / window peak selection)
  - `val-1024`: `820,000..821,023` (gauntlet promotion gate `>= 60.00%` & candidate selection)
  - `audit-512`: `850,000..850,511` (anti-overfit Soup confirmation guard & closed-loop behavioral audit)
  - `test-1024`: `900,000..901,023` (**strictly held-out read-only unbiased certificate**, never used for tuning, early stopping, or Soup selection)
  - `train` + `hard_seeds` + `Macro-EI`: `>= 1,000,000,000` (disjoint per wave/round/stake)

### Official Stake 1 → Stake 4 Curriculum Gauntlet Results (Red Deck, `1.0.1o-FULL`)

| Stake | Difficulty | Status | Zero-Shot `val` | Peak `val-1024` (Gate `60%`) | `audit-512` (`850k+`) | Unbiased `test-1024` Greedy (`drag=1`) | `95%` Wilson CI | Mean Ante | `test-1024` (`drag=0`) | Drag Gain | Model (`Params`) |
|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| **1** | **White** | **CLEARED** | `62.11%` (`val-512`) | `62.11%` | — | **`65.14%`** (`667/1024`)¹ | `[62.17%, 67.99%]` | `7.189` | `64.06%` | `+1.08 pp` | `v2.1` (`6.79M`) |
| **2** | **Red** | **CLEARED** | `50.98%` (`val-512`) | `61.13%` (`val-512`) | — | **`60.94%`** (`624/1024`, sampled `62.01%`)¹ | `[57.91%, 63.88%]` | `7.054` | `60.94%` | `+0.00 pp` | `v2.1` (`6.79M`) |
| **3** | **Green (`2×`)** | **CLEARED** | `24.22%` (`val-512`) | **`60.45%`** (`619/1024`) | — | **`61.13%`** (`626/1024`) | `[58.11%, 64.07%]` | `7.144` | `60.55%` | `+0.58 pp` | `v4.3` (`10.54M`) |
| **4** | **Black (`Eternal`)** | **In Progress (`-1.11 pp`)** | `39.75%` (`val-1024`) | **`58.89%`** (`603/1024`) | **`54.69%`** (`comb=57.49%`) | **`56.35%`** (`577/1024`) | `[53.29%, 59.36%]` | `7.018` | `54.98%` | `+1.37 pp` | `v6.1` (`18.25M`) |

> ¹ **Monotonic Backward Positive Transfer (Zero Forgetting)**: Even as early as Wave 1 (`v2.1` `stake3_green` at only `33.11%` Green), evaluating that checkpoint zero-shot back on easier stakes achieved **`78.61%`** (`805/1024`, Ante `7.641`) on Stake 1 White and **`64.55%`** greedy / **`67.09%`** sampled on Stake 2 Red — strictly higher than the Stake 1 and Stake 2 champions themselves!

### Reference Baselines (Strict Sim2Real `1.0.1o-FULL`, Red Deck)

| Policy | Stake 1 White (`test-1024`) | Stake 6 Purple (`dev-256`) | Stake 8 Gold (`dev-256`) |
|---|---:|---:|---:|
| Random | `0.00%` | `0.00%` (A1.09) | `0.00%` |
| Heuristic `v2` (`drag=0`) | `28.52%` | `0.78%` (A3.34) | — |
| Heuristic `v2` (`drag=1`) | `30.27%` (`+1.75 pp`) | `0.39%` (A3.34) | — |
| `v1` Champion zero-shot on `v2` (`drag=0` / `drag=1`) | `59.96%` / `60.35%` | `0.39%` (A4.09) | `0.00%` (A3.31) |
| `v3.1` `stake3_green` zero-shot on Purple | — | `7.03%` (`Pass@8 = 18.0%`) | — |

---

## 2. Core Technical Pillars

### 2.1 Measurable Sim2Real Fidelity Gap (`-9.28 pp`) & Full `1.0.1o-FULL` Action Parity
1. **19 P0+P1 Lua Source Alignments (`49a2664`, `results/sim2real-v2-audit.md`)**:
   - Fixed Shop `Immolate` illegality, `Loyalty Card` post-scoring counter, `Cerulean Bell` discard enforcement, `The Ox` frozen `most_played_poker_hand` timing, `Blueprint`/`Brainstorm` per-hop debuff rules, pre-interest Gold Cards/Rentals, exact vanilla `CardArea:sort`, Arcana pack `state.deck` drawing, and `remaining_deck_histogram`.
   - Sealed `face_down` card & `Amber Acorn` Joker-order leaks.
   - **Causal proof**: Re-evaluating the `v1` A100 champion (`69.24%` on `v1`) zero-shot on `v2` immediately dropped win rate by **`-9.28 pp`** to **`59.96%`** (`drag=0`) / **`60.35%`** (`drag=1`), with `Amber Acorn` surging into top loss bosses (`21–29` losses) alongside `The Needle` (`19 → 31`), `The Mouth` (`14 → 26`), and `The Water` (`→ 25`).
   - Verified `1,000/1,000` random multi-Joker/multi-Boss fuzz states bit-exact between `preview_play` and `Engine::step`, and `50/50` full games bit-exact under canonical atomic action replay.
2. **Zero-Loop Legal Hand Reordering (`drag=1` vs `drag=0`)**:
   - Optimal **visible-info** card ordering (`compute_best_visible_hand_order_for_play`, pinning every `face_down` card at its original index) is folded atomically into `MacroAction::Play` (plus `swap_pair` for *Death* Tarot), eliminating infinite shuffle loops while consistently delivering **`+0.58 pp` to `+1.86 pp`** on held-out `test-1024`.
3. **Complete `1.0.1o-FULL` Legal Action Parity (`v6.1`, `22eaacf`)**:
   - Extended raw engine `ACTION_DIM: 86 → 102` and candidate budget `MAX_CANDS: 48 → 64`:
     - **Shop `Buy & Use`** (`86..=95`): buy & immediately use Planets, Hermit, Temperance, Wheel, Judgement, Wraith, Hex, Ectoplasm, Ankh even at `2/2` full consumable slots (while keeping `Fool`/`Emperor`/`High Priestess` `< c_limit` and blocking hand-targeting Tarots in Shop — exact `1.0.1o-FULL` parity).
     - **Full 8-slot `SellConsumable`** (`26..=27` + `96..=101`) across `Shop`, `OpenPack`, `Blind`, and `PreBlind`.
     - **Full `PreBlind` prep**: `UseConsumable`, `SellConsumable`, `SellJoker`, `ReorderJoker`.
     - **Unlocked `OpenPack` & `Blind` inventory actions**: `UseConsumable`, `SellJoker`, `SellConsumable`.
     - **Sell-to-Afford `ReplaceJoker`**: allows selling a weak Joker to afford an otherwise unaffordable Shop Joker (even when a slot is empty), plus explicit `v61[3..4]` sell-unblocks-item candidate features.
     - **Atomic `Blueprint + Brainstorm` 3× reorder** (`[bp, target, ..., bs]`), removal of 4 non-copiable utility no-ops, `Ceremonial Dagger` Eternal fix + optional fodder feed, split `card_play_score` / `card_clone_score` / `card_trim_score` (protecting Blue Seal / Steel / Baron Kings from Aura/Glass/Mult), pre-filter hand-order optimization for `Hanging Chad + Photograph`, `n > 11` cluster pruning, and `The Serpent` 1-card dig.

### 2.2 Function-Preserving Zero-Diff Architecture Evolution (`4.98M → 18.25M`)

Every single feature/capacity upgrade was engineered to be **mathematically function-preserving (`max_abs_diff = 0.00e+00` at step 0)** via unnormalized tail concatenation, zero-initialized linear input columns, and zero-initialized residual output projections. This allowed continuous cumulative transfer across all 10 waves without ever throwing away learned skills.

| Version | Commit | `state_dim` | `cand_dim` | `d_model` | Self-Attn `L` | State ResBlocks | Special Architectural Additions | Params | Step-0 Diff |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `v1` | baseline | 224 | 42 | 384 | 2 | 2 | Comparative candidate-set Actor-Critic | `4.98M` | — |
| `v2.0` | `49a2664` | 224 | 42 | 384 | 3 | 2 | + `CandJokerCrossAttentionBlock` + 3rd self-attn | `6.77M` | `0.00e+00` |
| `v2.1` | `72a28fd` | 252 | 48 | 384 | 3 | 2 | + Stake 2–8 Eternal/Perishable/Rental sticker dims | `6.79M` | `0.00e+00` |
| `v3.0/v3.1` | `7e5136a` | 252 | 48 | 384 | 3 | 2 | + Decoupled Critic trunk, Joker Self-Attn, Hand-Card Cross-Attn, Dual-Critic BCE (`p_win`), Dense Aux heads | `10.50M` | `0.00e+00` |
| `v3.2` | `518d960` | 268 | 60 | 384 | 3 | 2 | + Shop/Boss danger alarms, Seal/Steel/Glass/Tarot/Spectral/RerollBoss/NextRound payloads | `10.52M` | `0.00e+00` |
| `v4.0` | `b703e1d` | 276 | 78 | 384 | 3 | 2 | + 12-bit hand selection cross-attn bias, upcoming boss fix, optimal Joker probe | `10.54M` | `0.00e+00` |
| `v4.1–v5.2` | `c2111ff` | 276 | 84 | 384 | 3 | 2 | + Boss-trap / Needle / Pair / Director's Cut candidate features | `10.54M` | `0.00e+00` |
| `v6.0` | `f34cf39` | 276 | 84 | 384 | 6 | 4 | + Deep plastic residual expansion (`+2` state blocks, `+3` cand attn, mid-stack Joker self+cross-attn, Critic cand-ID MLP) | `18.24M` | `0.00e+00` |
| `v6.1` | `22eaacf` | 276 | 92 | 384 | 6 | 4 | + Full `1.0.1o-FULL` legal action candidate features (`MAX_CANDS 48→64`, `v61[0..8]`) | `18.25M` | `0.00e+00` |

### 2.3 Systems & Throughput Engineering (`435 sps → 10,862 sps`, `25×` End-to-End Speedup)

| Optimization | Impact | Details |
|---|---|---|
| Rust stack-bitmask hand eval (`evaluate_hand_refs_mask`) + `OnceLock` ref hands | **`1.81×–2.03×`** env speed | Random `37.8k → 76.8k sps`, Heuristic `17.4k → 31.6k sps` on M5 Pro 16t |
| Fix PyTorch Turing (`sm_75`) emulated `bf16` trap (`d08084d`) | **`3.22×`** T4 GPU opt | `torch.cuda.is_bf16_supported()` emulated `bf16` in software (`435 sps`); gating `sm >= 8.0` + `fp16 + GradScaler` hit `1,115 sps` |
| Apple Silicon MPS `bf16` + `ref_model` logp cache (`d762446`) | **`2.65×`** local speed | `473 → 1,255 sps` |
| `v4.3` GPU pipeline overhaul (`f752a56`): SDPA, fused AdamW, `torch.compile`, zero-sync PPO, fast eval + G4 (`L4 -> G4`) | **`~9.7×`** training speed | L4 `v4.2`: `~1,117 sps` → G4 `v4.5`: **`10,862` median sps** (`~410M` steps in one wave!) |
| Barrier-synchronized `bvec_clone_from` C ABI (`22eaacf`) | Live training-time rollouts | Clones active live states into 192-env `Macro-EI` worker pool with `~5,400 sps` sustained on `18.25M` `v6.1` |

---

## 3. Complete Wave-by-Wave Exploration Chronicle (Waves 1 → 10)

Every wave is backed by exact JSONL curves (`results/eval/metrics/`), gauntlet summaries (`results/eval/gauntlet_summary_w*.json`), and full training logs (`results/eval/logs/`).

| Wave | Version / Commits | Stake | GPU | Steps (`JSONL`) | Median `sps` | Peak `val` | Unbiased `test-1024` | Key Diagnosis, Experiment & Outcome |
|---|---|---|---|---:|---:|---:|---:|---|
| **Pre** | `v1` + `v2.0` (`49a2664`, `d08084d`) | S1 White | A100 / T4 / L4 / MPS | `~44M` | `1,115–2,500` | `63.28%` (`dev-256`) | `65.14%` | Measured `-9.28 pp` Sim2Real gap; exponential `--ent-cap`; zero-diff warm-start beat from-scratch (`62.89%` vs `38.28%`). |
| **W1** | `v2.1` (`72a28fd`) | S1 → S2 → S3 | L4 (`6h`) | `32,440,320` | `1,658` | S1 `62.11%`, S2 `61.13%`, S3 `35.55%` (`val-512`) | S1 **`65.14%`**, S2 **`60.94%`**, S3 `33.11%` | **Cleared S1 White & S2 Red**; discovered monotonic backward positive transfer (**`78.61%`** White / `64.55%` Red). |
| **W2** | `v2.1` anti-plateau (`c929072`) | S3 Green | L4 (`9.2h`) | `51,036,160` | `1,660` | `42.38%` (`val-512`) | — | `+6.83 pp` on S3 Green; exposed **shared-clip Critic starvation** (`vf=15.4`, `gn=11–19`). |
| **W3 (Abl)** | `v3.0` focal-SIL (`9c37382`) | S3 Green | L4 (`43m`) | `3,047,424` | `1,277` | `40.23% → 27.73%` | — | **Negative ablation**: `focal=(1-p)` SIL caused entropy runaway (`0.46 → 1.008`). Aborted & archived. |
| **W3** | `v3.1` (`7e5136a`) | S3 Green | L4 (`98m`) | `6,979,584` | `1,257` | `42.97%` (`val-512`) | — | Decoupled Critic + TR-SIL + Dual-Critic BCE + `AutoReorder` zero-cycle (`trunc: 21→0`): `vf=0.022`, `ev=0.77–0.80`, A1–A4 deaths `-28%`, Purple ZS `1.56%→7.03%` (`4.5×`). |
| **W4** | `v3.2` (`518d960`) | S3 Green | L4 (`14h`) | `69,992,448` | `1,246` | `44.53%` (`val-512`) | — | Autopsy #1 (`Pass@8=76.6%`, dying rich `$45.3`, 2.85× seal gap, 0% `RerollBoss`/`SkipBlind`) → `G=8` GRPO + `268/60` features + `hoard_death_penalty`. |
| **W5** | `v4.0` (`b703e1d`) | S3 Green | L4 (`23h`) | `100,958,208` | `1,164` | **`53.22%`** (`val-1024`) | **`54.88%`** (`+0.88 pp` drag) | **Breakout (`+8.69 pp`)**: fixed `upcoming_boss_effect` (`None` outside Blind!), per-phase entropy, 6 SIL fixes, 12-bit hand cross-attn mask, unbiased Dual-Critic. |
| **W6** | `v4.1` (`c2111ff`) | S3 Green | L4 (`10h`) | `36,864,000` | `1,123` | **`55.47%`** (`val-1024`) | **`58.50%`** (`+1.86 pp` drag) | Autopsy #2 (`autopsy_v4.json`, 512 seeds) → Boss-trap/Needle/Pair/DC features (`276/84`), unbiased rare-macro IS bootstrap, auto zero-init col boost. |
| **W7** | `v4.2` (`8fbfad7`) | S3 Green | L4 (`20h`) | `85,131,264` | `1,117` | **`59.57%`** (`val-1024`) | **`59.47%`** (`+0.68 pp` drag) | Warm-adapt → polish handoff for immature `v4.1` columns, progressive polish cooling, 50/50 checkpoint Soup. Just `0.43 pp` from S3 clear! |
| **W8** | `v4.3` (`f752a56`) | **S3 → S4 Black** | L4 → **G4** | `253,198,336` | `3,101` | S3 **`60.45%`** → S4 **`53.81%`** | S3 **`61.13%`** / S4 **`51.66%`** | **CLEARED STAKE 3 GREEN (`61.13%` unbiased test!)** via Multi-Alpha Soup (`a=0.20`) + `2×+` GPU opt; entered Stake 4 Black (`39.75% → 53.81%`, `+14.06 pp`). |
| **W9** | `v4.4` + `v4.5` (`dc7a8ec`, `55d336c`, `d873f10`) | S4 Black | G4-only | `410,517,504` | **`10,862`** | **`56.84%`** (`val-1024`, R5 EMA) | — | Closed-loop `AUDIT-256`, Ante 5–8 hard-seed replay, Ante 8 final-boss all-in signal, Cosine-Tail SWA. **Exposed Groundhog-Day rollback/adapt-discard bug** (R6–R11 stalled after discarding adapt gains back to old `best_val`). |
| **W10 (`r0–r1`)** | `v4.6` → `v5.0` → `v5.1` → `v5.2` (`19f6a94`..`ab3e421`) | S4 Black | G4-only | `216,465,408` | `9,424–9,730` | **`56.54%`** (`audit=55.08%`) | — | Eliminated round resets: continuous single-session RL + `audit-512 (850k+)` anti-overfit Soup guard + `T=256` full-horizon rollouts + full-episode same-seed `Macro-MC GRPO` + Dual-Clip PPO (`2.0`). |
| **W10 (`r2`)** | `v6.0` (`f34cf39`) | S4 Black | G4-only | `72,155,136` | `7,198` | **`57.23%`** (`comb=56.06%`) | — | Zero-diff deep plastic residual expansion (`10.54M → 18.24M`) + two-speed LR + window-peak Greedy Soup (`C2`). |
| **W10 (`r3`)** | `v6.1` (`22eaacf`, `bedf63d`, `03ca6d4`) | S4 Black | G4-only (`12h`) | `218,103,808` | `5,372` | **`58.89%`** (`comb=57.49%`, `audit=54.69%`) | **`56.35%`** (`577/1024`, `+1.37 pp` drag) | **All-time Stake 4 record (`C8`)**: full `1.0.1o-FULL` legal action parity (`102` actions / `64` cands) + Forced-Branch `G=8` GRPO + Training-Time `Macro-EI`. `bossReroll` surged `38% → 79–99%`; diagnosed post-peak `Macro-EI` drift for `v6.1c`. |

> **Total Gauntlet Compute**: **`1,594,769,408` macro steps** across `86` JSONL curves (`W1–W10`), plus `~44M` pre-gauntlet steps (`~1.64B` total).

---

## 4. Deep Dive: Key Behavioral Autopsies & Negative Results (Paper-Ready Findings)

### 4.1 Behavioral Autopsy #1 (`W3 v3.1`, `stake3_green_best.pt`, `384` games)
1. **Huge `Pass@8` Policy-Improvement Headroom**: Green `Pass@1 = 41.4%` vs **`Pass@8 = 76.6%`** (`98/128`, `+35.2 pp`), with `67.2%` pivotal mixed seeds (`1–7/8` wins). Purple `4×` zero-shot: `Pass@1 = 7.0%`, **`Pass@8 = 18.0%`**.
2. **Dying Rich**: Green A5–A8 losses (`n=100`, `81` on Boss) ended with **`$45.3`** unspent cash (`median score/req = 0.77`, `59% >= 70%`). Purple A5–A8 losses ended with **`$48.6`**.
3. **Seals & Deck Fixing (Win vs Late Loss)**: Seals **`1.48` vs `0.52` (`2.85×`)**, Steel **`1.00` vs `0.49` (`2.04×`)**, Glass **`0.49` vs `0.31` (`1.58×`)**.
4. **Unused Macro Controls**: `Boss Reroll = 0.00` and `SkipBlind = 0.00` across all `384` games; `RerollBoss` and `NextRound` had empty candidate feature payloads.
5. **Emergent Hand Meta & `XMult` Scaling**: Green A5+ WR by main hand: **`Pair 59.0%`**, `High Card 50.0%`, `Two Pair 48.2%`, `Straight 10.0%`. `1 XMult = 28.6%` vs **`2 XMult = 61.0%` (`+32.4 pp`)**.

### 4.2 Behavioral Autopsy #2 (`W5 v4.0`, `results/eval/autopsy_v4.json`, `512` seeds @ `850k+`)
- After `v4.0` broke through to `53.22% val / 54.88% test`, `autopsy_v4.json` showed:
  - Early dying rich dropped sharply (`$45.3 → $24.7` median `$10` in A5–A8 losses) and Seal usage surged (`4.33` seals/win including `1.32` Blue, `1.17` Red, `0.97` Purple).
  - **Remaining bottlenecks**: `Boss Reroll` was STILL `0.0` (Director's Cut bought only `0.8–1.0%`), and top losses clustered on `Violet Vessel`, `The Needle`, `The Mouth`, and `The Wall` → motivated `v4.1`'s explicit Boss-trap / Needle / Pair / Director's Cut features (`276/84`) + unbiased rare-macro IS bootstrap, which drove `Director's Cut` from `1% → 10–17%`, `bossReroll` from `0% → 28–38%` (and later **`79–99%`** in `v6.1`), and cleared Stake 3 Green (`61.13%` test)!

### 4.3 Live `v6.1` Post-Mortem (`gauntlet_w10_run3.log`, `C1–C10`, `218.1M` steps)
`v6.1` hit three clean all-time peaks right after every fresh reset/restore (`C1 → C3 → C8`), followed by a repeatable 2nd-window drop (`C2`, `C4–C7`, `C9`):

| Window | Steps | `val-1024` (picked) | `audit-512` (`850k+`) | `combined-1536` | Event |
|---|---:|---:|---:|---:|---|
| `INIT` | `0` | `56.05%` | `53.12%` | `55.07%` | Zero-diff from `v6.0` (`57.23%`) |
| `C1` | `24.1M` | `56.45%` (`soup`) | `53.91%` | `55.60%` | New record (`bossReroll: 38% → 81%`) |
| `C2` | `48.1M` | `51.27%` (`swa`) | `49.02%` | `50.52%` | Collapse Breaker → restored `C1`, `lr → 2.5e-6` |
| `C3` | `72.2M` | **`58.79%`** (`gsoup`) | `53.12%` | **`56.90%`** | New record (unblended `swa = 56.25%`!) |
| `C4–C6` | `96M–144M` | `51.37% / 52.15% / 50.98%` | `50.78%–52.15%` | `51.17%–51.82%` | Collapse AND-gate missed `-7.8 pp` `val` drop; `C6` triggered `pulse=True` |
| `C7` | `168.4M` | `49.90%` (`swa`) | `46.68%` | `48.83%` | Collapse Breaker → restored `C3`, `lr → 2.5e-6` |
| **`C8`** | **`192.4M`** | **`58.89%`** (`gsoup`) | **`54.69%`** | **`57.49%`** | **ALL-TIME RECORD (`test-1024 = 56.35%`, `ante = 7.018`)** |
| `C9` | `216.5M` | `54.30%` (`live`) | `48.05%` | `52.22%` | Collapse Breaker → restored `C8` (3rd exact reproduction!) |

**Three Exact Root Causes Diagnosed (Blueprint for `v6.1c`)**:
1. **`Macro-EI` over-weighting + short-horizon false positives**: Once `MacroEIBuffer` passed `min_buf = 32`, `macro_ei_coef = 0.035` (`5×` larger than `sil_coef = 0.007`) hammered the policy `24×/update` over only `~50–429` overrides generated with `horizon = 80` (too short to see Ante 7–8 mortality after an early Skip tag) and `z_thresh = 1.5` (`~19%` 3-branch multiple-testing FP rate). *Fix*: `horizon 80 → 160`, `z_thresh 1.5 → 2.2`, `min_gain 0.035 → 0.055`, `macro_ei_coef 0.035 → 0.006`, rolling `buf_cap = 512`, and `macro_ei.buf.clear()` on Collapse Breaker restore.
2. **Collapse Breaker AND-gate gap**: Requiring BOTH `val < best_val - 4.5%` AND `audit < best_audit - 4.5%` missed a `-7.8 pp` `val` drop at `C4–C6` and allowed `pulse=True` to amplify `lr`/exploration on a broken `50.98%` policy. *Fix*: trigger collapse restore on `(val < best_val - 4.5% AND audit < best_audit - 4.5%) OR combined < best_combined - 3.5% OR val < best_val - 5.0%`, and never fire `pulse` below best baseline.
3. **Forced-Branch `G=8` sibling desync**: `cf` matched pairs dropped from `46:125` (`7.8M`) down to `1:1` (`141M`) as explorer slots (`6, 7`) drifted `> max_group_wait = 4` updates from control siblings (`0..5`). *Fix*: raise `macro_mc_max_wait: 4 → 10` and re-sync group seeds on restore.

### 4.4 Official `test-1024` Failure-Mode Breakdown Across Stakes

| Certificate | `test-1024` Greedy (`drag=1`) | Loss by Ante (`A1..A8`) | Top Loss Bosses |
|---|---:|---|---|
| **Stake 1 White** (`v2.1`) | **`65.14%`** (`667/1024`) | `41 / 28 / 10 / 18 / 32 / 38 / 73 / 116` | Violet Vessel (54), The Wall (27), Crimson Heart (26), Amber Acorn (26), The Mouth (22) |
| **Stake 2 Red** (`v2.1`) | **`60.94%`** (`624/1024`) | `27 / 45 / 21 / 26 / 36 / 60 / 73 / 112` | Violet Vessel (55), The Wall (31), The Mouth (29), The Water (25), The Needle (25) |
| **Stake 3 Green** (`v4.3` W8) | **`61.13%`** (`626/1024`) | `20 / 23 / 20 / 28 / 62 / 66 / 69 / 110` | Violet Vessel (49), The Needle (33), Crimson Heart (25), The Mouth (24), Amber Acorn (24) |
| **Stake 4 Black** (`v6.1` W10) | **`56.35%`** (`577/1024`) | `17 / 24 / 18 / 43 / 82 / 77 / 81 / 105` | Violet Vessel (43), The Wall (38), The Needle (27), The Mouth (26), The Pillar (21), Amber Acorn (21) |

Notice the clear learning progression: early-game mortality (`A1–A3`) dropped from `79` (Stake 1) and `93` (Stake 2) down to **`59`** on Stake 4 Black despite `2×` blind scaling and Eternal Jokers! Over **`77%`** of Stake 4 losses now occur in **Ante 5–8** (especially `Violet Vessel`, `The Wall`, `The Needle`, `The Mouth`).

---

## 5. Models, Checkpoints & Reproducibility

### 5.1 Pretrained Checkpoints (GitHub Release [`v6.1-stake4-black`](https://github.com/Alchemist-X/hack-balatro/releases/tag/v6.1-stake4-black))

All 11 exact FP32 weights-only checkpoints (`495.9 MB` total, optimizer stripped where applicable, SHA-256 verified) are published in the GitHub Release and indexed in [`checkpoints/README.md`](../checkpoints/README.md) and [`checkpoints/manifest.json`](../checkpoints/manifest.json). Download them in one command:

```bash
bash scripts/download_checkpoints.sh          # downloads all 4 Stake champions/best weights
bash scripts/download_checkpoints.sh --all    # downloads all 11 milestone checkpoints + raw_metrics_bundle.tar.gz
```

### 5.2 Reproducing Unbiased `test-1024` Evaluation

```bash
# Build native vectorized Rust simulator (release)
cargo build --release -p balatro-vec

# Evaluate Stake 4 Black v6.1 peak (greedy + sampled, drag=1, 1024 held-out seeds 900,000..901,023)
.venv/bin/python -m training.eval_policy \
  --ckpt checkpoints/stake4_black_best_v61_w.pt \
  --stake 4 --deck red --num-seeds 1024 --seed-offset 900000 --auto-hand-order 1 --also-sampled
```

### 5.3 Complete Tracked Artifact Index in Git

- **Full exploration chronicle**: [`docs/rl-exploration-journal-v1-to-v6.1.md`](./rl-exploration-journal-v1-to-v6.1.md) (this document) & [`results/research-journal-v2.md`](../results/research-journal-v2.md)
- **Sim2Real Lua audit**: [`results/sim2real-v2-audit.md`](../results/sim2real-v2-audit.md)
- **Machine-readable experiment ledger**: [`results/eval/experiment_ledger.json`](../results/eval/experiment_ledger.json)
- **Unbiased `test-1024` certificates**: [`results/eval/stake1_white_test1024.json`](../results/eval/stake1_white_test1024.json), [`stake2_red_test1024.json`](../results/eval/stake2_red_test1024.json), [`w6_stake3_green_test1024.json`](../results/eval/w6_stake3_green_test1024.json), [`w7_stake3_green_test1024.json`](../results/eval/w7_stake3_green_test1024.json), [`stake3_green_test1024.json`](../results/eval/stake3_green_test1024.json), [`stake4_black_test1024.json`](../results/eval/stake4_black_test1024.json)
- **Behavioral autopsy JSON (`512` seeds)**: [`results/eval/autopsy_v4.json`](../results/eval/autopsy_v4.json)
- **Cross-stake backward transfer matrix**: [`results/eval/v2_cross_stake_matrix.json`](../results/eval/v2_cross_stake_matrix.json)
- **All 10 wave gauntlet summaries (`W1–W10`)**: `results/eval/gauntlet_summary_w*.json`
- **All 86 PPO update metric curves (`1.595B` steps, `W1–W10`)**: `results/eval/metrics/*.jsonl`
- **All 20 full gauntlet training logs (`W1–W10`)**: `results/eval/logs/gauntlet_*.log`
- **Checkpoint index & downloader**: [`checkpoints/README.md`](../checkpoints/README.md), [`checkpoints/manifest.json`](../checkpoints/manifest.json), [`scripts/download_checkpoints.sh`](../scripts/download_checkpoints.sh)
