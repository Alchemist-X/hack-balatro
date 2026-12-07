#!/usr/bin/env bash
# Autonomous 6-hour Colab A100 v2 training pipeline (Red Deck · White Stake)
# Strict Balatro 1.0.1o-FULL Sim2Real v2 engine + zero hidden-info leaks + legal hand reordering
# Total budget: ~345 min (5h45m), leaving buffer for final test-1024 + download + shutdown.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

OUT_ROOT="${1:-results/rl_runs/a100_v2}"
S1_DIR="${OUT_ROOT}/stage1"
S2_DIR="${OUT_ROOT}/stage2"
THREADS="${THREADS:-12}"
NUM_ENVS="${NUM_ENVS:-256}"
S1_MINUTES="${S1_MINUTES:-195}"
S2_MINUTES="${S2_MINUTES:-135}"

export PATH="$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1

echo "=== [v2 A100] Host summary ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
nproc
free -h | head -n 2

echo "=== [v2 A100] Building & verifying Rust crates (--release) ==="
cargo test -p balatro-spec -p balatro-engine -p balatro-vec --release
cargo build --release -p balatro-vec

echo "=== [v2 A100] Running quick eval_baseline (1024 test seeds, heuristic drag=0 vs drag=1) ==="
mkdir -p "$OUT_ROOT"
./target/release/eval_baseline 1024 "$THREADS" 900000 red 1 | tee "${OUT_ROOT}/heuristic_v2_baseline.txt"

echo "=== [v2 A100] Stage 1: BC Warm-Start (60 upd) + Exploration PPO (${S1_MINUTES}m cap) ==="
python3 training/balatro_ppo.py \
  --out-dir "$S1_DIR" \
  --deck red \
  --stake 1 \
  --num-envs "$NUM_ENVS" \
  --threads "$THREADS" \
  --rollout-len 64 \
  --total-steps 48000000 \
  --max-minutes "$S1_MINUTES" \
  --target-win-rate 0.90 \
  --d-model 384 \
  --item-emb-dim 48 \
  --num-heads 6 \
  --num-attn-layers 3 \
  --use-joker-cross-attn \
  --auto-hand-order 1 \
  --bc-updates 60 \
  --bc-epochs 2 \
  --bc-lr 6e-4 \
  --bc-kl-coef 0.03 \
  --bc-kl-decay-frac 0.18 \
  --lr 2.5e-4 \
  --lr-min 6e-5 \
  --gamma 0.997 \
  --gae-lambda 0.95 \
  --clip-coef 0.20 \
  --vf-coef 0.5 \
  --ent-start 0.0085 \
  --ent-end 0.0020 \
  --ent-cap 0.72 \
  --ppo-epochs 3 \
  --minibatch-size 2048 \
  --max-grad-norm 0.5 \
  --win-reward 20.0 \
  --loss-reward -1.0 \
  --train-seed-base 1 \
  --dev-seeds 256 \
  --dev-seed-offset 800000 \
  --test-seeds 0 \
  --eval-every 25 \
  --save-every 25 \
  --log-every 5 \
  --seed 2026

S1_BEST="${S1_DIR}/best.pt"
if [[ ! -f "$S1_BEST" ]]; then
  S1_BEST="${S1_DIR}/latest.pt"
fi
echo "=== [v2 A100] Stage 2: Low-Entropy PPO Polish from ${S1_BEST} (${S2_MINUTES}m cap, fresh seeds 2M+) ==="
python3 training/balatro_ppo.py \
  --out-dir "$S2_DIR" \
  --resume "$S1_BEST" \
  --resume-weights-only \
  --deck red \
  --stake 1 \
  --num-envs "$NUM_ENVS" \
  --threads "$THREADS" \
  --rollout-len 64 \
  --total-steps 36000000 \
  --max-minutes "$S2_MINUTES" \
  --target-win-rate 0.92 \
  --auto-hand-order 1 \
  --lr 9e-5 \
  --lr-min 8e-6 \
  --gamma 0.998 \
  --gae-lambda 0.95 \
  --clip-coef 0.15 \
  --vf-coef 0.5 \
  --ent-start 0.0022 \
  --ent-end 0.00025 \
  --ent-cap 0.45 \
  --ppo-epochs 3 \
  --minibatch-size 2048 \
  --max-grad-norm 0.5 \
  --win-reward 25.0 \
  --loss-reward -1.0 \
  --train-seed-base 2000000 \
  --dev-seeds 256 \
  --dev-seed-offset 800000 \
  --test-seeds 1024 \
  --test-seed-offset 900000 \
  --eval-every 20 \
  --save-every 20 \
  --log-every 5 \
  --seed 2027

echo "=== [v2 A100] Pipeline complete! ==="
date -u
