#!/usr/bin/env bash
# Launch script executed INSIDE the Google Colab A100 runtime.
set -euo pipefail

WORKDIR="${WORKDIR:-/content/hack-balatro}"
OUT_DIR="${OUT_DIR:-/content/balatro_run}"
TOTAL_STEPS="${TOTAL_STEPS:-40000000}"
MAX_MINUTES="${MAX_MINUTES:-175}"
NUM_ENVS="${NUM_ENVS:-256}"
ROLLOUT_LEN="${ROLLOUT_LEN:-64}"
BC_UPDATES="${BC_UPDATES:-50}"
D_MODEL="${D_MODEL:-384}"
NUM_HEADS="${NUM_HEADS:-6}"
NUM_ATTN_LAYERS="${NUM_ATTN_LAYERS:-2}"
THREADS="$(nproc || echo 12)"

export PATH="$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1

cd "$WORKDIR"
echo "=== Host Info ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "CPUs: $THREADS"
python3 -c "import torch, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'bf16', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False, 'numpy', numpy.__version__)"

if ! command -v cargo >/dev/null 2>&1; then
  echo "=== Installing Rust toolchain (minimal) ==="
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi
rustc --version
cargo --version

echo "=== Building balatro-vec release cdylib + baseline check ==="
cargo build --release --lib -p balatro-vec
cargo test -p balatro-spec -p balatro-engine -p balatro-vec --release --quiet

echo "=== Running PPO (+ BC warm-start) ==="
mkdir -p "$OUT_DIR"
python3 training/balatro_ppo.py \
  --out-dir "$OUT_DIR" \
  --deck red \
  --stake 1 \
  --num-envs "$NUM_ENVS" \
  --threads "$THREADS" \
  --rollout-len "$ROLLOUT_LEN" \
  --total-steps "$TOTAL_STEPS" \
  --max-minutes "$MAX_MINUTES" \
  --target-win-rate 0.85 \
  --d-model "$D_MODEL" \
  --item-emb-dim 48 \
  --num-heads "$NUM_HEADS" \
  --num-attn-layers "$NUM_ATTN_LAYERS" \
  --bc-updates "$BC_UPDATES" \
  --bc-epochs 3 \
  --bc-lr 8e-4 \
  --bc-kl-coef 0.03 \
  --bc-kl-decay-frac 0.12 \
  --lr 2.5e-4 \
  --lr-min 2.5e-5 \
  --gamma 0.997 \
  --gae-lambda 0.95 \
  --clip-coef 0.2 \
  --vf-coef 0.5 \
  --ent-start 0.014 \
  --ent-end 0.003 \
  --ppo-epochs 3 \
  --minibatch-size 2048 \
  --max-grad-norm 1.0 \
  --win-reward 20.0 \
  --loss-reward -2.0 \
  --eval-every 30 \
  --save-every 30 \
  --log-every 5 \
  --dev-seeds 256 \
  --dev-seed-offset 800000 \
  --test-seeds 1024 \
  --test-seed-offset 900000 \
  --device cuda
