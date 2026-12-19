#!/usr/bin/env bash
# Download pretrained Macro-RL checkpoints from GitHub Release v6.1-stake4-black.
set -euo pipefail

REPO_SLUG="Alchemist-X/hack-balatro"
TAG="v6.1-stake4-black"
BASE_URL="https://github.com/${REPO_SLUG}/releases/download/${TAG}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/checkpoints"
mkdir -p "${OUT_DIR}"

PRIMARY=(
  "stake1_white_champion_w.pt"
  "stake2_red_champion_w.pt"
  "stake3_green_champion_w.pt"
  "stake4_black_best_v61_w.pt"
  "SHA256SUMS.txt"
)

ALL_EXTRA=(
  "w5_v40_s3_val5322_test5488_w.pt"
  "w6_v41_s3_val5547_test5850_w.pt"
  "w7_v42_s3_val5957_test5947_w.pt"
  "w8_v43_s4_val5381_test5166_w.pt"
  "w9_v45_s4_val5684_w.pt"
  "w10_v52_s4_val5654_w.pt"
  "w10_v60_s4_val5723_w.pt"
  "raw_metrics_bundle.tar.gz"
)

FILES=("${PRIMARY[@]}")
if [[ "${1:-}" == "--all" ]]; then
  FILES+=("${ALL_EXTRA[@]}")
fi

for f in "${FILES[@]}"; do
  dst="${OUT_DIR}/${f}"
  if [[ -f "${dst}" && "${f}" != "SHA256SUMS.txt" ]]; then
    echo "[skip] ${f} already exists"
    continue
  fi
  echo "[download] ${f} -> ${dst}"
  curl -fL --retry 3 --retry-delay 2 -o "${dst}" "${BASE_URL}/${f}"
done

echo ""
echo "Downloaded ${#FILES[@]} file(s) to ${OUT_DIR}."
echo "Tip: verify checksums with: (cd checkpoints && shasum -a 256 -c SHA256SUMS.txt --ignore-missing)"
