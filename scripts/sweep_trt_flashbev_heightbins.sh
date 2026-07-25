#!/usr/bin/env bash
# TensorRT height-bin (Z) scaling: FlashBEV vs Tensorized Sampling-VT (paper Table 6).
# Builds the FlashBEV plugin, profiles latency + peak memory for both methods across a
# Z sweep, verifies numerical exactness, and writes the comparison table (md + csv).
#
# Overrides:  Z="8 16 32"  CUDA_ARCH=sm_89  CALIB=inputs/projection_matrices_nuscenes.json
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="$ROOT/.venv/bin/python"

Z="${Z:-8 16 32}"
CUDA_ARCH="${CUDA_ARCH:-sm_89}"
CALIB="${CALIB:-inputs/projection_matrices_nuscenes.json}"
OUT="$ROOT/outputs"
mkdir -p "$OUT"

echo "[1/4] Building FlashBEV TRT plugin (CUDA_ARCH=$CUDA_ARCH) ..."
CUDA_ARCH="$CUDA_ARCH" bash scripts/build_flashbev_trtplugin.sh

echo "[2/4] Profiling latency + peak memory across Z=$Z ..."
"$PYTHON" -u tools/profile_latency_trt.py --method flashbev \
  --load-calib "$CALIB" --num-height-bins $Z --skip-build-plugin --cuda-arch "$CUDA_ARCH" \
  --output-json "$OUT/trt_heightbins_flashbev.json"
"$PYTHON" -u tools/profile_latency_trt.py --method sampling_vt \
  --load-calib "$CALIB" --num-height-bins $Z \
  --output-json "$OUT/trt_heightbins_sampling_vt.json"

echo "[3/4] Verifying TRT numerical exactness vs PyTorch baseline ..."
"$PYTHON" -u tools/verify_trt_max_error.py \
  --load-calib "$CALIB" --num-height-bins $Z --methods all --skip-build-plugin --cuda-arch "$CUDA_ARCH" \
  --output-json "$OUT/trt_max_error.json"

echo "[4/4] Assembling Table 6 ..."
"$PYTHON" tools/make_trt_height_bin_table.py \
  --flashbev-json "$OUT/trt_heightbins_flashbev.json" \
  --sampling-vt-json "$OUT/trt_heightbins_sampling_vt.json" \
  --flashbev-max-error-json "$OUT/trt_max_error.json" \
  --sampling-vt-max-error-json "$OUT/trt_max_error.json" \
  --output-md "$OUT/trt_height_bin_summary_table.md" \
  --output-csv "$OUT/trt_height_bin_summary_table.csv"

echo
echo "Done. Table written to $OUT/trt_height_bin_summary_table.md"
cat "$OUT/trt_height_bin_summary_table.md"
