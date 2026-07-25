#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/_trt_plugin_common.sh
source "${ROOT_DIR}/scripts/_trt_plugin_common.sh"

SRC_DIR="${ROOT_DIR}/trt/plugins/flash_bevpool_sca"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/build/trt_plugins/flash_bevpool_sca}"
OUTPUT_SO="${OUTPUT_DIR}/libflashbevpool_sca_inference_plugin.so"

build_trt_plugin "${OUTPUT_SO}" "${SRC_DIR}" \
  "${SRC_DIR}/inference_plugin.cpp" "${SRC_DIR}/inference_kernel.cu" \
  -- -lnvinfer -lcudart
