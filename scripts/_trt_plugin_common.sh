#!/usr/bin/env bash
# Shared toolchain setup + build helper for the TRT plugin build scripts.
# Source this, then call build_trt_plugin. It sets CUDA_HOME / TENSORRT_HOME /
# CXX / NVCC, parses CUDA_ARCH into NVCC_ARCH_FLAGS, and resolves the
# multiarch-aware TRT_INC / TRT_LIB.
#
# Overrides (env): CUDA_HOME, TENSORRT_HOME, CXX, NVCC, CUDA_ARCH (e.g. sm_89).

if [[ -f /opt/nvidia/.env.sh ]]; then
  # shellcheck disable=SC1091
  source /opt/nvidia/.env.sh
fi

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
TENSORRT_HOME="${TENSORRT_HOME:-/usr}"
CXX="${CXX:-g++}"
NVCC="${NVCC:-${CUDA_HOME}/bin/nvcc}"
CUDA_ARCH="${CUDA_ARCH:-sm_89}"

if [[ "${CUDA_ARCH}" =~ ^sm_([0-9]+)$ ]]; then
  NVCC_ARCH_FLAGS=("-gencode=arch=compute_${BASH_REMATCH[1]},code=${CUDA_ARCH}")
else
  echo "ERROR: CUDA_ARCH must look like sm_89, got '${CUDA_ARCH}'." >&2
  exit 1
fi

# Resolve TensorRT include/lib dirs, supporting the Debian/Ubuntu multiarch layout
# (apt-installed TensorRT puts headers in /usr/include/<triplet> and libs in
# /usr/lib/<triplet>) as a fallback when ${TENSORRT_HOME}/{include,lib} don't hold them.
ARCH_TRIPLET="$("${CXX}" -dumpmachine 2>/dev/null || echo x86_64-linux-gnu)"
TRT_INC="${TENSORRT_HOME}/include"
TRT_LIB="${TENSORRT_HOME}/lib"
[[ ! -f "${TRT_INC}/NvInfer.h" && -f "${TENSORRT_HOME}/include/${ARCH_TRIPLET}/NvInfer.h" ]] && TRT_INC="${TENSORRT_HOME}/include/${ARCH_TRIPLET}"
[[ ! -e "${TRT_LIB}/libnvinfer.so" && -e "${TENSORRT_HOME}/lib/${ARCH_TRIPLET}/libnvinfer.so" ]] && TRT_LIB="${TENSORRT_HOME}/lib/${ARCH_TRIPLET}"

# build_trt_plugin <output_so> <src_dir> <src_file>... -- <link_lib>...
# Compiles the given sources into a shared TRT plugin .so. Link libs after `--`
# (default: -lnvinfer -lcudart).
build_trt_plugin() {
  local output_so="$1"; shift
  local src_dir="$1"; shift
  local sources=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do sources+=("$1"); shift; done
  [[ "${1:-}" == "--" ]] && shift
  local libs=("$@")
  [[ ${#libs[@]} -eq 0 ]] && libs=("-lnvinfer" "-lcudart")

  mkdir -p "$(dirname "${output_so}")"
  "${NVCC}" \
    -std=c++17 -shared "${NVCC_ARCH_FLAGS[@]}" \
    -Xcompiler=-fPIC \
    -Xcompiler=-Wno-deprecated-declarations \
    -Xcompiler=-Wno-unused-parameter \
    -ccbin "${CXX}" \
    "${sources[@]}" \
    -o "${output_so}" \
    "-I${src_dir}" "-I${CUDA_HOME}/include" "-I${TRT_INC}" \
    "-L${CUDA_HOME}/lib64" "-L${TRT_LIB}" \
    "${libs[@]}"
  echo "Built ${output_so}"
}
