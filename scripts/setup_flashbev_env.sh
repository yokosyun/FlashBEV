#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required but was not found in PATH." >&2
    exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
    echo "Creating project virtualenv with uv..."
    uv venv
fi

echo "Installing benchmark dependencies..."
uv sync --extra benchmark

echo "Registering flashbev package in editable mode..."
uv pip install --no-build-isolation -e .

echo "Building CUDA extension in place against the active torch..."
(
    cd flashbev
    "$ROOT_DIR/.venv/bin/python" setup.py build_ext --inplace
)

echo
echo "Environment is ready."
echo "Example height-bin benchmark:"
echo "  uv run python tools/profile_latency.py load_calib=inputs/projection_matrices_nuscenes.json num_height_bins=[4,8,12,16,20,24,28,32]"
