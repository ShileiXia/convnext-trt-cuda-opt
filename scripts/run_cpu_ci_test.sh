#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/cpp/build_cpu}"

echo "[CI] Configuring CPU-only build in ${BUILD_DIR}"
cmake -S "${REPO_ROOT}/cpp" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_CUDA_TRT=OFF

echo "[CI] Building CPU-only targets"
cmake --build "${BUILD_DIR}" -j"$(nproc 2>/dev/null || echo 4)"

echo "[CI] Running CTest suite"
ctest --test-dir "${BUILD_DIR}" --output-on-failure

echo "[CI] All CPU-only tests passed."
