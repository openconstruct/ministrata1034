#!/usr/bin/env bash
# build.sh - build the ministrata engines against ROCm (supports wave32 RDNA like gfx1034 and wave64 Vega like gfx90c/gfx906).
#
#   ./build.sh                  both engines on wave32; q4lite (`strata`) on wave64 (gfx90c/gfx906)
#   ./build.sh poly             strata-poly  (Mellum 2.1, MiniCPM5, wave32 only) -> terminal/build-tune/strata-poly
#   ./build.sh q4lite           strata       (Qwen4 35B-A3B)                     -> terminal/build-q4lite/strata
#   ./build.sh tune_rocblas     rocBLAS GEMM solution-table tuner                -> terminal/build-q4lite/tune_rocblas
#
# Env: ROCM_PATH (else /opt/rocm, /opt/rocm-*, /usr/lib/rocm, or TheRock venv _rocm_sdk_devel),
#      GPU_ARCH (default gfx1034; e.g. GPU_ARCH=gfx90c), JOBS (default nproc/2).
# The build dirs keep the names the run configs (terminal/strata-*.json) point at.
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
ARCH="${GPU_ARCH:-gfx1034}"
JOBS="${JOBS:-$(( $(nproc) / 2 > 1 ? $(nproc) / 2 : 1 ))}"
WHAT="${1:-all}"

# ---- ROCm (system or TheRock pip SDK in terminal/.venv)
ROCM=""
CANDIDATES=()
[ -n "${ROCM_PATH:-}" ] && CANDIDATES+=("$ROCM_PATH")
CANDIDATES+=(/opt/rocm /opt/rocm-* /usr/lib/rocm)
if [ -x "$ROOT/terminal/.venv/bin/rocm-sdk" ]; then
  SDK_ROOT="$("$ROOT/terminal/.venv/bin/rocm-sdk" path --root 2>/dev/null || true)"
  [ -n "$SDK_ROOT" ] && CANDIDATES+=("$SDK_ROOT")
fi
CANDIDATES+=("$ROOT"/terminal/.venv/lib/python*/site-packages/_rocm_sdk_devel)
HIPCC=""
for d in "${CANDIDATES[@]}"; do
  [ -d "$d/lib/cmake/hip" ] || continue
  for c in "$d/llvm/bin/clang++" "$d/lib/llvm/bin/clang++" "$d/bin/hipcc"; do
    if [ -x "$c" ]; then ROCM="$d"; HIPCC="$c"; break 2; fi
  done
done
if [ -z "$ROCM" ] || [ -z "$HIPCC" ]; then
  echo "build.sh: ROCm HIP compiler not found (looked in /opt/rocm, /opt/rocm-*, /usr/lib/rocm, terminal/.venv _rocm_sdk_devel). Set ROCM_PATH." >&2; exit 1
fi
DEVLIB="$ROCM/lib/llvm/amdgcn/bitcode"; [ -d "$DEVLIB" ] || DEVLIB="$ROCM/amdgcn/bitcode"

# Wave64 GCN5/Vega (gfx90c, gfx906, gfx900, gfx902) uses the STRATA_HIP_GFX906 wave64 compat backend;
# RDNA (gfx10xx/gfx11xx/gfx12xx) uses STRATA_ENABLE_HIP (wave32).
WAVE64=0
case "${ARCH%%[;:]*}" in gfx900|gfx902|gfx906|gfx90c) WAVE64=1 ;; esac

# ---- cmake + ninja (system, else the venv's pip copies from requirements-build.txt)
VENV_BIN="$ROOT/terminal/.venv/bin"
CMAKE="$(command -v cmake || true)"; NINJA="$(command -v ninja || command -v ninja-build || true)"
if [ -z "$CMAKE" ] || [ -z "$NINJA" ]; then
  [ -x "$VENV_BIN/pip" ] || { echo "build.sh: need cmake + ninja (apt install cmake ninja-build), or run install.sh first" >&2; exit 1; }
  "$VENV_BIN/pip" install -q -r "$ROOT/terminal/requirements-build.txt"
  CMAKE="${CMAKE:-$VENV_BIN/cmake}"; NINJA="${NINJA:-$VENV_BIN/ninja}"
fi
echo "ROCm $ROCM | compiler $HIPCC | arch $ARCH (wave$([ "$WAVE64" = 1 ] && echo 64 || echo 32)) | jobs $JOBS"
export PATH="$ROCM/bin:$PATH"

configure_and_build() {  # <build dir> <target> <extra cmake args...>
  local B="$1" T="$2"; shift 2
  local BACKEND_FLAGS=(-DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF)
  if [ "$WAVE64" = 1 ]; then
    BACKEND_FLAGS=(-DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF)
  fi
  "$CMAKE" -S "$ROOT/engine" -B "$B" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_HIP_COMPILER="$HIPCC" -DCMAKE_HIP_ARCHITECTURES="$ARCH" -DGPU_TARGETS="$ARCH" \
    "-DCMAKE_HIP_FLAGS=-isystem $ROCM/include --rocm-path=$ROCM --rocm-device-lib-path=$DEVLIB" \
    -DCMAKE_PREFIX_PATH="$ROCM" -Dhip_DIR="$ROCM/lib/cmake/hip" \
    "${BACKEND_FLAGS[@]}" -DSTRATA_ENABLE_SYCL=OFF \
    -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=OFF \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_AMD_COMMUNITY_TUNING=ON \
    -DSTRATA_PORTABLE=OFF -DSTRATA_WERROR=OFF -DSTRATA_WINDOW_MAX_T=auto -DSTRATA_POLY_MMQ=OFF \
    "$@"
  nice -n 5 "$CMAKE" --build "$B" --target "$T" -j "$JOBS"
}

case "$WHAT" in all|poly)
  if [ "$WAVE64" = 1 ]; then
    [ "$WHAT" = "poly" ] && { echo "build.sh: strata-poly requires wave32 RDNA; use './build.sh q4lite' for $ARCH" >&2; exit 2; }
    echo "== skipping strata-poly ($ARCH is wave64; building q4lite strata only)"
  else
    echo "== strata-poly (Mellum 2.1, MiniCPM5)"
    configure_and_build "$ROOT/terminal/build-tune" strata-poly -DSTRATA_BUILD_POLY=ON -DSTRATA_GEOMETRY=flash_next
    ls -la "$ROOT/terminal/build-tune/strata-poly"
  fi ;; esac
case "$WHAT" in all|q4lite|qwen4)
  echo "== strata q4_lite (Qwen4 35B-A3B)"
  configure_and_build "$ROOT/terminal/build-q4lite" strata -DSTRATA_BUILD_POLY=OFF -DSTRATA_GEOMETRY=q4_lite
  ls -la "$ROOT/terminal/build-q4lite/strata" ;; esac
case "$WHAT" in tune_rocblas)
  echo "== tune_rocblas ($ARCH)"
  configure_and_build "$ROOT/terminal/build-q4lite" tune_rocblas -DSTRATA_BUILD_POLY=OFF -DSTRATA_GEOMETRY=q4_lite
  ls -la "$ROOT/terminal/build-q4lite/tune_rocblas" ;; esac
case "$WHAT" in all|poly|q4lite|qwen4|tune_rocblas) ;; *) echo "build.sh: unknown target '$WHAT' (all|poly|q4lite|tune_rocblas)" >&2; exit 2 ;; esac
