#!/usr/bin/env bash
# build.sh - build the two ministrata engines for gfx1034 (RX 6500M) against the system ROCm.
#
#   ./build.sh            both engines
#   ./build.sh poly       strata-poly  (Mellum 2.1, MiniCPM5)   -> terminal/build-tune/strata-poly
#   ./build.sh q4lite     strata       (Qwen4 35B-A3B)          -> terminal/build-q4lite/strata
#
# Env: ROCM_PATH (else /opt/rocm, /opt/rocm-*, /usr/lib/rocm), GPU_ARCH (default gfx1034), JOBS (default nproc/2).
# The build dirs keep the names the run configs (terminal/strata-*.json) point at.
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
ARCH="${GPU_ARCH:-gfx1034}"
JOBS="${JOBS:-$(( $(nproc) / 2 > 1 ? $(nproc) / 2 : 1 ))}"
WHAT="${1:-all}"

# ---- ROCm
ROCM="${ROCM_PATH:-}"
if [ -z "$ROCM" ]; then
  for d in /opt/rocm $(ls -d /opt/rocm-* /usr/lib/rocm 2>/dev/null | sort -r); do
    [ -d "$d/lib/cmake/hip" ] && { ROCM="$d"; break; }
  done
fi
HIPCC=""
for c in "$ROCM/llvm/bin/clang++" "$ROCM/lib/llvm/bin/clang++" "$ROCM/bin/hipcc"; do
  [ -n "$ROCM" ] && [ -x "$c" ] && { HIPCC="$c"; break; }
done
if [ -z "$ROCM" ] || [ -z "$HIPCC" ]; then
  echo "build.sh: ROCm not found (looked in /opt/rocm, /opt/rocm-*, /usr/lib/rocm). Set ROCM_PATH." >&2; exit 1
fi
DEVLIB="$ROCM/lib/llvm/amdgcn/bitcode"; [ -d "$DEVLIB" ] || DEVLIB="$ROCM/amdgcn/bitcode"

# ---- cmake + ninja (system, else the venv's pip copies from requirements-build.txt)
VENV_BIN="$ROOT/terminal/.venv/bin"
CMAKE="$(command -v cmake || true)"; NINJA="$(command -v ninja || command -v ninja-build || true)"
if [ -z "$CMAKE" ] || [ -z "$NINJA" ]; then
  [ -x "$VENV_BIN/pip" ] || { echo "build.sh: need cmake + ninja (apt install cmake ninja-build), or run install.sh first" >&2; exit 1; }
  "$VENV_BIN/pip" install -q -r "$ROOT/terminal/requirements-build.txt"
  CMAKE="${CMAKE:-$VENV_BIN/cmake}"; NINJA="${NINJA:-$VENV_BIN/ninja}"
fi
echo "ROCm $ROCM | compiler $HIPCC | arch $ARCH | jobs $JOBS"
export PATH="$ROCM/bin:$PATH"

configure_and_build() {  # <build dir> <target> <extra cmake args...>
  local B="$1" T="$2"; shift 2
  "$CMAKE" -S "$ROOT/engine" -B "$B" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_HIP_COMPILER="$HIPCC" -DCMAKE_HIP_ARCHITECTURES="$ARCH" -DGPU_TARGETS="$ARCH" \
    "-DCMAKE_HIP_FLAGS=-isystem $ROCM/include --rocm-path=$ROCM --rocm-device-lib-path=$DEVLIB" \
    -DCMAKE_PREFIX_PATH="$ROCM" -Dhip_DIR="$ROCM/lib/cmake/hip" \
    -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_SYCL=OFF \
    -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=OFF \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_AMD_COMMUNITY_TUNING=ON \
    -DSTRATA_PORTABLE=OFF -DSTRATA_WERROR=OFF -DSTRATA_WINDOW_MAX_T=auto -DSTRATA_POLY_MMQ=OFF \
    "$@"
  nice -n 5 "$CMAKE" --build "$B" --target "$T" -j "$JOBS"
}

case "$WHAT" in all|poly)
  echo "== strata-poly (Mellum 2.1, MiniCPM5)"
  configure_and_build "$ROOT/terminal/build-tune" strata-poly -DSTRATA_BUILD_POLY=ON -DSTRATA_GEOMETRY=flash_next
  ls -la "$ROOT/terminal/build-tune/strata-poly" ;; esac
case "$WHAT" in all|q4lite|qwen4)
  echo "== strata q4_lite (Qwen4 35B-A3B)"
  configure_and_build "$ROOT/terminal/build-q4lite" strata -DSTRATA_BUILD_POLY=OFF -DSTRATA_GEOMETRY=q4_lite
  ls -la "$ROOT/terminal/build-q4lite/strata" ;; esac
case "$WHAT" in all|poly|q4lite|qwen4) ;; *) echo "build.sh: unknown target '$WHAT' (all|poly|q4lite)" >&2; exit 2 ;; esac
