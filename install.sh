#!/usr/bin/env bash
# install.sh - set up ministrata-1034 on a fresh machine (Linux, ROCm, RX 6500M / gfx1034 class GPU).
#
#   ./install.sh                         build Swift and fetch IQ2_S + Q8 n-grams
#   ./install.sh --models none           use the existing local files
#   ./install.sh --no-build              skip the engine builds (e.g. already built)
#   ./install.sh --no-link               do not symlink `ministrata` into ~/.local/bin
#
# Safe to re-run: finished steps are skipped (downloads are verified and resumed, builds are incremental).
# Prerequisites: ROCm with HIP + rocBLAS (ROCM_PATH or /opt/rocm), python3 (3.10+) with venv, curl, cmake + ninja
# (or the venv installs them), ~16 GB RAM recommended. HF_TOKEN is used for downloads if set.
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
T="$ROOT/terminal"; M="$ROOT/models"; PY="$T/.venv/bin/python"
MODELS="all"; BUILD=1; LINK=1
while [ $# -gt 0 ]; do
  case "$1" in
    --models) MODELS="$2"; shift 2 ;;
    --no-build) BUILD=0; shift ;;
    --no-link) LINK=0; shift ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "install.sh: unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
warn() { printf '\033[33m!! %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[31mxx %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- 1. checks
case "$MODELS" in all|swift|swift-64k|none) ;; *) die "Choose swift or none for --models" ;; esac
step "checks"
command -v python3 >/dev/null || die "python3 missing (apt install python3 python3-venv)"
command -v curl >/dev/null || die "curl missing"
ROCM="${ROCM_PATH:-}"
SDK_PY="$HOME/.local/opt/therock-10.2/bin/python"
if [ -z "$ROCM" ] && [ -x "$SDK_PY" ]; then
  ROCM="$("$SDK_PY" -m rocm_sdk path --root)"
fi
if [ -z "$ROCM" ]; then
  for d in /opt/rocm $(ls -d /opt/rocm-* /usr/lib/rocm 2>/dev/null | sort -r); do
    [ -d "$d/lib/cmake/hip" ] && { ROCM="$d"; break; }
  done
fi
[ -n "$ROCM" ] || die "ROCm not found (set ROCM_PATH). Needs HIP + rocBLAS."
export ROCM_PATH="$ROCM"
echo "ROCm: $ROCM"
GPU="${GPU_ARCH:-$("$ROCM/bin/rocminfo" 2>/dev/null | grep -m1 -o 'gfx10[0-9][0-9]' || true)}"
echo "GPU:  ${GPU:-not seen by rocminfo}"
case "$GPU" in
  gfx1034) ;;
  "") warn "rocminfo shows no GPU - check that you are in the 'render' and 'video' groups, then log in again" ;;
  *) warn "this build is tuned for gfx1034; building for $GPU instead (GPU_ARCH=$GPU)"; export GPU_ARCH="$GPU" ;;
esac
id -nG | grep -qw render || warn "you are not in the 'render' group: sudo usermod -aG render,video \$USER (then log in again)"
RB="$(ls "$ROCM"/lib/librocblas.so.*.* 2>/dev/null | head -1 || true)"
[ -n "$RB" ] && echo "rocBLAS: $(basename "$RB")"

# ---------------------------------------------------------------- 2. python venv
step "python venv (terminal/.venv)"
if [ ! -x "$PY" ]; then python3 -m venv "$T/.venv" || die "python3 -m venv failed (apt install python3-venv)"; fi
"$T/.venv/bin/pip" install -q --upgrade pip
"$T/.venv/bin/pip" install -q -r "$T/requirements.txt"
echo "ok: $("$PY" --version)"

# ---------------------------------------------------------------- 3. engines
if [ "$BUILD" = 1 ]; then
  step "build Swift engine"
  "$ROOT/build.sh" swift
fi

# ---------------------------------------------------------------- 3b. rocBLAS kernels for this GPU
# ROCm 7.x's rocBLAS ships no gfx1034 kernels (the engine aborts at load: "Cannot read TensileLibrary.dat ... gfx1034").
# Then build-rocblas.sh builds the same rocBLAS with them into ~/.local/opt, and the run configs load it first.
ARCH="${GPU_ARCH:-gfx1034}"; EXTRA_LIB=""
if ! ls "$ROCM"/lib/rocblas/library/TensileLibrary*_"$ARCH".dat >/dev/null 2>&1; then
  EXTRA_LIB="$HOME/.local/opt/rocblas-$ARCH/install/lib"
  if [ ! -f "$EXTRA_LIB/rocblas/library/TensileLibrary_lazy_$ARCH.dat" ]; then
    if [ "$BUILD" = 1 ]; then
      step "rocBLAS for $ARCH (ROCm's has no $ARCH kernels; 10-60 min the first time)"
      GPU_ARCH="$ARCH" "$ROOT/build-rocblas.sh"
    else
      warn "ROCm's rocBLAS has no $ARCH kernels and none is built: run ./build-rocblas.sh (models will not start)"
      EXTRA_LIB=""
    fi
  fi
  [ -n "$EXTRA_LIB" ] && RB="$(ls "$EXTRA_LIB"/librocblas.so.*.* 2>/dev/null | head -1 || true)"
fi

# ---------------------------------------------------------------- 4. models
if [ "$MODELS" != none ]; then
  step "download and verify Swift"
  "$ROOT/scripts/download-models.sh"
fi

# ---------------------------------------------------------------- 5. Swift pack (dense tensors + MTP drafter)
Q1="$M/swift/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
if [ -f "$Q1" ]; then
  step "Swift pack"
  cd "$T"
  if [ ! -f "$M/packs/swift/dense.bin" ]; then
    echo "iq_pack (a few minutes)..."
    "$PY" tools/iq_pack.py --gguf "$Q1" --out "$M/packs/swift" --compat-bf16 --experts-bin
  else echo "have dense.bin"; fi
  if [ ! -d "$M/packs/swift/mtp" ] || [ -z "$(ls -A "$M/packs/swift/mtp")" ]; then
    echo "MTP drafter (~30 s)..."
    "$PY" tools/mtp_rt_gguf.py --gguf "$Q1" --out "$M/packs/swift/mtp"
  else echo "have mtp drafter"; fi
  cd "$ROOT"
fi

# ---------------------------------------------------------------- 6. point the run configs at this checkout
step "run configs"
# terminal/configs/strata-*.json -> terminal/strata-*.json (a local rocBLAS build first on the library path)
if [ -n "$EXTRA_LIB" ]; then "$PY" "$T/configs/render.py" --rocm "$ROCM" --lib "$EXTRA_LIB"
else "$PY" "$T/configs/render.py" --rocm "$ROCM" --no-lib; fi
# rocBLAS tuning table: only valid for the exact rocBLAS build it was made with
if [ -n "$RB" ]; then
  RBVER="$(strings "$RB" 2>/dev/null | grep -m1 -oE '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9a-f]{7,}' || true)"
  TBL="$(ls "$T"/tools/hip/"$ARCH"-rocblas-*.txt 2>/dev/null || true)"      # one per rocBLAS build
  if [ -n "$TBL" ] && [ -n "$RBVER" ] && ! grep -qF -- "-rocblas-$RBVER" <<<"$TBL"; then
    warn "rocBLAS here is $RBVER and no $ARCH tuning table matches it: the engine will run without one"
    warn "(everything works, prefill ~12-37% slower). See README: 'rocBLAS tuning table'."
  fi
fi

# ---------------------------------------------------------------- 7. launcher
if [ "$LINK" = 1 ]; then
  step "launcher"
  mkdir -p "$HOME/.local/bin"
  ln -sf "$ROOT/ministrata" "$HOME/.local/bin/ministrata"
  echo "ministrata -> ~/.local/bin/ministrata"
  case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) warn "~/.local/bin is not on PATH; add it or run $ROOT/ministrata" ;; esac
fi

step "done"
"$ROOT/ministrata" --list
echo
echo "start one:  ./ministrata swift      (OpenAI API on http://0.0.0.0:8080/v1)"
