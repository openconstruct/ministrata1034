#!/bin/bash
# build-sysrocm.sh - build strata-poly for mellum1034 against the SYSTEM ROCm (not a venv SDK).
# Same flags as ~/ps/build-h16.sh; only the ROCm location and the build dir differ.
# Run AFTER Jerry's all-clear that the ROCm install is finished.
set -e
M=/home/jerr/mellum1034
B=${B:-$M/terminal/build-tune}
CT=/home/jerr/.local/opt/cmake-tools/bin

# --- find the system ROCm ---
ROCM=${ROCM_PATH:-}
if [ -z "$ROCM" ]; then
  if [ -d /opt/rocm/lib/cmake/hip ]; then ROCM=/opt/rocm;
  else for d in $(ls -d /opt/rocm-* /usr/lib/rocm 2>/dev/null | sort -r); do
    if [ -d "$d/lib/cmake/hip" ]; then ROCM=$d; break; fi
  done; fi
fi
HIPCC=""
for c in "$ROCM/llvm/bin/clang++" "$ROCM/lib/llvm/bin/clang++" "$ROCM/bin/hipcc"; do
  [ -n "$ROCM" ] && [ -x "$c" ] && HIPCC=$c && break
done
if [ -z "$ROCM" ] || [ -z "$HIPCC" ] || [ ! -d "$ROCM/lib/cmake/hip" ]; then
  echo "!! system ROCm not found or incomplete (ROCM='$ROCM' HIPCC='$HIPCC')" >&2
  echo "   looked in /opt/rocm, /opt/rocm-*, /usr/lib/rocm; set ROCM_PATH to the install root and retry" >&2
  exit 1
fi
echo "ROCm: $ROCM"
echo "HIP compiler: $HIPCC"
"$ROCM/bin/rocminfo" 2>/dev/null | grep -m1 "gfx" || true

export PATH=$CT:$ROCM/bin:$PATH
CM=$(command -v cmake)
$CM -S $M/engine -B $B -G Ninja \
  -DCMAKE_MAKE_PROGRAM=$CT/ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=$HIPCC \
  -DCMAKE_HIP_ARCHITECTURES=gfx1034 -DGPU_TARGETS=gfx1034 \
  "-DCMAKE_HIP_FLAGS=-isystem $ROCM/include --rocm-path=$ROCM --rocm-device-lib-path=$ROCM/lib/llvm/amdgcn/bitcode" \
  "-DCMAKE_PREFIX_PATH=$ROCM" \
  -Dhip_DIR=$ROCM/lib/cmake/hip \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_SYCL=OFF \
  -DSTRATA_BUILD_POLY=ON -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_TESTS=${TESTS:-ON} -DSTRATA_BUILD_CONVERSATION_TESTS=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_AMD_COMMUNITY_TUNING=ON \
  -DSTRATA_GEOMETRY=flash_next -DSTRATA_PORTABLE=OFF -DSTRATA_WERROR=OFF -DSTRATA_WINDOW_MAX_T=auto \
  -DSTRATA_POLY_MMQ=OFF

nice -n 5 $CM --build $B --target strata-poly ${EXTRA_TARGETS:-} -j 12
ls -la $B/strata-poly
