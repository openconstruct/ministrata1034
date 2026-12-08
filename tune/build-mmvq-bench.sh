#!/bin/bash
# builds tune/qwen4_mmvq_bench against terminal/build-q4lite's kernel library (run ./build-q4lite.sh first)
set -e
cd "$(dirname "$0")/.."
B=terminal/build-q4lite
/opt/rocm/bin/hipcc -x hip -c -O3 -std=c++20 --offload-arch=gfx1034 -DSTRATA_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1 \
  -include engine/include/strata/hip_compat/cuda_runtime.h \
  -I$B/strata_geometry -Iengine/include -Iengine/include/strata/hip_compat -Iengine/third_party/ggml \
  tune/qwen4_mmvq_bench.cpp -o ${TMPDIR:-/tmp}/qwen4_mmvq_bench.$$.o
/opt/rocm/bin/hipcc --offload-arch=gfx1034 ${TMPDIR:-/tmp}/qwen4_mmvq_bench.$$.o $B/libstrata_kernels.a $B/libstrata_core.a $B/libstrata_kernels_cpu.a $B/libstrata_quant.a \
  -lpthread -o tune/qwen4_mmvq_bench
rm -f ${TMPDIR:-/tmp}/qwen4_mmvq_bench.$$.o
