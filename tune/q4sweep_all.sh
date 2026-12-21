#!/bin/bash
# q4sweep_all.sh - the RDNA2 switch sweep for Qwen4 (each candidate alone, on top of the gfx1034 rocBLAS table); results in tune/q4sweep.tsv
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"   # the ministrata checkout
export ROCBLAS_TABLE=$ROOT/terminal/tools/hip
S=$ROOT/tune/q4sweep.sh
$S base1
for kv in STRATA_GDN_HEAD=1 STRATA_GDN_PP=2 STRATA_GDN_CONVL2=1 STRATA_GDN_NOY=1 STRATA_ATTN_LANECELL=1 STRATA_ATTN_MERGE_V2=1 \
          STRATA_TSUM=1 STRATA_EXPDEC=1 STRATA_SMALL_UNR=3 STRATA_GR_Q32_G=2 STRATA_GR_Q8_PFS=1 STRATA_Q8_PACKED=1; do $S "${kv%%=*}" $kv; done
$S base2
for kv in STRATA_Q6_PACKED=1 STRATA_MMVF_ROWS=1 STRATA_LFUSE=1 STRATA_GDN_SPLIT=1 STRATA_QFUSE=1 STRATA_PLE_BATCH=1 STRATA_SH_STREAM=1 \
          STRATA_GR_NORM_FAST=1 STRATA_ROUTE_WIN=1 STRATA_NORM_ROPE=1 STRATA_EXP_MODE=8 STRATA_KV_PREFETCH=1; do $S "${kv%%=*}" $kv; done
$S base3
echo ALL DONE
