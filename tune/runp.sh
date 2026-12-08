#!/bin/bash
# runp.sh TAG PROMPT [env...] : one standalone engine run (prompt + 64 tokens); prints the engine's summary line
tag=$1; p=$2; shift 2
env STRATA_POLY_BLAS_H16=16 STRATA_HIP_SPLIT_ATTEND=2 "$@" timeout 1200 ${EXE:-/home/jerr/mellum1034/terminal/build-tune/strata-poly} \
  --model ${MODEL:-/home/jerr/mellum1034/models/Mellum2.1-Thinking-MTP-static-Q3_K_M.gguf} --max-context 65536 --kv q8_0 --expert-swaps 64 --vram-pool \
  --prompt-batch ${PB:-2048} --vram-reserve-mib ${RES:-768} ${ARGS:-} --tokens @/home/jerr/mellum1034/tune/prompts/$p.txt --max-new ${NEW:-64} 2>&1 \
  | grep -E "^prompt|error|Error|failed|lacks|routed|far|mirror" | sed "s/^/[$tag] /"
