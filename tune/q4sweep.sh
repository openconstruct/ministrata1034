#!/bin/bash
# q4sweep.sh - A/B one Strata setting at a time for Qwen4-35B-A3B (q4_lite engine) on this card.
#   tune/q4sweep.sh TAG [ENV=VAL ...] [-- extra engine flags]
# Two runs per arm: a 5k-token prompt (prefill tok/s) and a short prompt + 200 tokens (decode tok/s).
# Appends one line per arm to tune/q4sweep.tsv: tag, prefill tok/s, decode tok/s, env, flags.
# Prompt files: $Q4P/long4k.txt and $Q4P/hoA.txt (comma-separated token ids, trailing newline).
set -u
tag=$1; shift
envs=(); flags=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; flags=("$@"); break; fi
  envs+=("$1"); shift
done
M=/home/jerr/mellum1034/models
Q4P=${Q4P:-/home/jerr/mellum1034/tune/prompts/qwen4}
BIN=${BIN:-/home/jerr/mellum1034/terminal/build-q4lite/strata}
OUT=/home/jerr/mellum1034/tune/q4sweep.tsv
LOGD=/home/jerr/mellum1034/tune/logs/q4sweep; mkdir -p "$LOGD"
run() {   # prompt new-tokens -> log path
  env LD_LIBRARY_PATH=/opt/rocm/lib HIP_VISIBLE_DEVICES=0 ${ROCBLAS_TABLE:+STRATA_ROCBLAS_TUNING=$ROCBLAS_TABLE} "${envs[@]}" \
    timeout 900 "$BIN" --pack $M/packs/qwen4 --native $M/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
    --ple-gguf $M/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf --max-context 16384 --kv int8 --spec 2 --prefill auto \
    --expert-cache 448 --expert-profile $M/packs/qwen4/expert-profile.bin --tokens-file "$Q4P/$1.txt" --max-new "$2" "${flags[@]}" \
    > "$LOGD/$tag-$1.log" 2>&1
}
run long4k 16; pf=$(grep -E '^prefill' "$LOGD/$tag-long4k.log" | awk '{for(i=1;i<=NF;i++) if($i=="->") print $(i+1)}')
run hoA 200;   dc=$(grep -E '^decode' "$LOGD/$tag-hoA.log" | awk '{for(i=1;i<=NF;i++) if($i=="->") print $(i+1)}')
printf "%s\t%s\t%s\t%s\t%s\n" "$tag" "${pf:-FAIL}" "${dc:-FAIL}" "${envs[*]:-}" "${flags[*]:-}" | tee -a "$OUT"
