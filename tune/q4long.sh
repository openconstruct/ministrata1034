#!/bin/bash
# q4long.sh TAG PROMPT NEW [ENV=VAL ...] [-- extra flags]: one Qwen4 run at --max-context 65536; prints prefill/decode/spec lines
set -u
tag=$1; p=$2; new=$3; shift 3
envs=(); flags=()
while [ $# -gt 0 ]; do if [ "$1" = "--" ]; then shift; flags=("$@"); break; fi; envs+=("$1"); shift; done
M=/home/jerr/mellum1034/models; L=/home/jerr/mellum1034/tune/logs/q4long; mkdir -p $L
env LD_LIBRARY_PATH=/opt/rocm/lib HIP_VISIBLE_DEVICES=0 "${envs[@]}" timeout 1800 ${BIN:-/home/jerr/mellum1034/terminal/build-q4lite/strata} \
  --pack $M/packs/qwen4 --native $M/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf --ple-gguf $M/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf \
  --max-context ${CTX:-65536} --kv int8 --spec 2 --prefill auto --expert-cache 448 --expert-profile $M/packs/qwen4/expert-profile.bin \
  --tokens-file /home/jerr/mellum1034/tune/prompts/qwen4/$p.txt --max-new $new "${flags[@]}" > $L/$tag.log 2>&1
echo "[$tag] rc=$? $(grep -E '^prefill ' $L/$tag.log | grep -oE '[0-9]+ tokens.*tok/s' | head -1) | $(grep -E '^decode ' $L/$tag.log | grep -oE '[0-9.]+ tok/s') | $(grep -E '^speculation' $L/$tag.log | grep -oE '\([0-9.]+\)') $(grep -iE 'do not fit|out of memory|error' $L/$tag.log | head -1 | cut -c1-110)"
