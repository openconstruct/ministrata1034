#!/bin/bash
# instruct_all.sh - resumable: download the HF shards (resumes partial files), convert to bf16 GGUF locally, then quant_pipeline.sh.
# Safe to re-run after a reboot: each step skips what is already done.
set -euo pipefail
M=/home/jerr/mellum1034/models
HF=$M/hf-Mellum2.1-12B-A2.5B-Instruct-MTP
BF16=$M/Mellum2.1-Instruct-MTP-BF16.gguf
echo "== $(date +%T) download"
for try in $(seq 1 30); do   # Hugging Face drops long downloads now and then; each try resumes the partial files
  if /usr/bin/python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('JetBrains/Mellum2.1-12B-A2.5B-Instruct-MTP', local_dir='$HF', allow_patterns=['*.json','*.safetensors','*.jinja','*.txt'])
print('downloaded')"; then break; fi
  [ $try = 30 ] && { echo "download failed 30 times"; exit 1; }
  echo "== $(date +%T) download try $try failed; retrying"; sleep 15
done
if [ ! -f $BF16.done ]; then
  echo "== $(date +%T) convert"
  cd /home/jerr/.unsloth/llama.cpp
  nice -n 5 /usr/bin/python3 convert_hf_to_gguf.py $HF --outtype bf16 --outfile $BF16
  touch $BF16.done
fi
echo "== $(date +%T) pipeline"
/home/jerr/mellum1034/tune/quant_pipeline.sh
echo "== $(date +%T) ALL DONE"
