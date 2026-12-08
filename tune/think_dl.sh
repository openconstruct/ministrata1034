#!/bin/bash
# think_dl.sh - resumable: mradermacher's Thinking-MTP static Q3_K_M (the HE 36/40 file) into ~/mellum1034/models
set -euo pipefail
M=/home/jerr/mellum1034/models
OUT=$M/Mellum2.1-Thinking-MTP-static-Q3_K_M.gguf
[ -f $OUT ] && { echo have; exit 0; }
/usr/bin/python3 -c "
from huggingface_hub import hf_hub_download
p=hf_hub_download('mradermacher/Mellum2.1-12B-A2.5B-Thinking-MTP-GGUF','Mellum2.1-12B-A2.5B-Thinking-MTP.Q3_K_M.gguf', local_dir='$M/hf-think')
print(p)"
mv $M/hf-think/Mellum2.1-12B-A2.5B-Thinking-MTP.Q3_K_M.gguf $OUT && rm -rf $M/hf-think
echo "THINK DONE $(date +%T)"
