#!/bin/bash
# quant_pipeline.sh - Mellum 2.1 Instruct-MTP: bf16 -> Q8_0 (imatrix source / KLD reference) -> imatrix (code-weighted) -> IQ3_M and Q3_K_M with a
# higher-precision MTP draft block -> KLD of each against Q8_0 on held-out code.  Every step skips if its output exists, so it can be re-run.
set -euo pipefail
L=/home/jerr/llama
M=/home/jerr/mellum1034/models
C=/home/jerr/mellum1034/tune/calib
LOG=/home/jerr/mellum1034/tune/quant
mkdir -p $LOG
BF16=$M/Mellum2.1-Instruct-MTP-BF16.gguf
Q8=$M/Mellum2.1-Instruct-MTP-Q8_0.gguf
IMAT=$M/imatrix-mellum21-instruct-code.gguf
DEV="-dev Vulkan1 -ngl 99 -ot exps=CPU -t 6"   # attention on the RX 6500M, the experts on the CPU

[ -f $BF16 ] || { echo "no $BF16"; exit 1; }
# GPU steps wait while an eval or bench holds the card (tune/gpu.lock): two of them on 4 GB run out of VRAM
gpu_wait() { while [ -f /home/jerr/mellum1034/tune/gpu.lock ]; do sleep 30; done; }

if [ ! -f $Q8 ]; then
  echo "== Q8_0"; nice -n 5 $L/llama-quantize $BF16 $Q8.part Q8_0 > $LOG/q8.log 2>&1 && mv $Q8.part $Q8
fi

if [ ! -f $IMAT ]; then
  gpu_wait; echo "== imatrix"
  nice -n 5 $L/llama-imatrix -m $Q8 -f $C/calib-mellum.txt -o $IMAT.part.gguf -c 512 --chunks 400 $DEV > $LOG/imatrix.log 2>&1 && mv $IMAT.part.gguf $IMAT
fi

# the MTP draft block (blk.28, after the 28 trunk layers): its attention and projection Q8_0, its experts Q5_K (the trunk's imatrix has no data
# for it: it is not run in a plain forward pass)
MTP_TYPES=(--tensor-type 'blk\.28\.attn_(q|k|v|output)\.weight=q8_0' --tensor-type 'blk\.28\.nextn\.eh_proj\.weight=q8_0'
           --tensor-type 'blk\.28\.ffn_(gate|up|down)_exps\.weight=q5_K')
for T in IQ3_M Q3_K_M; do
  OUT=$M/Mellum2.1-Instruct-MTP-$T-imat.gguf
  if [ ! -f $OUT ]; then
    echo "== $T"
    nice -n 5 $L/llama-quantize --imatrix $IMAT "${MTP_TYPES[@]}" $BF16 $OUT.part $T > $LOG/quant-$T.log 2>&1 && mv $OUT.part $OUT
  fi
done

# KLD on held-out code: the Q8_0 logits are the base
BASE=$M/kld-base-q8.bin
if [ ! -f $BASE ]; then
  gpu_wait; echo "== KLD base"
  nice -n 5 $L/llama-perplexity -m $Q8 -f $C/kld-heldout.txt -c 512 --chunks 30 --kl-divergence-base $BASE.part $DEV > $LOG/kld-base.log 2>&1 && mv $BASE.part $BASE
fi
for T in IQ3_M Q3_K_M; do
  OUT=$M/Mellum2.1-Instruct-MTP-$T-imat.gguf
  if [ ! -f $LOG/kld-$T.log ]; then
    gpu_wait; echo "== KLD $T"
    nice -n 5 $L/llama-perplexity -m $OUT --kl-divergence-base $BASE --kl-divergence -c 512 --chunks 30 $DEV > $LOG/kld-$T.log.part 2>&1 && mv $LOG/kld-$T.log.part $LOG/kld-$T.log
  fi
done
ls -la $M
for T in IQ3_M Q3_K_M; do echo "== $T"; grep -E "Mean    KLD|Same top p|Mean PPL\(Q\)" $LOG/kld-$T.log || true; done
echo PIPELINE DONE
