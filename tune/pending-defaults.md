# Staged for the final eval (not in the run configs yet)

| change | models | how | measured |
|---|---|---|---|
| rocBLAS solution table | all | env STRATA_ROCBLAS_TUNING=/home/jerr/mellum1034/terminal/tools/hip | Qwen4 p5k 182->217; Mellum p8k 627->707; MiniCPM5 p5k 385->522; decode same |
| few-row experts on quantized kernels (kFewRows=24 build) | Qwen4 | env STRATA_PF_FEWROWS=1 | p5k 217->250, p12k 216->250 (+16%); decode same |
| Qwen4 MTP drafter from the GGUF's own blk.40 (tools/mtp_rt_gguf.py -> models/packs/qwen4/mtp) | Qwen4 | args --mtp models/packs/qwen4/mtp --mtp-q4 proj --prefill 512; env STRATA_MTP_KEEP=1 | decode 28 -> 40 tok/s (accept 0.93); prefill p5k 253 (512-token chunks needed: 1024 no longer fits) |

Tried, not kept:
- Qwen4 MTP --spec 3 / 4: 33 / 28 tok/s (spec 2: 37 with Q8 projections). --expert-cache 192-320 with MTP: the 1024 chunk still does not fit; STRATA_MTP_ROOM_MIN=0 neither.
- poly STRATA_POLY_FEWROWS (new, mmq_own.cu, default off): MiniCPM5 522->529, Mellum 707->714 (~1%, not bitwise) - not worth an eval.
- MiniCPM5 --prompt-batch 3072/4096, --stage-mib 512/4096, --stage-ahead 256, --cpu-share 0: no gain (4096 fails).

## Long-context round (2026-12-06; 128 new tokens after the prompt)
| model | prompt | base prefill / decode | staged prefill / decode |
|---|---|---|---|
| Mellum Thinking | 32,768 | 539 / 55.6 | 587 / 55.5 (table) |
| Mellum Thinking | 61,000 | 439 / 50.5 | 472 / 51.1 |
| Mellum Instruct | 32,768 | 526 / 54.7 | 591 / 56.5 |
| Mellum Instruct | 61,000 | 441 / 48.4 | 477 / 47.5 |
| MiniCPM5 | 27,860 | 268 / 30.9 | 333 / 31.7 |
| MiniCPM5 | 61,598 | 179 / 22.2 | 203 / 19.6 (decode noisy; VRAM expert hits 48%) |
| Qwen4 (ctx 65536 --kv-grow) | 30,999 | 174 / 24.8 | (MTP: verify arena does not fit at ctx 65536) |
| Qwen4 32k config (MTP, ctx 32768 --kv-grow) | 30,999 | - | 240 / 32.2 (accept 0.87) |
| Qwen4 64k config (no MTP, --kv-grow) | 61,999 | (16k config cannot) | 237 / 24.1 |
Qwen4 without --kv-grow at ctx 65536: prompt buffers do not fit. Draft-vocab subset (data/draft_vocab_en.bin, 98.8% code coverage) + --mtp-q4 all: decode 31-35, worse than full head (+55 MiB VRAM) - removed.
Candidate configs written 2026-12-06 (backups *.json.pre_final.bak): table in all 6; qwen4/-nothink = 32k + MTP + fewrows; new strata-qwen4-64k.json. Final eval: tune/run_final_evals.sh -> tune/results/*-final.json.

## Final eval (2026-12-06) - ALL KEPT as defaults (configs live; backups terminal/*.json.pre_final.bak)
qwen4-nothink 36/58/14, qwen4 38/58/14, mellum-instruct 37/58/16, mellum-think 34/59/16, minicpm5-nothink 39/58/15,
minicpm5 (think) 37/59/16 after --vram-reserve-mib 300 -> 512 (at 300 it hit cudaGraphInstantiate OOM -> SIGSEGV -> '<s>' loops: 17/7/10).
Reserve cost on MiniCPM5 decode (p5k): 300 43.5, 400 41.0, 512 38.9 tok/s; prefill same. 512 kept (eval-verified); 400 untested for stability.
