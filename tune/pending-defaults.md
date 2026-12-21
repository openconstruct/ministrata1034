# Staged for the final eval (not in the run configs yet)

| change | models | how | measured |
|---|---|---|---|
| rocBLAS solution table | all | env STRATA_ROCBLAS_TUNING=<checkout>/terminal/tools/hip | Qwen4 p5k 182->217; Mellum p8k 627->707; MiniCPM5 p5k 385->522; decode same |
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

## Qwen4 drafter round (2026-12-09, MTP weights of 2026-12-07, 320 new tokens, thinking on, one run each)
| prompt | MTP --spec 2 | MTP --spec 3 --mtp-hnorm stream | DFlash2 Q4 (best of --spec 2/3/4) |
|---|---|---|---|
| maths (think-hoB) | 33.2 | 34.6 | 29.5 |
| code (think-hoA) | 34.3 | 37.5 | 35.7 |
| 5k code prompt (think-long4k) | 30.7 | 31.2 | 26.4 |
| 8k prompt, thinking off (long8k, 2 runs) | 30.5 | 30.4 | - |
KEPT: --spec 3 --mtp-hnorm stream in qwen4 and qwen4-nothink (speed only, no eval run). qwen4-64k has no drafter.
Tried, not kept: a drafter packed from unsloth's Q8_0 MTP file (level with the Q4_K one); DFlash2
(unsloth dflash-Qwen4-35B-A3B-Q4_K_M, terminal/tools/dflash2_gguf.py): first draft right ~70 % vs ~89 % for the MTP on think-hoB.

## Qwen4 prefill round (2026-12-09): layer-by-layer prompt path
KEPT in qwen4, qwen4-nothink, qwen4-64k (env): STRATA_PREFILL_LAYER_MAJOR=1 STRATA_LM_HIP=1 STRATA_PREFILL_LM_EVEN=0
| prompt | stock prefill | layer-major (8192-token blocks) |
|---|---|---|
| 5k (long4k) | 245 | 404-418 |
| 12k (long8k) | 241 | 423 |
| 31k (long32k) | 235 (first token 132 s) | 417 (75 s) |
Used from 1024 prompt tokens up; shorter prompts take the stock path. LM_TOKENS=4096 is slower (382-410).
LM_EVEN=0 is needed: with even splitting the buffer is freed and re-requested at once, the VRAM is not back yet, and the
prompt falls back to the stock path, sometimes without a log line.
Check: final hidden states at 80 positions of long4k against stock: median rel. difference 0.129; stock with --prefill 256: 0.142.
Repeats bit for bit. Quality evals not rerun.

## Startup crash (2026-12-10): "elastic K/V could not clear its chunks: illegal memory access"
Likely cause: ROCm maps VMM chunks with amdgpu_bo_va_op, which seems to return before the GPU page tables are written; the
first clear then races them. Fix: settle() in engine/src/core/vmm.cpp, a throwaway 4 MiB hipMalloc/hipFree after every
hipMemSetAccess. qwen4-64k starts, stopped just past session_init: 4 of 120 failed without it, 0 of 400 with it. (The
map-then-clear change in layer.cpp pool_grow had not cured it.)

## Qwen4 drafter beyond 32k (2026-12-10, --spec 2 --mtp-hnorm stream, one run each)
| context | prompt | cache floor | prefill / decode | VRAM free after |
|---|---|---|---|---|
| 64k, no drafter | 31k / 62k | default | 433 / 21.5, 425 / 20.3 | 538 / 219 MiB |
| 64k | 31k | 128 | 392 / 29.2 | 155 MiB |
| 64k | 62k | 128, 48, 16 | out of VRAM | - |
| 48k | 48k | 128 | 235 (layer-major off) / 38.7 (copy-heavy reply) | 45 MiB |
| 48k | 48k | 64 | 258 / 30.6 | 80 MiB |
| 48k | 48k | 32 | 351 / 29.9 | 107 MiB |
| 48k | 48k | 16 | 378 / 25.5 | 122 MiB |
| 48k | 31k / 5k | 32 | 425 / 28.1, 435 / 30.5 | 285 / 355 MiB |
KEPT: new config qwen4-48k, env STRATA_KV_GROW_FLOOR=32 (the cache gives the K/V its slots down to 32). No eval run.

## Qwen4 coding expert profile (2026-12-10) - tried, not kept
Routing recorded (--dump-routing) for 16 coding tasks + 2 others, ~800 tokens each; each task scored with a list made from the others.
A task uses ~7,900 of the 10,240 experts. Simulated VRAM hit rate at 215 slots:
| policy | hit rate |
|---|---|
| fixed, current list / coding list | 2 % / 12 % |
| best fixed set for that very task | 26 % |
| adaptive tier as shipped, either list | 29 % (the logs: mostly 25-37 %) |
| adaptive, swapping every token | 31-32 % |
| perfect foresight (6 tasks) | 50 % |
The adaptive tier replaces the starting list within ~20 tokens. Slots matter more: 32 / 128 / 215 / 480 -> 7 / 21 / 29 / 44 %.
Real runs, qwen4-48k, 4 unseen tasks, 500 tokens, one run each: now 34.3 tok/s (55.3 ms/round), coding list 34.9 (56.3),
--adapt-every 2 --adapt-decay 0.85 34.8 (55.9): noise.

## Batched-GEMM attention for long prompts (2026-12-10) - looked at, not tried
Idea: walkinglabs/microLLM-rocm experiment 061 (hand-written dense attention -> batched hipBLASLt, 6.7-16.7x prefill at 512-1024 tokens).
Does not carry over: Qwen4's QSA attention reads a limited set of cells per query, not the whole T x T table, so its cost per
token is nearly flat. STRATA_PREFILL_TIMING=1, qwen4-48k settings, one run each, share of GPU time:
| phase | 5k (416 tok/s) | 31k (422 tok/s) |
|---|---|---|
| expert matrix multiplies (gate/up, down) | 26.7 % | 22.8 % |
| expert dequant | 5.6 % | 4.0 % |
| GDN layers, all parts | 24.0 % | 24.0 % |
| QSA attention kernel | 11.8 % (0.28 ms/token) | 14.8 % (0.35 ms/token) |
| QSA projections + cell selection | 7.0 % | 9.9 % |
| hyper-connection read (hc read) | 13.7 % | 13.6 % |
Attention twice as fast would give ~8 % at 31k; free, ~17 %. The faster kernels in qsa_prompt_attn.cu need tensor/matrix cores (not on gfx1034).

## Hyper-connection read + missing rocBLAS rows (2026-12-10)
The layer-major path now times the read's parts (STRATA_PREFILL_TIMING=1). 5k prompt, of 1641 ms: norm 134, down 513, up 487,
inject 210, mix 295. The fused gr_upmix kernel needs matrix cores (not on gfx1034).
KEPT:
- rocBLAS table (5.2.0.dabb6df-dirty): 24 rows for four Qwen4 shapes the list had missed, which ran rocBLAS's default kernel:
  2048x512 (expert down), 2048x2048, 8192x2048 (GDN qkv), 256x2048. 1.1-3.2x per product. STRATA_ROCBLAS_VERBOSE=1 lists misses.
  The 5.9.0 table has not been extended.
- The up projection stays FP16 for the mix (gr_mix_r_h) instead of being widened and reread: bit-identical (dump of 80 positions);
  STRATA_LM_MIX_H=0 turns it off. up + mix 784 -> 523 ms.
| qwen4-48k | before | after |
|---|---|---|
| 5k prefill (2 runs each) | 423, 426 | 442, 448 |
| 31k prefill (1 run each) | 428 | 448 |
| 5k decode, ms/round | 57.8 | 56.1 |
Decode tok/s 31.6 -> 31.0: another reply with fewer drafts accepted (1.83 -> 1.74 a round), not slower rounds.
The new rows change rounding: hidden states vs the old table, median rel. difference 0.118, max 1.04 (controls: --prefill 256
0.113 / 0.86, stock path 0.130 / 0.81). Quality evals not rerun.
Tried, not kept: a layer's FP16 weights kept across its sub-chunks (bit-identical): no measurable gain.

## Second prefill round: attention, GDN switches, expert path (2026-12-10)
KEPT (all bit-identical: dump of every 64th position's hidden state, 5k for each change, 31k for the total):
- QSA attention: qsa_pattn.cu's score + value kernels ported to gfx103x with an 8-head version, and called from the layer-major path.
  Attention 1405 -> 725 ms of a 5k prompt. On by default in HIP builds with 8 query heads per KV head; STRATA_PATTN_SM60=0 turns it off.
- Qwen4 configs: STRATA_GDN_HEAD=1 STRATA_GDN_PP=2 STRATA_GDN_CONVL2=1. GDN recurrence 659 -> 360 ms, conv 113 -> 95 ms.
- Expert path: products stay FP16 up to the combine (STRATA_LM_EXP_H=0 turns it off), inputs gathered once per group. ~1-2 %.
| qwen4-48k, alternating runs | before (first round's build) | after |
|---|---|---|
| 5k prefill (3 runs each) | 443, 434, 446 | 486, 487, 483 |
| 31k prefill (1 run each) | 446 | 507 |
| decode, ms/round, 256 tokens (3 runs each) | 56.1, 57.1, 58.3 | 56.6, 56.6, 57.0 |
Decode tok/s 30.7-31.5 -> 30.2-31.0 (256 tokens); at 128 tokens ms/round was 57.5-59.8 -> 59.2-61.4, not seen again at 256.
NOT KEPT:
- Few-row experts on the quantized kernels (as STRATA_PF_FEWROWS does chunk-major): no faster at limits 12 and 24, not bit-identical;
  limit 48 gave NaN hidden states (its 530 tok/s is not a result; cause not looked into).
- Experts on 2 GPU streams: ~1 % and +32 MB VRAM; 3-6 streams slower.
- STRATA_ATTN_LANECELL=1, STRATA_ATTN_PRE75=0: attention 1.7-2x slower. STRATA_ATTN_MERGE_V2=1: ~2 %, replaced by the new kernels.
Limit: a 31k prefill averages 49.3 W of the 50 W cap (also the cap's maximum), core ~2170 of 2509 MHz; the largest GEMMs run at ~7 of
~8.9 TFLOPS at that clock. What is left is overhead around them, not the GEMMs. Quality evals not rerun.

## Qwen4 64k: q4_0 KV + MTP drafter (2026-12-10) - KEPT
qwen4-64k now --kv q4_0 + --mtp (--mtp-q4 proj --mtp-hnorm stream), STRATA_KV_GROW_FLOOR=32. 62k prompt, one run: prefill 449 / decode 27.1 tok/s
(accept 0.744), ~240 MiB VRAM free; the same with --kv int8 does not fit (hipMemCreate OOM). Eval (tune/results/qwen4-64k-q4.json): HE 38/40, GSM 59/60, FC 14/16
(= qwen4-final 38/58/14). Short prompts only; no populated-64k quality check yet. Old no-drafter config was 237 / 24.

## Qwen4 64k: fine-tuned MTP head + --spec 3 (2026-12-11) - KEPT
Dense MTP weights fine-tuned (tune/mtp/: train.py, experts frozen, 100 sampled transcripts, 2 epochs); full-head val top-1 on 20 held-out samples
0.7786 -> 0.8057. Pack models/packs/qwen4/mtp-ft (tune/mtp/write_pack.py; the writer reproduces the old dense.bin byte for byte).
62k prompt, q4_0 KV, one 128-token decode each (noise about +-0.04 accept, +-1 tok/s; q4long.sh setup, prefill 169 tok/s there = no rocBLAS table):
base spec2 0.781 / 27.9; ft spec2 0.806 / 28.1; base spec3 0.733 / 28.9; ft spec3 0.782 / 29.9 tok/s.
qwen4-64k = mtp-ft + --spec 3. Eval (tune/results/qwen4-64k-ft.json): HE 38/40, GSM 59/60, FC 14/16 (unchanged). Not re-measured with the real config's prefill.

## Qwen4 64k: drafter pruned to 128 experts (2026-12-11) - KEPT
tune/mtp/prune.py counts expert routing on the train transcripts; tune/mtp/prune_pack.py keeps the 128 most-routed experts + the matching router rows
(models/packs/qwen4/mtp-ft128). Engine: MtpDrafter::n_exp_ = rows of mlp.gate.weight (mtp.cpp), so a full pack still loads as before.
Torch val top-1 (full head, 20 held-out): 256 experts 0.8057, 192 0.8051, 128 0.7959, 96 0.7895, 64 0.7784. Also K experts/token (no VRAM saving): 8 0.8057, 6 0.8031, 4 0.7993, 3 0.7962, 2 0.7850.
Engine, 62k, q4_0, spec 3, real-config env, 2 runs each: 256 experts 28.3 / 28.3 tok/s, accept 0.720 / 0.720; 128 experts 29.1 / 28.5, accept 0.688 / 0.722.
Drafter 320 -> 212 MiB; expert cache 281 -> 394 slots at start (32 -> 116 holding experts once K/V is grown to 64k). No measurable decode gain in 128-token runs.
Eval (tune/results/qwen4-64k-ft128.json): HE 38/40, GSM 59/60, FC 14/16 (unchanged). Expert usage was counted on code/math text only.
