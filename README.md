# ministrata-1034

Local LLM serving tuned for a **4 GB RDNA2 laptop GPU** (Radeon RX 6500M, `gfx1034`) with 14-16 GB of system RAM.
Mixture-of-experts models whose weights don't fit in VRAM stream their experts from RAM; the engines are
[PolyStrata / Strata](docs/POLYSTRATA-README.md) with gfx1034-specific kernels and tuning on top.

One command starts an OpenAI-compatible server (`/v1/chat/completions`, tool calls, streaming) for one of these:


| Profile | Model | Quantization | Context | Prefill (tok/s) | Decode (tok/s) |
|:--|:--|:--:|--:|--:|--:|
| `qwen4` | Qwen4 35B-A3B · Thinking · MTP | IQ2_S | 32k | ~240 | 32–40 |
| `qwen4-nothink` | Qwen4 35B-A3B · No Thinking · MTP | IQ2_S | 32k | ~240 | 32–40 |
| `qwen4-64k` | Qwen4 35B-A3B · No Drafter | IQ2_S | 64k | 237 | 24* |
| `mellum-instruct` | Mellum 2.1 12B-A2.5B · Instruct-MTP | IQ3_M | 64k | 591 / 477 | 56 / 48 |
| `mellum-think` | Mellum 2.1 12B-A2.5B · Thinking-MTP | Q3_K_M | 64k | 587 / 472 | 55 / 51 |
| `minicpm5` | MiniCPM5 15B-A2.5B · Thinking | IQ3_M | 64k | 515 / 333 | 39 / 32 |
| `minicpm5-nothink` | MiniCPM5 15B-A2.5B · No Thinking | IQ3_M | 64k | 515 / 333 | 39 / 32 |

Quality checks (40 HumanEval / 60 GSM8K / 16 tool-call prompts) are in `tune/results/`; every default
here passed them before it became a default.

## Install

Needs: Linux, ROCm (HIP + rocBLAS; tested with ROCm 10.3 / rocBLAS 5.9.0), python3 with venv, curl, cmake + ninja
(or let the venv install them), your user in the `render` and `video` groups, ~60 GB of disk for all models.

```bash
git clone <this repo> ministrata-1034 && cd ministrata-1034
./install.sh                          # venv + both engines + all models (~54 GB)
./install.sh --models mellum,minicpm5 # or just some (mellum-instruct, mellum-think, minicpm5, qwen4)
```

`install.sh` is safe to re-run: downloads resume and are checked (sha256 / size), builds are incremental.
It also rewrites the run configs (`terminal/strata-*.json`) to point at wherever you cloned the repo.

## Run

```bash
ministrata                      # pick from a menu
ministrata qwen4                # or by name (ministrata --list)
ministrata mellum --port 8081   # other port; --host 127.0.0.1 to keep it local
ministrata -n minicpm5          # dry run: show the command
```

One model at a time (4 GB card). All per-model settings - context, KV format, kernel switches, VRAM reserve,
drafter - live in `terminal/strata-<name>.json`; `ministrata` only picks one.

## What was changed for gfx1034

- **sdot4 for gfx1033-1036** (`engine/include/strata/hip_compat/intrinsics.hpp`): dp4a fell back to a byte loop on
  gfx1034. Bit-exact; dense mmvq 1.6-2.3x, decode +18-32 % on every model.
- **FP16 prompt GEMMs on gfx1034** (`arch_defaults.hpp`): Qwen4 prefill +25-30 %.
- **rocBLAS solution table** (`terminal/tools/hip/gfx1034-rocblas-*.txt`, via `STRATA_ROCBLAS_TUNING`): prefill +12-37 %.
- **Fused flash-attention prefill** (`engine/src/poly/hip_fa_prefill.cuh`) and split-K decode attention, templated for
  head dim 128 and GQA group 8/16: Mellum 61k prefill 190 -> 445 tok/s.
- **Qwen4 MTP drafter** built from the GGUF's own `blk.40` (`terminal/tools/mtp_rt_gguf.py`): decode 28 -> 40 tok/s.
- Few-row prompt experts on the quantized kernels (`STRATA_PF_FEWROWS`, kFewRows 24): Qwen4 prefill +16 %.
- Ports: MiniCPM5 (`minicpm5_moe` on the Laguna engine, tool-call dialect), Qwen4 GSQ-RCO fused-tensor GGUFs.

Tuning notes and every measurement: `tune/pending-defaults.md`, `docs/PORT-NOTES.md`.

## rocBLAS tuning table

The table is only valid for the rocBLAS build it was made with (its name carries the version). On another rocBLAS the
engine ignores it - everything still works, prompt processing is ~12-37 % slower. To regenerate it, build
`tune_rocblas` (`cmake --build terminal/build-q4lite --target tune_rocblas`) and see `engine/src/prefill/rocblas_tuning.hpp`.

## Models

Downloaded by `install.sh` from Hugging Face (`models.manifest.json`):
- Qwen4: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (IQ2_S + n-gram table)
- Mellum Thinking: `mradermacher/Mellum2.1-12B-A2.5B-Thinking-MTP-GGUF` (Q3_K_M)
- Mellum Instruct IQ3_M and MiniCPM5 IQ3_M: made for this project, `jerrimu/Mellum2.1-Instruct-IQ3`,
  `jerrimu/MiniCPM5-15B-A2.5B-IQ3`

Each model keeps its own license (Apache-2.0 for Mellum and MiniCPM5; see the Qwen4 repo for Qwen4).

## Credits

Engine: [PolyStrata](https://github.com/simplexai-labs/PolyStrata) / [Strata](https://github.com/Niko1221/Strata) -
their README is kept in `docs/POLYSTRATA-README.md`. Third-party code under `engine/third_party/` keeps its own licenses.
