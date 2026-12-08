---
license: apache-2.0
base_model: openbmb/MiniCPM5-15B-A2.5B
tags: [gguf, imatrix, iq3_m, moe, amd, rdna2, ministrata]
---
# MiniCPM5-15B-A2.5B - IQ3_M (imatrix) GGUF

IQ3_M quant (3.55 bpw) of [openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B), quantized from
OpenBMB's Q8_0 with [bartowski's importance matrix](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF). Hybrid
thinking / no-thinking model. Made for **ministrata-1034** (4 GB RDNA2 laptop GPU: RX 6500M / gfx1034).

| file | size | sha256 |
|---|---|---|
| MiniCPM5-15B-A2.5B-IQ3_M-imat.gguf | 6.67 GB | d281f1a2b22a1172e313faa01827c403b650d6c8ac22c8ee6d74ec2a768d5e08 |

Measured on RX 6500M 4 GB + Ryzen 5 7535HS, 14 GB RAM (PolyStrata engine, 64k context): prefill 515 tok/s / decode 39 tok/s at
5k tokens; 333 / 32 at 28k. Short evals (40 HumanEval, 60 GSM8K, 16 tool calls): thinking 37 / 59 / 16, no thinking 39 / 58 / 15.

License: Apache-2.0, as the base model.
