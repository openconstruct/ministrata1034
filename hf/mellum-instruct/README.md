---
license: apache-2.0
base_model: JetBrains/Mellum2.1-12B-A2.5B-Instruct-MTP
tags: [gguf, imatrix, iq3_m, moe, code, amd, rdna2, ministrata]
---
# Mellum2.1-12B-A2.5B-Instruct-MTP - IQ3_M (code imatrix) GGUF

IQ3_M quant of [JetBrains/Mellum2.1-12B-A2.5B-Instruct-MTP](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Instruct-MTP),
with an importance matrix computed on code-focused calibration text (400 chunks). The in-file MTP layer is kept, so engines
that support it can draft with it. Made for **ministrata-1034** (4 GB RDNA2 laptop GPU: RX 6500M / gfx1034).

| file | size | sha256 |
|---|---|---|
| Mellum2.1-Instruct-MTP-IQ3_M-imat.gguf | 6.22 GB | ac0bc80b5826f3da57065d11759cf2e64a329a90ce98605381d18683618bbfab |
| imatrix-mellum21-instruct-code.gguf (the imatrix used) | 82 MB | cfad2daec9adb417fe2bdae0a6487e41e512e25f830ccf1a356fe6fb4213845c |

Measured on RX 6500M 4 GB + Ryzen 5 7535HS, 14 GB RAM (PolyStrata engine, 64k context):
prefill 591 tok/s / decode 56 tok/s at 32k tokens; 477 / 48 at 61k. Short evals (40 HumanEval, 60 GSM8K, 16 tool calls): 37 / 58 / 16.

License: Apache-2.0, as the base model.
