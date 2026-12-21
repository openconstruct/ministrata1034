# Swift 64k experiments, 2026-12-13

RX 6500M, ROCm 7.2.4, local rocBLAS 5.2.0.dabb6df-dirty (199 of 220 entries tuned).
The engine ran directly with the rendered profile. Each run started a fresh process. OS file cache and temperatures varied.

## Optional drafter

Run `./ministrata swift64k-ft` to use the full fine-tuned Qwen4 MTP pack from
`models/packs/swift/mtp-ft`. Use `./ministrata swift64k` for the original.
The Swift and Qwen4 stock MTP dense and expert files had identical SHA256 hashes.
Only the drafter path, label and log differ between the rendered profiles.

| Prompt | Generated | Stock TG | Fine-tuned TG |
|---|---:|---:|---:|
| think-hoA | 32 | 25.72 | 28.40 |
| think-hoA | 48 | 28.52 | 29.94 |
| think-hoB | 48 | 28.98, 29.31 | 30.46 |

Output token IDs matched within each row. Very short samples, no full quality or long-context validation.
The pruned 128-expert variant dropped to 26.07–26.67 on think-hoB and changed the output.
Stock with --spec-min-p 0.5 got 28.89 there.

## Longer inputs with stock drafter

On think-long4k (5069 tokens), warm stock reached 461.1 prefill and 30.56 TG for 256 outputs.
Spec 2 and 4 gave 28.86 and 26.32 TG. Eleven pool workers gave 23.99.
For 384 outputs stock gave 464.27 / 30.62. Pinned experts, 48 MiB layer-major margin and
0.24 PCIe share gave 465.11 / 32.64, but swapping during startup and a 61999-token result of
366.84 / 15.04 (256 outputs) ruled this out as a default. The corresponding long stock run was
stopped when the CPU reached 100 °C. No paired long-context conclusion.

## Reproduce short comparisons

```bash
./ministrata -n swift64k-ft
python3 tune/swift_bench.py think-hoA 48 ft base
python3 tune/swift_bench.py think-hoB 48 base ft
```

The benchmark waits for k10temp to fall to 68 °C and stops at 94 °C when that sensor is present.
These are local test precautions. The server is unchanged.

## TheRock 10.2.0

The 5.8.0.8faffed0f table loaded 220 rows with 200 custom solutions.
On think-long4k (5069 input, 48 output), Swift reached 444.35 prefill and 29.83 TG.
The full fine-tuned drafter reached 446.51 and 25.20, with 65.1% draft acceptance
versus 83.3% for stock. Keep stock as default. The earlier cold prefill measured
239.3 with 12.56 seconds spent staging experts. One cache-warming run reached
311.95 and 17.25 before the 444.35 result. CPU temperature interrupted other runs.

## Swift Q4_0 prompt attention on TheRock 10.2

The gfx1034 path now unpacks Q4_0 keys and values in the prompt kernels.
On the RX 6500M, qsa_pattn_parity passed 468 Q4_0 cases and 468 int8
cases with zero bit differences against the reference.

For think-long4k (5069 input, 48 output), warm runs in off/on/on/off order
gave the following rates in tokens per second. All output IDs matched.

| Prompt kernel | Prefill | Generation |
|---|---:|---:|
| Off | 462.69 | 25.17 |
| On | 507.88 | 25.85 |
| On | 507.34 | 25.23 |
| Off | 460.64 | 25.11 |

Mean prefill improved 10.0%. Separate instrumented runs measured attention
at 1827 ms before and 780 ms after. Generation varies with draft acceptance
and expert residency. This test establishes no reliable generation gain.
The 96-output cache experiment stopped at 94 °C and is excluded.

```bash
terminal/.venv/bin/ninja -C terminal/build-q4lite -j1 qsa_pattn_parity
terminal/build-q4lite/qsa_pattn_parity --q4
terminal/build-q4lite/qsa_pattn_parity
python3 tune/swift_bench.py think-long4k 48 STRATA_PATTN_SM60=0 base base STRATA_PATTN_SM60=0
```

On think-hoB (78 input, 48 output) the stock VRAM reserve gave 29.64 and
29.62 TG. With --vram-reserve-mib 576 the CPU pool took 31.6–32.0 ms
per round instead of 33.9–34.6, but draft acceptance varied and more
experts were swapped. TG was 27.91 and 30.98. Keep the stock reserve.
