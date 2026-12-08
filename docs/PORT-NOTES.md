# mellum1034 — the combined PolyStrata tree (assembled 2026-11-25, Nova)

One tree: ~/ps's engine (proven stable on this card) + the fork's Mellum NextN/MTP
support, a fresh venv for Python deps only, and a build against the SYSTEM ROCm.

## What the port actually was

The fork (~/novalook) and ~/ps share an identical engine core: engine.cpp differs
by 4 lines (include order + factory line position), and ~/ps's engine.hpp is a
superset (it adds the Inkling passes virtuals). The engine's draft machinery —
block_layer_, draft_ auto-detection (engine.cpp:1726: block present and no
nextn.embed_tokens.weight tensor), the n_all loader — was already in ~/ps.
Only the Mellum architecture file lacked the draft block. So the port is
mellum.cpp + mellum.hpp only:

Base: ~/ps's mellum.cpp/hpp (per-layer query heads, separate full/window RoPE
counts, the MSCALE test hook). Added from the fork:

- `of_layer_opt()` — per-layer metadata reads that fall back instead of throwing
  past the trunk. ~/ps's loader died on blk.28 because heads_ was sized to the
  trunk and index 28 read garbage (the `[2304, -127500398592]` expected shape).
- load_geometry sizes heads_/swa_ to n_all = n_layer + (block_layer_ ? 1 : 0).
  Draft block heads: the file's value where it reaches, else the last trunk
  layer's. Draft block SWA: the pattern where the file extends it, else sliding
  (the converter's default for the MTP layer).
- `attn_store()` + `block_attend()`/`block_rows()` overrides — the engine's
  draft path entry points (base-class no-ops in engine.hpp:590).
- `w_norm_` — the file's expert_weights_norm now gates weight renormalization in
  route()/route_card() (was hard-coded on); expert_gating_func checked softmax.
- widest() takes the fork's form: max(max_head_ * head_dim_, 2 * n_embd_).
- serve/models.py: "mellum" registered in BACKENDS (was missing in ~/ps; this is
  why polystrata.py benchmark refused Mellum there).

The MTP block is shape-regular: blk.28.attn_q is [2304, 4096] = n_embd 2304,
32 heads x 128 — no eh_proj/embed tensors in these GGUFs, which is exactly the
case the engine's draft_ auto-detection handles.

NOT ported: the fork's engine (identical anyway) and its scalar-heads mellum
variant (~/ps's per-layer handling is strictly more general).

## Layout

- engine/ — ~/ps source with the merged mellum.cpp/hpp (inkling2.cu keeps ~/ps's
  gfx1034 __ldcs/__ldcg shim).
- terminal/ — ~/ps serve stack, minus .venv and build dirs; new .venv with only
  Python deps (numpy, jinja2, regex, pyyaml, tqdm, requests).
- terminal/build-sys/ — where build-sysrocm.sh will put the binary.
- Configs: strata-mellum.json (baseline), strata-mellumxs.json,
  strata-mellumstatic.json — same tuning as ~/ps (prompt-batch 2048,
  expert-swaps 64, kv q8_0, 32k, BLAS_H16=16). Model files still live in ~/ps.
- lib_dirs in the configs says /opt/rocm/lib — VERIFY against the actual
  install layout at build time (build-sysrocm.sh probes /opt/rocm,
  /opt/rocm-*, /usr/lib/rocm and refuses to guess).

## After the all-clear

1. ./build-sysrocm.sh — if the ROCm is 10.3 and gfx1034 codegen fails or the
   binary misbehaves, the regress is the TheRock 7.13 route (wheels in a venv,
   like ~/ps) — the tree does not care which ROCm built it.
2. Smoke: baseline via ./run-mellum.sh — it must load and bench like ~/ps
   (decode ~40 fresh / ~36 @5.5k / ~28 @27k) before any MTP file is trusted.
3. XS + static: confirm the draft engages (mtp acceptance in the log), then the
   full quality eval (~/mellum-eval) against this tree.
4. Watch for the fork's crash signature — "expert upload: an illegal memory
   access" under sustained load. The engine core is shared, so if it reproduces
   here it is a shared bug the MTP workload triggers, not a fork bug; the
   baseline eval on ~/ps (41 min, clean) never exercised drafting.

Everything above was assembled without compiling or running anything, per
Jerry's hold while ROCm installs.
