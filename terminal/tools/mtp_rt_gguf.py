#!/usr/bin/env python3
"""tools/mtp_rt_gguf.py - the MTP draft layer's runtime files (what tools/mtp_rt.py writes) straight from a Qwen4 GGUF's
in-file MTP layer (blk.N.nextn.*, llama.cpp's newer qwen4exp converter, e.g. the GSQ-RCO files), for `strata --mtp DIR`.

    python tools/mtp_rt_gguf.py --gguf models/swift/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf --out models/packs/swift/mtp

The engine must be built for the file's geometry (STRATA_GEOMETRY, e.g. q4_lite for the 35B-A3B: 2048 wide, 256 experts of
512).  GGUF names -> the HF names the drafter reads (core/mtp.cpp):
  nextn.eh_proj [2N -> N]          fc_embedding (input columns 0..N-1) + fc_hidden (N..2N-1)   (--eh-order he swaps them)
  nextn.enorm / nextn.hnorm        pre_fc_norm_embedding / pre_fc_norm_hidden
  attn_q/k/v/output, q/k_norm      self_attn.{q,k,v,o}_proj, self_attn.{q,k}_norm
  hc_attn_down_inject              attn_hyper_connection.input_mix_weight_down (first rows) + block_inject_weight (last hc rows)
  hc_attn_up / hc_attn_norm        attn_hyper_connection.input_mix_weight_up / hc_norm           (hc_ffn_* -> mlp_hyper_connection)
  nextn.hc_head_down/up/norm       hyper_connection_mixer.*
  ffn_gate_inp / _shexp            mlp.gate / mlp.shared_expert_gate
  ffn_{gate,up,down}_shexp         mlp.shared_expert.{gate,up,down}_proj
  ffn_{gate,up,down}_exps          experts.bin: Q2_0 (error-minimising scale per 64 values, as tools/mtp_pack.py), blob layout
The GGUF's norms already carry GemmaRMSNorm's +1 (the main engine reads them as stored), so they are copied unchanged.
Quantized sources are dequantized first; the projections are Q8_0 (ggml reference), the rest BF16.  Drafts only: the
verify window decides every emitted token.
"""
from __future__ import annotations

import argparse
import mmap
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402
import strata_quants as SQ  # noqa: E402
from mtp_pack import q2_0  # noqa: E402
from mtp_rt import q8_0  # noqa: E402

Q8 = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
      "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
      "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"}


def bf16(x: np.ndarray) -> bytes:
    u = x.astype(np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return r.tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the shard holding blk.N.nextn.*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eh-order", choices=["eh", "he"], default="eh", help="eh_proj's input halves: embedding then hidden (default)")
    a = ap.parse_args()
    g = G.GGUFFile(Path(a.gguf))
    f = open(g.path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    md = g.metadata
    arch = md["general.architecture"]
    hc = int(md[f"{arch}.hyper_connection.count"])
    n_layer = int(md[f"{arch}.block_count"])
    L = n_layer - int(md.get(f"{arch}.nextn_predict_layers", 1))
    pre = f"blk.{L}."
    T = {t.name[len(pre):]: t for t in g.tensors if t.name.startswith(pre)}
    if "nextn.eh_proj.weight" not in T:
        print(f"{a.gguf}: no {pre}nextn.* tensors (no in-file MTP layer)", file=sys.stderr)
        return 2

    def floats(name: str) -> np.ndarray:
        t = T[name]
        raw = np.frombuffer(mm, dtype=np.uint8, count=t.expected_bytes(), offset=g.data_start + t.offset)
        v = SQ.dequantize(raw, t.type_name).astype(np.float32).reshape(-1)
        cols = int(t.shape[0])
        return v.reshape(-1, cols)            # rows = outputs, cols = inputs (GGUF ne0 = the input axis)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dense: list[tuple[str, np.ndarray, str]] = []

    eh = floats("nextn.eh_proj.weight")
    n = eh.shape[1] // 2
    e_half, h_half = (eh[:, :n], eh[:, n:]) if a.eh_order == "eh" else (eh[:, n:], eh[:, :n])
    dense += [("fc_embedding.weight", np.ascontiguousarray(e_half), "w"), ("fc_hidden.weight", np.ascontiguousarray(h_half), "w")]
    dense += [("pre_fc_norm_embedding.weight", floats("nextn.enorm.weight"), "n"),
              ("pre_fc_norm_hidden.weight", floats("nextn.hnorm.weight"), "n")]
    for src, dst in [("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj")]:
        dense.append((f"self_attn.{dst}.weight", floats(f"{src}.weight"), "w"))
    dense += [("self_attn.q_norm.weight", floats("attn_q_norm.weight"), "n"),
              ("self_attn.k_norm.weight", floats("attn_k_norm.weight"), "n")]
    for src, dst in [("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")]:
        di = floats(f"hc_{src}_down_inject.weight")
        dense += [(f"{dst}.input_mix_weight_down.weight", di[:-hc], "w"), (f"{dst}.block_inject_weight.weight", di[-hc:], "w"),
                  (f"{dst}.input_mix_weight_up.weight", floats(f"hc_{src}_up.weight"), "w"),
                  (f"{dst}.hc_norm.weight", floats(f"hc_{src}_norm.weight"), "n")]
    dense += [("hyper_connection_mixer.input_mix_weight_down.weight", floats("nextn.hc_head_down.weight"), "w"),
              ("hyper_connection_mixer.input_mix_weight_up.weight", floats("nextn.hc_head_up.weight"), "w"),
              ("hyper_connection_mixer.hc_norm.weight", floats("nextn.hc_head_norm.weight"), "n")]
    dense += [("mlp.gate.weight", floats("ffn_gate_inp.weight"), "w"),
              ("mlp.shared_expert_gate.weight", floats("ffn_gate_inp_shexp.weight"), "w")]
    for p in ("gate", "up", "down"):
        dense.append((f"mlp.shared_expert.{p}_proj.weight", floats(f"ffn_{p}_shexp.weight"), "w"))

    lines, off = [], 0
    with open(out / "dense.bin", "wb") as fo:
        for name, arr, what in dense:
            if what == "n":
                raw, kind, rows, cols = arr.astype(np.float32).tobytes(), "f32", 1, arr.size
            else:
                rows, cols = arr.shape
                raw, kind = (q8_0(arr), "q8_0") if name in Q8 else (bf16(arr), "bf16")
            pad = (-off) % 256
            fo.write(b"\0" * pad)
            off += pad
            fo.write(raw)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # experts: [E][FF rows][H] gate/up, [E][H rows][FF] down -> Q2_0 blobs (gate/up rows interleaved, codes then scales)
    tg, tu, td = T["ffn_gate_exps.weight"], T["ffn_up_exps.weight"], T["ffn_down_exps.weight"]
    H, FF, NE = int(tg.shape[0]), int(tg.shape[1]), int(tg.shape[2])
    blob = 3 * (H * FF * 18 // 64)

    def expert(t, e):
        per = t.expected_bytes() // NE
        raw = np.frombuffer(mm, dtype=np.uint8, count=per, offset=g.data_start + t.offset + e * per)
        return SQ.dequantize(raw, t.type_name).astype(np.float32)

    with open(out / "experts.bin", "wb") as fo:
        for e in range(NE):
            gate = q2_0(expert(tg, e).reshape(FF, H)).reshape(FF, H // 64, 18)
            up = q2_0(expert(tu, e).reshape(FF, H)).reshape(FF, H // 64, 18)
            dn = q2_0(expert(td, e).reshape(H, FF)).reshape(H, FF // 64, 18)
            inter = np.empty((2 * FF, H // 64, 18), dtype=np.uint8)
            inter[0::2], inter[1::2] = gate, up
            b = b"".join([inter[:, :, 2:].tobytes(), dn[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dn[:, :, :2].tobytes()])
            assert len(b) == blob, (len(b), blob)
            fo.write(b)
            if e % 32 == 31:
                print(f"  experts {e + 1}/{NE}", flush=True)
    print(f"{pre}: experts.bin {NE * blob} B ({NE} x {blob}), dense.bin {off} B, {len(lines)} tensors -> {out}")
    for l in lines:
        print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
