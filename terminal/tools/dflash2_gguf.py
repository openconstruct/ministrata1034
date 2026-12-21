#!/usr/bin/env python3
"""tools/dflash2_gguf.py - a llama.cpp DFlash2 drafter GGUF (general.architecture "dflash") -> the engine's DF2P pack (see dflash2_pack.py).

    python tools/dflash2_gguf.py models/qwen4/dflash-Qwen4-35B-A3B-Q4_K_M.gguf models/packs/qwen4/dflash2-q4.pack [--matrices q8_0|q4_0] [--selector bf16|q4_0]

The engine runs Q8_0 or Q4_0 matrices, not K-quants, so the file's tensors are dequantized and quantized again.  q8_0 (default) keeps a Q4_K
file's values almost exactly; q4_0 is half the size and a second lossy step.  The selector codebooks: bf16 (default) or Q4_0 rows.
GGUF -> engine: target_layers are llama.cpp's "input of layer n" = the output of layer n - 1, which is what the engine taps (the original
config.json of RadixArk/Qwen4-35B-A3B-Dflash2 says 19,23,27,31,35 where the GGUF says 20,24,28,32,36).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_reader as G  # noqa: E402
import strata_quants as SQ  # noqa: E402
import struct  # noqa: E402
from dflash2_pack import quant_q4_0, quant_q8_0  # noqa: E402


def bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("out")
    ap.add_argument("--matrices", choices=["q8_0", "q4_0"], default="q8_0")
    ap.add_argument("--selector", choices=["bf16", "q4_0"], default="bf16")
    a = ap.parse_args()
    g = G.GGUFFile(Path(a.gguf))
    md = g.metadata
    if md.get("general.architecture") != "dflash":
        sys.exit(f"{a.gguf}: architecture {md.get('general.architecture')!r}, not a dflash drafter")
    d = {k[len("dflash."):]: v for k, v in md.items() if k.startswith("dflash.")}
    if d["attention.head_count"] * d["attention.key_length"] != d["embedding_length"] or float(d.get("logit_scale", 1.0)) != 1.0:
        sys.exit("a drafter shape this converter does not know")
    T = {t.name: t for t in g.tensors}
    mm = np.memmap(a.gguf, dtype=np.uint8, mode="r")
    used = set()

    def get(name):
        t = T[name]
        used.add(name)
        raw = np.asarray(mm[g.data_start + t.offset:g.data_start + t.offset + t.expected_bytes()])
        return SQ.dequantize(raw, t.type_name).astype(np.float32).reshape(-1, int(t.shape[0]))   # rows = outputs

    items = []   # (name, dtype, rows, cols, bytes)

    def mat(src, dst):
        w = get(src)
        items.append((dst, a.matrices, *w.shape, (quant_q8_0 if a.matrices == "q8_0" else quant_q4_0)(w)))

    def vec(src, dst):
        w = get(src)
        items.append((dst, "f32", *w.shape, w.tobytes()))

    mat("fc.weight", "fc.weight")
    vec("enc.output_norm.weight", "hidden_norm.weight")
    vec("output_norm.weight", "norm.weight")
    for l in range(d["block_count"]):
        b, p = f"blk.{l}.", f"layers.{l}."
        for s, t in (("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"), ("attn_v", "self_attn.v_proj"), ("attn_output", "self_attn.o_proj"),
                     ("ffn_gate", "mlp.gate_proj"), ("ffn_up", "mlp.up_proj"), ("ffn_down", "mlp.down_proj"),
                     ("attn_conv_proj", "attention_conv.kernel_projection"), ("ffn_conv_proj", "mlp_conv.kernel_projection")):
            mat(b + s + ".weight", p + t + ".weight")
        for s, t in (("attn_norm", "input_layernorm"), ("ffn_norm", "post_attention_layernorm"), ("attn_q_norm", "self_attn.q_norm"), ("attn_k_norm", "self_attn.k_norm")):
            vec(b + s + ".weight", p + t + ".weight")
        vec(b + "attn_conv_base", p + "attention_conv.base_kernel")
        vec(b + "ffn_conv_base", p + "mlp_conv.base_kernel")
    mat("selector_hidden.weight", "candidate_selector.hidden_projection.weight")
    for n in ("predecessor", "successor"):
        w = get(f"selector_{n}.weight")
        items.append((f"candidate_selector.{n}_codebook", a.selector, *w.shape, bf16(w) if a.selector == "bf16" else quant_q4_0(w)))
        vocab = w.shape[0]
    left = set(T) - used
    if left:
        sys.exit(f"tensors this converter does not know: {sorted(left)}")

    cfg = {"hidden": d["embedding_length"], "layers": d["block_count"], "heads": d["attention.head_count"], "kv_heads": d["attention.head_count_kv"],
           "head_dim": d["attention.key_length"], "inter": d["feed_forward_length"], "window": d["attention.sliding_window"],
           "rope_theta": int(d["rope.freq_base"]), "eps": "%.3g" % d["attention.layer_norm_rms_epsilon"], "block": d["block_size"],
           "conv_group": d["conv_group_size"], "conv_kernel": d["conv_kernel_size"], "mask_token": md["tokenizer.ggml.mask_token_id"],
           "rank": d["selector_rank"], "top_k": d["selector_top_k"], "taps": ",".join(str(x - 1) for x in d["target_layers"]), "vocab": vocab,
           "causal": int(bool(d.get("attention.causal", False))), "source": Path(a.gguf).name}
    lines, off, offs = [f"cfg {k} {v}" for k, v in cfg.items()], 0, []
    for name, dt, r, c, b in items:
        off = (off + 255) & ~255
        offs.append(off)
        lines.append(f"t {name} {dt} {r} {c} {off} {len(b)}")
        off += len(b)
    js = ("\n".join(lines + ["end"]) + "\n").encode()
    js += b" " * ((-(len(js) + 12)) % 4096)
    with open(a.out, "wb") as o:
        o.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
        base = o.tell()
        for at, it in zip(offs, items):
            o.seek(base + at)
            o.write(it[4])
    print("\n".join(lines[:len(cfg)]))
    print(f"wrote {a.out}: {len(items)} tensors, {(base + off) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
