"""Write a fine-tuned (or the original) MTP dense set into an engine pack dir, using the existing pack's dense.txt layout.

  write_pack.py --base models/packs/swift/mtp --out DIR [--ft tune/mtp/data/ft.pt]   (no --ft: re-derive from the GGUF, for a byte check)
experts.bin is copied unchanged (the fine-tune froze the experts)."""
import argparse, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "terminal/tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mtp_rt_gguf as R
import torch
import model as M

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--out", required=True); ap.add_argument("--ft")
ap.add_argument("--eh-order", default="eh")
a = ap.parse_args()
base, out = Path(a.base), Path(a.out)
HC = 4
if a.ft:
    sd = {k: v.numpy() for k, v in torch.load(a.ft, map_location="cpu").items()}
else:
    g = M.Gguf(); f = lambda n: g.floats("blk.40." + n)
    sd = {"eh": f("nextn.eh_proj.weight"), "enorm": f("nextn.enorm.weight"), "hnorm": f("nextn.hnorm.weight"),
          "wq": f("attn_q.weight"), "wk": f("attn_k.weight"), "wv": f("attn_v.weight"), "wo": f("attn_output.weight"),
          "qn": f("attn_q_norm.weight"), "kn": f("attn_k_norm.weight"),
          "head_down": f("nextn.hc_head_down.weight"), "head_up": f("nextn.hc_head_up.weight"), "head_norm": f("nextn.hc_head_norm.weight"),
          "router": f("ffn_gate_inp.weight"), "sh_gate_w": f("ffn_gate_inp_shexp.weight"),
          "sh_g": f("ffn_gate_shexp.weight"), "sh_u": f("ffn_up_shexp.weight"), "sh_d": f("ffn_down_shexp.weight")}
    for p in ("attn", "ffn"):
        di = f(f"hc_{p}_down_inject.weight")
        sd[f"{p}_down"], sd[f"{p}_inj"] = di[:-HC], di[-HC:]
        sd[f"{p}_up"] = f(f"hc_{p}_up.weight"); sd[f"{p}_norm"] = f(f"hc_{p}_norm.weight")
n = sd["eh"].shape[1] // 2
eh_a, eh_b = sd["eh"][:, :n], sd["eh"][:, n:]
e_half, h_half = (eh_a, eh_b) if a.eh_order == "eh" else (eh_b, eh_a)
src = {"fc_embedding.weight": e_half, "fc_hidden.weight": h_half,
       "pre_fc_norm_embedding.weight": sd["enorm"], "pre_fc_norm_hidden.weight": sd["hnorm"],
       "self_attn.q_proj.weight": sd["wq"], "self_attn.k_proj.weight": sd["wk"], "self_attn.v_proj.weight": sd["wv"],
       "self_attn.o_proj.weight": sd["wo"], "self_attn.q_norm.weight": sd["qn"], "self_attn.k_norm.weight": sd["kn"],
       "hyper_connection_mixer.input_mix_weight_down.weight": sd["head_down"],
       "hyper_connection_mixer.input_mix_weight_up.weight": sd["head_up"],
       "hyper_connection_mixer.hc_norm.weight": sd["head_norm"],
       "mlp.gate.weight": sd["router"], "mlp.shared_expert_gate.weight": sd["sh_gate_w"],
       "mlp.shared_expert.gate_proj.weight": sd["sh_g"], "mlp.shared_expert.up_proj.weight": sd["sh_u"],
       "mlp.shared_expert.down_proj.weight": sd["sh_d"]}
for p, dst in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
    src[f"{dst}.input_mix_weight_down.weight"] = sd[f"{p}_down"]; src[f"{dst}.block_inject_weight.weight"] = sd[f"{p}_inj"]
    src[f"{dst}.input_mix_weight_up.weight"] = sd[f"{p}_up"]; src[f"{dst}.hc_norm.weight"] = sd[f"{p}_norm"]
out.mkdir(parents=True, exist_ok=True)
buf = bytearray((base / "dense.bin").stat().st_size)
for line in (base / "dense.txt").read_text().splitlines():
    name, kind, rows, cols, off, nb = line.split(); rows, cols, off, nb = int(rows), int(cols), int(off), int(nb)
    arr = np.ascontiguousarray(src[name]).astype(np.float32)
    if kind == "f32": raw = arr.reshape(-1).tobytes()
    else:
        arr = arr.reshape(rows, cols)
        raw = bytes(R.q8_0(arr)) if kind == "q8_0" else R.bf16(arr)
    assert len(raw) == nb, (name, len(raw), nb)
    buf[off:off + nb] = raw
(out / "dense.bin").write_bytes(buf)
shutil.copy(base / "dense.txt", out / "dense.txt")
if not (out / "experts.bin").exists(): shutil.copy(base / "experts.bin", out / "experts.bin")
print("wrote", out)
