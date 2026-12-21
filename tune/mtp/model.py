"""tune/mtp/model.py - the Qwen4 MTP draft layer in torch (CPU), after llama_model_qwen4exp::graph_mtp (qwen4exp.cpp).

Weights: the GGUF's blk.40.* (dequantized) for everything but the routed experts, which come from the engine's own
pack (models/packs/swift/mtp/experts.bin, Q2_0) so the forward sees what the engine runs.  Cell i pairs the main
model's final residual R_i (hc*n_embd) with token t_{i+1}; its output predicts t_{i+2}.  Dense causal attention."""
import mmap, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
import gguf_reader as G  # noqa: E402
import strata_quants as SQ  # noqa: E402

GGUF1 = ROOT / "models/swift/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
PACK = ROOT / "models/packs/swift/mtp"
N, HC, NH, NKV, HD, NROT, NE, FF, K = 2048, 4, 16, 2, 256, 64, 256, 512, 8
EPS = 9.999999974752427e-07
ROPE_BASE = 1.0e7
DATA = ROOT / "tune/mtp/data"


class Gguf:
    def __init__(self, path=GGUF1):
        self.g = G.GGUFFile(Path(path))
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.T = {t.name: t for t in self.g.tensors}

    def raw(self, name, off=0, nbytes=None):
        t = self.T[name]
        return np.frombuffer(self.mm, dtype=np.uint8, count=nbytes or t.expected_bytes(), offset=self.g.data_start + t.offset + off)

    def floats(self, name):
        t = self.T[name]
        v = SQ.dequantize(self.raw(name), t.type_name).astype(np.float32).reshape(-1)
        return v.reshape(-1, int(t.shape[0]))   # rows = outputs

    def embed(self, ids):   # token_embd is BF16 [vocab][2048]
        t = self.T["token_embd.weight"]; out = np.empty((len(ids), N), np.float32)
        for j, i in enumerate(ids):
            b = self.raw("token_embd.weight", int(i) * N * 2, N * 2).view(np.uint16).astype(np.uint32) << 16
            out[j] = b.view(np.float32)
        return out


def load_experts():
    """experts.bin (Q2_0, engine blob layout) -> bf16 gate/up [E,FF,N], down [E,N,FF]"""
    nb_in, nb_ff = N // 64, FF // 64
    cg = 2 * FF * nb_in * 16; cd = N * nb_ff * 16; sg = 2 * FF * nb_in * 2; sd = N * nb_ff * 2
    blob = cg + cd + sg + sd
    raw = np.memmap(PACK / "experts.bin", dtype=np.uint8, mode="r")
    assert raw.size == NE * blob, (raw.size, NE * blob)
    gate = torch.empty(NE, FF, N, dtype=torch.bfloat16); up = torch.empty_like(gate); down = torch.empty(NE, N, FF, dtype=torch.bfloat16)

    def deq(codes, scales, rows, nb):
        c = codes.reshape(rows, nb, 16)
        q = np.stack([(c >> (2 * s)) & 3 for s in range(4)], axis=-1).reshape(rows, nb, 64).astype(np.float32) - 1.0
        d = scales.view(np.float16).astype(np.float32).reshape(rows, nb, 1)
        return torch.from_numpy((q * d).reshape(rows, nb * 64))
    for e in range(NE):
        b = np.asarray(raw[e * blob:(e + 1) * blob])
        inter = deq(b[:cg], b[cg + cd:cg + cd + sg], 2 * FF, nb_in)
        gate[e], up[e] = inter[0::2].bfloat16(), inter[1::2].bfloat16()
        down[e] = deq(b[cg:cg + cd], b[cg + cd + sg:], N, nb_ff).bfloat16()
    return gate, up, down


def load_experts_gguf(g):
    """the GGUF's own (Q4_K) experts, bf16 - what the engine's 2-bit pack was made from"""
    def get(name, rows, cols):
        t = g.T[name]; per = t.expected_bytes() // NE; out = torch.empty(NE, rows, cols, dtype=torch.bfloat16)
        for e in range(NE):
            out[e] = torch.from_numpy(SQ.dequantize(g.raw(name, e * per, per), t.type_name).reshape(rows, cols)).bfloat16()
        return out
    return get("blk.40.ffn_gate_exps.weight", FF, N), get("blk.40.ffn_up_exps.weight", FF, N), get("blk.40.ffn_down_exps.weight", N, FF)


def load_output_head(g):
    """output.weight (Q5_K [2048 in, 248320 out]) -> fp16 [vocab, 2048], cached"""
    cache = DATA / "output_fp16.npy"
    if cache.exists():
        return torch.from_numpy(np.load(cache, mmap_mode="r").copy())
    t = g.T["output.weight"]; V = int(t.shape[1]); per = t.expected_bytes() // V
    out = np.empty((V, N), np.float16)
    for r0 in range(0, V, 8192):
        r1 = min(V, r0 + 8192)
        out[r0:r1] = SQ.dequantize(g.raw("output.weight", r0 * per, (r1 - r0) * per), t.type_name).reshape(r1 - r0, N).astype(np.float16)
    np.save(cache, out)
    return torch.from_numpy(out)


def rms(x, w=None, eps=EPS):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def rope(x, pos):   # x [..., T, heads, HD]; neox pairs (j, j+NROT/2) on the first NROT dims
    half = NROT // 2
    inv = ROPE_BASE ** (-torch.arange(0, half, dtype=torch.float32) * 2 / NROT)
    ang = pos.float()[:, None] * inv[None]                        # [T, half]
    cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
    a, b = x[..., :half], x[..., half:NROT]
    return torch.cat([a * cos - b * sin, b * cos + a * sin, x[..., NROT:]], -1)


class Mtp(nn.Module):
    def __init__(self, g, experts):
        super().__init__()
        P = lambda a: nn.Parameter(torch.from_numpy(np.ascontiguousarray(a)).float())
        self.eh = P(g.floats("blk.40.nextn.eh_proj.weight"))                  # [2048, 4096]
        self.enorm = P(g.floats("blk.40.nextn.enorm.weight").reshape(-1))
        self.hnorm = P(g.floats("blk.40.nextn.hnorm.weight").reshape(-1))
        self.wq = P(g.floats("blk.40.attn_q.weight")); self.wk = P(g.floats("blk.40.attn_k.weight"))
        self.wv = P(g.floats("blk.40.attn_v.weight")); self.wo = P(g.floats("blk.40.attn_output.weight"))
        self.qn = P(g.floats("blk.40.attn_q_norm.weight").reshape(-1)); self.kn = P(g.floats("blk.40.attn_k_norm.weight").reshape(-1))
        for p in ("attn", "ffn"):
            di = g.floats(f"blk.40.hc_{p}_down_inject.weight")                  # [260, 8192]
            setattr(self, f"{p}_down", P(di[:-HC])); setattr(self, f"{p}_inj", P(di[-HC:]))
            setattr(self, f"{p}_up", P(g.floats(f"blk.40.hc_{p}_up.weight")))
            setattr(self, f"{p}_norm", P(g.floats(f"blk.40.hc_{p}_norm.weight").reshape(-1)))
        self.head_down = P(g.floats("blk.40.nextn.hc_head_down.weight")); self.head_up = P(g.floats("blk.40.nextn.hc_head_up.weight"))
        self.head_norm = P(g.floats("blk.40.nextn.hc_head_norm.weight").reshape(-1))
        self.router = P(g.floats("blk.40.ffn_gate_inp.weight"))
        self.sh_gate_w = P(g.floats("blk.40.ffn_gate_inp_shexp.weight").reshape(-1))
        self.sh_g = P(g.floats("blk.40.ffn_gate_shexp.weight")); self.sh_u = P(g.floats("blk.40.ffn_up_shexp.weight"))
        self.sh_d = P(g.floats("blk.40.ffn_down_shexp.weight"))
        self.eg, self.eu, self.ed = experts   # frozen bf16

    def hc_mix(self, res, norm, down, up, inj=None):   # res [T, HC, N]
        T = res.shape[0]
        xn = rms(res, norm.view(HC, N))
        flat = xn.reshape(T, HC * N)
        lo = F.silu(flat @ down.T / HC)
        gate = (lo @ up.T).view(T, HC, N)
        mixed = (xn * torch.sigmoid(gate)).mean(1)
        return mixed, (None if inj is None else flat @ inj.T / HC)

    def combine(self, res, block, inject):
        return res + block[:, None, :] * (2 * torch.sigmoid(inject))[:, :, None]

    def attn(self, x, pos):
        T = x.shape[0]
        qf = (x @ self.wq.T).view(T, NH, 2 * HD)
        q, gate = qf[..., :HD], qf[..., HD:]
        q = rope(rms(q, self.qn), pos)
        k = rope(rms((x @ self.wk.T).view(T, NKV, HD), self.kn), pos)
        v = (x @ self.wv.T).view(T, NKV, HD)
        o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=True,
                                           scale=1.0 / HD ** 0.5, enable_gqa=True)   # [NH, T, HD]
        o = o.transpose(0, 1) * torch.sigmoid(gate)
        return o.reshape(T, NH * HD) @ self.wo.T

    def ffn(self, x):
        T = x.shape[0]
        probs = torch.softmax(x @ self.router.T, -1)
        if getattr(self, "mask", None) is not None: probs = probs * self.mask
        w, idx = probs.topk(K, -1)
        if getattr(self, "counts", None) is not None: self.counts += torch.bincount(idx.flatten(), minlength=NE)
        w = w / w.sum(-1, keepdim=True).clamp_min(6.103515625e-5)
        out = torch.zeros(T, N)
        xb = x.bfloat16()
        for e in idx.unique().tolist():
            rows, slot = (idx == e).nonzero(as_tuple=True)
            xe = xb[rows]
            h = F.silu((xe @ self.eg[e].T).float()) * (xe @ self.eu[e].T).float()
            y = (h.bfloat16() @ self.ed[e].T).float()
            out.index_add_(0, rows, y * w[rows, slot][:, None])
        sh = (F.silu(x @ self.sh_g.T) * (x @ self.sh_u.T)) @ self.sh_d.T
        return out + sh * torch.sigmoid(x @ self.sh_gate_w)[:, None]

    def forward(self, R, emb):
        """R [T, HC*N] main residual rows, emb [T, N] embedding of the NEXT token -> head input [T, N] (before output.weight)"""
        T = R.shape[0]
        pos = torch.arange(T)
        e = rms(emb, self.enorm)[:, None, :].expand(T, HC, N)
        h = rms(R.view(T, HC, N), self.hnorm.view(HC, N))
        res = torch.cat([e, h], -1) @ self.eh.T                                  # [T, HC, N]
        m, inj = self.hc_mix(res, self.attn_norm, self.attn_down, self.attn_up, self.attn_inj)
        res = self.combine(res, self.attn(m, pos), inj)
        m, inj = self.hc_mix(res, self.ffn_norm, self.ffn_down, self.ffn_up, self.ffn_inj)
        res = self.combine(res, self.ffn(m), inj)
        mixed, _ = self.hc_mix(res, self.head_norm, self.head_down, self.head_up)
        return mixed


def read_dump(path):
    """-> R [T, HC*N] f32, nxt [T] int (token at cell+1); cells written twice: last wins"""
    import struct
    f = open(path, "rb"); assert f.read(8)[:5] == b"MTPD1"; hcn = struct.unpack("i", f.read(4))[0]
    rows = {}
    while True:
        h = f.read(16)
        if len(h) < 16: break
        c0, n = struct.unpack("qq", h)
        tok = np.frombuffer(f.read(4 * n), np.int32); R = np.frombuffer(f.read(4 * n * hcn), np.float32).reshape(n, hcn)
        for j in range(n): rows[c0 + j] = (tok[j], R[j])
    cells = sorted(rows)
    assert cells == list(range(len(cells))), "gaps in the cells"
    return np.stack([rows[c][1] for c in cells]), np.array([rows[c][0] for c in cells])
