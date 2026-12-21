#!/usr/bin/env python3
"""topk.py K...: full-head val top-1 (last 20 samples, as train.py) of the fine-tuned layer with K experts per token (no retraining)."""
import sys, glob, time
sys.path.insert(0, __import__("os").path.dirname(__file__))
import torch, numpy as np
import model as M
torch.set_num_threads(10)
t0 = time.time(); g = M.Gguf(); head = M.load_output_head(g)
mtp = M.Mtp(g, M.load_experts())
mtp.load_state_dict(torch.load(M.DATA / "ft.pt", map_location="cpu"), strict=False); mtp.eval()
va = []
for f in sorted(glob.glob(str(M.DATA / "dump/s*.bin")))[-20:]:
    R, nxt = M.read_dump(f); L = len(nxt) - 1
    va.append((torch.from_numpy(R[:L]), torch.from_numpy(g.embed(nxt[:L])), torch.from_numpy(nxt[1:L + 1].astype(np.int64))))
for k in map(int, sys.argv[1:]):
    M.K = k; h = n = 0
    with torch.no_grad():
        for R, e, t in va:
            out = mtp(R, e)
            lg = torch.cat([out @ head[i:i + 62080].float().T for i in range(0, head.shape[0], 62080)], 1)
            h += int((lg.argmax(-1) == t).sum()); n += len(t)
    print(f"K={k} val top-1 {h/n:.4f} ({n} cells) {time.time()-t0:.0f}s", flush=True)
