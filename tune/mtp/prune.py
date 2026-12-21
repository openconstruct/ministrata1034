#!/usr/bin/env python3
"""prune.py KEEP...: keep only the KEEP most-routed experts (usage counted on the train split), val top-1 with routing limited to them."""
import sys, glob, time
sys.path.insert(0, __import__("os").path.dirname(__file__))
import torch, numpy as np
import model as M
torch.set_num_threads(10)
t0 = time.time(); g = M.Gguf(); head = M.load_output_head(g)
mtp = M.Mtp(g, M.load_experts())
mtp.load_state_dict(torch.load(M.DATA / "ft.pt", map_location="cpu"), strict=False); mtp.eval()
def load(fs):
    o = []
    for f in fs:
        R, nxt = M.read_dump(f); L = len(nxt) - 1
        o.append((torch.from_numpy(R[:L]), torch.from_numpy(g.embed(nxt[:L])), torch.from_numpy(nxt[1:L + 1].astype(np.int64))))
    return o
fs = sorted(glob.glob(str(M.DATA / "dump/s*.bin")))
tr, va = load(fs[:-20]), load(fs[-20:])
mtp.counts = torch.zeros(M.NE, dtype=torch.long)
with torch.no_grad():
    for R, e, t in tr: mtp(R, e)
cnt = mtp.counts.clone(); mtp.counts = None
order = cnt.argsort(descending=True); tot = cnt.sum().item()
print("usage: experts never routed", int((cnt == 0).sum()), "; top-128 cover %.3f" % (cnt[order[:128]].sum().item() / tot), flush=True)
torch.save(cnt, M.DATA / "expert_counts.pt")
for keep in map(int, sys.argv[1:]):
    m = torch.zeros(M.NE); m[order[:keep]] = 1; mtp.mask = m; h = n = 0
    with torch.no_grad():
        for R, e, t in va:
            out = mtp(R, e)
            lg = torch.cat([out @ head[i:i + 62080].float().T for i in range(0, head.shape[0], 62080)], 1)
            h += int((lg.argmax(-1) == t).sum()); n += len(t)
    print(f"keep {keep} val top-1 {h/n:.4f} coverage {cnt[order[:keep]].sum().item()/tot:.3f} {time.time()-t0:.0f}s", flush=True)
