#!/usr/bin/env python3
"""check.py [n_samples] [--dump DIR]: top-1 accuracy of the torch MTP layer on dumped samples (target: token at cell+2)."""
import sys, time, glob
sys.path.insert(0, __import__("os").path.dirname(__file__))
import torch, numpy as np
import model as M
torch.set_num_threads(6)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
t0 = time.time(); g = M.Gguf()
head = M.load_output_head(g); print(f"head {tuple(head.shape)} {time.time()-t0:.0f}s", flush=True)
import os
mtp = M.Mtp(g, M.load_experts_gguf(g) if os.environ.get('EXPERTS') == 'gguf' else M.load_experts()).eval(); print(f"model {time.time()-t0:.0f}s", flush=True)
hits = tot = 0; hits3 = 0
for f in sorted(glob.glob(str(M.DATA / "dump/s*.bin")))[:n]:
    R, nxt = M.read_dump(f)
    L = len(nxt) - 1                       # cell i predicts nxt[i+1] (= token at i+2)
    with torch.no_grad():
        emb = torch.from_numpy(g.embed(nxt[:L]))
        out = mtp(torch.from_numpy(R[:L]), emb)
        logits = out @ head.float().T if False else (out.half().float() @ head.float().T) if False else torch.cat([out @ head[i:i+62080].float().T for i in range(0, head.shape[0], 62080)], 1)
    pred = logits.argmax(-1).numpy(); tgt = nxt[1:L + 1]
    top3 = logits.topk(3, -1).indices.numpy()
    h = int((pred == tgt).sum()); h3 = int((top3 == tgt[:, None]).any(1).sum())
    hits += h; hits3 += h3; tot += L
    print(f"{f[-8:-4]} L={L} top1 {h/L:.3f} top3 {h3/L:.3f}  running {hits/tot:.3f}  {time.time()-t0:.0f}s", flush=True)
print(f"TOTAL top1 {hits/tot:.4f} top3 {hits3/tot:.4f} over {tot} cells")
