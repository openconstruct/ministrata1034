#!/usr/bin/env python3
"""train.py: fine-tune the torch MTP layer's dense weights (experts frozen) on the dumped hidden states.
    train.py [--epochs 2] [--lr 1e-5] [--val 20] [--out tune/mtp/data/ft.pt]
Loss: cross-entropy over a restricted vocabulary (every corpus target + the baseline's top-64 per cell); validation uses the full head."""
import argparse, glob, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import torch.nn.functional as F
import model as M

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--val", type=int, default=20); ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--out", default=str(M.DATA / "ft.pt")); ap.add_argument("--threads", type=int, default=6)
a = ap.parse_args()
torch.set_num_threads(a.threads); torch.manual_seed(0)
t0 = time.time(); log = lambda *x: print(f"[{time.time()-t0:5.0f}s]", *x, flush=True)

g = M.Gguf(); head = M.load_output_head(g)
mtp = M.Mtp(g, M.load_experts())
files = sorted(glob.glob(str(M.DATA / "dump/s*.bin")))
data = []
for f in files:
    R, nxt = M.read_dump(f); L = len(nxt) - 1
    data.append((torch.from_numpy(R[:L]), torch.from_numpy(g.embed(nxt[:L])), torch.from_numpy(nxt[1:L + 1].astype(np.int64))))
tr, va = data[:-a.val], data[-a.val:]
log(f"{len(tr)} train / {len(va)} val samples, {sum(len(d[2]) for d in tr)} train cells")


def full_acc(samples):
    mtp.eval(); h = n = 0
    with torch.no_grad():
        for R, e, t in samples:
            out = mtp(R, e)
            lg = torch.cat([out @ head[i:i + 62080].float().T for i in range(0, head.shape[0], 62080)], 1)
            h += int((lg.argmax(-1) == t).sum()); n += len(t)
    mtp.train(); return h / n


# restricted vocabulary
cand = set()
with torch.no_grad():
    mtp.eval()
    for R, e, t in tr:
        out = mtp(R, e)
        lg = torch.cat([out @ head[i:i + 62080].float().T for i in range(0, head.shape[0], 62080)], 1)
        cand.update(lg.topk(64, -1).indices.flatten().tolist()); cand.update(t.tolist())
mtp.train()
vocab = torch.tensor(sorted(cand)); remap = torch.full((head.shape[0],), -1, dtype=torch.long); remap[vocab] = torch.arange(len(vocab))
hv = head[vocab].float()
log(f"restricted vocab {len(vocab)}; baseline val top-1 {full_acc(va):.4f}")

params = [p for p in mtp.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
best = full_acc(va); step = 0
total = a.epochs * len(tr) // a.accum
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 5) * max(0.1, 1 - s / max(1, total)))
for ep in range(a.epochs):
    perm = torch.randperm(len(tr)).tolist(); run = []
    for k, i in enumerate(perm):
        R, e, t = tr[i]
        loss = F.cross_entropy(mtp(R, e) @ hv.T, remap[t])
        (loss / a.accum).backward(); run.append(loss.item())
        if (k + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
            if step % 5 == 0: log(f"ep {ep} step {step}/{total} loss {np.mean(run[-20:]):.4f}")
    acc = full_acc(va); log(f"epoch {ep} done: train loss {np.mean(run):.4f}  val top-1 {acc:.4f} (best {best:.4f})")
    if acc > best:
        best = acc; torch.save({k: v for k, v in mtp.state_dict().items() if k not in ("eg", "eu", "ed")}, a.out); log(f"saved {a.out}")
log(f"done; best val top-1 {best:.4f}")
