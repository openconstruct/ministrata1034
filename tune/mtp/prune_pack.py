"""prune_pack.py --base PACK --out DIR --keep N [--counts tune/mtp/data/expert_counts.pt]

Keep the N most-routed drafter experts (counts from prune.py) and the matching rows of the router (mlp.gate.weight).
Routing over the kept rows is what the torch test measured; the engine reads the expert count from the router's rows."""
import argparse, sys
from pathlib import Path
import numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--out", required=True); ap.add_argument("--keep", type=int, required=True)
ap.add_argument("--counts", default=str(Path(__file__).resolve().parent / "data/expert_counts.pt"))
a = ap.parse_args()
base, out = Path(a.base), Path(a.out); out.mkdir(parents=True, exist_ok=True)
cnt = torch.load(a.counts)
NE = len(cnt); keep = np.sort(cnt.argsort(descending=True)[:a.keep].numpy())
ex = np.memmap(base / "experts.bin", dtype=np.uint8, mode="r"); blob = ex.size // NE
assert blob * NE == ex.size, "experts.bin is not NE blobs"
np.asarray(ex.reshape(NE, blob)[keep]).tofile(out / "experts.bin")
dense = (base / "dense.bin").read_bytes(); lines, buf, off = [], bytearray(), 0
for line in (base / "dense.txt").read_text().splitlines():
    name, kind, rows, cols, o, nb = line.split(); rows, cols, o, nb = int(rows), int(cols), int(o), int(nb)
    raw = dense[o:o + nb]
    if name == "mlp.gate.weight":
        assert kind == "bf16" and rows == NE
        raw = np.frombuffer(raw, dtype=np.uint8).reshape(NE, cols * 2)[keep].tobytes(); rows = len(keep)
    pad = (-off) % 256; buf += b"\0" * pad; off += pad
    buf += raw; lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}"); off += len(raw)
(out / "dense.bin").write_bytes(bytes(buf)); (out / "dense.txt").write_text("\n".join(lines) + "\n")
print(f"kept {len(keep)}/{NE} experts: experts.bin {(out/'experts.bin').stat().st_size>>20} MiB, dense.bin {len(buf)>>20} MiB -> {out}")
