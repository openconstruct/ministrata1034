"""profsum.py DIR [split_ts] - kernel time by name from a rocprofv3 kernel trace; with --split, separates prefill from decode at the
largest gap-free change... simple: pass a timestamp fraction to split (0..1 of the run) or 'auto' = split at the first kernel after the
longest idle gap (prefill -> first decode)."""
import csv, collections, re, sys, glob
d = sys.argv[1]
rows = []
for r in csv.DictReader(open(glob.glob(d + "/**/*kernel_trace.csv", recursive=True)[0])):
    n = re.sub(r"\(.*", "", re.sub(r"<.*", "", r["Kernel_Name"]))[:60]
    rows.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), n))
rows.sort()
def table(rs, title):
    k = collections.defaultdict(lambda: [0.0, 0]); tot = 0
    for s, e, n in rs: k[n][0] += (e - s) / 1e6; k[n][1] += 1; tot += (e - s) / 1e6
    span = (rs[-1][1] - rs[0][0]) / 1e6 if rs else 0
    print(f"== {title}: {len(rs)} kernels, busy {tot/1000:.2f} s of {span/1000:.2f} s wall")
    for n, (t, c) in sorted(k.items(), key=lambda x: -x[1][0])[:15]:
        print(f"  {t/1000:7.3f} s {100*t/tot:5.1f}% {c:7d}  {n}")
split = sys.argv[2] if len(sys.argv) > 2 else None
if split:
    gaps = [(rows[i+1][0] - rows[i][1], i) for i in range(len(rows) - 1)]
    _, i = max(gaps)
    table(rows[:i+1], "before the longest gap (prefill)"); table(rows[i+1:], "after it (decode)")
else:
    table(rows, "all")
