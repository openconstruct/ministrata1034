#!/usr/bin/env python3
"""bench.py - mellum1034 tuning bench: the MTP static Q3_K_M server at a 64k context.

usage: bench.py TAG [--flag value ...] [--env K=V ...] [--sizes 30000,60000] [--exe path]
Prints prefill / decode / MTP acceptance / VRAM per prompt; appends a line to tune/results.jsonl.
"""
import json, sys, time, copy, urllib.error
from pathlib import Path

T = Path("/home/jerr/mellum1034/terminal")
sys.path.insert(0, str(T))
import polystrata as ps  # noqa: E402

argv = sys.argv[1:]
tag = argv.pop(0)
args, env, sizes, exe = [], {}, [21000, 44000], None
i = 0
while i < len(argv):
    a = argv[i]
    if a == "--env":
        k, v = argv[i + 1].split("=", 1); env[k] = v; i += 2
    elif a == "--sizes":
        sizes = [int(x) for x in argv[i + 1].split(",") if x]; i += 2
    elif a == "--exe":
        exe = argv[i + 1]; i += 2
    else:
        args += [a, argv[i + 1]]; i += 2

base = json.load(open(T / "strata-mellum-think.json"))
cfg = copy.deepcopy(base)
cfg["args"] = [x for x in cfg["args"]]
def setv(a, flag, val):
    if flag in a: a[a.index(flag) + 1] = val
    else: a += [flag, val]
setv(cfg["args"], "--max-context", "65536")
for f, v in zip(args[::2], args[1::2]):
    if v == "DEL":
        j = cfg["args"].index(f); del cfg["args"][j:j + 2]
    else:
        setv(cfg["args"], f, v)
cfg["env"] = {**cfg.get("env", {}), **env}
if exe: cfg["exe"] = exe
cfg["model_name"] = "tune-" + tag
cfg["port"] = 8093
cfg["log"] = str(Path("/home/jerr/mellum1034/tune/logs") / f"{tag}.log")
Path(cfg["log"]).parent.mkdir(exist_ok=True)
cfgp = T / f"strata-tune-{tag}.json"
json.dump(cfg, open(cfgp, "w"), indent=1)
print(f"=== {tag}: args={cfg['args']} env={cfg['env']}", flush=True)
t0 = time.time()
runs = []
try:
    entry = {"id": "tune-" + tag, "config": str(cfgp), "context": 65536, "backend": "mellum", "quantization": "Q3_K_M"}
    srv = ps.Server(entry, 8093, "", quiet=True)
    try:
        runs.append(ps.run_once(srv, "short", ps.SHORT, 256))
        for n in sizes:
            for part in (1.0, 0.95, 0.9):
                try:
                    runs.append(ps.run_once(srv, f"long-{n}", ps.long_prompt(n, part), 256)); break
                except urllib.error.HTTPError as e:
                    if e.code != 400 or part == 0.9: raise
    finally:
        srv.close()
except Exception as e:
    print("ERROR", type(e).__name__, e, flush=True)
finally:
    cfgp.unlink(missing_ok=True)
for r in runs:
    print("  %-11s tokens=%-6s prefill=%-7s decode=%-6s mtp=%-6s vram=%s" % (
        r["prompt"], r["prompt_tokens"], r["prefill_tok_s"], r["decode_tok_s"], r["mtp_acceptance"], r["vram_peak_gib"]), flush=True)
with open("/home/jerr/mellum1034/tune/results.jsonl", "a") as f:
    f.write(json.dumps({"tag": tag, "args": cfg["args"], "env": cfg["env"], "exe": cfg["exe"], "runs": runs,
                        "time": time.strftime("%F %T")}) + "\n")
print(f"=== {tag} took {time.time() - t0:.0f}s", flush=True)
