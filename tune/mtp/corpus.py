#!/usr/bin/env python3
"""tune/mtp/corpus.py - model-written text for MTP drafter training.

    corpus.py gen  OUT.jsonl [--n 60] [--port 8080] [--max-tokens 1800]   chat each prompt through a running server
    corpus.py dump OUT.jsonl DUMPDIR [--config strata-swift-64k.json]          teacher-force each transcript through the engine
                                                                            with STRATA_MTP_DUMP (one .bin per sample)
HumanEval rows 40+ and GSM8K rows 60+ (the eval suites use the first 40 / 60), so training text never overlaps the evals."""
import argparse, gzip, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))


def prompts(n):
    he = [json.loads(l) for l in gzip.open(ROOT / "tune/evaldata/HumanEval.jsonl.gz", "rt")][40:]
    gs = [json.loads(l) for l in open(ROOT / "tune/evaldata/gsm8k-test.jsonl")][60:]
    out = []
    for i in range(n):
        if i % 2 == 0 and he:
            r = he[(i // 2) % len(he)]
            out.append(("humaneval", "Complete this Python function. Reply with the full function in a code block.\n\n" + r["prompt"]))
        else:
            r = gs[(i // 2) % len(gs)]
            out.append(("gsm8k", r["question"]))
    return out


def gen(a):
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["i"] for l in open(a.out)}
    with open(a.out, "a") as f:
        for i, (kind, p) in enumerate(prompts(a.n)):
            if i in done:
                continue
            body = json.dumps({"model": "any", "messages": [{"role": "user", "content": p}], "max_tokens": a.max_tokens}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", body, {"Content-Type": "application/json"})
            t = time.time()
            m = json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["message"]
            content = m.get("content") or ""
            reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
            if not reasoning and "</think>" in content:
                reasoning, content = content.split("</think>", 1)
                reasoning = reasoning.replace("<think>", "")
            f.write(json.dumps({"i": i, "kind": kind, "prompt": p, "reasoning": reasoning.strip(), "content": content.strip()}) + "\n")
            f.flush()
            print(f"[{i}] {kind} {len(reasoning)}+{len(content)} chars {time.time() - t:.0f}s", flush=True)


def dump(a):
    import collect_profile_traces as C
    cfg = json.load(open(ROOT / "terminal" / a.config, encoding="utf-8-sig"))
    tok = C.load_tokenizer(cfg["tokenizer"])
    args = C.drop(C.drop(cfg["args"], "--serve"), "--batch", True)
    args[args.index("--max-context") + 1] = str(a.max_ctx)
    env = dict(os.environ); env.update({k: str(v) for k, v in cfg.get("env", {}).items()})
    env["LD_LIBRARY_PATH"] = ":".join(cfg.get("lib_dirs", []))
    env["HIP_VISIBLE_DIVICES"] = ""; env["HIP_VISIBLE_DEVICES"] = "0"
    out = Path(a.dumpdir).resolve(); out.mkdir(parents=True, exist_ok=True)
    for l in open(a.out):
        r = json.loads(l)
        b = out / f"s{r['i']:03d}.bin"
        if b.exists() and b.stat().st_size > 0:
            continue
        text = (f"<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n{r['reasoning']}\n</think>\n\n"
                f"{r['content']}<|im_end|>\n")
        ids = tok.encode(text, parse_special=True)[: a.max_ctx - 8]
        tf = out / f"s{r['i']:03d}.tok"; tf.write_text(",".join(map(str, ids)))
        e = dict(env, STRATA_MTP_DUMP=str(b))
        cmd = [cfg["exe"]] + args + ["--tokens-file", str(tf), "--max-new", "1", "--greedy"]
        t = time.time()
        p = subprocess.run(cmd, env=e, cwd=cfg.get("cwd"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(f"[{r['i']}] {len(ids)} tokens rc={p.returncode} {b.stat().st_size / 1e6 if b.exists() else 0:.0f} MB {time.time() - t:.0f}s", flush=True)
        if p.returncode: print(p.stdout[-400:])


ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
g = sp.add_parser("gen"); g.add_argument("out"); g.add_argument("--n", type=int, default=60); g.add_argument("--port", type=int, default=8080); g.add_argument("--max-tokens", type=int, default=1800)
d = sp.add_parser("dump"); d.add_argument("out"); d.add_argument("dumpdir"); d.add_argument("--config", default="strata-swift-64k.json"); d.add_argument("--max-ctx", type=int, default=4096)
a = ap.parse_args()
{"gen": gen, "dump": dump}[a.cmd](a)
