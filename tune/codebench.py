#!/usr/bin/env python3
"""codebench.py - run one coding prompt on each local model, one server at a time, and save every answer side by side.

    tune/codebench.py "Write a Python function that ..."          prompt as an argument
    tune/codebench.py -f task.md                                   prompt from a file
    tune/codebench.py                                              prompt typed in (end with Ctrl-D)
    tune/codebench.py -m qwen4,mellum-think -f task.md             only some models
    tune/codebench.py --list                                       the model names

Output: tune/codebench/<date>-<time>-<slug>/
    prompt.md                 the prompt
    <model>.md                the answer (its thinking, if any, in a collapsed block above it)
    <model>.code.<ext>        the code blocks of the answer, concatenated (for diff / running)
    summary.md                one row per model: tokens, prefill and decode tok/s, wall time, finish reason
Compare two answers with:  diff -u tune/codebench/<run>/qwen4.code.py tune/codebench/<run>/minicpm5.code.py

Each model's server is started from its run config (terminal/strata-*.json) on port 8080, asked once, and stopped before
the next one starts, since there is one GPU. A server already on the port is refused (stop it first) unless --use-running.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TERM = ROOT / "terminal"
PY = TERM / ".venv" / "bin" / "python"
PORT = 8080

# name -> run config.  Default set: one config per model plus the Mellum instruct/thinking split.
MODELS = {
    "mellum-instruct": "strata-mellum-instruct.json",
    "mellum-think": "strata-mellum-think.json",
    "minicpm5": "strata-minicpm5.json",
    "minicpm5-nothink": "strata-minicpm5-nothink.json",
    "qwen4": "strata-qwen4.json",
    "qwen4-nothink": "strata-qwen4-nothink.json",
    "qwen4-64k": "strata-qwen4-64k.json",
}
DEFAULT = ["mellum-instruct", "mellum-think", "minicpm5", "qwen4"]


def up(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=timeout):
            return True
    except Exception:
        return False


def start(name: str, logdir: Path) -> subprocess.Popen:
    cfg = MODELS[name]
    log = open(logdir / f"{name}.server.log", "w")
    p = subprocess.Popen([str(PY), "serve/server.py", "--engine", "strata", "--config", cfg, "--port", str(PORT), "--host", "127.0.0.1"],
                         cwd=TERM, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 600:
        if p.poll() is not None:
            raise RuntimeError(f"{name}: server exited with {p.returncode} (see {log.name})")
        if up():
            return p
        time.sleep(3)
    stop(p)
    raise RuntimeError(f"{name}: server not ready after 600 s")


def stop(p: subprocess.Popen) -> None:
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    for _ in range(60):                       # the engine child lets go of the GPU a moment after the server
        if not up(0.5):
            break
        time.sleep(1)
    time.sleep(3)


def ask(prompt: str, system: str | None, max_tokens: int, temperature: float) -> tuple[dict, float]:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": "any", "messages": msgs, "max_tokens": max_tokens, "temperature": temperature}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    return d, time.time() - t0


EXT = {"python": "py", "py": "py", "javascript": "js", "js": "js", "typescript": "ts", "ts": "ts", "c": "c", "cpp": "cpp",
       "c++": "cpp", "rust": "rs", "go": "go", "java": "java", "bash": "sh", "sh": "sh", "shell": "sh", "html": "html", "css": "css",
       "sql": "sql", "json": "json", "yaml": "yaml", "kotlin": "kt", "ruby": "rb", "php": "php", "lua": "lua", "zig": "zig"}


def code_blocks(text: str) -> tuple[str, str]:
    blocks = re.findall(r"```([\w+#-]*)[^\n]*\n(.*?)```", text, re.S)
    if not blocks:
        return "", "txt"
    langs = [b[0].lower() for b in blocks if b[0]]
    ext = EXT.get(max(set(langs), key=langs.count), "txt") if langs else "txt"
    return "\n\n".join(b[1].rstrip() for b in blocks) + "\n", ext


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:40].rstrip("-") or "prompt"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?", help="the prompt (else -f, else typed in)")
    ap.add_argument("-f", "--file", help="read the prompt from this file")
    ap.add_argument("-m", "--models", default=",".join(DEFAULT), help=f"comma-separated (default {','.join(DEFAULT)}; 'all' for every config)")
    ap.add_argument("-s", "--system", help="system prompt")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.0, help="default 0 = greedy, so reruns are comparable")
    ap.add_argument("-o", "--out", default=str(ROOT / "tune" / "codebench"), help="parent directory of the runs")
    ap.add_argument("--use-running", action="store_true", help="ask the server already on the port (one model) instead of starting configs")
    ap.add_argument("--list", action="store_true", help="list the model names and exit")
    a = ap.parse_args()

    if a.list:
        for n, c in MODELS.items():
            print(f"{n:18s} terminal/{c}{'  (default)' if n in DEFAULT else ''}")
        return 0
    if a.prompt:
        prompt = a.prompt
    elif a.file:
        prompt = Path(a.file).read_text()
    else:
        print("Enter the prompt, then Ctrl-D:", file=sys.stderr)
        prompt = sys.stdin.read()
    prompt = prompt.strip()
    if not prompt:
        print("empty prompt", file=sys.stderr)
        return 2
    names = list(MODELS) if a.models == "all" else [m.strip() for m in a.models.split(",") if m.strip()]
    bad = [n for n in names if n not in MODELS]
    if bad:
        print(f"unknown model(s): {', '.join(bad)} (see --list)", file=sys.stderr)
        return 2
    if a.use_running:
        if not up():
            print(f"--use-running: nothing answers on port {PORT}", file=sys.stderr)
            return 2
        names = names[:1]
    elif up():
        print(f"a server is already running on port {PORT}: stop it first (or pass --use-running to ask it)", file=sys.stderr)
        return 2

    run = Path(a.out) / f"{dt.datetime.now():%Y%m%d-%H%M%S}-{slug(prompt)}"
    run.mkdir(parents=True)
    (run / "prompt.md").write_text(prompt + "\n")
    rows = []
    print(f"run directory: {run}")
    for n in names:
        print(f"[{n}] starting ...", flush=True)
        p = None
        try:
            if not a.use_running:
                p = start(n, run)
            d, wall = ask(prompt, a.system, a.max_tokens, a.temperature)
        except Exception as e:   # one model failing does not end the run
            print(f"[{n}] FAILED: {e}", flush=True)
            rows.append((n, "-", "-", "-", "-", f"error: {e}"))
            (run / f"{n}.md").write_text(f"ERROR: {e}\n")
            continue
        finally:
            if p is not None:
                stop(p)
        ch = d["choices"][0]
        msg = ch.get("message", {})
        answer = msg.get("content") or ""
        thinking = msg.get("reasoning_content") or ""
        t = d.get("timings", {})
        u = d.get("usage", {})
        text = ""
        if thinking:
            text += f"<details><summary>thinking ({len(thinking)} chars)</summary>\n\n{thinking}\n\n</details>\n\n"
        text += answer + "\n"
        (run / f"{n}.md").write_text(text)
        code, ext = code_blocks(answer)
        if code:
            (run / f"{n}.code.{ext}").write_text(code)
        pf, dc = t.get("prompt_per_second"), t.get("predicted_per_second")
        rows.append((n, str(u.get("completion_tokens", "-")), f"{pf:.0f}" if pf else "-", f"{dc:.1f}" if dc else "-",
                     f"{wall:.0f}", ch.get("finish_reason", "-")))
        print(f"[{n}] {rows[-1][1]} tokens, decode {rows[-1][3]} tok/s, {rows[-1][4]} s, finish {rows[-1][5]}", flush=True)

    lines = ["| model | tokens | prefill tok/s | decode tok/s | wall s | finish |", "|---|---|---|---|---|---|"]
    lines += [f"| {' | '.join(r)} |" for r in rows]
    (run / "summary.md").write_text(f"# {slug(prompt)}\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nanswers in {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
