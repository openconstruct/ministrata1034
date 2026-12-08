#!/usr/bin/env python3
"""tb_agent.py - drive toolbelt's real agent loop (Provider.run_turn + its tools) headlessly against the running server.

    ~/toolbelt/.venv/bin/python tune/tb_agent.py LABEL [--thinking off|low|...] [--task FILE] [--turns N]

Uses a throwaway TOOLBELT_DATA / config under tune/tb_runs/<label>-<time>/, so the user's toolbelt data is never touched.
Prints every tool call, the reply, timings, and finally runs the workspace's test command itself to grade the result.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TB = Path.home() / "toolbelt"
ap = argparse.ArgumentParser()
ap.add_argument("label")
ap.add_argument("--thinking", default=None, help="toolbelt thinking level (default: auto = server decides)")
ap.add_argument("--task", default=None, help="file with the task (default: the built-in one)")
ap.add_argument("--grade", default="python3 lru.py", help="command run in the workspace afterwards to grade it")
ap.add_argument("--port", default="8080")
a = ap.parse_args()

run = Path(__file__).resolve().parent / "tb_runs" / f"{a.label}-{dt.datetime.now():%H%M%S}"
run.mkdir(parents=True)
os.environ["TOOLBELT_DATA"] = str(run / "data")
os.environ["TOOLBELT_CONFIG"] = str(run / "config.json")
os.environ["FASTEMBED_CACHE_PATH"] = str(TB / "data" / "fastembed_cache")   # reuse the downloaded embedder
(run / "config.json").write_text(json.dumps({"ip": f"127.0.0.1:{a.port}", "endpoint": "/v1", "key": ""}))
sys.path.insert(0, str(TB))
import logmem  # noqa: E402
import projects  # noqa: E402
import provider as P  # noqa: E402
import tools  # noqa: E402

TASK = """In the workspace, create `lru.py` with a class `LRUCache(capacity: int)` that has `get(key)` (returns the value \
or None) and `put(key, value)`, both O(1), evicting the least recently used entry when full. Do not use functools or \
OrderedDict. At the bottom, under `if __name__ == "__main__":`, add plain-assert tests for eviction order and for \
updating an existing key, then print "ALL TESTS PASSED". Run it with Bash (`python3 lru.py`) and fix it until it passes. \
Finish with a one-paragraph summary."""


class UI:
    def __init__(self):
        self.t0 = time.time()
        self.first_text = None
        self.reasoning = 0

    def on_text(self, full):
        if self.first_text is None:
            self.first_text = time.time() - self.t0

    def on_reasoning(self, full):
        self.reasoning = max(self.reasoning, len(full))

    def on_tool(self, name, summary):
        print(f"  [{time.time() - self.t0:6.1f}s] tool {name}: {summary[:110]}", flush=True)

    def on_trim(self, rep):
        print(f"  trim: {rep}", flush=True)

    def on_usage(self):
        pass


async def main() -> int:
    task = Path(a.task).read_text() if a.task else TASK
    prov = P.Provider()
    models = await prov.refresh_models()
    proj = projects.create(f"bench {a.label}")
    if a.thinking:
        proj.data["thinking"] = a.thinking
        proj.save()
    ctx = tools.ToolContext(workspace=proj.workspace, write_roots=proj.write_roots(),
                            store=logmem.LogStore(proj.logs_dir, proj.index_path))
    print(f"[{a.label}] model {models} window {prov.window_for(models[0])} thinking {a.thinking or 'auto'}", flush=True)
    ui = UI()
    reply, status = await prov.run_turn(proj, task, ctx, ui)
    wall = time.time() - ui.t0
    calls = sum(len(m.get("tool_calls") or []) for m in proj.wire)
    print(f"[{a.label}] status {status}, {calls} tool calls, {wall:.0f} s, reasoning chars (last call) {ui.reasoning}", flush=True)
    print("---- reply\n" + reply[-1500:])
    files = sorted(p.name for p in proj.workspace.iterdir())
    g = subprocess.run(a.grade, shell=True, cwd=proj.workspace, capture_output=True, text=True, timeout=60) if files else None
    ok = bool(g) and g.returncode == 0
    print(f"---- workspace {files}; grade `{a.grade}`: {'PASS' if ok else 'FAIL'} {(g.stdout + g.stderr)[-300:] if g else ''}")
    (run / "result.json").write_text(json.dumps({"label": a.label, "status": status, "tool_calls": calls, "wall_s": round(wall), "reasoning_chars": ui.reasoning, "thinking": a.thinking,
                                                 "grade": ok, "files": files}, indent=1))
    return 0


sys.exit(asyncio.run(main()))
