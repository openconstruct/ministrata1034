#!/usr/bin/env python3
"""render.py - turn the committed run-config templates into this checkout's run configs.

    terminal/configs/strata-<name>.json   (in git)  paths written as @ROOT@/..., ROCm libs as @ROCM@/lib
 -> terminal/strata-<name>.json           (not in git)  absolute paths for this machine

    render.py [--rocm DIR] [--lib DIR ...] [--no-lib] [--quiet]

ROCm: --rocm, else $ROCM_PATH, else whatever an already-rendered config used, else /opt/rocm.
--lib DIR: a library folder searched before ROCm's (lib_dirs), e.g. a local rocBLAS build for a GPU the
  packaged rocBLAS has no kernels for. Repeatable. Without --lib, the folders an already-rendered config
  had stay; --no-lib drops them.
Edit the templates to change a model's defaults; a local tweak to a rendered config lasts until the template changes.
Writes a config only when its content would change, so it is cheap to run before every launch.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TERM = HERE.parent
ROOT = TERM.parent


def subst(v, root, rocm):
    if isinstance(v, str):
        return v.replace("@ROOT@", root).replace("@ROCM@", rocm)
    if isinstance(v, list):
        return [subst(x, root, rocm) for x in v]
    if isinstance(v, dict):
        return {k: subst(x, root, rocm) for k, x in v.items()}
    return v


def previous(out: Path):
    """(rocm, extra lib dirs) an already-rendered config was written with, or (None, [])."""
    try:
        libs = json.loads(out.read_text()).get("lib_dirs") or []
    except (OSError, ValueError):
        return None, []
    if not libs:
        return None, []
    return str(Path(libs[-1]).parent), libs[:-1]          # ROCm's lib is last; anything before it was --lib


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rocm")
    ap.add_argument("--lib", action="append", default=[])
    ap.add_argument("--no-lib", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    forced = bool(a.rocm or a.lib or a.no_lib)
    for tpl in sorted(HERE.glob("strata-*.json")):
        out = TERM / tpl.name
        prev = out.read_text() if out.exists() else None
        if prev is not None and not forced and out.stat().st_mtime >= tpl.stat().st_mtime \
                and json.loads(prev).get("cwd") == str(TERM):
            continue                                        # rendered for this checkout, template unchanged
        prev_rocm, prev_libs = previous(out)
        rocm = (a.rocm or os.environ.get("ROCM_PATH") or prev_rocm or "/opt/rocm").rstrip("/")
        libs = [] if a.no_lib else [str(Path(d).resolve()) for d in a.lib] or prev_libs
        d = subst(json.loads(tpl.read_text()), str(ROOT), rocm)
        if libs and d.get("lib_dirs") is not None:
            d["lib_dirs"] = libs + [x for x in d["lib_dirs"] if x not in libs]
        text = json.dumps(d, indent=1) + "\n"
        if text != prev:
            out.write_text(text)
            if not a.quiet:
                print(f"ok {out.name}" + (f"  (libs first: {', '.join(libs)})" if libs else ""))
        else:
            out.touch()

    # Share Swift's rendered paths and rocBLAS settings with the optional drafter.
    swift = TERM / "strata-swift-64k.json"
    if (HERE / swift.name).is_file() and (ROOT / "models/packs/swift/mtp-ft/dense.bin").is_file():
        variant = json.loads(swift.read_text())
        args = variant["args"]
        args[args.index("--mtp") + 1] = str(ROOT / "models/packs/swift/mtp-ft")
        variant["display_name"] += " (fine-tuned Qwen4 drafter)"
        out = TERM / "strata-swift-64k-ft.json"
        variant["log"] = str(out.with_suffix(".log"))
        text = json.dumps(variant, indent=1) + "\n"
        if not out.exists() or out.read_text() != text:
            out.write_text(text)
            if not a.quiet:
                print(f"ok {out.name}")


if __name__ == "__main__":
    sys.exit(main())
