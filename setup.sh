#!/usr/bin/env bash
# Bootstrap TheRock and Swift without changing the user's existing launcher.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
sdk="$HOME/.local/opt/therock-10.2"
if [[ ! -x terminal/.venv/bin/python ]]; then python3 -m venv terminal/.venv; fi
if [[ ! -x "$sdk/bin/python" ]]; then python3 -m venv --without-pip "$sdk"; fi
if ! "$sdk/bin/python" -c 'from importlib.metadata import version
import sys
sys.exit(any(version(p) != "10.2.0" for p in ("rocm", "rocm-sdk-core", "rocm-sdk-devel", "rocm-sdk-libraries", "rocm-sdk-device-gfx1034")))' 2>/dev/null; then
    terminal/.venv/bin/python -m pip install --upgrade pip
    terminal/.venv/bin/python -m pip --python "$sdk/bin/python" install \
        --index-url https://stable.repo.amd.com/rocm/whl-next/ \
        'rocm[devel,libraries,device-gfx1034]==10.2.0'
fi
if ! "$sdk/bin/python" -m rocm_sdk path --root >/dev/null 2>&1; then "$sdk/bin/python" -m rocm_sdk init; fi
ROCM_PATH=$("$sdk/bin/python" -m rocm_sdk path --root)
export ROCM_PATH GPU_ARCH=gfx1034 JOBS="${JOBS:-2}"
exec ./install.sh --no-link "$@"
