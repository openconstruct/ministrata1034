#!/usr/bin/env bash
# Copy source and setup files only.
set -euo pipefail
src="$(cd "$(dirname "$0")/.." && pwd -P)"
dest="$(realpath -m "${1:?Usage: scripts/copy-setup.sh NEW_DIRECTORY}")"
cd "$src"
[[ ! -e "$dest" && ! -L "$dest" && "$dest/" != "$src/"* ]] || { echo "Choose a new directory outside $src" >&2; exit 1; }
remote=$(git remote get-url origin 2>/dev/null || true)
git clone --no-hardlinks --no-checkout . "$dest"
git -C "$dest" remote remove origin
if [[ -n "$remote" ]]; then git -C "$dest" remote add origin "$remote"; fi
git -C "$dest" read-tree HEAD
# Include uncommitted source edits and respect working-tree deletions.
git ls-files -co --exclude-standard -z |
  python3 -c 'import os,sys
for p in sys.stdin.buffer.read().split(b"\0"):
    if p and os.path.isfile(p) and not p.startswith((b"models/",b"tune/mtp/data/",b"tune/mtp/.venv/")) and not p.endswith((b".log",b".log.1")):
        sys.stdout.buffer.write(p+b"\0")' |
  rsync -a --from0 --files-from=- ./ "$dest/"
echo "Source copied to $dest. Run ./setup.sh there to install Swift."
