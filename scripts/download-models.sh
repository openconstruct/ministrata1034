#!/usr/bin/env bash
# Resume incomplete Swift downloads. Never replace an unknown local model.
set -euo pipefail
cd "$(dirname "$0")/.."
manifest=$(python3 - <<'PY'
import json
for f in json.load(open('models.manifest.json'))['swift']:
    url = f"https://huggingface.co/{f['repo']}/resolve/{f['revision']}/{f['file']}"
    print(url, f['local'], f['size'], f['sha256'], f.get('existing_sha256', '-'), sep='\t')
PY
)
while IFS=$'\t' read -r url local_file size expected alternate; do
    dst="models/$local_file"
    mkdir -p "$(dirname "$dst")"
    if [[ -f "$dst" ]]; then
        digest=$(sha256sum < "$dst")
        hash=${digest%% *}
        if [[ "$hash" == "$expected" || "$hash" == "$alternate" ]]; then
            echo "Verified $local_file"
            continue
        fi
        echo "Unrecognized checksum, preserving $dst. Move it aside before retrying." >&2
        exit 1
    fi
    part="$dst.part"
    if [[ ! -f "$part" || $(stat -c %s "$part") -lt $size ]]; then
        auth=()
        if [[ -n "${HF_TOKEN:-}" ]]; then
            auth=(--header @-)
        fi
        curl -fL --retry 5 --continue-at - "${auth[@]}" -o "$part" "$url" <<< "Authorization: Bearer ${HF_TOKEN:-}"
    fi
    if [[ $(stat -c %s "$part") != "$size" ]] || ! echo "$expected  $part" | sha256sum -c -; then
        echo "Verification failed. Move $part aside to restart this download." >&2
        exit 1
    fi
    mv "$part" "$dst"
done <<< "$manifest"
