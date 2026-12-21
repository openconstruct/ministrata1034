# Ministrata

Ministrata serves Swift Qwen4 35B-A3B GSQ-RCO IQ2_S on a 4 GB Radeon RX 6500M
(`gfx1034`). The Strata engine streams experts from system RAM. The OpenAI-compatible
server supports streaming and tool calls at `/v1/chat/completions`.

## Run

```bash
./ministrata                          # Swift 64k with its original MTP drafter
./ministrata swift --host 127.0.0.1   # loopback only
./ministrata swift64k-ft              # optional local fine-tuned drafter
./ministrata --dry-run swift
```

The default address is `0.0.0.0:8080`. Run one profile at a time.
Edit `terminal/configs/strata-swift-64k.json` to change settings. The optional
profile uses `models/packs/swift/mtp-ft` and inherits all other engine settings.
See [Swift benchmarks](tune/swift-results.md) for measurements and limitations.

## Recreate the Swift setup

Run `./setup.sh` from the repository root to build the engine and download Swift.

On Debian 13 x86-64 with an RX 6500M, install the host tools and ensure
your account can access the GPU through the render and video groups.
Allow 50 GB for Swift plus room for the SDK, pip cache and build.

```bash
sudo apt install git curl build-essential binutils python3 python3-venv rsync
./setup.sh
./ministrata --dry-run swift
./ministrata swift --host 127.0.0.1
```

The setup script installs TheRock 10.2.0 for gfx1034 under
`~/.local/opt/therock-10.2`, installs pinned Python dependencies, builds
with two jobs, downloads Swift, prepares its expert pack and stock MTP
drafter, then renders local paths. It leaves the global launcher alone.
Use `JOBS=1 ./setup.sh` for lower build memory use.

Run `./scripts/download-models.sh` for the two GGUF files alone. The
[Swift release](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/a8525bde2c99870b6a82ea348268cd88faad8403)
is pinned in models.manifest.json. Downloads resume from .part files and
are SHA-256 checked. The first shard also accepts the known local checksum.
An unknown existing file stops the download. HF_TOKEN is optional.
Use a clean checkout when switching between model revisions so generated
packs match the weights.

## Copy the setup only

Run `./scripts/copy-setup.sh /path/to/new-directory` to copy the source,
setup scripts, Git history and origin. The copy excludes downloaded models,
generated packs, virtual environments, compiled engines and training data.
The small expert ranking table in `terminal/configs/` is a runtime setting.

Run `./setup.sh` in the new checkout when ready to install Swift.
The optional fine-tuned drafter is local only. Review `git status` and
`git remote -v` before committing.

## rocBLAS tuning table

Solution indices depend on the exact rocBLAS version. The runtime log reports
the selected version and number of tuned cases. The 10.2 SDK uses the table
`terminal/tools/hip/gfx1034-rocblas-5.8.0.8faffed0f.txt`.

## Credits

Engine: [PolyStrata](https://github.com/simplexai-labs/PolyStrata) / [Strata](https://github.com/Niko1221/Strata) -
their README is kept in `docs/POLYSTRATA-README.md`. Third-party code under `engine/third_party/` keeps its own licenses.
