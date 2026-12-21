#!/usr/bin/env bash
# build-rocblas.sh - build rocBLAS for a GPU the packaged rocBLAS ships no kernels for (gfx1034 / RX 6500M on ROCm 7.x).
#
#   ./build-rocblas.sh            -> ~/.local/opt/rocblas-<arch>/install/lib   (then: terminal/configs/render.py --lib <that>)
#
# The source is the rocm-libraries tag of the installed ROCm (rocm-<version>), so the library is the same rocBLAS
# as the packaged one, plus kernels for ARCH. Nothing under /opt/rocm is touched; no sudo. What it changes:
#  - Tensile's kernel list for gfx1034: the navi24 one from a newer rocm-libraries tag (KERNELS_TAG; rocm-7.2.4 has
#    none), else gfx1030's (navi21) relabelled - that one runs ~4x slower on the RX 6500M.
#  - gfx1034 added to Tensile's supported ISAs, and to the device-name -> processor maps in Tensile (AMDGPU.hpp) and
#    rocBLAS (handle.cpp): without that a gfx1034 card is "processor 0", every gfx1034 kernel library is skipped and only
#    the generic fallback kernels run (~1.9 instead of ~6.5 TFLOPS FP16).
# The library's version string is then 5.2.0.<commit>-dirty; terminal/tools/hip/gfx1034-rocblas-<that>.txt is its
# tuning table (tune_rocblas). Takes ~10-60 min. Re-running resumes the build.
#
# Env: ROCM_PATH (default /opt/rocm), GPU_ARCH (default gfx1034), OUT (default ~/.local/opt/rocblas-$GPU_ARCH),
#      JOBS (default nproc - 2), KERNELS_TAG (default therock-10.2).
set -euo pipefail
ROCM="${ROCM_PATH:-/opt/rocm}"
ARCH="${GPU_ARCH:-gfx1034}"
O="${OUT:-$HOME/.local/opt/rocblas-$ARCH}"
JOBS="${JOBS:-$(( $(nproc) > 3 ? $(nproc) - 2 : 1 ))}"
KTAG="${KERNELS_TAG:-therock-10.2}"
VER="$(cat "$ROCM/.info/version" 2>/dev/null | cut -d- -f1)"
[ -n "$VER" ] || { echo "build-rocblas.sh: no $ROCM/.info/version (set ROCM_PATH)" >&2; exit 1; }
[ "$ARCH" = gfx1034 ] || { echo "build-rocblas.sh: only gfx1034 is set up here (got $ARCH)" >&2; exit 2; }
ISA="(10, 3, 4)"; ISA_SHORT="(10,3,4)"; LIKE="(10, 3, 0)"; LIKE_SHORT="(10,3,2),"; DEV="743f"; NAME=navi24
PATCH_REV=2   # bump when the patches below change: the build's Tensile copy and kernel library are then redone
echo "rocBLAS for $ARCH from rocm-libraries rocm-$VER -> $O"
mkdir -p "$O"

# ---- tools: cmake, ninja and Tensile's python deps in a venv of their own
if [ ! -x "$O/venv/bin/cmake" ]; then
  python3 -m venv "$O/venv"
  "$O/venv/bin/pip" install -q cmake ninja msgpack pyyaml joblib packaging setuptools wheel
fi
export PATH="$O/venv/bin:$PATH"

# ---- source: only rocBLAS + Tensile out of the monorepo
if [ ! -d "$O/src/.git" ]; then
  git clone -q --filter=blob:none --no-checkout --depth 1 --branch "rocm-$VER" https://github.com/ROCm/rocm-libraries "$O/src"
  git -C "$O/src" sparse-checkout set --cone projects/rocblas shared/tensile shared/origami cmake
  git -C "$O/src" checkout -q
fi

# ---- msgpack-cxx headers (Tensile's library format), without Boost
if [ ! -d "$O/deps/lib/cmake/msgpack-cxx" ]; then
  [ -d "$O/msgpack-c" ] || git clone -q --depth 1 --branch cpp-6.1.0 https://github.com/msgpack/msgpack-c "$O/msgpack-c"
  cmake -S "$O/msgpack-c" -B "$O/msgpack-c/build" -G Ninja -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DMSGPACK_USE_BOOST=OFF \
    -DMSGPACK_BUILD_TESTS=OFF -DMSGPACK_BUILD_EXAMPLES=OFF -DMSGPACK_BUILD_DOCS=OFF -DCMAKE_INSTALL_PREFIX="$O/deps" >/dev/null
  cmake --install "$O/msgpack-c/build" >/dev/null
fi

# ---- teach Tensile the ISA (idempotent)
T="$O/src/shared/tensile/Tensile"
grep -q "$ISA_SHORT" "$T/Common.py" || sed -i "s/$LIKE_SHORT/$LIKE_SHORT $ISA_SHORT,/" "$T/Common.py"
grep -q "$ISA_SHORT" "$T/Common.py" || { echo "build-rocblas.sh: could not add $ARCH to Tensile's SupportedISA" >&2; exit 1; }
if ! grep -q "cachedAsmCaps\[$ISA\]" "$T/AsmCaps.py"; then
  # only compared against: Tensile uses the caps it probes from the assembler, and warns if they differ
  python3 - "$T/AsmCaps.py" "$ISA" "$LIKE" <<'EOF'
import sys
p, isa, like = sys.argv[1:]
s = open(p).read(); anchor = "    def nested_update_(left, right):"
assert s.count(anchor) == 1, "AsmCaps.py layout changed"
open(p, "w").write(s.replace(anchor, f"    cachedAsmCaps[{isa}] = dict(cachedAsmCaps[{like}])  # build-rocblas.sh\n\n" + anchor))
EOF
fi
# device name -> processor: gfx1031/1032/1034/1035 next to gfx1030 (Tensile's kernel-library match, rocBLAS's handle)
python3 - "$T/Source/lib/include/Tensile/AMDGPU.hpp" "$O/src/projects/rocblas/library/src/handle.cpp" <<'EOF'
import re, sys
for path, ret in ((sys.argv[1], "AMDGPU::Processor::{}"), (sys.argv[2], "Processor::{}")):
    s = open(path).read()
    if 'find("gfx1034")' in s:
        continue
    m = re.search(r'( *)else if\(deviceString\.find\("gfx1030"\) != std::string::npos\)\n\1\{\n\1    return '
                  + re.escape(ret.format("gfx1030")) + r';\n\1\}\n', s)
    assert m, f"gfx1030 branch not found in {path}"
    ind = m.group(1)
    add = "".join(f'{ind}else if(deviceString.find("{g}") != std::string::npos)\n{ind}{{\n{ind}    return {ret.format(g)};\n{ind}}}\n'
                  for g in ("gfx1031", "gfx1032", "gfx1034", "gfx1035"))
    open(path, "w").write(s[:m.end()] + add + s[m.end():])
    print("patched", path)
EOF

# ---- kernel list for the ISA
L="$O/src/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
if [ ! -d "$L/$NAME" ]; then
  rm -rf "$L/$NAME.tmp"; mkdir -p "$L/$NAME.tmp"
  P=projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/$NAME
  if git -C "$O/src" fetch -q --depth 1 --filter=blob:none origin tag "$KTAG" 2>/dev/null \
      && files="$(git -C "$O/src" ls-tree --name-only "$KTAG" "$P/")" && [ -n "$files" ]; then
    echo "kernel list: $NAME from $KTAG"
    for f in $files; do git -C "$O/src" show "$KTAG:$f" > "$L/$NAME.tmp/$(basename "$f")"; done
  else
    echo "kernel list: $KTAG has no $NAME; using navi21's relabelled (slower)" >&2
    for f in "$L"/navi21/*.yaml; do
      sed -e "1,6{s/^- navi21\$/- $NAME/;s/^- gfx1030\$/- $ARCH/;s/^- \[Device 73a2\]\$/- [Device $DEV]/}" "$f" \
        > "$L/$NAME.tmp/$(basename "$f" | sed "s/^navi21_/${NAME}_/")"
    done
  fi
  bad="$(grep -L "^- $ARCH\$" "$L/$NAME.tmp"/*.yaml || true)"
  [ -z "$bad" ] || { echo "build-rocblas.sh: not a $ARCH kernel list: $bad" >&2; exit 1; }
  mv "$L/$NAME.tmp" "$L/$NAME"
fi

# ---- the build copies Tensile into its own venv at configure time: redo it when the patches changed
if [ "$(cat "$O/build/.patch_rev" 2>/dev/null)" != "$PATCH_REV" ]; then
  rm -rf "$O/build/virtualenv" "$O/build/Tensile/library"
fi

# ---- build. ROCm's headers / libs ahead of a distro HIP (Debian's libamdhip64-dev puts HIP 5.x in /usr)
export ROCM_PATH="$ROCM" HIP_PATH="$ROCM" CPLUS_INCLUDE_PATH="$ROCM/include" C_INCLUDE_PATH="$ROCM/include"
cmake -S "$O/src/projects/rocblas" -B "$O/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$ROCM/llvm/bin/amdclang++" -DCMAKE_C_COMPILER="$ROCM/llvm/bin/amdclang" \
  -DROCM_PATH="$ROCM" -DCMAKE_PREFIX_PATH="$O/deps;$ROCM" -DCMAKE_INSTALL_PREFIX="$O/install" \
  -DGPU_TARGETS="$ARCH" -DBUILD_WITH_TENSILE=ON -DBUILD_WITH_HIPBLASLT=OFF -DTensile_LOGIC=asm_full \
  -DTensile_CPU_THREADS="$JOBS" -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF \
  -DCMAKE_CXX_FLAGS=-DMSGPACK_NO_BOOST -DCMAKE_SHARED_LINKER_FLAGS="-L$ROCM/lib" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  > "$O/configure.log"
echo "$PATCH_REV" > "$O/build/.patch_rev"
nice -n 5 cmake --build "$O/build" -j "$JOBS"
cmake --install "$O/build" > "$O/install.log"

LIB="$O/install/lib"
ls "$LIB"/rocblas/library/TensileLibrary_lazy_"$ARCH".dat >/dev/null
ls "$LIB"/rocblas/library/TensileLibrary_*_"$ARCH".co >/dev/null 2>&1 \
  || { echo "build-rocblas.sh: no $ARCH assembly kernels were built" >&2; exit 1; }
echo "ok: $LIB  (rocBLAS $(strings "$LIB"/librocblas.so.5 | grep -m1 -oE '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9a-f]+(-dirty)?'))"
echo "use it:  terminal/.venv/bin/python terminal/configs/render.py --lib $LIB"
