"""Measure the existing gfx1034 shapes on the active Swift SDK, without reusing solution IDs."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TERM = ROOT / 'terminal'
HIP = TERM / 'tools/hip'
SOURCE = HIP / 'gfx1034-rocblas-5.2.0.dabb6df-dirty.txt'


def main():
    cfg = json.loads((TERM / 'strata-swift-64k.json').read_text())
    env = dict(os.environ, HIP_VISIBLE_DEVICES='0', LD_LIBRARY_PATH=':'.join(cfg['lib_dirs']))
    tuner = TERM / 'build-q4lite/tune_rocblas'
    rows = [line.split()[:5] for line in SOURCE.read_text().splitlines()
            if line.startswith(('f16o ', 'f16n '))]
    header = None
    result = []
    with tempfile.TemporaryDirectory() as tmp:
        for kind in ('f16o', 'f16n'):
            out = Path(tmp) / kind
            cmd = [str(tuner), '--tuning-out', str(out)]
            if kind == 'f16n':
                cmd.append('--plain')
            shapes = [row for row in rows if row[0] == kind]
            for _, n, k, ldy, t in shapes:
                cmd.extend(['--case', f'{t},{n},{k},{ldy}'])
            subprocess.run(cmd, env=env, check=True)
            lines = out.read_text().splitlines()
            tag = next(line for line in lines if line.startswith('STRATA_ROCBLAS_TUNING_V1 '))
            _, arch, version = tag.split()
            if arch != 'gfx1034' or (header and header != tag):
                raise ValueError(tag)
            header = tag
            measured = [line for line in lines if line.startswith(kind + ' ')]
            if sorted(line.split()[:5] for line in measured) != sorted(shapes):
                raise ValueError(f'Incomplete tuning for {kind}')
            result.extend(measured)
    dest = HIP / f'{arch}-rocblas-{version}.txt'
    with dest.open('x') as f:
        f.write('\n'.join([header, *result]) + '\n')
    print(f'Wrote {len(result)} rows to {dest}')


if __name__ == '__main__':
    main()
