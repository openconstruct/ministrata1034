"""Run Swift engine benchmarks, one new process per case, preserving the OS file cache.

Run ./ministrata -n swift64k-ft first to render both profiles.
Example: python3 tune/swift_bench.py think-long4k 384 base ft spec=2
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
TERM = ROOT / 'terminal'
PROMPTS = ROOT / 'tune/prompts/qwen4'


def cpu_temp():
    for sensor in Path('/sys/class/hwmon').glob('hwmon*/name'):
        if sensor.read_text().strip() == 'k10temp':
            return int(sensor.with_name('temp1_input').read_text()) / 1000
    return None


def run(case, tokens, count, log):
    profile, *options = case.split(',')
    if profile not in ('base', 'ft'):
        options.insert(0, profile)
        profile = 'base'
    suffix = '-ft' if profile == 'ft' else ''
    cfg = json.loads((TERM / f'strata-swift-64k{suffix}.json').read_text())
    env = dict(os.environ, **cfg['env'])
    env.update(HIP_VISIBLE_DEVICES='0', LD_LIBRARY_PATH=':'.join(cfg['lib_dirs']))
    args = cfg['args']
    for option in options:
        name, value = option.split('=', 1)
        if name.startswith('STRATA_'):
            env[name] = value
        elif '--' + name in args:
            args[args.index('--' + name) + 1] = value
        else:
            args.extend(['--' + name, value])

    cmd = [cfg['exe'], *args, '--tokens-file', str(tokens), '--max-new', str(count)]
    print(case, log, flush=True)
    start = time.monotonic()
    with log.open('w') as f:
        f.write(f'{case} {tokens.name} {count}\n')
        f.flush()
        with subprocess.Popen(cmd, cwd=cfg['cwd'], env=env, stdout=f,
                              stderr=subprocess.STDOUT) as result:
            try:
                while result.poll() is None:
                    temp = cpu_temp()
                    if temp is not None and temp >= 94:
                        raise SystemExit(f'Benchmark stopped at {temp} C')
                    if time.monotonic() - start > 900:
                        raise SystemExit('Benchmark timed out')
                    time.sleep(0.25)
            finally:
                if result.poll() is None:
                    result.terminate()
    lines = log.read_text(errors='replace').splitlines()
    if result.returncode or not all(any(s.startswith(p) for s in lines)
                                    for p in ('prefill  ', 'decode  ')):
        raise SystemExit(f'Incomplete run (exit {result.returncode}), see {log}')
    for line in lines:
        if line.startswith(('prefill  ', 'decode  ', 'speculation ', 'verify window ',
                            'mtp  ', 'strata generate: prefill ')):
            print(line)
    print(f'Elapsed including process startup and shutdown: {time.monotonic() - start:.1f}s',
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prompt', choices=sorted(p.stem for p in PROMPTS.glob('*.txt')))
    parser.add_argument('count', type=int)
    parser.add_argument('cases', nargs='*', help='base, ft or comma-separated overrides')
    opts = parser.parse_args()
    if opts.count < 1:
        parser.error('count must be positive')
    out = Path(tempfile.mkdtemp(prefix='swift-'))
    for i, case in enumerate(opts.cases or ['base']):
        deadline = time.monotonic() + 120
        while (cpu_temp() or 0) > 68:
            if time.monotonic() >= deadline:
                raise SystemExit('CPU still warm, stopping')
            time.sleep(2)
        run(case, PROMPTS / (opts.prompt + '.txt'), opts.count, out / f'{i}.log')
