#!/usr/bin/env python3
"""Run revision runs one after another on a local GPU (Windows, Linux or Mac).
usage:
  python run_local.py tier2.txt --only lam1__ [--only single128__ ...] [--epochs 100000] [--out results_local]
  python run_local.py tier2.txt --only lam1__re1k__on__s42 --epochs 2000 --out bench     (speed test)
Skips runs whose output folder already has metrics, and runs another window is working on (RUNNING file). Output folders use the same tag names as on SQUID,
so the finished folders can be copied into results_rev/ there and read by collect.py."""
import argparse, os, subprocess, sys, time, glob
ap = argparse.ArgumentParser()
ap.add_argument('runlist'); ap.add_argument('--only', action='append', default=[])
ap.add_argument('--epochs', type=int, default=100000); ap.add_argument('--out', default='results_local')
ap.add_argument('--allow-cpu', action='store_true', help='run even if no CUDA GPU is found (only for tests)')
a = ap.parse_args()
try:
    import torch
    gpu = torch.cuda.is_available()
    print('GPU:', torch.cuda.get_device_name(0) if gpu else 'none found', '| torch', torch.__version__, flush=True)
except ImportError:
    sys.exit('torch is not installed in this Python environment')
if not gpu and not a.allow_cpu:
    sys.exit('No CUDA GPU visible to torch: install the CUDA build of torch (see README_LOCAL.txt). Stopping so nothing runs on the CPU.')
# UTF-8 output: the scripts print symbols such as Omega and arrows, which a Windows code page cannot encode
env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
root = os.path.dirname(os.path.abspath(__file__)); out_root = os.path.join(root, a.out); os.makedirs(out_root, exist_ok=True)

# A RUNNING file marks a run that some window is working on, so several windows (or a window started later)
# can share overlapping run lists without doing a run twice. A marker left by a crashed or killed window is
# ignored: on Linux/Mac if its process no longer exists, on Windows if it is older than 30 hours.
def _lock_alive(path):
    try:
        pid, t0 = open(path).read().split()[:2]; pid, t0 = int(pid), float(t0)
    except Exception:
        # empty or half-written: another window created it a moment ago, unless it is old
        try: return time.time() - os.path.getmtime(path) < 120
        except OSError: return False
    if os.name == 'nt':
        return time.time() - t0 < 30 * 3600
    try:
        os.kill(pid, 0); return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
def take_lock(out):
    path = os.path.join(out, 'RUNNING')
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f'{os.getpid()} {time.time()}'.encode()); os.close(fd); return True
        except FileExistsError:
            if _lock_alive(path): return False
            try: os.remove(path)
            except OSError: pass
    return False
runs = []
for line in open(os.path.join(root, a.runlist)):
    parts = [p.strip() for p in line.split('|')]
    if len(parts) < 5 or not parts[0]: continue
    if a.only and not any(parts[0].startswith(o) for o in a.only): continue
    runs.append(parts)
print(f'{len(runs)} run(s) selected', flush=True)
for tag, cdir, script, wall, args in runs:
    out = os.path.join(out_root, tag)
    if glob.glob(os.path.join(out, 'metrics*.npz')): print('done   ', tag); continue
    os.makedirs(out, exist_ok=True)
    if not take_lock(out): print('busy   ', tag, '(another window is running it)', flush=True); continue
    cmd = [sys.executable, '-u', '-X', 'utf8', script] + args.split() + ['--n-epochs', str(a.epochs), '--output-dir', out]
    print(time.strftime('%m-%d %H:%M'), 'start  ', tag, flush=True); t0 = time.time()
    try:
        with open(os.path.join(out, 'job.o'), 'w') as log:
            r = subprocess.run(cmd, cwd=os.path.join(root, 'cases', cdir), stdout=log, stderr=subprocess.STDOUT, env=env)
    finally:
        try: os.remove(os.path.join(out, 'RUNNING'))
        except OSError: pass
    print(time.strftime('%m-%d %H:%M'), 'ok     ' if r.returncode == 0 else f'FAILED ({r.returncode})', tag,
          f'{(time.time() - t0) / 3600:.2f} h', flush=True)
