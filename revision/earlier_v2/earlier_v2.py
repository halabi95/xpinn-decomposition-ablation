#!/usr/bin/env python3
"""Rerun the earlier sweeps at Re = 10,000 on the converged reference: placement fraction (42 runs), overlap width
(12 runs), budget (12 runs) and physics only (N = 0, 3 runs), 69 in all. These are the sweeps behind Supplementary Tables S1 to S3 and S6 to S8 and
Supplementary Fig. S2. They use the original scripts of the earlier study, copied from its case folder, so the code is
the code that produced those sweeps; only the reference file is the converged one installed in
cases/naca0012_re10k. The non-overlapping near-body script gets the vectorized interface sampler
(speedup_D_interface.py), which returns bit-identical points.

Runs are packed 8 to a GPU node, one GPU each, into results_earlier_v2/<tag>; job scripts and run lists in
results_earlier_v2/packs. Runs that already have metrics are skipped, so the same line can be repeated.

usage (from sr_revision):
  python3 earlier_v2/earlier_v2.py --dry          prepare and list, submit nothing
  python3 earlier_v2/earlier_v2.py                prepare and submit (SQUID-H)
options: --src DIR (case folder of the earlier study), --queue SQUID|SQUID-H
"""
import os, sys, glob, shutil, hashlib, subprocess, argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--src', default='/sqfs2/cmc/1/home/z6b512/sphinx_project/GITHUB_CODE/SPHINX-main/cases/naca0012_re10k')
ap.add_argument('--queue', default='SQUID-H'); ap.add_argument('--dry', action='store_true')
ap.add_argument('--per', type=int, default=8); ap.add_argument('--results', default='results_earlier_v2')
A = ap.parse_args()

BASE = {'on': 'sphinx_naca_re10k.py', 'oq': 'sphinx_naca_re10k_A.py', 'nn': 'sphinx_naca_re10k_D.py',
        'nq': 'sphinx_naca_re10k_nonoverlap.py'}
DST = os.path.join(ROOT, 'earlier_v2', 'naca0012_re10k')
REF = os.path.join(ROOT, 'cases', 'naca0012_re10k', 'naca0012_re10k_aoa5_reference.npz')
SHIP = os.path.join(HERE, 'orig_scripts')        # copy of the four scripts from the public repository, as a fallback
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()

# 1. scripts of the earlier study (copied once; later calls keep the copies, including the sped-up sampler)
os.makedirs(DST, exist_ok=True)
src_ok = os.path.isdir(A.src) and all(os.path.exists(os.path.join(A.src, f)) for f in BASE.values())
print('earlier-study case folder:', A.src, 'found' if src_ok else 'NOT FOUND, using the copy shipped in earlier_v2/orig_scripts')
if src_ok:
    extra = sorted(os.path.basename(p) for p in glob.glob(os.path.join(A.src, '*w0*.py')))
    print('  width scripts in that folder:', ', '.join(extra) if extra else 'none')
for f in BASE.values():
    s = os.path.join(A.src if src_ok else SHIP, f); d = os.path.join(DST, f)
    if not os.path.exists(d):
        shutil.copy2(s, d)
    same = os.path.exists(os.path.join(SHIP, f)) and md5(s) == md5(os.path.join(SHIP, f))
    print(f'  {f:36s} {"identical to" if same else "DIFFERS from"} the public repository copy')

# 2. overlap-width variants: the earlier study's own files if present, else made by changing the half-width constant
WVAR = {}
for conf in ('on', 'oq'):
    base = BASE[conf]; stem = base[:-3]
    for w in ('050', '070'):
        name = f'{stem}_w{w}.py'; d = os.path.join(DST, name)
        if not os.path.exists(d):
            if src_ok and os.path.exists(os.path.join(A.src, name)):
                shutil.copy2(os.path.join(A.src, name), d)
            else:
                t = open(os.path.join(DST, base)).read()
                assert t.count('overlap = 0.3') == 1, f'half-width constant not found exactly once in {base}'
                open(d, 'w').write(t.replace('overlap = 0.3', f'overlap = 0.{w[1]}'))
        how = 'from the earlier study' if (src_ok and os.path.exists(os.path.join(A.src, name))) else f'made from {base}'
        diff = [l for l in zip(open(os.path.join(DST, base)).read().splitlines(), open(d).read().splitlines()) if l[0] != l[1]]
        print(f'  {name:36s} {how}; lines differing from {base}: {len(diff)}' + (f' ({diff[0][1].strip()[:64]})' if diff else ''))
        WVAR[(conf, w)] = name

# 3. the converged reference, and the bit-identical fast sampler for the non-overlapping near-body script
r = np.load(REF)
if 'mesh_points' not in r.files or int(r['mesh_points']) != 1128912:
    sys.exit(f'ABORT: {REF} is not the converged reference (run re10k_v2/make_ref_v2.py first)')
shutil.copy2(REF, os.path.join(DST, 'naca0012_re10k_aoa5_reference.npz'))
print(f'reference: converged SU2 solution ({int(r["mesh_points"])} points), Cl {float(r["Cl"]):.4f}')
dpath = os.path.join(DST, BASE['nn'])
if not os.path.exists(dpath + '.bak_slowsampler'):
    out = subprocess.run([sys.executable, os.path.join(ROOT, 'speedup_D_interface.py'), dpath], capture_output=True, text=True)
    print('  fast sampler:', (out.stdout + out.stderr).strip().splitlines()[-1] if (out.stdout + out.stderr).strip() else out.returncode)

# 4. the 66 runs
SEEDS = (42, 123, 456); runs = []
for f in ('0.0', '0.1', '0.2', '0.3', '0.4', '0.5'):
    for conf in ('on', 'oq'):
        for s in SEEDS:
            runs.append((f'earlier__re10k__{conf}_f{f}__s{s}', BASE[conf], f'--re 10000 --interface-frac {f} --seed {s} --n-points 200'))
for conf in ('nn', 'nq'):
    for s in SEEDS:
        runs.append((f'earlier__re10k__{conf}_f0.0__s{s}', BASE[conf], f'--re 10000 --interface-frac 0.0 --seed {s} --n-points 200'))
for conf in ('on', 'oq'):
    for w in ('050', '070'):
        for s in SEEDS:
            runs.append((f'earlier__re10k__{conf}_w{w}__s{s}', WVAR[(conf, w)], f'--re 10000 --interface-frac 0.1 --seed {s} --n-points 200'))
for n in (30, 50, 100, 500, 0):   # N = 0: physics only (quoted in the letter, R2.1)
    for s in SEEDS:
        runs.append((f'earlier__re10k__on_N{n}__s{s}', BASE['on'], f'--re 10000 --interface-frac 0.1 --seed {s} --n-points {n}'))
assert len(runs) == 69

# 5. pack 8 per node and submit
res = os.path.join(ROOT, A.results); pdir = os.path.join(res, 'packs'); os.makedirs(pdir, exist_ok=True)
todo = [x for x in runs if not glob.glob(os.path.join(res, x[0], 'metrics*.npz'))]
print(f'{len(runs)} runs defined, {len(runs) - len(todo)} already finished, {len(todo)} to run')
packs = [todo[i:i + A.per] for i in range(0, len(todo), A.per)]
for k, P in enumerate(packs, 1):
    name = 'pack%02d' % k
    L = ['#!/bin/bash', f'#PBS -N e2_{name}', f'#PBS -q {A.queue}', '#PBS --group=hp260073', '#PBS -l elapstim_req=12:00:00',
         '#PBS -l gpunum_job=8', '#PBS -l cpunum_job=76', '#PBS -l memsz_job=240gb', '#PBS -j o', f'#PBS -o {pdir}/{name}.o', '#PBS -V',
         'source /sqfs/work/hp240004/z6b512/miniforge/etc/profile.d/conda.sh',
         'conda activate /sqfs/work/hp240004/z6b512/conda_env/sphinx', 'export OMP_NUM_THREADS=8',
         'echo "start $(date) on $(uname -n)"', 'PIDS=()']
    for g, (tag, script, args) in enumerate(P):
        out = os.path.join(res, tag)
        L += [f'mkdir -p {out}',
              f'( cd {DST} && CUDA_VISIBLE_DEVICES={g} exec python3 -u {script} {args} --n-epochs 100000 --output-dir {out} > {out}/job.o 2>&1 ) &',
              f'PIDS+=($!); echo "GPU {g}: {tag}"']
    L += ['wait "${PIDS[@]}"', 'echo "end $(date)"']
    js = os.path.join(pdir, name + '.sh'); open(js, 'w').write('\n'.join(L) + '\n')
    open(os.path.join(pdir, name + '.txt'), 'w').write('\n'.join(t for t, _, _ in P) + '\n')
    if A.dry:
        print('dry   ', name, len(P), 'runs')
    else:
        o = subprocess.run(['qsub', js], capture_output=True, text=True); print(name, len(P), 'runs:', (o.stdout + o.stderr).strip())
print(f'{len(todo)} runs in {len(packs)} job(s)')
