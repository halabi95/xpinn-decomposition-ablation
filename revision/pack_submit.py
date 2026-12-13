#!/usr/bin/env python3
"""Submit runs 8 to a GPU node instead of one per node.

In the SQUID and SQUID-H classes a GPU job gets a whole node (8 A100s) even with gpunum_job=1, so one run per job
leaves 7 GPUs idle and needs one free node per run. This packs up to 8 runs into one job, one GPU each.

usage (from sr_revision):
  python3 pack_submit.py re10k_v2/re10k_v2.txt --results results_re10k_v2 --first-id 1879995 [--queue SQUID-H] [--dry]
Skips runs that already have metrics, and runs whose one-per-node job (IDs from --first-id, in list order) is
still running. Refuses to submit while any of those jobs is still queued (cancel them first)."""
import os, sys, subprocess, argparse

ap = argparse.ArgumentParser()
ap.add_argument('list'); ap.add_argument('--results', required=True); ap.add_argument('--first-id', type=int, required=True)
ap.add_argument('--queue', default='SQUID-H'); ap.add_argument('--per', type=int, default=8)
ap.add_argument('--dry', action='store_true'); ap.add_argument('--qstat-file')
a = ap.parse_args()
ROOT = os.path.dirname(os.path.abspath(__file__))
runs = []
for line in open(a.list):
    f = [x.strip() for x in line.split('|')]
    if len(f) == 5 and f[0]:
        runs.append(f)
qs = open(a.qstat_file).read() if a.qstat_file else subprocess.run(['qstat'], capture_output=True, text=True).stdout
state = {}
for line in qs.splitlines():
    w = line.split()
    if w and w[0].endswith('.sqd') and w[0][:-4].isdigit():
        k = int(w[0][:-4]) - a.first_id
        if 0 <= k < len(runs):
            state[runs[k][0]] = w[5]
queued = [t for t, s in state.items() if s != 'RUN']
if queued:
    sys.exit('%d of the one-per-node jobs are still waiting (%s ...). Cancel them first:\n'
             "  qstat | awk '$6==\"QUE\"{print $1}' | xargs qdel" % (len(queued), queued[0]))
todo, skipped = [], []
for r in runs:
    out = os.path.join(ROOT, a.results, r[0])
    done = os.path.isdir(out) and any(n.startswith('metrics') and n.endswith('.npz') for n in os.listdir(out))
    if done or state.get(r[0]) == 'RUN':
        skipped.append((r[0], 'done' if done else 'running')); continue
    todo.append(r)
for t, why in skipped:
    print('skip', why, t)
# long runs together, short (single-network) runs together, so a pack is not held up by one slow member
todo.sort(key=lambda r: ('single' not in r[2], r[0]))
packs = [todo[i:i + a.per] for i in range(0, len(todo), a.per)]
pdir = os.path.join(ROOT, a.results, 'packs'); os.makedirs(pdir, exist_ok=True)
for k, P in enumerate(packs, 1):
    name = 'pack%02d' % k
    wall = 12   # runs take 2.5 to 4.6 h on an A100 (one took 9.7 h); a short request starts sooner
    lines = ['#!/bin/bash', '#PBS -N v2_%s' % name, '#PBS -q %s' % a.queue, '#PBS --group=hp260073',
             '#PBS -l elapstim_req=%d:00:00' % wall, '#PBS -l gpunum_job=8', '#PBS -l cpunum_job=76',
             '#PBS -l memsz_job=240gb', '#PBS -j o', '#PBS -o %s/%s.o' % (pdir, name), '#PBS -V',
             'source /sqfs/work/hp240004/z6b512/miniforge/etc/profile.d/conda.sh',
             'conda activate /sqfs/work/hp240004/z6b512/conda_env/sphinx',
             'export OMP_NUM_THREADS=8', 'echo "start $(date) on $(uname -n)"', 'PIDS=()']
    for g, (tag, cdir, script, w, args) in enumerate(P):
        out = os.path.join(ROOT, a.results, tag)
        lines += ['mkdir -p %s' % out,
                  '( cd %s/cases/%s && CUDA_VISIBLE_DEVICES=%d exec python3 -u %s %s --n-epochs 100000 --output-dir %s '
                  '> %s/job.o 2>&1 ) &' % (ROOT, cdir, g, script, args, out, out),
                  'PIDS+=($!); echo "GPU %d: %s"' % (g, tag)]
    lines += ['wait "${PIDS[@]}"', 'echo "end $(date)"']
    js = os.path.join(pdir, name + '.sh')
    open(js, 'w').write('\n'.join(lines) + '\n')
    open(os.path.join(pdir, name + '.txt'), 'w').write('\n'.join(r[0] for r in P) + '\n')
    if a.dry:
        print('dry   ', name, len(P), 'runs, %d h requested' % wall)
    else:
        r = subprocess.run(['qsub', js], capture_output=True, text=True)
        print(name, len(P), 'runs:', (r.stdout + r.stderr).strip())
print('%d runs in %d job(s), %d skipped' % (len(todo), len(packs), len(skipped)))
