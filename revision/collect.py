#!/usr/bin/env python3
"""Summarize finished revision runs.
usage: python3 collect.py [results_rev] [--csv out.csv]
Prints, per experiment / case / configuration: number of finished draws, mean and min-max of
u, v, p (raw normalization as in the submitted paper) and p with the domain mean removed, and training time."""
import sys, glob, os, re, numpy as np, collections, csv
root = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else 'results_rev'
out_csv = sys.argv[sys.argv.index('--csv') + 1] if '--csv' in sys.argv else None
rows, groups = [], collections.defaultdict(list)
for p in sorted(glob.glob(os.path.join(root, '*', 'metrics*.npz'))):
    tag = os.path.basename(os.path.dirname(p)); m = re.match(r'(.+?)__(.+?)__(.+?)__s(\d+)$', tag)
    if not m: continue
    exp, case, conf, seed = m.groups(); d = np.load(p, allow_pickle=True)
    g = lambda k: float(d[k]) if k in d.files else np.nan
    r = dict(tag=tag, exp=exp, case=case, conf=conf, seed=int(seed), u=g('u_err'), v=g('v_err'), p=g('p_err'),
             p_gauge=g('p_err_gauge'), hours=g('train_time') / 3600, draw=int(d['draw']) if 'draw' in d.files else -1)
    rows.append(r); groups[(exp, case, conf)].append(r)
print(f"{len(rows)} finished runs in {root}\n")
print(f"{'experiment':10s} {'case':6s} {'config':10s} {'n':>2s}  {'u %':>15s} {'v %':>17s} {'p %':>17s} {'p mean-removed %':>17s} {'hours':>6s}")
fmt = lambda a: f"{np.mean(a):6.2f} [{np.min(a):5.2f}-{np.max(a):5.2f}]" if len(a) > 1 else f"{a[0]:6.2f}" + ' ' * 14
for k in sorted(groups):
    G = groups[k]; A = {x: np.array([r[x] for r in G]) for x in ('u', 'v', 'p', 'p_gauge', 'hours')}
    print(f"{k[0]:10s} {k[1]:6s} {k[2]:10s} {len(G):2d}  {fmt(A['u']):>15s} {fmt(A['v']):>17s} {fmt(A['p']):>17s} {fmt(A['p_gauge']):>17s} {np.mean(A['hours']):6.1f}")
if out_csv:
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {out_csv}")
