#!/usr/bin/env python3
"""Thin-plate-spline RBF reconstruction on the revision's measurement draws.
Measurement points and values are taken from the case scripts themselves (sections 0-4 and 7,
via offline/weighting.load), so they are exactly the points the networks are trained on.
Error definition and evaluation mask follow analysis/sphinx_rbf_baseline.py.
usage (from sr_revision/):  python3 offline/rbf_draws.py [n_draws]"""
import sys, os, numpy as np
from scipy.interpolate import RBFInterpolator
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'offline')); import weighting as W
ND = int(sys.argv[1]) if len(sys.argv) > 1 else 20
CASES = [('cyl', 'cylinder_re40', 'sphinx_cylinder', [], 0.005), ('re1k', 'naca0012_re1k', 'sphinx_naca_re1k', [], 0.005),
         ('re10k', 'naca0012_re10k', 'sphinx_naca_re10k', ['--re', '10000'], 0.005)]
def rel(a, b):
    return np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)) * 100
rows = []
for tag, cdir, pre, extra, mm in CASES:
    os.chdir(os.path.join(ROOT, 'cases', cdir))
    for conf, script, f in (('f=0', pre + '_D_rev.py', 0.0), ('f=0.1 near-body bands', pre + '_rev.py', 0.1)):
        for d in range(ND if f == 0 else 3):
            g = W.load(script, extra + ['--interface-frac', str(f), '--seed', '42', '--draw', str(d), '--output-dir', '/tmp/_rbfprobe'])
            X, Y, U, V, P = g['X_ref'] if 'X_ref' in g else None, None, g['U_ref'], g['V_ref'], g['P_ref']
            Xg, Yg = np.meshgrid(g['x_grid'], g['y_grid'])
            body = g['inside_airfoil'] if 'inside_airfoil' in g else g['inside_cylinder']
            m = ~body(Xg.ravel(), Yg.ravel(), margin=mm) & np.isfinite(U.ravel())
            xy = np.column_stack([Xg.ravel()[m], Yg.ravel()[m]])
            e = {}
            for k, vals, ref in (('u', g['sparse_u'], U), ('v', g['sparse_v'], V), ('p', g['sparse_p'], P)):
                pred = RBFInterpolator(g['sparse_xy'], vals, kernel='thin_plate_spline', smoothing=0.0)(xy)
                r = ref.ravel()[m]; e[k] = rel(pred, r)
                if k == 'p': e['p_gauge'] = rel(pred - pred.mean(), r - r.mean())
            rows.append((tag, conf, d, e)); print(f"{tag:5s} {conf:22s} draw {d:2d}  u {e['u']:6.2f}  v {e['v']:6.2f}  p {e['p']:6.2f}  p(mean removed) {e['p_gauge']:6.2f}", flush=True)
print('\nsummary: mean [min-max] over draws')
for tag, cdir, *_ in CASES:
    for conf in ('f=0', 'f=0.1 near-body bands'):
        R = [r[3] for r in rows if r[0] == tag and r[1] == conf]
        for sub, lab in ((R[:3], 'draws 0-2'), (R, f'all {len(R)} draws')):
            if lab.startswith('all') and len(R) <= 3: continue
            s = '  '.join(f"{k} {np.mean([x[k] for x in sub]):6.2f} [{min(x[k] for x in sub):5.2f}-{max(x[k] for x in sub):5.2f}]" for k in ('u', 'v', 'p', 'p_gauge'))
            print(f"{tag:5s} {conf:22s} {lab:12s} {s}")
