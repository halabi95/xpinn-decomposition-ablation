#!/usr/bin/env python3
"""Evaluate the saved networks of finished runs directly (no grid interpolation, no nearest-value filling).
The reconstructed field is formed exactly as in the case scripts: at a point covered by several subdomains,
the mean of the predictions of all networks whose evaluation region contains it.

Surface mode writes, for each run, <run>/surface.csv with points offset by DELTA (in units of chord or
diameter) along the outward wall normal: side, s (x/c for the airfoil, angle in degrees for the cylinder),
x, y, u, v, p, and p_aligned = p shifted by the domain-mean difference to the reference field, which removes
the pressure gauge (needed for velocity-only runs, harmless otherwise).

usage (from sr_revision/):
  python3 offline/evaluate_saved.py results_rev base__re1k__nn__s42            # one run
  python3 offline/evaluate_saved.py results_rev base__re1k                     # every finished run whose name starts with this
options: --delta 0.005  --n 300
"""
import sys, os, glob, argparse, io, contextlib, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'offline')); import weighting as W
ap = argparse.ArgumentParser(); ap.add_argument('results'); ap.add_argument('prefix')
ap.add_argument('--delta', type=float, default=0.005); ap.add_argument('--n', type=int, default=300)
ap.add_argument('--script'); ap.add_argument('--args', default=None, help='testing only: case script and its arguments')
ap.add_argument('--case-dir'); A = ap.parse_args()

def run_line(tag):
    for f in sorted(glob.glob(os.path.join(ROOT, 'tier*.txt'))) + sorted(glob.glob(os.path.join(ROOT, '*local*.txt'))):
        for line in open(f):
            parts = [p.strip() for p in line.split('|')]
            if len(parts) == 5 and parts[0] == tag: return parts[1], parts[2], parts[4]
    raise SystemExit(f'run {tag} not found in any tier*.txt')

def load_run(cdir, script, args, run_dir):
    os.chdir(os.path.join(ROOT, 'cases', cdir))
    argv = args.split() + ['--output-dir', '/tmp/_eval_probe']
    g = W.load(script, argv)
    width = 128
    if '--width' in argv: width = int(argv[argv.index('--width') + 1])
    state = torch.load(os.path.join(run_dir, 'models.pt'), map_location='cpu')
    nets = {}
    for k in g['subdomains']:
        m = g['SubPINN'](n_neurons=width); m.load_state_dict(state[k]); m.eval(); nets[k] = m
    return g, nets

def predict(g, nets, X, Y):
    acc = np.zeros((len(X), 3)); cnt = np.zeros(len(X))
    xy = torch.tensor(np.column_stack([X, Y]), dtype=torch.float32)
    with torch.no_grad():
        for k, sd in g['subdomains'].items():
            m = g['point_in_subdomain'](X, Y, sd)
            if m.any():
                acc[m] += nets[k](xy[torch.from_numpy(m)]).numpy(); cnt[m] += 1
    out = np.full((len(X), 3), np.nan); ok = cnt > 0; out[ok] = acc[ok] / cnt[ok, None]
    return out

def surface_points(g, delta, n):
    if 'naca0012_half_thickness' in g:
        th = np.linspace(0, np.pi, n); x = 0.5 * (1 - np.cos(th)); x = np.clip(x, 1e-6, 1.0)
        yt = g['naca0012_half_thickness'](x); dy = np.gradient(yt, x)
        rows = []
        for side, sgn in (('upper', 1.0), ('lower', -1.0)):
            nx, ny = -dy, sgn * np.ones_like(x); nrm = np.hypot(nx, ny)
            rows.append((side, x, x + delta * nx / nrm, sgn * yt + delta * ny / nrm))
        return rows
    R = 0.5; cx, cy = g.get('cx', 0.0), g.get('cy', 0.0)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [('surface', np.degrees(th), cx + (R + delta) * np.cos(th), cy + (R + delta) * np.sin(th))]

def gauge_shift(g, run_dir):
    f = glob.glob(os.path.join(run_dir, 'metrics*.npz'))[0]; d = np.load(f)
    Pr, Pp = g['P_ref'] if 'P_ref' in g else None, d['P_pred']
    if Pr is None: return 0.0
    m = np.isfinite(Pr) & np.isfinite(Pp)
    return float(Pr[m].mean() - Pp[m].mean())

if A.script:
    runs = [(A.prefix, A.case_dir, A.script, A.args, os.path.join(A.results, A.prefix))]
else:
    tags = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(A.results, A.prefix + '*', 'models.pt')))
    runs = [(t,) + run_line(t) + (os.path.join(os.path.abspath(A.results), t),) for t in tags]
print(f'{len(runs)} run(s)')
for tag, cdir, script, args, run_dir in runs:
    run_dir = os.path.abspath(run_dir)
    with contextlib.redirect_stdout(io.StringIO()):
        g, nets = load_run(cdir, script, args, run_dir)
    shift = gauge_shift(g, run_dir)
    lines = ['side,s,x,y,u,v,p,p_aligned']
    for side, s, X, Y in surface_points(g, A.delta, A.n):
        out = predict(g, nets, X, Y)
        for i in range(len(X)):
            lines.append(f'{side},{s[i]:.6f},{X[i]:.6f},{Y[i]:.6f},{out[i,0]:.6e},{out[i,1]:.6e},{out[i,2]:.6e},{out[i,2] + shift:.6e}')
    open(os.path.join(run_dir, 'surface.csv'), 'w').write('\n'.join(lines) + '\n')
    print(f'  {tag}: surface.csv written ({len(lines) - 1} points, gauge shift {shift:+.4f})')
