#!/usr/bin/env python3
"""Per-run diagnostics from the stored grids (metrics*.npz) and the direct surface evaluation (surface.csv):

  u, v, p_gauge        whole-domain relative L2 errors (%), recomputed as a cross-check of collect.py
  nb_u, nb_v, nb_p     near-body region errors (%), as defined in Methods: RMS error in the region divided by the
                       RMS reference value over the whole domain; pressure with each field's domain mean removed.
                       Region: disk r < 1.5D about the cylinder centre; airfoil box -0.3 < x/c < 1.8, |y/c| < 0.35
  peak_direct          suction peak from direct network evaluation (surface.csv, gauge-aligned): airfoil upper side,
                       cylinder whole surface
  peak_grid            the same, but extracted from the stored grid as in the submitted version: cells within one grid
                       cells masked in either stored field (body and wall margin), masked cells filled with the nearest
                       valid value, then bilinear interpolation at the same points
  rms_dg, max_dg       RMS and largest |direct - grid| over the surface points
  peak_ref_grid        reference suction peak extracted from the reference grid the same way

usage (from sr_revision/):  python3 offline/post4.py RESULTS PREFIX [PREFIX ...] > post4.csv
"""
import sys, os, csv, argparse, numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.interpolate import RegularGridInterpolator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runtools as RT

ap = argparse.ArgumentParser(); ap.add_argument('results'); ap.add_argument('prefixes', nargs='+')
ap.add_argument('--script'); ap.add_argument('--args'); ap.add_argument('--case-dir')   # testing only
A = ap.parse_args()
CACHE = {}


def case_env(cdir, script, args, run_dir):
    if cdir not in CACHE:
        g, _ = RT.load_run(cdir, script, args, run_dir, with_nets=False)
        X, Y = np.asarray(g['X_ref']), np.asarray(g['Y_ref'])
        airfoil = 'naca0012_half_thickness' in g
        dx, dy = abs(X[0, 1] - X[0, 0]), abs(Y[1, 0] - Y[0, 0])
        if airfoil:
            xx = np.clip(X, 0, 1); yt = g['naca0012_half_thickness'](xx)
            wall = (X >= -dx) & (X <= 1 + dx) & (np.abs(Y) < yt + max(dx, dy))
            region = (X > -0.3) & (X < 1.8) & (np.abs(Y) < 0.35)
        else:
            cx, cy = g.get('cx', 0.0), g.get('cy', 0.0); r = np.hypot(X - cx, Y - cy)
            wall = r < 0.5 + max(dx, dy); region = r < 1.5
        CACHE[cdir] = dict(X=X, Y=Y, U=np.asarray(g['U_ref']), V=np.asarray(g['V_ref']), P=np.asarray(g['P_ref']),
                           airfoil=airfoil, wall=wall, region=region, xg=X[0, :], yg=Y[:, 0])
    return CACHE[cdir]


def extract(field, bad, xg, yg, x, y):
    F = np.array(field, dtype=float)
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
    F = F[tuple(idx)]
    return RegularGridInterpolator((yg, xg), F, bounds_error=False, fill_value=None)(np.column_stack([y, x]))


def rel(a, b, m, norm):
    return float(np.sqrt(np.mean((a[m] - b[m])**2)) / norm * 100)


cols = ['tag', 'u', 'v', 'p_gauge', 'nb_u', 'nb_v', 'nb_p', 'peak_direct', 'peak_grid', 'rms_dg', 'max_dg', 'peak_ref_grid']
w = csv.writer(sys.stdout); w.writerow(cols)
if A.script:
    runs = [(A.prefixes[0], A.case_dir, A.script, A.args, os.path.abspath(os.path.join(A.results, A.prefixes[0])))]
else:
    runs = [r for p in A.prefixes for r in RT.finished_runs(A.results, p)]
for tag, cdir, script, args, run_dir in runs:
    try:
        E = case_env(cdir, script, args, run_dir)
        d = np.load(RT.metrics_file(run_dir))
        Up, Vp, Pp = d['U_pred'], d['V_pred'], d['P_pred']
        valid = ~np.isnan(E['U']) & ~np.isnan(Up)
        nu_, nv_, np_ = (float(np.sqrt(np.mean(E[k][valid]**2))) for k in ('U', 'V', 'P'))
        Pr0, Pp0 = E['P'] - E['P'][valid].mean(), Pp - Pp[valid].mean()
        np0 = float(np.sqrt(np.mean(Pr0[valid]**2)))
        reg = valid & E['region']
        row = dict(tag=tag, u=rel(Up, E['U'], valid, nu_), v=rel(Vp, E['V'], valid, nv_), p_gauge=rel(Pp0, Pr0, valid, np0),
                   nb_u=rel(Up, E['U'], reg, nu_), nb_v=rel(Vp, E['V'], reg, nv_), nb_p=rel(Pp0, Pr0, reg, np0))
        S = list(csv.DictReader(open(os.path.join(run_dir, 'surface.csv'))))
        x = np.array([float(r['x']) for r in S]); y = np.array([float(r['y']) for r in S])
        p = np.array([float(r['p']) for r in S]); pa = np.array([float(r['p_aligned']) for r in S])
        side = np.array([r['side'] for r in S]); shift = float(np.mean(pa - p))
        bad = np.isnan(Pp) | np.isnan(E['P'])          # one mask for both fields, as in the submitted extraction
        pg = extract(Pp, bad, E['xg'], E['yg'], x, y) + shift
        pr = extract(E['P'], bad, E['xg'], E['yg'], x, y)
        sel = (side == 'upper') if E['airfoil'] else np.ones(len(x), bool)
        row.update(peak_direct=float(pa[sel].min()), peak_grid=float(pg[sel].min()), rms_dg=float(np.sqrt(np.mean((pa - pg)**2))),
                   max_dg=float(np.abs(pa - pg).max()), peak_ref_grid=float(pr[sel].min()))
        w.writerow([row[c] if isinstance(row[c], str) else f'{row[c]:.6g}' for c in cols]); sys.stdout.flush()
    except Exception as e:
        print(f'  {tag}: FAILED {type(e).__name__}: {e}', file=sys.stderr)
