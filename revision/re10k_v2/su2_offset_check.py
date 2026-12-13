#!/usr/bin/env python3
"""Surface pressure of the Re = 10,000 reference at the points of the direct surface evaluation (0.005c outside the wall):
the SU2 solution on the finest mesh interpolated there directly, against the 0.01c evaluation grid interpolated there as in
the paper (masked cells filled with the nearest valid value), plus the SU2 wall pressure itself.
usage (from sr_revision/):  python3 re10k_v2/su2_offset_check.py [flow.vtu] [surface.csv] [reference.npz] > su2_offset_v2.txt
Writes su2_offset_v2.csv (side, s, x, y, p_su2, p_grid)."""
import os, sys, csv, glob, numpy as np
from scipy.interpolate import griddata, RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'refcheck2'))
import su2tools as T

vtu = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'refcheck_out', 'su2_s0125', 'flow.vtu')
if len(sys.argv) > 2:
    surf = sys.argv[2]
else:
    cand = [os.path.join(ROOT, 'results_re10k_v2', 'base__re10k__nn__s42', 'surface.csv')] + \
           sorted(glob.glob(os.path.join(ROOT, 'results_re10k_v2', '*', 'surface.csv')))
    surf = next(c for c in cand if os.path.exists(c))
refp = sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, 'cases', 'naca0012_re10k', 'naca0012_re10k_aoa5_reference.npz')

rows = list(csv.DictReader(open(surf)))
side = np.array([r['side'] for r in rows]); s = np.array([float(r['s']) for r in rows])
X = np.array([float(r['x']) for r in rows]); Y = np.array([float(r['y']) for r in rows])

V = T.read_su2_vtu(vtu)
P = V['Points'][:, :2].astype(float); pr = V['Pressure'].astype(float)
box = (P[:, 0] > -0.2) & (P[:, 0] < 1.2) & (np.abs(P[:, 1]) < 0.3)
p_su2 = griddata(P[box], pr[box], (X, Y), method='linear')

d = np.load(refp); Pg = d['P'].copy(); bad = np.isnan(Pg)
idx = distance_transform_edt(bad, return_distances=False, return_indices=True); Pf = Pg[tuple(idx)]
xg, yg = d['x_grid'], d['y_grid']
if Pf.shape != (len(yg), len(xg)): Pf = Pf.T
p_grid = RegularGridInterpolator((yg, xg), Pf)(np.column_stack([Y, X]))

up = side == 'upper'; le = s < 0.1
dif = p_su2 - p_grid
rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
iw = T.wall_nodes(V); Pw = P[iw]; pw = pr[iw]; upw = Pw[:, 1] > 0
print(f'flow.vtu: {vtu} ({len(pr)} points), surface points: {surf} ({len(X)}), reference: {refp}')
print(f'far-field pressure {T.p_far(V):.2e} (pressures below are raw SU2 values, the gauge of the reference)')
print(f'suction peak at the offset points, upper side: SU2 {np.nanmin(p_su2[up]):.3f} at x/c {s[up][np.nanargmin(p_su2[up])]:.3f}, '
      f'grid {np.nanmin(p_grid[up]):.3f} at x/c {s[up][np.nanargmin(p_grid[up])]:.3f}')
print(f'RMS difference SU2 - grid: whole surface {rms(dif):.4f}, leading-edge region x/c < 0.1 {rms(dif[le]):.4f}, '
      f'elsewhere {rms(dif[~le]):.4f}; largest |difference| {np.nanmax(np.abs(dif)):.4f}')
print(f'SU2 wall pressure: upper-side minimum {pw[upw].min():.3f} at x/c {Pw[upw][np.argmin(pw[upw]), 0]:.3f}, maximum {pw.max():.3f}')
with open('su2_offset_v2.csv', 'w') as f:
    f.write('side,s,x,y,p_su2,p_grid\n')
    for i in range(len(X)):
        f.write(f'{side[i]},{s[i]:.6f},{X[i]:.6f},{Y[i]:.6f},{p_su2[i]:.6e},{p_grid[i]:.6e}\n')
