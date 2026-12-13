#!/usr/bin/env python3
"""Reference-solution check (Reviewer 2, point 3): mesh-level and iteration differences of the three steady
reference solutions, in the paper's error metric (relative L2 over the evaluation grid, pressure with each field's
domain mean removed), plus forces, wall-pressure peaks and residuals.
usage: python refcheck_analysis.py  -> data/revision/reference_check/refcheck_summary.txt and refcheck_metrics.csv
Needs the outputs of revision/refcheck (refcheck_out/, set REFCHECK_OUT). "stored" is the reference of each case as
stored when this check ran; for Re = 10,000 that is the original-mesh file (naca0012_re10k_aoa5_reference_original.npz)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # this folder's modules
import os, glob, csv, json
import numpy as np
from scipy.interpolate import griddata
import paths

RC = paths.REFCHECK_OUT
REPO = paths.CASES
OUT = os.path.join(paths.DATA, 'reference_check')
lines, rows = [], []


def say(s=''):
    print(s); lines.append(s)


def rel(a, b, mask, gauge=False):
    a = a[mask]; b = b[mask]
    if gauge:
        a = a - a.mean(); b = b - b.mean()
    return 100.0 * np.linalg.norm(a - b) / np.linalg.norm(b)


def compare(case, name_a, A, name_b, B, note=''):
    m = np.isfinite(A['U']) & np.isfinite(B['U']) & np.isfinite(A['P']) & np.isfinite(B['P'])
    r = dict(case=case, a=name_a, b=name_b, u=rel(A['U'], B['U'], m), v=rel(A['V'], B['V'], m),
             p=rel(A['P'], B['P'], m, gauge=True), n=int(m.sum()), note=note)
    rows.append(r)
    say(f'  {name_a:>16s} vs {name_b:<16s}  u {r["u"]:7.3f}%  v {r["v"]:7.3f}%  p {r["p"]:7.3f}%   ({r["n"]} points) {note}')
    return r


def npz(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


# ------------------------------------------------------------------ cylinder Re 40
say('CYLINDER Re = 40 (FEniCS, P2/P1). L1 = original gmsh recipe regenerated; L2, L3 = sizes /2, /4. '
    'L0 (sizes x2) did not converge from the zero initial guess with the original Newton settings.')
S = npz(f'{REPO}/cylinder_re40/cylinder_re40_reference.npz')
C = {L: npz(f'{RC}/cyl_L{L}.npz') for L in (1, 2, 3)}
for L, d in C.items():
    say(f'  L{L}: cells {int(d["cells"])}, dofs {int(d["dofs"])}, h_min {float(d["hmin"]):.4f}, Newton its '
        f'{int(d["newton_iterations"])}, residual {float(d["residual_initial"]):.2e} -> {float(d["residual_final"]):.2e}, '
        f'Cd {float(d["Cd"]):.5f}, L/D {float(d["Lr"]):.4f}, wall Cp min {2 * d["p_cyl"].min():.4f} max {2 * d["p_cyl"].max():.4f}')
say(f'  stored reference: Cd {float(S["Cd"]):.5f}, wall Cp min {2 * S["p_cyl"].min():.4f} max {2 * S["p_cyl"].max():.4f}')
cd = [float(C[L]['Cd']) for L in (1, 2, 3)]
q = (cd[1] - cd[0]) / (cd[2] - cd[1]); p_ord = np.log(q) / np.log(2); cd_ext = cd[2] + (cd[2] - cd[1]) / (q - 1)
say(f'  Cd change L1->L2 {100*(cd[1]/cd[0]-1):+.3f}%, L2->L3 {100*(cd[2]/cd[1]-1):+.3f}%, observed order {p_ord:.2f}, '
    f'Richardson Cd {cd_ext:.5f} (L1 {100*(cd[0]/cd_ext-1):+.3f}%)')
compare('cyl', 'stored', S, 'L1', C[1], 'reproduction')
compare('cyl', 'L1', C[1], 'L3', C[3])
compare('cyl', 'L2', C[2], 'L3', C[3])
compare('cyl', 'stored', S, 'L3', C[3], 'reference vs finest')

# ------------------------------------------------------------------ NACA 0012 Re 1,000
say('\nNACA 0012 Re = 1,000 (FEniCS, P2/P1). L1 = original mesh (2 refinement passes); L0, L2 = 1 and 3 passes.')
S = npz(f'{REPO}/naca0012_re1k/naca0012_re1000_aoa5_reference.npz')
N = {L: npz(f'{RC}/naca1k_L{L}.npz') for L in (0, 1, 2)}
for L, d in N.items():
    say(f'  L{L}: cells {int(d["cells"])}, dofs {int(d["dofs"])}, h_min {float(d["hmin"]):.2e}, Re reached '
        f'{int(d["Re_reached"])}, final residual {float(d["residual_final"]):.2e}, Cd {float(d["Cd"]):.5f}, '
        f'Cl {float(d["Cl"]):.5f}, gauge-aligned Cp_upper min (0.005c above the wall) {np.nanmin(d["Cp_upper"] - 2 * np.nanmean(d["P"])):.4f}')
say(f'  stored reference: Cd {float(S["Cd"]):.5f}, Cl {float(S["Cl"]):.5f}, gauge-aligned Cp_upper min {np.nanmin(S["Cp_upper"] - 2 * np.nanmean(S["P"])):.4f}'
    '  (pressure level is arbitrary in this setup: no pressure condition, so only gauge-aligned values compare)')
for k in ('Cd', 'Cl'):
    a, b, c = (float(N[L][k]) for L in (0, 1, 2))
    say(f'  {k} change L0->L1 {100*(b/a-1):+.3f}%, L1->L2 {100*(c/b-1):+.3f}%')
compare('re1k', 'stored', S, 'L1', N[1], 'reproduction')
compare('re1k', 'L0', N[0], 'L2', N[2])
compare('re1k', 'L1', N[1], 'L2', N[2])
compare('re1k', 'stored', S, 'L2', N[2], 'reference vs finest')

# ------------------------------------------------------------------ NACA 0012 Re 10,000 (SU2)
say('\nNACA 0012 Re = 10,000 (SU2 8.3, INC_RANS SST).')
S = npz(paths.REF10K_ORIGINAL)
X, Y = S['X'], S['Y']
xi = np.column_stack([X.ravel(), Y.ravel()])
mask_store = ~np.isfinite(S['U'])


def from_points(xy, u, v, p):
    out = {}
    for k, f in (('U', u), ('V', v), ('P', p)):
        g = griddata(xy, f, xi, method='linear').reshape(X.shape)
        g[mask_store] = np.nan
        out[k] = g
    return out


def from_restart(path):
    a = np.genfromtxt(path, delimiter=',', names=True)
    xy = np.column_stack([a['x'], a['y']])
    d = from_points(xy, a['Velocity_x'], a['Velocity_y'], a['Pressure'])
    d['npts'] = len(a)
    r = np.hypot(a['x'] - 0.5, a['y'])
    d['p_far'] = float(a['Pressure'][r > 25].mean())
    return d


def read_su2_vtu(path):
    """SU2 VTU with appended raw data and UInt64 block headers: points and point arrays."""
    import re
    raw = open(path, 'rb').read()
    head, _, rest = raw.partition(b'<AppendedData encoding="raw">')
    base = rest.index(b'_') + 1
    dt = {'Float32': '<f4', 'Float64': '<f8', 'Int32': '<i4', 'Int64': '<i8', 'UInt8': 'u1'}
    out = {}
    for m_ in re.finditer(rb'<DataArray type="(\w+)" Name="([^"]*)" NumberOfComponents= "(\d+)" offset="(\d+)"', head):
        typ, name, nc, off = m_.group(1).decode(), m_.group(2).decode(), int(m_.group(3)), int(m_.group(4))
        start = base + off
        nbytes = int(np.frombuffer(rest[start:start + 8], '<u8')[0])
        a = np.frombuffer(rest[start + 8:start + 8 + nbytes], dt[typ])
        out[name or 'Points'] = a.reshape(-1, nc) if nc > 1 else a
    return out


V = read_su2_vtu(f'{RC}/orig/flow.vtu')
orig = from_points(V['Points'][:, :2].astype(float), V['Velocity'][:, 0].astype(float), V['Velocity'][:, 1].astype(float),
                   V['Pressure'].astype(float))
compare('re10k', 'regridded orig', orig, 'stored', S, 'method check (original flow.vtu)')


def hist_last(path):
    rows_ = list(csv.reader(open(path)))
    hdr = [h.strip().strip('"') for h in rows_[0]]
    last = [float(x) for x in rows_[-1]]
    return dict(zip(hdr, last)), len(rows_) - 1


def wall_cp(path, p_far):
    a = np.genfromtxt(path, delimiter=',', names=True)
    cp = 2.0 * (a['Pressure'] - p_far)
    up = a['y'] > 0
    return cp[up].min(), cp.max(), a['x'][up][np.argmin(cp[up])]


R = {}
for name, f, h, sfile in (('coarse', 'su2_coarse/restart_flow.csv', 'su2_coarse/history.csv', 'su2_coarse/surface_flow.csv'),
                          ('original', 'su2_medium/it15000_restart_flow.csv', 'su2_medium/it15000_history.csv', 'su2_medium/it15000_surface_flow.csv'),
                          ('regenerated', 'su2_medium_regen/restart_flow.csv', 'su2_medium_regen/history.csv', 'su2_medium_regen/surface_flow.csv'),
                          ('fine', 'su2_fine/restart_flow.csv', 'su2_fine/history.csv', 'su2_fine/surface_flow.csv')):
    d = from_restart(f'{RC}/{f}')
    H, n = hist_last(f'{RC}/{h}')
    cpmin, cpmax, xmin = wall_cp(f'{RC}/{sfile}', d['p_far'])
    d.update(CL=H['CL'], CD=H['CD'], iters=n, res=H['rms[P]'], cpmin=cpmin, cpmax=cpmax, xmin=xmin)
    R[name] = d
    say(f'  {name:12s}: points {d["npts"]}, iterations {n}, final rms[P] {H["rms[P]"]:.2f}, rms[U] {H["rms[U]"]:.2f}, '
        f'CL {H["CL"]:.4f}, CD {H["CD"]:.5f}, wall Cp: suction peak {cpmin:.3f} at x/c {xmin:.3f}, max {cpmax:.3f}  (p_far {d["p_far"]:.2e})')
SV = read_su2_vtu(f'{RC}/orig/surface_flow.vtu')
cps = 2.0 * (SV['Pressure'].astype(float) - R['original']['p_far']); ys = SV['Points'][:, 1]
say(f'  stored run (orig/surface_flow.vtu): wall Cp suction peak {cps[ys > 0].min():.3f}, max {cps.max():.3f}; '
    f'stored npz Cd {float(S["Cd"]):.5f}, Cl {float(S["Cl"]):.5f}')
compare('re10k', 'original rerun', R['original'], 'stored', S, 'reproduction')
compare('re10k', 'regenerated', R['regenerated'], 'original rerun', R['original'], 'gmsh version, same sizes')
compare('re10k', 'coarse', R['coarse'], 'fine', R['fine'])
compare('re10k', 'original rerun', R['original'], 'fine', R['fine'])
compare('re10k', 'regenerated', R['regenerated'], 'fine', R['fine'])
compare('re10k', 'stored', S, 'fine', R['fine'], 'reference vs finest')
seg = sorted(glob.glob(f'{RC}/su2_medium/seg*_restart_flow.csv'))
say(f'  continuation: {len(seg)} segments of 200 iterations after iteration 15000')
compare('re10k', 'after +2000 its', from_restart(seg[-1]), 'original rerun', R['original'], 'iteration change')

with open(f'{OUT}/refcheck_metrics.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
open(f'{OUT}/refcheck_summary.txt', 'w').write('\n'.join(lines) + '\n')
