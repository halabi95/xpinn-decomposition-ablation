"""Surface pressure from direct network evaluation (surface.csv at offset 0.005 along the wall normal)
against the reference interpolated at the same points (stored grid, masked cells filled with the nearest valid value)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # this folder's modules
import numpy as np, glob, os, csv, collections, statistics as st
from scipy.ndimage import distance_transform_edt
from scipy.interpolate import RegularGridInterpolator
import paths as V2P
REFF = V2P.REF
def ref_interp(case):
    d = np.load(REFF[case]); P = d['P'].copy(); bad = np.isnan(P)
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
    Pf = P[tuple(idx)]
    xg, yg = d['x_grid'], d['y_grid']
    if Pf.shape != (len(yg), len(xg)): Pf = Pf.T
    f = RegularGridInterpolator((yg, xg), Pf)
    return lambda x, y: f(np.column_stack([y, x])), d
REF = {c: ref_interp(c) for c in REFF}
def wall_ref(case, side, s, x, y):
    """Reference pressure at the evaluation points. Cylinder: the stored wall pressure of the FEniCS solution against
    angle (the 0.043D grid underestimates the suction minimum by 0.025). Airfoils: the 0.01c reference grid
    interpolated at the same points, as in the submitted extraction."""
    d = REF[case][1]
    if case == 'cyl':
        th = np.degrees(d['theta_cyl']); pc = d['p_cyl']
        return np.interp(s, np.r_[th, th[0] + 360], np.r_[pc, pc[0]])
    return REF[case][0](x, y)   # airfoils: reference grid interpolated at the same points (masked cells nearest-filled)
def load_surface(path):
    rows = list(csv.DictReader(open(path)))
    side = np.array([r['side'] for r in rows]); s = np.array([float(r['s']) for r in rows])
    x = np.array([float(r['x']) for r in rows]); y = np.array([float(r['y']) for r in rows])
    p = np.array([float(r['p']) for r in rows]); pa = np.array([float(r['p_aligned']) for r in rows])
    return side, s, x, y, p, pa
def metrics(case, side, s, x, y, pa):
    pr = wall_ref(case, side, s, x, y) if WALL else REF[case][0](x, y)
    dev = pa - pr
    if case == 'cyl':
        ip, ir = np.argmin(pa), np.argmin(pr)
        return dict(rms=np.sqrt(np.mean(dev**2)), maxabs=np.abs(dev).max(), peak=pa[ip], peak_ref=pr[ir], peak_dev=pa[ip]-pr[ir], peak_s=s[ip], peak_s_ref=s[ir])
    up = side == 'upper'
    ip = np.argmin(np.where(up, pa, np.inf)); ir = np.argmin(np.where(up, pr, np.inf))
    le = s < 0.1   # leading-edge region, both sides
    return dict(rms=np.sqrt(np.mean(dev**2)), maxabs=np.abs(dev).max(), peak=pa[ip], peak_ref=pr[ir], peak_dev=pa[ip]-pr[ir],
                peak_s=s[ip], peak_s_ref=s[ir], rms_le=np.sqrt(np.mean(dev[le]**2)), rms_aft=np.sqrt(np.mean(dev[~le]**2)))
def surface_path(tag):
    """data/revision/surfaces/<tag>.csv: the surface.csv written by revision/offline/evaluate_saved.py for that run."""
    return os.path.join(V2P.SURF, tag + '.csv')
def collect():
    out = []
    for f in sorted(glob.glob(os.path.join(V2P.SURF, '*.csv'))):
        tag = os.path.basename(f)[:-4]; exp, case, conf, seed = tag.split('__')
        side, s, x, y, p, pa = load_surface(f)
        out.append(dict(tag=tag, exp=exp, case=case, conf=conf, seed=seed, **metrics(case, side, s, x, y, pa)))
    return out
WALL = True
if __name__ == '__main__':
    R = collect()
    keys = list(R[0].keys())
    allk = sorted({k for r in R for k in r}, key=lambda k: (k not in keys, k))
    with open(os.path.join(V2P.DATA, 'surface_metrics.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=allk); w.writeheader(); [w.writerow(r) for r in R]
    G = collections.defaultdict(list)
    for r in R: G[(r['exp'], r['case'], r['conf'])].append(r)
    for case in ('cyl', 're1k', 're10k'):
        print(f'\n## {case}  reference peak (grid, same points): {G[("base",case,"nn")][0]["peak_ref"]:.3f}')
        for exp in ('base','single','single128','offq','offqov','nnstrict','nonut','lam1','lam100','uv','uvstrict','uvnoise2'):
            for conf in ('on','oq','nn','nq','single','single128','offq','offqov','nnstrict'):
                g = G.get((exp, case, conf))
                if not g: continue
                pk = [r['peak'] for r in g]; rms = [r['rms'] for r in g]
                extra = ''
                if case != 'cyl': extra = f"  rmsLE {st.mean(r['rms_le'] for r in g):.3f} rmsAft {st.mean(r['rms_aft'] for r in g):.3f}  x_peak {st.mean(r['peak_s'] for r in g):.3f}"
                print(f'  {exp:9s} {conf:9s} n={len(g)} peak {st.mean(pk):7.3f} [{min(pk):7.3f},{max(pk):7.3f}]  rms {st.mean(rms):.4f} [{min(rms):.4f}-{max(rms):.4f}]  maxabs {st.mean(r["maxabs"] for r in g):.3f}' + extra)
