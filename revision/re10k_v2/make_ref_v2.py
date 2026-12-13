#!/usr/bin/env python3
"""Replace the Re = 10,000 reference by the mesh-converged SU2 solution (s = 0.125, 1,128,912 points), sampled onto
the same evaluation grid as the stored reference (refcheck2). Keeps every other array of the stored file.
The original file is kept as naca0012_re10k_aoa5_reference_original.npz (written once, never overwritten).
usage (from sr_revision):  python3 re10k_v2/make_ref_v2.py"""
import os, shutil, sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = os.path.join(ROOT, 'cases', 'naca0012_re10k')
REF = os.path.join(CASE, 'naca0012_re10k_aoa5_reference.npz')
ORIG = os.path.join(CASE, 'naca0012_re10k_aoa5_reference_original.npz')
NEW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'refcheck_out', 'samples2', 's0125.npz')
if not os.path.exists(ORIG):
    shutil.copy2(REF, ORIG); print('kept the original reference as', ORIG)
S = dict(np.load(ORIG, allow_pickle=True))
N = np.load(NEW)
assert np.array_equal(S['x_grid'], N['x_grid']) and np.array_equal(S['y_grid'], N['y_grid']), 'grids differ'
for k in ('U', 'V', 'P', 'nu_t'):
    assert np.array_equal(np.isnan(S['U']), np.isnan(N[k])), 'masks differ in ' + k
def rel(a, b, gauge=False):
    m = np.isfinite(a) & np.isfinite(b); a, b = a[m], b[m]
    if gauge: a, b = a - a.mean(), b - b.mean()
    return 100 * np.linalg.norm(a - b) / np.linalg.norm(b)
out = dict(S)
for k in ('U', 'V', 'P', 'nu_t'):
    out[k] = N[k].astype(np.float64)
out['nu_eff'] = float(S['nu']) + out['nu_t']
out['Cl'], out['Cd'] = np.float64(N['CL']), np.float64(N['CD'])
out['mesh_points'] = np.int64(N['npts'])
out['reference_version'] = np.array('v2: SU2 8.3 INC_RANS SST, original settings, gmsh recipe at 1/8 of the original sizes')
np.savez(REF, **out)
print('new reference written:', REF)
print('  mesh points %d, Cl %.4f (was %.4f), Cd %.5f (was %.5f), max nu_t/nu %.2f (was %.2f)' % (
    out['mesh_points'], out['Cl'], S['Cl'], out['Cd'], S['Cd'], np.nanmax(out['nu_t']) / S['nu'], np.nanmax(S['nu_t']) / S['nu']))
print('  original vs new (relative L2 %%): u %.2f  v %.2f  p (mean removed) %.2f' % (
    rel(S['U'], out['U']), rel(S['V'], out['V']), rel(S['P'], out['P'], True)))
