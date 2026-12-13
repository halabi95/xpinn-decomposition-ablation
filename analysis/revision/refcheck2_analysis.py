"""Values for the text from the refcheck2 data (Re = 10,000 reference replaced by the finest SU2 level).
Input: the outputs of revision/refcheck2 (refcheck_out/, set REFCHECK_OUT). Output (data/revision/reference_check unless
RC2_OUT is set): refcheck2_values.json, refcheck2_report.txt, and the converged reference rebuilt from the finest level
exactly as revision/re10k_v2/make_ref_v2.py does (naca0012_re10k_aoa5_reference_rebuilt.npz)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # this folder's modules
import sys, os, csv, json, numpy as np
import paths
sys.path.insert(0, os.path.join(paths.ROOT, 'revision', 'offline'))
import residual_check as RC

IN = paths.REFCHECK_OUT
OLD = paths.REF10K_ORIGINAL
_O = os.environ.get('RC2_OUT', os.path.join(paths.DATA, 'reference_check'))
NEWREF = f'{_O}/naca0012_re10k_aoa5_reference_rebuilt.npz'
OUT = f'{_O}/refcheck2_values.json'
S = dict(np.load(OLD, allow_pickle=True))
N = np.load(f'{IN}/samples2/s0125.npz')
assert np.array_equal(S['x_grid'], N['x_grid']) and np.array_equal(S['y_grid'], N['y_grid'])
ref = dict(S)
for k in ('U', 'V', 'P', 'nu_t'):
    assert np.array_equal(np.isnan(S['U']), np.isnan(N[k]))
    ref[k] = N[k].astype(np.float64)
ref['nu_eff'] = float(S['nu']) + ref['nu_t']
ref['Cl'], ref['Cd'] = np.float64(N['CL']), np.float64(N['CD'])
ref['mesh_points'] = np.int64(N['npts'])
ref['reference_version'] = np.array('v2: SU2 8.3 INC_RANS SST, original settings, gmsh recipe at 1/8 of the original sizes')
np.savez(NEWREF, **ref)

V = json.load(open(OUT)) if os.path.exists(OUT) else {}
rep = []
def say(s): print(s); rep.append(s)

# residual of the implemented equations on the new reference (Table S12), and the omitted closure term
o = RC.run(NEWREF, 'NACA Re=10000 v2')
o_old = RC.run(OLD, 'NACA Re=10000 submitted')
for lab, d in (('new', o), ('submitted', o_old)):
    say(f'residual check ({lab}): ' + ', '.join(f'{k} {v:.4g}' for k, v in d.items() if isinstance(v, float)))
V['res_all_10k'] = 100 * o['mom_resid']; V['res_far_10k'] = 100 * o['mom_resid_far']; V['res_near_10k'] = 100 * o['mom_resid_nearbody']
V['cont_10k'] = 100 * o['cont_resid']; V['omit_conv_10k'] = 100 * o['omitted']; V['omit_visc_10k'] = 100 * o['omitted_over_visc']
ratio = o['mom_resid'] / o['omitted']
words = {2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten', 20: 'twenty',
         30: 'thirty', 40: 'forty', 50: 'fifty', 60: 'sixty', 70: 'seventy', 80: 'eighty', 90: 'ninety', 100: 'a hundred'}
r10 = int(round(ratio)) if ratio < 10.5 else int(round(ratio / 10.0) * 10)
V['omit_ratio_words'] = f'about {words[r10]} times' if r10 in words else f'about {ratio:.0f} times'
say(f'momentum residual / omitted term = {ratio:.1f} -> "{V["omit_ratio_words"]}"')

# eddy viscosity on the evaluation grid: maximum, where it is, and how much of the domain exceeds the molecular value
nu = float(S['nu']); R = ref['nu_t'] / nu; X, Y = S['X'], S['Y']
i = np.nanargmax(R); V['nut_max_grid'] = float(np.nanmax(R))
say(f'nu_t/nu on the evaluation grid: max {np.nanmax(R):.2f} at x/c {X.flat[i]:.3f}, y/c {Y.flat[i]:.3f}; '
    f'share of points above 1: {100 * np.nanmean(R > 1):.1f}%, above 5: {100 * np.nanmean(R > 5):.1f}%')
for name, box in (('near-body box', (-0.3, 1.8, -0.35, 0.35)), ('upper surface ahead of separation, within 0.05c', (0.0, 0.3, 0.0, 0.12)),
                  ('wake x/c > 1.2', (1.2, 3.0, -1.5, 1.5)), ('upstream x/c < -0.1', (-0.5, -0.1, -1.5, 1.5))):
    m = (X >= box[0]) & (X <= box[1]) & (Y >= box[2]) & (Y <= box[3]) & np.isfinite(R)
    say(f'  {name}: max {np.nanmax(R[m]):.2f}, median {np.nanmedian(R[m]):.3f}')
R_old = S['nu_t'] / nu
say(f'submitted reference: max nu_t/nu {np.nanmax(R_old):.2f}')

# stationarity of lift and drag on the two finest meshes (last 20% of the iterations)
for lv in ('s025', 's0125'):
    rr = list(csv.reader(open(f'{IN}/su2_{lv}/history.csv'))); hdr = [h.strip().strip('"') for h in rr[0]]
    D = np.array([[float(x) for x in r] for r in rr[1:] if r]); c = {h: j for j, h in enumerate(hdr)}
    n = len(D); t = D[int(0.8 * n):]
    rngL, rngD = np.ptp(t[:, c['CL']]), np.ptp(t[:, c['CD']])
    say(f'{lv}: {n} iterations, CL {D[-1, c["CL"]]:.6f}, CD {D[-1, c["CD"]]:.6f}, last-20% range CL {rngL:.2e}, CD {rngD:.2e}, '
        f'rms[P] {D[-1, c["rms[P]"]]:.2f}')
    if lv == 's0125':
        V['cd_ref'], V['cl_ref'] = float(D[-1, c['CD']]), float(D[-1, c['CL']])
        V['cd_range_last20'] = float(rngD); V['cl_range_last20'] = float(rngL)
mx = V['cd_range_last20']
V['cd_stationary_clause'] = 'and drag by less than 10^−%d^ ' % (5 if mx < 1e-5 else -int(np.ceil(np.log10(mx))))
json.dump(V, open(OUT, 'w'), indent=1)
open(f'{_O}/refcheck2_report.txt', 'w').write('\n'.join(rep) + '\n')
print(json.dumps(V, indent=1))
