"""Effective data weighting and collocation density implied by each decomposition.
Executes sections 0-4 and 7 of a case script (setup, decomposition, sampling, data draw), never training.
Loss structure in the scripts: sum over subdomains k of
   PDE mean over 2500 points drawn uniformly in Omega_k,   lambda_data * data mean over the N_k points inside Omega_k.
So a measurement i carries weight  w_i = lambda_data * sum_{k contains i} 1/N_k   and the PDE density at x is
   rho(x) = sum_{k contains x} 2500 / A_k   (A_k = fluid area of Omega_k)."""
import sys, os, re, io, contextlib, numpy as np, json
def load(script, argv):
    src = open(script).read()
    a = src.index('# 6. XPINN TRAINING'); b = src.index('# 7. GENERATE SPARSE DATA'); c = src.index('# 8. RUN SINGLE TRIAL')
    code = src[:a] + '\n' + src[b:c]
    g = {'__name__': 'probe'}; sys.argv = [script] + argv
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(code, script, 'exec'), g)
    return g
def body_mask(g, x, y):
    if 'inside_airfoil' in g: return g['inside_airfoil'](x, y, margin=0.01)
    return g['inside_cylinder'](x, y, margin=0.0) if 'inside_cylinder' in g else np.zeros_like(x, bool)
def analyse(script, argv, label):
    g = load(script, argv); sds = g['subdomains']; xy = g['sparse_xy']
    xmin, xmax, ymin, ymax = g['x_min_d'], g['x_max_d'], g['y_min_d'], g['y_max_d']
    rng = np.random.default_rng(0); M = 400000
    X = rng.uniform(xmin, xmax, M); Y = rng.uniform(ymin, ymax, M); fl = ~body_mask(g, X, Y)
    Adom = (xmax - xmin) * (ymax - ymin) * fl.mean()
    # data assignment and evaluation use point_in_subdomain; PDE collocation (sample_subdomain) uses the bounding box
    memb_eval = np.stack([g['point_in_subdomain'](X, Y, sd) & fl for sd in sds.values()])
    memb = np.stack([(X >= sd['x_lo']) & (X <= sd['x_hi']) & (Y >= sd['y_lo']) & (Y <= sd['y_hi']) & fl for sd in sds.values()])
    A = {k: (xmax - xmin) * (ymax - ymin) * memb[i].mean() for i, k in enumerate(sds)}
    colloc_unused = [float((memb[i] & ~memb_eval[i]).sum() / memb[i].sum()) for i in range(len(sds))]
    nbc_wall = []
    for k, sd in sds.items():
        r = g['get_bc_points_subdomain'](sd)
        nbc_wall.append(0 if r[0] is None else int(((r[1].cpu().numpy() == 0) & (r[2].cpu().numpy() == 0)).sum()))
    ncol = 2500 * (4 if len(sds) == 1 else 1)
    rho = sum(memb[i] * ncol / A[k] for i, k in enumerate(sds))
    nnet = memb_eval.sum(0); ntrain = memb.sum(0)
    pm = np.stack([g['point_in_subdomain'](xy[:, 0], xy[:, 1], sd) for sd in sds.values()])
    Nk = pm.sum(1); w = (pm / np.maximum(Nk, 1)[:, None]).sum(0) * 10.0
    w_single = 10.0 / len(xy)
    # near-body band: within 0.5 chord/diameter units of body centre region
    near = (np.abs(X - (0.5 if 'inside_airfoil' in g else g.get('cx', 0))) < 1.0) & (np.abs(Y - (0 if 'inside_airfoil' in g else g.get('cy', 0))) < 0.6) & fl
    out = dict(label=label, n_sub=len(sds), N=len(xy), N_k=Nk.tolist(),
               frac_multi=float((nnet[fl] > 1).mean()), frac_multi_train=float((ntrain[fl] > 1).mean()), colloc_unused=[round(c,3) for c in colloc_unused], wall_bc_pts=nbc_wall, frac_3plus=float((nnet[fl] > 2).mean()),
               w_min=float(w.min() / w_single), w_max=float(w.max() / w_single), w_ratio=float(w.max() / w.min()),
               rho_near_over_mean=float(rho[near].mean() / (rho[fl].mean())), rho_max_over_min=float(rho[fl].max() / rho[fl][rho[fl] > 0].min()),
               pts_multi=int((pm.sum(0) > 1).sum()))
    return out
if __name__ == '__main__':
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cases')
    CASES = [('cylinder_re40', 'sphinx_cylinder', []), ('naca0012_re1k', 'sphinx_naca_re1k', []), ('naca0012_re10k', 'sphinx_naca_re10k', ['--re', '10000'])]
    CONF = [('overlap near-body', '_rev.py', 0.1), ('overlap near-body f=0', '_rev.py', 0.0), ('overlap quadrant', '_A_rev.py', 0.1),
            ('non-overlap near-body', '_D_rev.py', 0.0), ('non-overlap quadrant', '_nonoverlap_rev.py', 0.0),
            ('offset quadrant', '_offset_rev.py', 0.0), ('single network', '_single_rev.py', 0.0)]
    res = []
    for cdir, pre, extra in CASES:
        os.chdir(f'{base}/{cdir}')
        for name, suf, f in CONF:
            for draw in (-1, 0):
                o = analyse(pre + suf, extra + ['--interface-frac', str(f), '--seed', '42', '--draw', str(draw), '--output-dir', '/tmp/probe'], f'{cdir} | {name} | draw {draw}')
                res.append(o); print(json.dumps(o))
    json.dump(res, open(os.path.join(os.path.dirname(base), 'weighting.json'), 'w'), indent=1)
