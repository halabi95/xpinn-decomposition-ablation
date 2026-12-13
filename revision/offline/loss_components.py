#!/usr/bin/env python3
"""Final loss components of finished runs, evaluated from the saved networks (no training).

For each run the terms of the training loss are recomputed exactly as in the case script, on fresh samples
(fixed seed, 4x the training sample sizes, so the estimate is stable):
  pde   = sum over subdomains of the mean squared PDE residual
  bc    = sum over subdomains of the mean squared boundary mismatch (no-slip and freestream)
  data  = sum over subdomains of the mean squared data mismatch (u, v and, if measured, p)
  val, grad = sum over coupled pairs of the mean squared mismatch of the values and of the normal derivatives
  total = pde + lambda_bc*bc + lambda_data*data + lambda_intf*(val + grad)
plus the RMS misfit of the reconstructed (averaged) field at the measurement points, per variable.
Writes one CSV row per run to stdout.

usage (from sr_revision/):  python3 offline/loss_components.py RESULTS PREFIX [PREFIX ...] > out.csv
"""
import sys, os, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runtools as RT

ap = argparse.ArgumentParser(); ap.add_argument('results'); ap.add_argument('prefixes', nargs='+')
ap.add_argument('--scale', type=int, default=4, help='sample sizes relative to training (default 4)')
ap.add_argument('--script'); ap.add_argument('--args'); ap.add_argument('--case-dir')   # testing only
A = ap.parse_args()
LAMBDA_BC, LAMBDA_DATA = 10.0, 10.0


def components(g, nets):
    dev = g.get('device', torch.device('cpu'))
    args = g['args']; lam_intf = float(getattr(args, 'lambda_intf', 10.0))
    subs, inter = g['subdomains'], g['interfaces']
    pde_fn = g.get('pde_residual') or g['compute_pde_loss']
    n_col = 2500 * (4 if len(subs) == 1 else 1) * A.scale
    rng = np.random.RandomState(20261128); torch.manual_seed(0)
    sxy, su, sv, sp = g['sparse_xy'], g['sparse_u'], g['sparse_v'], g['sparse_p']
    uvp = getattr(args, 'data_vars', 'uvp') == 'uvp'
    pde = bc = data = 0.0
    for k, sd in subs.items():
        xy_all = g['sample_subdomain'](sd, n_col, rng); acc = 0.0
        for c0 in range(0, len(xy_all), 2500):          # chunks keep the second derivatives within memory
            xy_c = torch.tensor(xy_all[c0:c0 + 2500], dtype=torch.float32, device=dev)
            acc += float(pde_fn(nets[k], xy_c).item()) * len(xy_c)
        pde += acc / len(xy_all)
        xy_bc, u_bc, v_bc = g['get_bc_points_subdomain'](sd)
        if xy_bc is not None and len(xy_bc) > 0:
            with torch.no_grad():
                o = nets[k](xy_bc.to(dev))
            bc += float((torch.mean((o[:, 0:1] - u_bc.to(dev))**2) + torch.mean((o[:, 1:2] - v_bc.to(dev))**2)).item())
        m = g['point_in_subdomain'](sxy[:, 0], sxy[:, 1], sd)
        if m.any():
            with torch.no_grad():
                o = nets[k](torch.tensor(sxy[m], dtype=torch.float32, device=dev)).cpu().numpy()
            data += float(np.mean((o[:, 0] - su[m])**2) + np.mean((o[:, 1] - sv[m])**2) + (np.mean((o[:, 2] - sp[m])**2) if uvp else 0.0))
    val = grad = 0.0
    for (i, j, itype) in inter:
        sd_i, sd_j = subs[i], subs[j]
        r = g['sample_interface'](sd_i, sd_j, 500 * A.scale, rng)
        if isinstance(r, tuple):
            xy_if, nrm = r
            if len(xy_if) == 0: continue
            normal = torch.tensor(np.asarray(nrm), dtype=torch.float32, device=dev)
        else:
            xy_if = r
            if len(xy_if) == 0: continue
            xlo, xhi = max(sd_i['x_lo'], sd_j['x_lo']), min(sd_i['x_hi'], sd_j['x_hi'])
            ylo, yhi = max(sd_i['y_lo'], sd_j['y_lo']), min(sd_i['y_hi'], sd_j['y_hi'])
            normal = torch.tensor([[1.0, 0.0]] if (xhi - xlo) < (yhi - ylo) else [[0.0, 1.0]], device=dev)
        x = torch.tensor(np.asarray(xy_if), dtype=torch.float32, device=dev).requires_grad_(True)
        oi, oj = nets[i](x), nets[j](x)
        val += float(sum(torch.mean((oi[:, c] - oj[:, c])**2) for c in range(3)).item())
        gsum = 0.0
        for c in range(3):
            gi = torch.autograd.grad(oi[:, c:c+1], x, torch.ones_like(oi[:, c:c+1]), retain_graph=True)[0]
            gj = torch.autograd.grad(oj[:, c:c+1], x, torch.ones_like(oj[:, c:c+1]), retain_graph=True)[0]
            gsum += torch.mean((torch.sum((gi - gj) * normal, dim=1))**2)
        grad += float(gsum.item())
    total = pde + LAMBDA_BC * bc + LAMBDA_DATA * data + lam_intf * (val + grad)
    fld = RT.predict(g, nets, sxy[:, 0], sxy[:, 1])
    rms = [float(np.sqrt(np.nanmean((fld[:, c] - ref)**2))) for c, ref in enumerate((su, sv, sp))]
    return dict(n_sub=len(subs), n_pairs=len(inter), lambda_intf=lam_intf, pde=pde, bc=bc, data=data, val=val, grad=grad,
                total=total, w_bc=LAMBDA_BC * bc, w_data=LAMBDA_DATA * data, w_intf=lam_intf * (val + grad),
                rms_u=rms[0], rms_v=rms[1], rms_p=rms[2], n_data=len(sxy))


cols = ['tag', 'n_sub', 'n_pairs', 'lambda_intf', 'pde', 'bc', 'data', 'val', 'grad', 'total', 'w_bc', 'w_data', 'w_intf',
        'rms_u', 'rms_v', 'rms_p', 'n_data', 'final_loss_logged']
print(','.join(cols)); sys.stdout.flush()
if A.script:
    runs = [(A.prefixes[0], A.case_dir, A.script, A.args, os.path.abspath(os.path.join(A.results, A.prefixes[0])))]
else:
    runs = [r for p in A.prefixes for r in RT.finished_runs(A.results, p)]
for tag, cdir, script, args, run_dir in runs:
    try:
        g, nets = RT.load_run(cdir, script, args, run_dir)
        row = components(g, nets)
        mf = RT.metrics_file(run_dir)
        row['final_loss_logged'] = float(np.load(mf)['final_loss']) if mf else float('nan')
        row['tag'] = tag
        print(','.join(f'{row[c]:.6e}' if isinstance(row[c], float) else str(row[c]) for c in cols)); sys.stdout.flush()
        print(f'  {tag}: total {row["total"]:.3e} (logged {row["final_loss_logged"]:.3e})', file=sys.stderr)
    except Exception as e:
        print(f'  {tag}: FAILED {type(e).__name__}: {e}', file=sys.stderr)
