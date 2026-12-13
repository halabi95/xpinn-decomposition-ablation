"""Residual of the implemented steady equations evaluated on the interpolated reference fields
(2nd-order central differences on the extraction grid). Points within 2 cells of a NaN (body) are excluded.
All terms are reported as RMS over the fluid region, relative to the RMS of the convective term."""
import numpy as np, sys
def grads(F, x, y):
    Fy, Fx = np.gradient(F, y, x)   # arrays are (ny, nx)
    return Fx, Fy
def run(path, label):
    d = np.load(path); x, y = d['x_grid'], d['y_grid']; U, V, P = d['U'], d['V'], d['P']; nu = float(d['nu'])
    Ux, Uy = grads(U, x, y); Vx, Vy = grads(V, x, y); Px, Py = grads(P, x, y)
    has_nut = 'nu_t' in d.files
    nut = np.nan_to_num(d['nu_t']) if has_nut else np.zeros_like(U)
    ne = np.clip(nu + nut, nu, 200 * nu)
    # implemented: div(ne grad u)
    a, _ = grads(ne * Ux, x, y); _, b = grads(ne * Uy, x, y); visc_x = a + b
    a, _ = grads(ne * Vx, x, y); _, b = grads(ne * Vy, x, y); visc_y = a + b
    # omitted: div(nut grad u^T)  -> x: d/dx(nut Ux) + d/dy(nut Vx);  y: d/dx(nut Uy) + d/dy(nut Vy)
    a, _ = grads(nut * Ux, x, y); _, b = grads(nut * Vx, x, y); om_x = a + b
    a, _ = grads(nut * Uy, x, y); _, b = grads(nut * Vy, x, y); om_y = a + b
    conv_x = U * Ux + V * Uy; conv_y = U * Vx + V * Vy
    rx = conv_x + Px - visc_x; ry = conv_y + Py - visc_y; rc = Ux + Vy
    bad = ~np.isfinite(U + V + P)
    from scipy.ndimage import binary_dilation
    m = ~binary_dilation(bad, iterations=2)
    m[:2, :] = m[-2:, :] = False; m[:, :2] = m[:, -2:] = False
    rms = lambda A: float(np.sqrt(np.nanmean(A[m] ** 2)))
    c = np.hypot(rms(conv_x), rms(conv_y)); vel_grad = np.hypot(rms(Ux), rms(Vy))
    out = dict(case=label, nu=nu, max_nut_over_nu=float(np.nanmax(nut) / nu) if has_nut else 0.0,
               conv=c, visc=np.hypot(rms(visc_x), rms(visc_y)) / c,
               mom_resid=np.hypot(rms(rx), rms(ry)) / c, cont_resid=rms(rc) / vel_grad,
               omitted=np.hypot(rms(om_x), rms(om_y)) / c if has_nut else 0.0,
               omitted_over_visc=(np.hypot(rms(om_x), rms(om_y)) / np.hypot(rms(visc_x), rms(visc_y))) if has_nut else 0.0)
    # near-body band vs far field
    dist = binary_dilation(bad, iterations=15) & m
    if dist.any():
        out['mom_resid_nearbody'] = float(np.hypot(np.sqrt(np.mean(rx[dist]**2)), np.sqrt(np.mean(ry[dist]**2)))) / c
        far = m & ~dist
        out['mom_resid_far'] = float(np.hypot(np.sqrt(np.mean(rx[far]**2)), np.sqrt(np.mean(ry[far]**2)))) / c
    return out
if __name__ == '__main__':
    for p, l in [('cylinder_re40/cylinder_re40_reference.npz', 'cylinder Re=40'),
                 ('naca0012_re1k/naca0012_re1000_aoa5_reference.npz', 'NACA Re=1000'),
                 ('naca0012_re10k/naca0012_re10k_aoa5_reference.npz', 'NACA Re=10000')]:
        o = run(p, l); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()})
