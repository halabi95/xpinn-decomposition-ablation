"""Revised Fig. 3 and Supplementary Figs. S4 to S10: reconstructed fields and absolute errors of the four decompositions,
measurement draw 0 (seed 42) of the new runs, f = 0.1 for the overlapping configurations. Pressure is shown with each
field's domain mean removed, as in the error metric."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # this folder's modules
import sys, os
from style import plt
import numpy as np
from matplotlib.patches import Circle, Polygon
from matplotlib import gridspec

import paths as V2P      # needs the per-run output directories (metrics*.npz): set RUNS and RUNS_RE10K
RUNS = V2P.RUNS
REF = V2P.REF
CROP = {'cyl': (-2.0, 6.0, -2.5, 2.5), 're1k': (-0.5, 2.0, -0.8, 0.8), 're10k': (-0.5, 2.0, -0.8, 0.8)}
CONFS = [('on', 'overlap near-body'), ('oq', 'overlap quadrant'), ('nn', 'non-overlap near-body'), ('nq', 'non-overlap quadrant')]
VAR = {'u': ('U', 'U_pred', '$u$'), 'v': ('V', 'V_pred', '$v$'), 'p': ('P', 'P_pred', '$p$')}
TITLE = {'cyl': 'Cylinder, $Re$ = 40', 're1k': 'NACA 0012, $Re$ = 1,000, $\\alpha$ = 5°',
         're10k': 'NACA 0012, $Re$ = 10,000, $\\alpha$ = 5°'}
VNAME = {'u': 'streamwise velocity $u$', 'v': 'cross-stream velocity $v$', 'p': 'pressure $p$ (domain mean removed)'}


def airfoil_poly():
    b = np.linspace(0, np.pi, 200); xc = 0.5 * (1 - np.cos(b))
    yt = 0.6 * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc**2 + 0.2843 * xc**3 - 0.1015 * xc**4)
    return np.column_stack([np.r_[xc[::-1], xc[1:]], np.r_[yt[::-1], -yt[1:]]])


def load(case, var):
    R = np.load(REF[case]); kr, kp, _ = VAR[var]
    x, y = R['x_grid'], R['y_grid']
    ref = R[kr].astype(float)
    preds = {}
    for c, _ in CONFS:
        f = 'metrics_nonoverlap.npz' if c == 'nq' else 'metrics.npz'
        preds[c] = np.load(os.path.join(V2P.RUNS_RE10K if case == 're10k' else RUNS, f'base__{case}__{c}__s42', f))[kp].astype(float)
    valid = np.isfinite(ref)
    for c in preds:
        valid &= np.isfinite(preds[c])
    if var == 'p':                       # domain mean removed from each field, as in the error metric
        ref = ref - ref[valid].mean()
        for c in preds:
            preds[c] = preds[c] - preds[c][valid].mean()
    ref[~valid] = np.nan
    for c in preds:
        preds[c][~valid] = np.nan
    x0, x1, y0, y1 = CROP[case]
    ix = (x >= x0) & (x <= x1); iy = (y >= y0) & (y <= y1)
    sub = lambda a: a[np.ix_(iy, ix)]
    return x[ix], y[iy], sub(ref), {c: sub(p) for c, p in preds.items()}


def body(ax, case):
    if case == 'cyl':
        ax.add_patch(Circle((0, 0), 0.5, fc='#6b6b6b', ec='none', zorder=3))
    else:
        ax.add_patch(Polygon(airfoil_poly(), closed=True, fc='#6b6b6b', ec='none', zorder=3))


def block(fig, outer, case, var, label=None):
    x, y, ref, preds = load(case, var)
    ext = (x[0], x[-1], y[0], y[-1])
    lim = np.nanpercentile(np.abs(ref), 99.5)
    if var == 'u':
        cmap, vmin, vmax = 'viridis', np.nanmin(ref), np.nanmax(ref)
    else:
        cmap, vmin, vmax = 'RdBu_r', -lim, lim
    err = {c: np.abs(p - ref) for c, p in preds.items()}
    pooled = np.concatenate([e[np.isfinite(e)] for e in err.values()])
    emax = pooled.max()
    escale = np.percentile(pooled, 99.5)          # shared scale; a few cells at the wall exceed it
    g = gridspec.GridSpecFromSubplotSpec(2, 6, subplot_spec=outer, width_ratios=[1, 1, 1, 1, 1, 0.05],
                                         wspace=0.12, hspace=0.32)
    head = f'{TITLE[case]}: {VNAME[var]}'
    axes_top = []
    for j, (key, name) in enumerate([('ref', 'Reference')] + CONFS):
        ax = fig.add_subplot(g[0, j])
        im = ax.imshow(ref if key == 'ref' else preds[key], extent=ext, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                       interpolation='nearest', aspect='equal')
        body(ax, case); ax.set_title(name, fontsize=7.5, pad=3)
        ax.tick_params(labelsize=6, length=2, pad=1)
        if j > 0:
            ax.set_yticklabels([])
        ax.set_xticklabels([])
        axes_top.append(ax)
    cb = fig.colorbar(im, cax=fig.add_subplot(g[0, 5]), extend='neither' if var == 'u' else 'both')
    cb.ax.tick_params(labelsize=6, length=2)
    ax = fig.add_subplot(g[1, 0]); ax.axis('off')
    ax.text(0.5, 0.5, f'|error|\nshared scale to {escale:.3g}\n(99.5th percentile;\nmaximum {emax:.3g})', ha='center',
            va='center', fontsize=6.5, transform=ax.transAxes)
    for j, (key, name) in enumerate(CONFS):
        ax = fig.add_subplot(g[1, j + 1])
        im2 = ax.imshow(err[key], extent=ext, origin='lower', cmap='inferno', vmin=0, vmax=escale, interpolation='nearest',
                        aspect='equal')
        body(ax, case)
        ax.tick_params(labelsize=6, length=2, pad=1)
        if j > 0:
            ax.set_yticklabels([])
        ax.set_xlabel('$x/D$' if case == 'cyl' else '$x/c$', fontsize=7, labelpad=1)
    cb2 = fig.colorbar(im2, cax=fig.add_subplot(g[1, 5]), extend='max')
    cb2.ax.tick_params(labelsize=6, length=2)
    axes_top[0].set_ylabel('$y/D$' if case == 'cyl' else '$y/c$', fontsize=7, labelpad=1)
    pos = axes_top[0].get_position()
    dy = 0.22 / fig.get_figheight()          # header 0.22 in above the panels, clear of the column titles
    if label:
        fig.text(0.01, pos.y1 + dy, label, fontsize=12, fontweight='bold', va='bottom')
    fig.text(0.5, pos.y1 + dy, head, ha='center', va='bottom', fontsize=8.5)
    return escale, emax


def single(case, var, path):
    fig = plt.figure(figsize=(7.2, 2.7 if case == 'cyl' else 2.5))
    outer = gridspec.GridSpec(1, 1, left=0.06, right=0.95, bottom=0.13, top=0.78)[0]
    emax = block(fig, outer, case, var)
    fig.savefig(path, dpi=300); plt.close(fig)
    return emax


if __name__ == '__main__':
    out = V2P.FIGS
    fig = plt.figure(figsize=(7.2, 5.4))
    outer = gridspec.GridSpec(2, 1, left=0.06, right=0.95, bottom=0.06, top=0.90, hspace=0.42)
    e_a = block(fig, outer[0], 're1k', 'p', 'a')
    e_b = block(fig, outer[1], 'cyl', 'u', 'b')
    fig.savefig(f'{out}/fig3.png', dpi=300); fig.savefig(f'{out}/fig3.pdf'); plt.close(fig)
    print('Fig 3 error scales (99.5th pct, max): a', np.round(e_a, 4), 'b', np.round(e_b, 4))
    for num, (case, var) in zip(range(4, 11), [('cyl', 'v'), ('cyl', 'p'), ('re1k', 'u'), ('re1k', 'v'),
                                               ('re10k', 'u'), ('re10k', 'v'), ('re10k', 'p')]):
        e = single(case, var, f'{out}/figS{num}_fields.png')
        print(f'S{num}', case, var, 'error scale (99.5th pct, max)', np.round(e, 4))
