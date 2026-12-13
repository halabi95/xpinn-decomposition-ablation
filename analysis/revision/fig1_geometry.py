"""Fig. 1: the four decompositions for the cylinder, with subdomain membership as implemented in the case scripts
(cases/cylinder_re40/*_rev.py): near-body box x/D in [-2, 3], y/D in [-2, 2]; outer split at the cylinder centre;
overlapping configurations extend each network's rectangle by w = 0.5D about the split lines.
Each point of the plotted domain (x/D in [-3, 10], y/D in [-4, 4], 0.01D grid) is coloured by its subdomain,
or grey where two or more networks share it. Also prints the shared fraction of the fluid area."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # this folder's modules
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Circle, Rectangle
import paths
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 8, 'xtick.direction': 'out', 'ytick.direction': 'out', 'savefig.dpi': 400,
                     'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42})
xs = np.arange(-3, 10.0001, 0.01); ys = np.arange(-4, 4.0001, 0.01); X, Y = np.meshgrid(xs, ys)
box = (X >= -2) & (X <= 3) & (Y >= -2) & (Y <= 2)
def members(conf):
    if conf == 'nn':
        return [~box & (X < 0), ~box & (X >= 0) & (Y >= 0), ~box & (X >= 0) & (Y < 0), box]
    if conf == 'on':
        return [X <= 0.5, (X >= -0.5) & (Y >= -0.5), (X >= -0.5) & (Y <= 0.5), box]
    if conf == 'nq':
        return [(X < 0) & (Y >= 0), (X >= 0) & (Y >= 0), (X < 0) & (Y < 0), (X >= 0) & (Y < 0)]
    return [(X <= 0.5) & (Y >= -0.5), (X >= -0.5) & (Y >= -0.5), (X <= 0.5) & (Y <= 0.5), (X >= -0.5) & (Y <= 0.5)]
COL = ['#C6D9EE', '#F6DDB4', '#CBE6CF', '#EBCDE0']; SH2, SH3 = '#A9AEB7', '#7D838E'
LAB = {'nn': ('Near-body zoning, non-overlapping', [(-1.6, 3.0), (6.0, 2.6), (6.0, -2.6), (1.9, 1.2)]),
       'on': ('Near-body zoning, overlapping', [(-1.6, 3.0), (6.0, 2.6), (6.0, -2.6), (1.9, 1.2)]),
       'nq': ('Quadrant zoning, non-overlapping', [(-1.6, 2.6), (6.0, 2.6), (-1.6, -2.6), (6.0, -2.6)]),
       'oq': ('Quadrant zoning, overlapping', [(-1.8, 2.6), (6.0, 2.6), (-1.8, -2.6), (6.0, -2.6)])}
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6))
for ax, conf, letter in zip(axs.flat, ('nn', 'on', 'nq', 'oq'), 'abcd'):
    M = members(conf); n = sum(m.astype(int) for m in M)
    img = np.ones(X.shape + (3,))
    for k, m in enumerate(M): img[m & (n == 1)] = to_rgb(COL[k])
    img[n == 2] = to_rgb(SH2); img[n >= 3] = to_rgb(SH3)
    ax.imshow(img, origin='lower', extent=(xs[0], xs[-1], ys[0], ys[-1]), interpolation='nearest')
    if conf == 'nn':
        ax.add_patch(Rectangle((-2, -2), 5, 4, fill=False, ls=(0, (4, 2)), lw=0.9, ec='#333333'))
        ax.plot([0, 0], [2, 4], [0, 0], [-4, -2], ls=(0, (4, 2)), lw=0.9, c='#333333'); ax.plot([3, 10], [0, 0], ls=(0, (4, 2)), lw=0.9, c='#333333')
    if conf == 'nq':
        ax.plot([0, 0], [-4, 4], ls=(0, (4, 2)), lw=0.9, c='#333333'); ax.plot([-3, 10], [0, 0], ls=(0, (4, 2)), lw=0.9, c='#333333')
    if conf == 'on':
        ax.add_patch(Rectangle((-2, -2), 5, 4, fill=False, ls='-', lw=0.9, ec='#333333'))
    ax.add_patch(Circle((0, 0), 0.5, fc='#2B2E33', ec='none', zorder=3))
    for k, (tx, ty) in enumerate(LAB[conf][1]):
        ax.text(tx, ty, rf'$\Omega_{k}$', ha='center', va='center', fontsize=9, zorder=4)
    ax.set_xlim(-3, 10); ax.set_ylim(-4, 4); ax.set_aspect('equal')
    ax.set_xticks([-2, 0, 2, 4, 6, 8, 10]); ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_title(LAB[conf][0], loc='left', fontsize=9)
    ax.text(-0.13, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')
for ax in axs[1]: ax.set_xlabel('x/D')
for ax in axs[:, 0]: ax.set_ylabel('y/D')
for ax in axs[0]: ax.set_xticklabels([])
for ax in axs[:, 1]: ax.set_yticklabels([])
handles = [Patch(fc=COL[k], ec='none', label=rf'$\Omega_{k}$ only') for k in range(4)] + [
    Patch(fc=SH2, ec='none', label='shared by two networks'), Patch(fc=SH3, ec='none', label='shared by three or more'),
    Patch(fc='#2B2E33', ec='none', label='cylinder')]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=8, handlelength=1.6, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=0.6, w_pad=0.4)
for ext in ('png', 'pdf'): fig.savefig(os.path.join(paths.FIGS, f'fig1.{ext}'))
fl = ~(X**2 + Y**2 < 0.25)
for conf in ('on', 'oq'):
    n = sum(m.astype(int) for m in members(conf))
    print(conf, 'shared fraction of the fluid area:', round(float(((n >= 2) & fl).sum() / fl.sum()), 3),
          '| by three or more:', round(float(((n >= 3) & fl).sum() / fl.sum()), 3))
