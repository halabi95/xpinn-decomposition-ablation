"""Supplementary Fig. S11: the four-way overlap at the junction of the overlapping quadrant split for the cylinder.
Cylinder of radius R = 0.5D at the origin, split at its centre with half-width w = 0.3D, 0.5D and 0.7D. The square
|x|, |y| <= w is where all four subdomains overlap; its corner lies at w*sqrt(2) from the centre, so below
w = R/sqrt(2) = 0.354D the whole square lies inside the body and no fluid point is shared by the four networks."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # this folder's modules
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import paths
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'xtick.direction': 'out', 'ytick.direction': 'out', 'savefig.dpi': 400, 'savefig.bbox': 'tight',
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), sharey=True)
for ax, w in zip(axs, (0.3, 0.5, 0.7)):
    inside = w * np.sqrt(2) < 0.5
    col = '#D55E00' if inside else '#0072B2'
    ax.add_patch(Circle((0, 0), 0.5, fc='#2B2E33', ec='none', zorder=2))
    ax.add_patch(Rectangle((-w, -w), 2 * w, 2 * w, fc='none' if inside else '#CFE3F2', ec=col, lw=1.4, ls=(0, (3, 1.5)) if inside else '-',
                           zorder=3 if inside else 1))
    ax.plot([w], [w], 'o', ms=4, color=col, zorder=4)
    ax.axhline(0, color='#888888', lw=0.6, ls=(0, (4, 3)), zorder=0); ax.axvline(0, color='#888888', lw=0.6, ls=(0, (4, 3)), zorder=0)
    ax.set_xlim(-0.95, 0.95); ax.set_ylim(-0.95, 0.95); ax.set_aspect('equal')
    ax.set_xticks([-0.75, -0.25, 0.25, 0.75]); ax.set_yticks([-0.75, -0.25, 0.25, 0.75])
    ax.set_title(f'w = {w}D: corner at {w*np.sqrt(2):.3f}D,\n' + ('inside the body' if inside else 'outside the body'), loc='left', fontsize=9)
    ax.text(0, -0.82, 'not run with our sampler' if inside else 'run', ha='center', va='center', fontsize=8,
            color='#A63F00' if inside else '#005A8C')
    ax.set_xlabel('x/D')
axs[0].set_ylabel('y/D')
for ax, l in zip(axs, 'abc'): ax.text(-0.2, 1.02, l, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')
fig.tight_layout(w_pad=0.8)
for ext in ('png', 'pdf'): fig.savefig(os.path.join(paths.FIGS, f'figS11.{ext}'))
