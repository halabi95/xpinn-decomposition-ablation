"""Supplementary Fig. S13: offset quadrant partition, without and with overlap, for the cylinder and the airfoil."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # this folder's modules
import os, paths
from style import plt
import numpy as np
from matplotlib.patches import Rectangle, Circle, Polygon
def naca(x): return 0.6 * (0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2 + 0.2843*x**3 - 0.1015*x**4)
CASES = [('Cylinder, $Re$ = 40', (-3, 10, -4, 4), (3.0, 1.5), 0.5, 'cyl', '$x/D$', '$y/D$'),
         ('NACA 0012', (-0.5, 3.0, -1.5, 1.5), (1.5, 0.5), 0.3, 'af', '$x/c$', '$y/c$')]
fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6))
for r, (title, (x0, x1, y0, y1), (xs, ys), w, kind, xl, yl) in enumerate(CASES):
    for c, ov in enumerate((False, True)):
        ax = axes[r, c]; ax.set_aspect('equal'); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.8, color='#333333'))
        if ov:
            ax.add_patch(Rectangle((xs - w, y0), 2 * w, y1 - y0, color='#9dc3e0', alpha=0.55, lw=0))
            ax.add_patch(Rectangle((x0, ys - w), x1 - x0, 2 * w, color='#9dc3e0', alpha=0.55, lw=0))
        ax.axvline(xs, color='#b03a48', lw=1.2); ax.axhline(ys, color='#b03a48', lw=1.2)
        if kind == 'cyl':
            ax.add_patch(Circle((0, 0), 0.5, color='#444444'))
        else:
            xx = np.linspace(0, 1, 200); yy = naca(xx)
            ax.add_patch(Polygon(np.c_[np.r_[xx, xx[::-1]], np.r_[yy, -yy[::-1]]], color='#444444'))
        for (px, py, lab) in ((x0 + 0.04 * (x1 - x0), y1 - 0.12 * (y1 - y0), '$\\Omega_1$'), (x1 - 0.1 * (x1 - x0), y1 - 0.12 * (y1 - y0), '$\\Omega_2$'),
                              (x0 + 0.04 * (x1 - x0), y0 + 0.05 * (y1 - y0), '$\\Omega_3$'), (x1 - 0.1 * (x1 - x0), y0 + 0.05 * (y1 - y0), '$\\Omega_4$')):
            ax.text(px, py, lab, fontsize=7)
        ax.set_title(f'({"abcd"[2 * r + c]}) {title}, offset quadrant' + (' + overlap' if ov else ''), fontsize=8, fontweight='bold', loc='left')
        ax.set_xlabel(xl); ax.set_ylabel(yl)
fig.tight_layout(w_pad=1.2, h_pad=1.0)
for ext in ('png', 'pdf'): fig.savefig(os.path.join(paths.FIGS, f'figS13.{ext}'), bbox_inches='tight')
print('saved')
