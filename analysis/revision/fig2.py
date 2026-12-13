"""Revised Fig. 2: reconstruction error at a fixed fraction (f = 0.1 for the overlapping configurations) over three
independent measurement draws, for the four decompositions and the new controls."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # this folder's modules
import os, paths
from style import plt, CONF, CASE_TITLE
import tables as T, numpy as np
ORDER = ['on', 'oq', 'nn', 'nq', 'nnstrict', 'offq', 'offqov', 'single']
def key(c, case): return ('base', case, c) if c in ('on', 'oq', 'nn', 'nq') else (c, case, c)
X = np.array([0, 1, 2, 3, 4.6, 5.6, 6.6, 7.9])
fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.0))
ylabels = {'u': '$u$ error (%)', 'v': '$v$ error (%)', 'p_gauge': '$p$ error (%), mean removed'}
for c_i, case in enumerate(('cyl', 're1k', 're10k')):
    for r_i, q in enumerate(('u', 'v', 'p_gauge')):
        ax = axes[r_i, c_i]; ax.grid(axis='y', zorder=0)
        for x, c in zip(X, ORDER):
            d = T.D[key(c, case)]; vals = np.array([d[i][q] for i in sorted(d)]); st = CONF[c]
            ax.bar(x, vals.mean(), width=0.78, color=st['fc'], edgecolor='white' if st['fc'] in ('#c4545f', '#2e5f8a') else '#555555',
                   hatch=st['hatch'], linewidth=0, zorder=2)
            ax.bar(x, vals.mean(), width=0.78, color='none', edgecolor='#333333', linewidth=0.5, zorder=3)
            ax.vlines(x, vals.min(), vals.max(), color='#111111', lw=0.8, zorder=4)
            ax.hlines([vals.min(), vals.max()], x - 0.14, x + 0.14, color='#111111', lw=0.8, zorder=4)
            ax.scatter(x + np.array([-0.18, 0, 0.18]), vals, s=5, color='#111111', zorder=5, linewidths=0)
        ax.set_xlim(-0.6, 8.5); ax.set_ylim(0, None)
        if c_i == 0: ax.set_ylabel(ylabels[q])
        if r_i == 0: ax.set_title(CASE_TITLE[case], fontweight='bold', pad=14)
        ax.set_xticks([])
        ax.axvline(3.8, color='#cccccc', lw=0.6, ls=(0, (2, 2)), zorder=1)
        if r_i == 0:
            tr = ax.get_xaxis_transform()
            ax.text(1.5, 1.015, 'four decompositions', transform=tr, ha='center', va='bottom', fontsize=6, color='#555555')
            ax.text(6.25, 1.015, 'controls', transform=tr, ha='center', va='bottom', fontsize=6, color='#555555')
from matplotlib.patches import Patch
handles = [Patch(facecolor=CONF[c]['fc'], hatch=CONF[c]['hatch'], edgecolor='#555555' if CONF[c]['fc'] not in ('#c4545f', '#2e5f8a') else 'white',
                 linewidth=0, label=CONF[c]['label']) for c in ORDER]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.025), handlelength=2.2, columnspacing=1.6)
fig.text(0.5, 0.004, 'Bars: mean over three measurement draws; whiskers: range; dots: individual draws. '
         'Overlapping configurations at f = 0.1; N = 200.', ha='center', fontsize=6.5, color='#444444')
fig.tight_layout(rect=(0, 0.085, 1, 0.985), h_pad=0.8, w_pad=0.8)
for ext in ('png', 'pdf'): fig.savefig(os.path.join(paths.FIGS, f'fig2.{ext}'), bbox_inches='tight')
print('saved')
