"""New Fig. 5: interface penalty strength at Re = 1,000 for the four decompositions."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # this folder's modules
import paths
from style import plt, CONF
import numpy as np, os, tables as T, surface as S
LAM = [(1, 'lam1'), (10, 'base'), (100, 'lam100')]
FOUR = ['on', 'oq', 'nn', 'nq']
def peaks(exp, c):
    out = []
    for seed in (42, 123, 456):
        tag = f'{exp}__re1k__{c}__s{seed}'
        side, s, x, y, p, pa = S.load_surface(S.surface_path(tag)); out.append(pa[side == 'upper'].min())
    return np.array(out)
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.35))
lab = {'u': '$u$ error (%)', 'v': '$v$ error (%)', 'p_gauge': '$p$ error (%), mean removed'}
mk = {'on': 'o', 'oq': 's', 'nn': 'D', 'nq': '^'}
for ai, q in enumerate(('u', 'v', 'p_gauge', 'peak')):
    ax = axes[ai]; ax.grid(True, zorder=0)
    for c in FOUR:
        st = CONF[c]; means = []
        for li, (lam, exp) in enumerate(LAM):
            vals = peaks(exp, c) if q == 'peak' else np.array([T.D[(exp, 're1k', c)][i][q] for i in (0, 1, 2)])
            xj = lam * np.array([0.88, 1.0, 1.13])
            ax.scatter(xj, vals, s=9, marker=mk[c], color=st['fc'], edgecolor='#222222', linewidth=0.4, zorder=4)
            means.append(vals.mean())
        ax.plot([1, 10, 100], means, color=st['lc'], ls=st['ls'], lw=1.1, zorder=3, label=st['label'])
    ax.set_xscale('log'); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(['1', '10', '100']); ax.set_xlim(0.6, 170)
    ax.set_xlabel(r'interface penalty weight $\lambda_{intf}$')
    if q == 'peak':
        side, s, x, y, p, pa = S.load_surface(S.surface_path('base__re1k__nn__s42'))
        ref = S.wall_ref('re1k', side, s, x, y)[side == 'upper'].min()
        ax.axhline(ref, color='#9a9a9a', lw=1.2, ls='--', zorder=1); ax.invert_yaxis(); ax.set_ylabel('recovered suction peak')
    else:
        ax.set_ylim(0, None); ax.set_ylabel(lab[q])
    ax.set_title(f'({"abcd"[ai]})', fontweight='bold', fontsize=8, loc='left')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.0)
for ext in ('png', 'pdf'): fig.savefig(os.path.join(paths.FIGS, f'fig5.{ext}'), bbox_inches='tight')
print('saved')
