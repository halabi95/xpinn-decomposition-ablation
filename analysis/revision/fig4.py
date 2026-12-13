"""Revised Fig. 4: surface pressure by direct network evaluation, over three measurement draws."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # this folder's modules
import paths
from style import plt, CONF, REF_STYLE, CASE_TITLE
import numpy as np, os, surface as S
def tag(c, case, seed):
    e = 'base' if c in ('on', 'oq', 'nn', 'nq') else c
    return f'{e}__{case}__{c}__s{seed}'
def load(c, case):
    out = []
    for seed in (42, 123, 456):
        side, s, x, y, p, pa = S.load_surface(S.surface_path(tag(c, case, seed)))
        out.append(pa)
    return side, s, x, y, np.array(out)
FOUR = ['on', 'oq', 'nn', 'nq']; ALL = ['on', 'oq', 'nn', 'nq', 'nnstrict', 'offq', 'offqov', 'single']
SHORT = {'on': 'overlap near-body', 'oq': 'overlap quadrant', 'nn': 'non-overlap near-body', 'nq': 'non-overlap quadrant',
         'nnstrict': 'near-body, strict', 'offq': 'offset quadrant', 'offqov': 'offset quad. + overlap', 'single': 'single network'}
fig = plt.figure(figsize=(7.2, 5.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.62, wspace=0.42)
for j, case in enumerate(('cyl', 're1k', 're10k')):
    ax = fig.add_subplot(gs[0, j]); ax.grid(True, zorder=0)
    side, s, x, y, _ = load('nn', case)
    pr = S.wall_ref(case, side, s, x, y)
    if case == 'cyl':
        o = np.argsort(s); ax.plot(s[o], pr[o], label='reference', **REF_STYLE)
    else:
        for sd in ('upper', 'lower'):
            m = side == sd; o = np.argsort(s[m]); ax.plot(s[m][o], pr[m][o], label='reference' if sd == 'upper' else None, **REF_STYLE)
    for c in FOUR:
        side, s, x, y, P = load(c, case); st = CONF[c]
        groups = [np.ones(len(s), bool)] if case == 'cyl' else [side == 'upper', side == 'lower']
        for gi, m in enumerate(groups):
            o = np.argsort(s[m]); xs = s[m][o]; Pm = P[:, m][:, o]
            ax.fill_between(xs, Pm.min(0), Pm.max(0), color=st['lc'], alpha=0.16, lw=0, zorder=2)
            ax.plot(xs, Pm.mean(0), color=st['lc'], ls=st['ls'], lw=1.0, zorder=3, label=st['label'] if gi == 0 else None)
    if case == 'cyl':
        ax.set_xlim(0, 360); ax.set_xticks([0, 90, 180, 270, 360]); ax.set_xlabel(r'$\theta$ (degrees from rear stagnation)')
        ax.set_ylabel(r'surface pressure $p$')
    else:
        ax.set_xlim(-0.01, 1.0); ax.set_xlabel('$x/c$'); ax.invert_yaxis()
        ax.set_ylim(0.45, -1.25 if case == 're10k' else -0.7)
        ax.text(0.97, 0.06, 'pressure side', transform=ax.transAxes, ha='right', fontsize=6, color='#666666')
        ax.text(0.97, 0.92, 'suction side', transform=ax.transAxes, ha='right', fontsize=6, color='#666666')
    ax.set_title(f'({"abc"[j]}) ' + CASE_TITLE[case], fontweight='bold', fontsize=8)
    if j == 0:
        h, l = ax.get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.995), handlelength=2.6)
for j, case in enumerate(('cyl', 're1k', 're10k')):
    ax = fig.add_subplot(gs[1, j]); ax.grid(axis='y', zorder=0)
    side, s, x, y, _ = load('nn', case); pr = S.wall_ref(case, side, s, x, y)
    ref_peak = pr.min() if case == 'cyl' else pr[side == 'upper'].min()
    ax.axhline(ref_peak, color='#9a9a9a', lw=1.2, ls='--', zorder=1)
    for i, c in enumerate(ALL):
        side, s, x, y, P = load(c, case); st = CONF[c]
        pk = P.min(1) if case == 'cyl' else P[:, side == 'upper'].min(1)
        ax.hlines(pk.mean(), i - 0.3, i + 0.3, color='#222222', lw=1.0, zorder=3)
        ax.scatter(np.full(3, i) + np.array([-0.12, 0, 0.12]), pk, s=16, color=st['fc'], edgecolor='#222222', linewidth=0.5,
                   hatch=st['hatch'], zorder=4)
    ax.set_xticks(range(len(ALL))); ax.set_xticklabels([SHORT[c] for c in ALL], rotation=50, ha='right', rotation_mode='anchor', fontsize=6)
    ax.invert_yaxis(); ax.set_xlim(-0.6, len(ALL) - 0.4)
    if j < 2: ax.set_ylabel('surface minimum of $p$' if case == 'cyl' else 'recovered suction peak')
    ax.set_title(f'({"def"[j]}) ' + CASE_TITLE[case], fontweight='bold', fontsize=8)
for ext in ('png', 'pdf'): fig.savefig(os.path.join(paths.FIGS, f'fig4.{ext}'), bbox_inches='tight')
print('saved')
