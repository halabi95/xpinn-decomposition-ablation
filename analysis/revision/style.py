import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'grid.color': '#e6e6e6', 'grid.linewidth': 0.5, 'savefig.dpi': 400, 'hatch.linewidth': 0.6})
# Configuration styles. The four decompositions keep the colours of the submitted figures (blue = overlap,
# red = non-overlap; dark = near-body, light = quadrant); the new controls reuse the family of the configuration
# they modify with a hatch, and the single network is neutral grey.
CONF = {
    'on':       dict(label='overlap near-body',        fc='#2e5f8a', hatch=None,   ls='-',  lc='#2e5f8a'),
    'oq':       dict(label='overlap quadrant',         fc='#9dc3e0', hatch=None,   ls='--', lc='#5f9fd0'),
    'nn':       dict(label='non-overlap near-body',    fc='#c4545f', hatch=None,   ls='-',  lc='#b03a48'),
    'nq':       dict(label='non-overlap quadrant',     fc='#eab8bd', hatch=None,   ls='-.', lc='#e08a94'),
    'nnstrict': dict(label='non-overlap near-body, strict', fc='#c4545f', hatch='////', ls=':', lc='#b03a48'),
    'offq':     dict(label='offset quadrant',          fc='#eab8bd', hatch='////', ls='-',  lc='#c9862b'),
    'offqov':   dict(label='offset quadrant + overlap', fc='#9dc3e0', hatch='////', ls='--', lc='#c9862b'),
    'single':   dict(label='single network',           fc='#8f8f8f', hatch=None,   ls='-',  lc='#3a3a3a'),
}
REF_STYLE = dict(color='#b5b5b5', lw=3.2, solid_capstyle='round', zorder=1)
CASE_TITLE = {'cyl': 'Cylinder, $Re$ = 40', 're1k': 'NACA 0012, $Re$ = 1,000', 're10k': 'NACA 0012, $Re$ = 10,000'}
