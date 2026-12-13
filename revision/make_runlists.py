#!/usr/bin/env python3
"""Writes tier1.txt and tier2.txt: one run per line
   TAG | CASE_DIR | SCRIPT | WALLTIME_H | ARGS
Seed s and measurement draw d are paired: (42,0) (123,1) (456,2).
Overlapping configs use the pre-specified f = 0.1; non-overlapping and single use f = 0."""
CASES = {'cyl': ('cylinder_re40', 'sphinx_cylinder', ''),
         're1k': ('naca0012_re1k', 'sphinx_naca_re1k', ''),
         're10k': ('naca0012_re10k', 'sphinx_naca_re10k', '--re 10000')}
CONF = {  # name: (script suffix, f, extra args, walltime h)
    'on':     ('_rev.py',             0.1, '', 12),   # overlap, near-body
    'oq':     ('_A_rev.py',           0.1, '', 12),   # overlap, quadrant
    'nn':     ('_D_rev.py',           0.0, '', 12),   # non-overlap, near-body
    'nq':     ('_nonoverlap_rev.py',  0.0, '', 12),   # non-overlap, quadrant
    'single': ('_single_rev.py',      0.0, '--width 256', 24),
    'offq':   ('_offset_rev.py',      0.0, '', 12),   # non-overlap, offset quadrant
    'offqov': ('_A_offset_rev.py',    0.1, '', 12),   # overlap, offset quadrant
    'single128': ('_single_rev.py',   0.0, '--width 128', 24),
    'nnstrict': ('_D_rev.py',         0.0, '--strict-partition', 12)}  # non-overlap near-body, true partition
SEEDS = [(42, 0), (123, 1), (456, 2)]
def runs(exp, confs, cases, extra=''):
    out = []
    for c in cases:
        cdir, pre, cargs = CASES[c]
        for k in confs:
            suf, f, cx, wall = CONF[k]
            for s, d in SEEDS:
                tag = f'{exp}__{c}__{k}__s{s}'
                args = f'{cargs} --interface-frac {f} --seed {s} --draw {d} {cx} {extra} --save-model'
                out.append(f"{tag} | {cdir} | {pre}{suf} | {wall} | {' '.join(args.split())}")
    return out
ALL = ['cyl', 're1k', 're10k']; MAIN = ['on', 'oq', 'nn', 'nq']
t1 = (runs('base', MAIN, ALL) + runs('single', ['single'], ALL) + runs('offq', ['offq'], ALL)
      + runs('uv', MAIN + ['single'], ALL, '--data-vars uv')
      + runs('nonut', MAIN + ['single'], ['re10k'], '--no-nut'))
t2 = (runs('uvnoise2', MAIN + ['single'], ALL, '--data-vars uv --noise 0.02')
      + runs('offqov', ['offqov'], ALL)
      + runs('lam1', ['on', 'oq'], ['re1k'], '--lambda-intf 1')
      + runs('lam100', ['on', 'oq'], ['re1k'], '--lambda-intf 100')
      + runs('single128', ['single128'], ALL))
t3 = runs('nnstrict', ['nnstrict'], ALL) + runs('uvstrict', ['nnstrict'], ALL, '--data-vars uv')
# Tier 4: penalty strength for the non-overlapping configurations too, so the lambda comparison is symmetric
t4 = runs('lam1', ['nn', 'nq'], ['re1k'], '--lambda-intf 1') + runs('lam100', ['nn', 'nq'], ['re1k'], '--lambda-intf 100')
for name, L in (('tier1.txt', t1), ('tier2.txt', t2), ('tier3.txt', t3), ('tier4.txt', t4)):
    open(name, 'w').write('\n'.join(L) + '\n'); print(name, len(L), 'runs')
