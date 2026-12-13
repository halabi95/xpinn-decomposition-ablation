"""Draw-paired summary of the run table (data/revision/runs.csv)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # this folder's modules
import csv, collections, statistics as st, sys
import paths as V2P
F = V2P.FINAL
rows = list(csv.DictReader(open(F)))
D = collections.defaultdict(dict)
for r in rows:
    D[(r['exp'], r['case'], r['conf'])][int(r['draw'])] = {k: float(r[k]) for k in ('u','v','p','p_gauge','hours')} | {'machine': r['machine']}
Q = ('u','v','p_gauge')
def m(key, q): return st.mean(x[q] for x in D[key].values())
def rng(key, q): v = [x[q] for x in D[key].values()]; return min(v), max(v)
def pr(a, b, q):
    c = sorted(set(D[a]) & set(D[b])); return st.mean(D[a][i][q] / D[b][i][q] for i in c), len(c)
CASES = ('cyl','re1k','re10k')
def show(title, keys):
    print(f'\n## {title}')
    for k in keys:
        if k not in D: print('  missing', k); continue
        s = '  '.join(f'{q[0]}={m(k,q):6.2f} [{rng(k,q)[0]:.2f}-{rng(k,q)[1]:.2f}]' for q in Q)
        print(f'  {k[1]:6s} {k[0]:9s} {k[2]:9s} n={len(D[k])} {s}  h={m(k,"hours"):.1f} ({next(iter(D[k].values()))["machine"]})')
if __name__ == '__main__':
    for case in CASES:
        show(f'{case}: main configurations (full data)', [('base',case,c) for c in ('on','oq','nn','nq')] + [('single',case,'single'),('single128',case,'single128'),('offq',case,'offq'),('offqov',case,'offqov'),('nnstrict',case,'nnstrict')])
    show('re10k without eddy viscosity', [('nonut','re10k',c) for c in ('on','oq','nn','nq','single')])
    for case in CASES:
        show(f'{case}: velocity-only', [('uv',case,c) for c in ('on','oq','nn','nq','single')] + [('uvstrict',case,'nnstrict')])
        show(f'{case}: velocity-only + 2% noise', [('uvnoise2',case,c) for c in ('on','oq','nn','nq','single')])
    show('re1k penalty strength 1 / 10 / 100', [(e,'re1k',c) for c in ('on','oq','nn','nq') for e in ('lam1','base','lam100')])
