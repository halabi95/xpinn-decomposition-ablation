#!/usr/bin/env python3
"""Replaces sample_interface() in a non-overlapping near-body (_D) script with a vectorized version.
It draws exactly the same random numbers in the same order and returns identical arrays (checked
bit for bit by test_speedup_D.py), so results do not change; only the run time does.
The original file is kept as <name>.bak_slowsampler. Aborts if the expected function is not found."""
import sys, re, shutil
p = sys.argv[1]; s = open(p).read()
a = s.find('def sample_interface(sd_i, sd_j, n, rng):'); b = s.find('def point_in_subdomain(x, y, sd):')
if a < 0 or b < 0 or b < a: sys.exit(f'ABORT: sampler not found in {p}')
old = s[a:b]
for must in ("if s == {'Upstream', 'Top-Wake'}:", "elif s == {'Upstream', 'Bot-Wake'}:", "elif s == {'Top-Wake', 'Bot-Wake'}:",
             "other = (s - {'Near-Body'}).pop()", "rng.uniform(lo, hi, n*2)", "idx = rng.permutation(len(P))[:n]"):
    if must not in old: sys.exit(f'ABORT: unexpected sampler body in {p} (missing {must!r})')
if 'inside_cylinder(x, y, margin=0.02)' in old: body = "inside_cylinder(X, Y, margin=0.02)"
elif 'inside_airfoil(' in old and 'margin=0.02' in old: body = "inside_airfoil(X, Y, margin=0.02)"
else: sys.exit(f'ABORT: body test not recognised in {p}')
new = f'''def sample_interface(sd_i, sd_j, n, rng):
    # Vectorized; draws the same random numbers in the same order as the original loop version,
    # so it returns identical points (original kept in the .bak_slowsampler file).
    nb = subdomains[3]
    s = {{sd_i['name'], sd_j['name']}}
    def _in_nb(X, Y):
        return (nb['x_lo'] <= X) & (X <= nb['x_hi']) & (nb['y_lo'] <= Y) & (Y <= nb['y_hi'])
    def _fluid(X, Y):
        return ~{body}
    Xs, Ys, NXs, NYs = [], [], [], []
    def _keep(X, Y, m, nx, ny):
        Xs.append(X[m]); Ys.append(Y[m]); NXs.append(np.full(int(m.sum()), nx)); NYs.append(np.full(int(m.sum()), ny))
    if s == {{'Upstream', 'Top-Wake'}}:
        Y = rng.uniform(y_split, subdomains[1]['y_hi'], n*4); X = np.full_like(Y, x_split)
        _keep(X, Y, ~_in_nb(X, Y) & _fluid(X, Y), 1.0, 0.0)
    elif s == {{'Upstream', 'Bot-Wake'}}:
        Y = rng.uniform(subdomains[2]['y_lo'], y_split, n*4); X = np.full_like(Y, x_split)
        _keep(X, Y, ~_in_nb(X, Y) & _fluid(X, Y), 1.0, 0.0)
    elif s == {{'Top-Wake', 'Bot-Wake'}}:
        X = rng.uniform(x_split, subdomains[1]['x_hi'], n*4); Y = np.full_like(X, y_split)
        _keep(X, Y, ~_in_nb(X, Y) & _fluid(X, Y), 0.0, 1.0)
    else:
        other = (s - {{'Near-Body'}}).pop()
        edges = [('x', nb['x_lo'], (nb['y_lo'], nb['y_hi']), (-1e-3, 0.0)),
                 ('x', nb['x_hi'], (nb['y_lo'], nb['y_hi']), (+1e-3, 0.0)),
                 ('y', nb['y_lo'], (nb['x_lo'], nb['x_hi']), (0.0, -1e-3)),
                 ('y', nb['y_hi'], (nb['x_lo'], nb['x_hi']), (0.0, +1e-3))]
        for axis, fixed, (lo, hi), (ox, oy) in edges:
            T = rng.uniform(lo, hi, n*2)
            if axis == 'x': X, Y, nx, ny = np.full_like(T, fixed), T, 1.0, 0.0
            else:           X, Y, nx, ny = T, np.full_like(T, fixed), 0.0, 1.0
            XO, YO = X + ox, Y + oy
            up = XO < x_split; top = YO >= y_split; inb = _in_nb(XO, YO)
            zone = {{'Upstream': ~inb & up, 'Top-Wake': ~inb & ~up & top, 'Bot-Wake': ~inb & ~up & ~top}}[other]
            _keep(X, Y, zone & _fluid(X, Y), nx, ny)
    P = np.column_stack([np.concatenate(Xs), np.concatenate(Ys)]) if Xs else np.zeros((0, 2))
    N = np.column_stack([np.concatenate(NXs), np.concatenate(NYs)]) if Xs else np.zeros((0, 2))
    if len(P) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    idx = rng.permutation(len(P))[:n]
    return P[idx], N[idx]


'''
shutil.copy(p, p + '.bak_slowsampler')
open(p, 'w').write(s[:a] + new + s[b:])
print(f'  ok  vectorized sampler written to {p} (backup {p}.bak_slowsampler)')
