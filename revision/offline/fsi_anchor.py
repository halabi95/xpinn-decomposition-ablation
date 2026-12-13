"""FSI1 anchored measurements: reproduces the draw in sphinx_fsi1.py (data_rng = RandomState(999), steady case:
random fluid nodes without replacement, then min(fN, n_FSI) interface nodes WITH replacement)."""
import os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref = np.load(os.path.join(ROOT, 'cases', 'fsi1_re20', 'turek_hron_fsi1_reference.npz'))
topo, mk = ref['topology'], ref['domain_markers']; n = ref['coordinates'].shape[0]
solid = np.zeros(n, bool); fluid = np.zeros(n, bool)
for e in range(topo.shape[0]):
    (solid if mk[e] == 2 else fluid)[topo[e]] = True
fsi_idx = np.where(solid & fluid)[0]; fluid_idx = np.where(fluid & ~solid)[0]
print(f'nodes: {n}, fluid-only {len(fluid_idx)}, FSI interface {len(fsi_idx)}')
for N in (200, 30, 50, 100, 500):
    for f in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        if N != 200 and f != 0.1: continue
        rng = np.random.RandomState(999)
        nf = int(round(f * N)); nr = N - nf
        rng.choice(fluid_idx, size=min(nr, len(fluid_idx)), replace=False)
        k = min(nf, len(fsi_idx)); ch = rng.choice(fsi_idx, size=k, replace=True) if nf > 0 else np.array([], int)
        tot = min(nr, len(fluid_idx)) + k
        print(f'N={N:3d} f={f:.1f}: anchored requested {nf:3d}, drawn {k:3d}, distinct {len(np.unique(ch)):3d}, total measurements {tot:3d}'
              + ('   <-- fewer than N' if tot < N else ''))
