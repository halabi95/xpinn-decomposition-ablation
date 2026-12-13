"""Bit-for-bit check of the vectorized D sampler against the original (.bak_slowsampler), plus timing.
Run from sr_revision/ after speedup_D_interface.py:  python3 test_speedup_D.py"""
import sys, os, time, numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'offline')); import weighting as W
CASES = [('cylinder_re40', 'sphinx_cylinder_D_rev.py', []), ('naca0012_re1k', 'sphinx_naca_re1k_D_rev.py', []),
         ('naca0012_re10k', 'sphinx_naca_re10k_D_rev.py', ['--re', '10000'])]
allok = True
for cdir, script, extra in CASES:
    os.chdir(os.path.join(ROOT, 'cases', cdir))
    for strict in (False, True):
        argv = extra + ['--interface-frac', '0.0', '--seed', '42', '--draw', '0', '--output-dir', '/tmp/_probe_' + os.environ.get('USER', 'u')] + (['--strict-partition'] if strict else [])
        go = W.load(script + '.bak_slowsampler', argv); gn = W.load(script, argv)
        sds = go['subdomains']; ncalls = 0; bad = 0; t_old = t_new = 0.0
        for (i, j, itype) in go['interfaces']:
            for seed in range(150):
                for n in (500, 37, 2):
                    ro = np.random.RandomState(seed); rn = np.random.RandomState(seed)
                    t0 = time.perf_counter(); Po, No = go['sample_interface'](sds[i], sds[j], n, ro); t_old += time.perf_counter() - t0
                    t0 = time.perf_counter(); Pn, Nn = gn['sample_interface'](gn['subdomains'][i], gn['subdomains'][j], n, rn); t_new += time.perf_counter() - t0
                    so, sn = ro.get_state(), rn.get_state()
                    same = (Po.shape == Pn.shape and np.array_equal(Po, Pn) and np.array_equal(No, Nn)
                            and Po.dtype == Pn.dtype and np.array_equal(so[1], sn[1]) and so[2] == sn[2])
                    ncalls += 1; bad += (not same)
        allok &= (bad == 0)
        print(f"{cdir:15s} strict={str(strict):5s} interfaces={len(go['interfaces'])} calls={ncalls} mismatches={bad} "
              f"time per call: old {1e3*t_old/ncalls:6.2f} ms, new {1e3*t_new/ncalls:5.2f} ms")
print('ALL IDENTICAL' if allok else 'MISMATCH FOUND')
