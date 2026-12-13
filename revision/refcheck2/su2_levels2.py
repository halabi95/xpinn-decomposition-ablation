#!/usr/bin/env python3
"""Two further mesh levels for the NACA 0012 Re = 10,000 SU2 reference (Reviewer 2, point 3), to find out whether
the steady SST solution converges with refinement.

Levels so far (refcheck): coarse s = 2, medium (original) s = 1, fine s = 0.5. This adds s = 0.25 (279,901 points)
and s = 0.125 (1,128,912 points) with the same recipe and the original numerics; only the mesh changes.

usage:
  python su2_levels2.py check                  meshes, SU2 parallel mode, python with scipy (seconds, login node)
  python su2_levels2.py prepare SRC_DIR OUT    OUT/su2_s025, OUT/su2_s0125: mesh and run.cfg
  python su2_levels2.py sample OUT             every level in OUT -> OUT/samples2/<level>.npz and OUT/summary2.txt
"""
import os, sys, re, csv, gzip, json, shutil, subprocess, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
S2 = '/sqfs/work/hp240004/z6b512/conda_env/su2_env'
SU2 = os.environ.get('SU2_CFD', os.path.join(S2, 'bin', 'SU2_CFD'))
NEW = {'s025': 0.25, 's0125': 0.125}
# level name -> (directory in OUT, volume file, history file); the medium run was continued afterwards, so its state
# at iteration 15000 is the it15000_ copy
LEVELS = [('coarse', 'su2_coarse', 'flow.vtu', 'history.csv'),
          ('medium', 'su2_medium', 'it15000_flow.vtu', 'it15000_history.csv'),
          ('medium_regen', 'su2_medium_regen', 'flow.vtu', 'history.csv'),
          ('fine', 'su2_fine', 'flow.vtu', 'history.csv'),
          ('s025', 'su2_s025', 'flow.vtu', 'history.csv'),
          ('s0125', 'su2_s0125', 'flow.vtu', 'history.csv')]
SCALE = {'coarse': 2.0, 'medium': 1.0, 'medium_regen': 1.0, 'fine': 0.5, 's025': 0.25, 's0125': 0.125}


def su2_mode():
    try:
        ldd = subprocess.run(['ldd', SU2], capture_output=True, text=True).stdout
    except Exception:
        ldd = ''
    mpiexec = os.path.join(os.path.dirname(SU2), 'mpiexec')
    if re.search(r'libmpi', ldd) and os.path.exists(mpiexec):
        ver = subprocess.run([mpiexec, '--version'], capture_output=True, text=True)
        return 'mpi', (ver.stdout + ver.stderr).strip().splitlines()[0] if (ver.stdout + ver.stderr).strip() else ''
    if re.search(r'libgomp|libomp|libiomp', ldd):
        return 'omp', ''
    return 'serial', ''


def check():
    sizes = json.load(open(os.path.join(HERE, 'meshes', 'sizes.json')))
    for name, h in sizes.items():
        f = os.path.join(HERE, 'meshes', 'su2_%s.su2.gz' % name)
        ok = os.path.exists(f) and os.path.getsize(f) == h['gz_bytes']
        print('mesh', name, 'scale', h['scale'], 'points', h['NPOIN'], 'elements', h['NELEM'],
              'OK' if ok else 'MISSING or incomplete (this level will be skipped)')
    print('SU2_CFD', SU2, 'found' if os.path.exists(SU2) else 'NOT FOUND')
    mode, ver = su2_mode()
    print('SU2 parallel mode:', mode, ver)
    print('expected run time:', 'about 2 to 3 hours' if mode != 'serial' else 'about 20 hours (serial SU2)')
    try:
        import scipy, numpy
        print('this python has numpy', numpy.__version__, 'and scipy', scipy.__version__)
    except ImportError:
        print('this python has no scipy (the job looks for one in the pinn, sphinx and su2_env environments)')


def write_cfg(src_cfg, out_cfg, iters):
    text = open(src_cfg).read()
    set_ = {'MESH_FILENAME': 'mesh.su2', 'RESTART_SOL': 'NO', 'ITER': str(iters),
            'HISTORY_OUTPUT': '(ITER, RMS_RES, AERO_COEFF)',
            'OUTPUT_FILES': '(RESTART, PARAVIEW, SURFACE_CSV)'}
    for key, val in set_.items():
        pat = re.compile(r'^%s=.*$' % key, re.M)
        text = pat.sub('%s= %s' % (key, val), text) if pat.search(text) else text + '\n%s= %s\n' % (key, val)
    open(out_cfg, 'w').write(text)


def prepare(src, out):
    cfg = os.path.join(src, 'naca0012_re10k.cfg')
    ship = os.path.join(HERE, 'original_naca0012_re10k.cfg')
    same = hashlib.md5(open(cfg, 'rb').read()).hexdigest() == hashlib.md5(open(ship, 'rb').read()).hexdigest()
    print('original configuration', cfg, 'identical to the copy in refcheck2' if same else 'DIFFERS from the copy in refcheck2')
    mode, _ = su2_mode()
    for name, s in NEW.items():
        gz = os.path.join(HERE, 'meshes', 'su2_%s.su2.gz' % name)
        if not os.path.exists(gz):
            print(name, 'mesh missing: skipped'); continue
        d = os.path.join(out, 'su2_' + name)
        os.makedirs(d, exist_ok=True)
        with gzip.open(gz, 'rb') as a, open(os.path.join(d, 'mesh.su2'), 'wb') as b:
            shutil.copyfileobj(a, b)
        # serial SU2 needs about 10 us per point and iteration; the finest level then gets 6000 iterations (lift settles
        # in about 500 on the fine mesh), otherwise 15000 as for every other level
        iters = 6000 if (mode == 'serial' and name == 's0125') else 15000
        write_cfg(cfg, os.path.join(d, 'run.cfg'), iters)
        print(name, 'scale', s, 'iterations', iters, 'mode', mode, flush=True)


def history(path):
    rows = list(csv.reader(open(path)))
    hdr = [h.strip().strip('"') for h in rows[0]]
    data = [[float(x) for x in r] for r in rows[1:] if r]
    col = {h: i for i, h in enumerate(hdr)}
    last = data[-1]
    cl = [r[col['CL']] for r in data]
    tail = cl[int(0.8 * len(cl)):]
    return dict(iters=len(data), CL=last[col['CL']], CD=last[col['CD']], rmsP=last[col['rms[P]']],
                rmsU=last[col['rms[U]']], CL_tail_range=max(tail) - min(tail))


def rel(a, b, gauge=False):
    import numpy as np
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if gauge:
        a = a - a.mean(); b = b - b.mean()
    return 100.0 * np.linalg.norm(a - b) / np.linalg.norm(b), int(m.sum())


def sample(out):
    import numpy as np
    sys.path.insert(0, HERE)
    import su2tools as T
    G = np.load(os.path.join(HERE, 'evalgrid.npz'))
    sd = os.path.join(out, 'samples2'); os.makedirs(sd, exist_ok=True)
    lines, R = [], {}
    def say(s=''):
        print(s, flush=True); lines.append(s)
    say('NACA 0012 Re = 10,000, SU2 8.3 INC_RANS SST, original numerics; s = mesh-size factor of the original recipe')
    for name, d, vol, hist in LEVELS:
        vf, hf = os.path.join(out, d, vol), os.path.join(out, d, hist)
        if not (os.path.exists(vf) and os.path.exists(hf)):
            say(f'  {name:12s}: not found ({vf})'); continue
        V = T.read_su2_vtu(vf)
        H = history(hf)
        pf = T.p_far(V)
        x0, _, _ = T.reversed_onset(V)
        cpmin, xcp, cpmax = T.wall_cp(V, pf)
        nut = V['Eddy_Viscosity'].astype(float) / V['Laminar_Viscosity'].astype(float)
        F = T.sample(V, G['x_grid'], G['y_grid'], G['mask'])
        np.savez_compressed(os.path.join(sd, name + '.npz'), U=F['U'].astype('f4'), V=F['V'].astype('f4'),
                            P=F['P'].astype('f4'), nu_t=F['nu_t'].astype('f4'), x_grid=G['x_grid'], y_grid=G['y_grid'],
                            CL=H['CL'], CD=H['CD'], iters=H['iters'], x_rev=x0, cpmin=cpmin, x_cpmin=xcp, cpmax=cpmax,
                            p_far=pf, npts=len(V['Pressure']), scale=SCALE[name])
        R[name] = F
        say(f'  {name:12s}: s {SCALE[name]:<5} points {len(V["Pressure"]):8d}, iterations {H["iters"]}, rms[P] {H["rmsP"]:.2f}, '
            f'rms[U] {H["rmsU"]:.2f}, CL {H["CL"]:.4f} (range over last 20% of iterations {H["CL_tail_range"]:.1e}), '
            f'CD {H["CD"]:.5f}, upper-surface reversed flow from x/c {x0:.3f}, suction peak {cpmin:.3f} at x/c {xcp:.3f}, '
            f'Cp max {cpmax:.3f}, max nu_t/nu {nut.max():.2f}')
    say('')
    say('Field differences on the evaluation grid (relative L2, %, pressure mean-removed), coarser vs finer:')
    order = [n for n in ('coarse', 'medium', 'fine', 's025', 's0125') if n in R]
    pairs = list(zip(order, order[1:])) + [(a, order[-1]) for a in order[:-2]]
    for a, b in pairs:
        (u, n), (v, _), (p, _) = rel(R[a]['U'], R[b]['U']), rel(R[a]['V'], R[b]['V']), rel(R[a]['P'], R[b]['P'], True)
        say(f'  {a:>7s} vs {b:<7s}  u {u:7.3f}  v {v:7.3f}  p {p:7.3f}   ({n} points)')
    open(os.path.join(out, 'summary2.txt'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'check':
        check()
    elif cmd == 'prepare':
        prepare(sys.argv[2], sys.argv[3])
    elif cmd == 'sample':
        sample(sys.argv[2])
    else:
        sys.exit(__doc__)
