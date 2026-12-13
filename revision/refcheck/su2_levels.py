#!/usr/bin/env python3
"""Mesh-refinement and iteration check of the NACA 0012 Re = 10,000 SU2 reference (Reviewer 2, point 3).

The medium level is the original mesh and configuration (New_Files/naca0012_re10k: naca0012_re10k.su2 and
naca0012_re10k.cfg), run again with lift and drag added to the history and ASCII restart and surface CSV output.
The coarse, medium_regen and fine meshes (refcheck/meshes, made by make_meshes.py with gmsh 4.15) follow
naca0012_su2_setup_v2.py with every mesh size multiplied by s = 2, 1 and 0.5; the boundary-layer stack keeps its
thickness (first layer 0.002 s, growth ratio 1.2^s, round(15/s) layers). medium_regen is the original recipe
regenerated, to separate the effect of the gmsh version from that of refinement.
The numerics of every run are those of the original configuration.

usage:
  python su2_levels.py check                       sizes of the shipped meshes
  python su2_levels.py prepare SRC_DIR OUT_DIR     OUT_DIR/su2_{coarse,medium,medium_regen,fine}/ with mesh and run.cfg
  python su2_levels.py segments RUN_DIR K ITERS    continue RUN_DIR K times by ITERS iterations, keeping each state
  (SU2_CFD is taken from the environment variable SU2_CFD, else from PATH)
"""
import os, re, sys, shutil, subprocess

LEVELS = {'coarse': 2.0, 'medium': 1.0, 'medium_regen': 1.0, 'fine': 0.5}
MESHDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'meshes')
SU2 = os.environ.get('SU2_CFD', 'SU2_CFD')


def make_mesh(scale, mesh_file):
    import gmsh
    import numpy as np
    chord = 1.0
    def naca0012(x):
        t = 0.12
        return 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)
    n_af = 150
    beta = np.linspace(0, np.pi, n_af)
    xc = 0.5 * (1 - np.cos(beta))
    yt = naca0012(xc)

    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 1)
    gmsh.model.add("naca0012")
    upper_pts = []
    for i in range(n_af):
        idx = n_af - 1 - i
        upper_pts.append(gmsh.model.geo.addPoint(xc[idx] * chord, yt[idx] * chord, 0))
    lower_pts = []
    for i in range(1, n_af):
        lower_pts.append(gmsh.model.geo.addPoint(xc[i] * chord, -yt[i] * chord, 0))
    upper_spline = gmsh.model.geo.addSpline(upper_pts)
    lower_spline = gmsh.model.geo.addSpline([upper_pts[-1]] + lower_pts)
    te_line = gmsh.model.geo.addLine(lower_pts[-1], upper_pts[0])
    airfoil_loop = gmsh.model.geo.addCurveLoop([upper_spline, lower_spline, te_line])

    R_far = 30.0 * chord
    center = gmsh.model.geo.addPoint(0.5 * chord, 0, 0)
    p_right = gmsh.model.geo.addPoint(0.5 * chord + R_far, 0, 0)
    p_top = gmsh.model.geo.addPoint(0.5 * chord, R_far, 0)
    p_left = gmsh.model.geo.addPoint(0.5 * chord - R_far, 0, 0)
    p_bottom = gmsh.model.geo.addPoint(0.5 * chord, -R_far, 0)
    arc1 = gmsh.model.geo.addCircleArc(p_right, center, p_top)
    arc2 = gmsh.model.geo.addCircleArc(p_top, center, p_left)
    arc3 = gmsh.model.geo.addCircleArc(p_left, center, p_bottom)
    arc4 = gmsh.model.geo.addCircleArc(p_bottom, center, p_right)
    farfield_loop = gmsh.model.geo.addCurveLoop([arc1, arc2, arc3, arc4])
    surface = gmsh.model.geo.addPlaneSurface([farfield_loop, airfoil_loop])
    gmsh.model.geo.synchronize()

    s = scale
    gmsh.model.mesh.field.add("Distance", 1)
    gmsh.model.mesh.field.setNumbers(1, "CurvesList", [upper_spline, lower_spline, te_line])
    gmsh.model.mesh.field.setNumber(1, "Sampling", 300)
    gmsh.model.mesh.field.add("Threshold", 2)
    gmsh.model.mesh.field.setNumber(2, "InField", 1)
    gmsh.model.mesh.field.setNumber(2, "SizeMin", 0.005 * s)
    gmsh.model.mesh.field.setNumber(2, "SizeMax", 2.0 * s)
    gmsh.model.mesh.field.setNumber(2, "DistMin", 0.01)
    gmsh.model.mesh.field.setNumber(2, "DistMax", 5.0)
    gmsh.model.mesh.field.add("Box", 3)
    gmsh.model.mesh.field.setNumber(3, "VIn", 0.02 * s)
    gmsh.model.mesh.field.setNumber(3, "VOut", 2.0 * s)
    gmsh.model.mesh.field.setNumber(3, "XMin", 0.9)
    gmsh.model.mesh.field.setNumber(3, "XMax", 5.0)
    gmsh.model.mesh.field.setNumber(3, "YMin", -0.5)
    gmsh.model.mesh.field.setNumber(3, "YMax", 0.5)
    gmsh.model.mesh.field.add("Min", 4)
    gmsh.model.mesh.field.setNumbers(4, "FieldsList", [2, 3])
    gmsh.model.mesh.field.setAsBackgroundMesh(4)
    gmsh.model.mesh.field.add("BoundaryLayer", 5)
    gmsh.model.mesh.field.setNumbers(5, "CurvesList", [upper_spline, lower_spline])
    gmsh.model.mesh.field.setNumber(5, "Size", 0.002 * s)
    gmsh.model.mesh.field.setNumber(5, "Ratio", 1.2 ** s)
    gmsh.model.mesh.field.setNumber(5, "NbLayers", int(round(15 / s)))
    gmsh.model.mesh.field.setNumber(5, "Quads", 1)
    gmsh.model.mesh.field.setAsBoundaryLayer(5)

    gmsh.model.addPhysicalGroup(1, [upper_spline, lower_spline, te_line], tag=1)
    gmsh.model.setPhysicalName(1, 1, "airfoil")
    gmsh.model.addPhysicalGroup(1, [arc1, arc2, arc3, arc4], tag=2)
    gmsh.model.setPhysicalName(1, 2, "farfield")
    gmsh.model.addPhysicalGroup(2, [surface], tag=3)
    gmsh.model.setPhysicalName(2, 3, "fluid")
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.RecombineAll", 0)
    gmsh.model.mesh.generate(2)
    gmsh.write(mesh_file)
    gmsh.finalize()
    return su2_header(mesh_file)


def su2_header(mesh_file):
    out = {}
    with open(mesh_file) as f:
        for line in f:
            for key in ('NELEM', 'NPOIN'):
                if line.startswith(key + '=') and key not in out:
                    out[key] = int(line.split('=')[1].split()[0])
            if line.startswith('MARKER_TAG='):
                tag = line.split('=')[1].strip()
                out['MARKER_' + tag] = int(next(f).split('=')[1])
    return out


def write_cfg(src_cfg, out_cfg, mesh_name, restart=False, iters=None):
    text = open(src_cfg).read()
    set_ = {
        'MESH_FILENAME': mesh_name,
        'RESTART_SOL': 'YES' if restart else 'NO',
        'HISTORY_OUTPUT': '(ITER, RMS_RES, AERO_COEFF)',
        'OUTPUT_FILES': '(RESTART, RESTART_ASCII, PARAVIEW, SURFACE_PARAVIEW, SURFACE_CSV)',
    }
    if iters is not None:
        set_['ITER'] = str(iters)
    for key, val in set_.items():
        pat = re.compile(r'^%s=.*$' % key, re.M)
        if pat.search(text):
            text = pat.sub('%s= %s' % (key, val), text)
        else:
            text += '\n%s= %s\n' % (key, val)
    with open(out_cfg, 'w') as f:
        f.write(text)


def prepare(src, out):
    for name, s in LEVELS.items():
        d = os.path.join(out, 'su2_' + name)
        os.makedirs(d, exist_ok=True)
        mesh = os.path.join(d, 'mesh.su2')
        if name == 'medium':
            shutil.copy(os.path.join(src, 'naca0012_re10k.su2'), mesh)
        else:
            shutil.copy(os.path.join(MESHDIR, 'su2_%s.su2' % name), mesh)
        info = su2_header(mesh)
        write_cfg(os.path.join(src, 'naca0012_re10k.cfg'), os.path.join(d, 'run.cfg'), 'mesh.su2')
        print(name, 'scale', s, info, flush=True)


def segments(run_dir, k, iters):
    os.chdir(run_dir)
    for f in ('flow.vtu', 'surface_flow.csv', 'history.csv', 'restart_flow.csv', 'su2.log'):
        if os.path.exists(f):
            shutil.copy(f, 'it15000_' + f)
    write_cfg('run.cfg', 'cont.cfg', 'mesh.su2', restart=True, iters=iters)
    for j in range(1, k + 1):
        with open('cont_%02d.log' % j, 'w') as log:
            rc = subprocess.call([SU2, 'cont.cfg'], stdout=log, stderr=subprocess.STDOUT)
        for f in ('flow.vtu', 'surface_flow.csv', 'history.csv', 'restart_flow.csv'):
            if os.path.exists(f):
                shutil.copy(f, 'seg%02d_%s' % (j, f))
        print('segment', j, 'exit', rc, flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'check':
        for name in ('coarse', 'medium_regen', 'fine'):
            print('su2', name, 'scale', LEVELS[name], su2_header(os.path.join(MESHDIR, 'su2_%s.su2' % name)), flush=True)
    elif cmd == 'prepare':
        prepare(sys.argv[2], sys.argv[3])
    elif cmd == 'segments':
        segments(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        sys.exit(__doc__)
