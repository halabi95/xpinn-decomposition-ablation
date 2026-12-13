#!/usr/bin/env python3
"""Generate the refinement-check meshes (run once with gmsh; the results ship in refcheck/meshes/).

Cylinder Re = 40: the gmsh recipe of New_Files/step1_cfd/cylinder_cfd_fenics.py with lc_near = 0.05 s and
lc_far = 1.0 s for s = 2, 1, 0.5, 0.25, written as legacy-DOLFIN XML (cyl_L0..3.xml.gz).
NACA 0012 Re = 10,000: the recipe of New_Files/naca0012_re10k/naca0012_su2_setup_v2.py scaled by s = 2 (coarse),
1 (medium_regen, the original sizes regenerated) and 0.5 (fine), written in SU2 format. The original
naca0012_re10k.su2 is used as the medium level itself.

usage: python make_meshes.py OUT_DIR
"""
import os, sys, gzip, tempfile
import numpy as np
import gmsh

CYL_SCALE = {0: 2.0, 1: 1.0, 2: 0.5, 3: 0.25}


def cylinder_mesh(s):
    x_min, x_max, y_min, y_max = -15.0, 25.0, -15.0, 15.0
    cx, cy, R = 0.0, 0.0, 0.5
    lc_far, lc_near = 1.0 * s, 0.05 * s
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("cylinder_flow")
    p1 = gmsh.model.geo.addPoint(x_min, y_min, 0, lc_far)
    p2 = gmsh.model.geo.addPoint(x_max, y_min, 0, lc_far)
    p3 = gmsh.model.geo.addPoint(x_max, y_max, 0, lc_far)
    p4 = gmsh.model.geo.addPoint(x_min, y_max, 0, lc_far)
    pc = gmsh.model.geo.addPoint(cx, cy, 0, lc_near)
    p5 = gmsh.model.geo.addPoint(cx + R, cy, 0, lc_near)
    p6 = gmsh.model.geo.addPoint(cx, cy + R, 0, lc_near)
    p7 = gmsh.model.geo.addPoint(cx - R, cy, 0, lc_near)
    p8 = gmsh.model.geo.addPoint(cx, cy - R, 0, lc_near)
    l1 = gmsh.model.geo.addLine(p1, p2)
    l2 = gmsh.model.geo.addLine(p2, p3)
    l3 = gmsh.model.geo.addLine(p3, p4)
    l4 = gmsh.model.geo.addLine(p4, p1)
    c1 = gmsh.model.geo.addCircleArc(p5, pc, p6)
    c2 = gmsh.model.geo.addCircleArc(p6, pc, p7)
    c3 = gmsh.model.geo.addCircleArc(p7, pc, p8)
    c4 = gmsh.model.geo.addCircleArc(p8, pc, p5)
    outer_loop = gmsh.model.geo.addCurveLoop([l1, l2, l3, l4])
    inner_loop = gmsh.model.geo.addCurveLoop([c1, c2, c3, c4])
    surface = gmsh.model.geo.addPlaneSurface([outer_loop, inner_loop])
    gmsh.model.geo.synchronize()
    gmsh.model.addPhysicalGroup(1, [l4], tag=1, name="Inlet")
    gmsh.model.addPhysicalGroup(1, [l2], tag=2, name="Outlet")
    gmsh.model.addPhysicalGroup(1, [l1, l3], tag=3, name="Walls")
    gmsh.model.addPhysicalGroup(1, [c1, c2, c3, c4], tag=4, name="Cylinder")
    gmsh.model.addPhysicalGroup(2, [surface], tag=5, name="Fluid")
    field_dist = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(field_dist, "CurvesList", [c1, c2, c3, c4])
    gmsh.model.mesh.field.setNumber(field_dist, "Sampling", 100)
    field_threshold = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(field_threshold, "InField", field_dist)
    gmsh.model.mesh.field.setNumber(field_threshold, "SizeMin", lc_near)
    gmsh.model.mesh.field.setNumber(field_threshold, "SizeMax", lc_far)
    gmsh.model.mesh.field.setNumber(field_threshold, "DistMin", 0.0)
    gmsh.model.mesh.field.setNumber(field_threshold, "DistMax", 5.0)
    gmsh.model.mesh.field.setAsBackgroundMesh(field_threshold)
    gmsh.model.mesh.generate(2)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    xyz = coords.reshape(-1, 3)
    _, elem_nodes = gmsh.model.mesh.getElementsByType(2)
    gmsh.finalize()
    tri_tags = elem_nodes.reshape(-1, 3)
    used = np.unique(tri_tags)                       # drop nodes outside any triangle (the circle centre)
    pos = {t: i for i, t in enumerate(tags)}
    new = {t: i for i, t in enumerate(used)}
    pts = xyz[[pos[t] for t in used], :2]
    tris = np.vectorize(new.get)(tri_tags)
    return pts, tris


def write_dolfin_xml_gz(path, pts, tris):
    with gzip.open(path, 'wt') as f:
        f.write('<?xml version="1.0"?>\n<dolfin xmlns:dolfin="http://fenicsproject.org">\n')
        f.write('  <mesh celltype="triangle" dim="2">\n    <vertices size="%d">\n' % len(pts))
        for i, (x, y) in enumerate(pts):
            f.write('      <vertex index="%d" x="%.17g" y="%.17g"/>\n' % (i, x, y))
        f.write('    </vertices>\n    <cells size="%d">\n' % len(tris))
        for i, (a, b, c) in enumerate(tris):
            f.write('      <triangle index="%d" v0="%d" v1="%d" v2="%d"/>\n' % (i, a, b, c))
        f.write('    </cells>\n  </mesh>\n</dolfin>\n')


if __name__ == '__main__':
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    print('gmsh', gmsh.__version__)
    for level, s in CYL_SCALE.items():
        pts, tris = cylinder_mesh(s)
        write_dolfin_xml_gz(os.path.join(out, 'cyl_L%d.xml.gz' % level), pts, tris)
        print('cylinder level', level, 'scale', s, 'cells', len(tris), 'vertices', len(pts))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import su2_levels
    for name, s in (('coarse', 2.0), ('medium_regen', 1.0), ('fine', 0.5)):
        print('su2', name, 'scale', s, su2_levels.make_mesh(s, os.path.join(out, 'su2_%s.su2' % name)))
