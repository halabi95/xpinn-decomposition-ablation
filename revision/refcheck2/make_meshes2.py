#!/usr/bin/env python3
"""Two further refinement levels of the NACA 0012 Re = 10,000 SU2 mesh: the recipe of
New_Files/naca0012_re10k/naca0012_su2_setup_v2.py (as in refcheck/su2_levels.py) with every size multiplied by
s = 0.25 and 0.125 (boundary-layer stack of the same thickness: first layer 0.002 s, growth 1.2^s, round(15/s) layers).
usage: python make_meshes2.py OUT_DIR   (needs gmsh; run once, the meshes ship gzipped in refcheck2/meshes)"""
import os, sys, gzip, shutil, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'refcheck'))
from su2_levels import make_mesh, su2_header

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
info = {}
for name, s in (('s025', 0.25), ('s0125', 0.125)):
    f = os.path.join(out, 'su2_%s.su2' % name)
    t0 = time.time()
    h = make_mesh(s, f)
    with open(f, 'rb') as a, gzip.open(f + '.gz', 'wb', compresslevel=9) as b:
        shutil.copyfileobj(a, b)
    os.remove(f)
    h.update(scale=s, gz_bytes=os.path.getsize(f + '.gz'), seconds=round(time.time() - t0))
    info[name] = h
    print(name, h, flush=True)
json.dump(info, open(os.path.join(out, 'sizes.json'), 'w'), indent=1)
