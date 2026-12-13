#!/usr/bin/env python3
"""Adds --strict-partition to a non-overlapping near-body (_D) script.
Default (off) reproduces the published behaviour: outer networks draw PDE collocation points and wall
no-slip points over their full bounding rectangles, which contain the near-body box.
With --strict-partition, collocation and boundary points of every network are restricted to the region
where that network receives data and is evaluated (point_in_subdomain), giving a true partition."""
import re, sys
p = sys.argv[1]; s = open(p).read()
def rep(old, new, label):
    global s
    if s.count(old) != 1: sys.exit(f'ABORT {label}: found {s.count(old)}x in {p}')
    s = s.replace(old, new); print('  ok', label)
rep("parser.add_argument('--lambda-intf', type=float, default=10.0)",
    "parser.add_argument('--lambda-intf', type=float, default=10.0)\nparser.add_argument('--strict-partition', action='store_true')", 'option')
body = 'inside_cylinder(x, y, margin=0.02)' if 'cylinder' in p else 'inside_airfoil(x, y, margin=0.01)'
rep(f"        mask = ~{body}\n        gx, gy = x[mask], y[mask]",
    f"        mask = ~{body}\n        if args.strict_partition: mask = mask & point_in_subdomain(x, y, sd)\n        gx, gy = x[mask], y[mask]", 'collocation restricted')
ret = "    if len(xy) == 0:\n        return None, None, None" if 'cylinder' in p else "    if len(xy) == 0: return None, None, None"
rep(ret, "    if args.strict_partition and len(xy) > 0:\n"
         "        _a = np.array(xy); _m = point_in_subdomain(_a[:, 0], _a[:, 1], sd)\n"
         "        xy = [q for q, m in zip(xy, _m) if m]; u_vals = [q for q, m in zip(u_vals, _m) if m]; v_vals = [q for q, m in zip(v_vals, _m) if m]\n" + ret,
    'boundary points restricted')
rep("no_nut=args.no_nut, lambda_intf=args.lambda_intf,", "no_nut=args.no_nut, lambda_intf=args.lambda_intf, strict_partition=args.strict_partition,", 'record in metrics')
open(p, 'w').write(s)
