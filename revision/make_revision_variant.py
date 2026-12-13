#!/usr/bin/env python3
"""
make_revision_variant.py -- derive a revision-experiment script from an existing
case script (cylinder or NACA). The source script is not modified.

Usage:
  python make_revision_variant.py SRC OUT [--decomp keep|single|offset]
                                         [--xs X --ys Y]   (offset only)

Adds command-line options to OUT (defaults reproduce the original behaviour):
  --draw D         measurement-set draw; -1 = original fixed draw; D>=0 draws a
                   fresh set that depends on D and N only, so all configurations
                   with the same D share the same random points, and the f>0 set
                   keeps the first (1-f)N of the f=0 set
  --data-vars      uvp (default) or uv (velocity-only measurements)
  --noise S        Gaussian noise, std S*U_inf on u,v and S*U_inf^2 on p
  --no-nut         Re=10,000 only: molecular viscosity only, no reference eddy viscosity
  --width W        neurons per hidden layer (default 128)
  --save-model     save network weights to OUTPUT_DIR/models.pt
Also writes p_err_gauge (pressure error with the domain mean removed from both
fields) and the run settings to the metrics file.

--decomp single  one network on the whole domain, total collocation matched (4 x 2500)
--decomp offset  quadrant split moved to (xs, ys); use on a quadrant script
Every edit aborts if its target text is not found exactly as expected.
"""
import re, sys, argparse

ap = argparse.ArgumentParser()
ap.add_argument('src'); ap.add_argument('out')
ap.add_argument('--decomp', default='keep', choices=['keep', 'single', 'offset'])
ap.add_argument('--xs', type=str); ap.add_argument('--ys', type=str)
a = ap.parse_args()
code = open(a.src).read()
is_naca = 'naca' in a.src.lower()

def sub1(pattern, repl, label, flags=0, required=True):
    global code
    new, n = re.subn(pattern, repl, code, count=1, flags=flags)
    if n != 1:
        if required:
            sys.exit(f"ABORT: '{label}' not found in {a.src}")
        return False
    code = new
    print(f"  ok  {label}")
    return True

# 1. command-line options
sub1(r'\nargs = parser\.parse_args\(\)\n', '''
parser.add_argument('--draw', type=int, default=-1)
parser.add_argument('--data-vars', type=str, default='uvp', choices=['uvp', 'uv'])
parser.add_argument('--noise', type=float, default=0.0)
parser.add_argument('--no-nut', action='store_true')
parser.add_argument('--width', type=int, default=128)
parser.add_argument('--save-model', action='store_true')
parser.add_argument('--lambda-intf', type=float, default=10.0)
args = parser.parse_args()
''', 'CLI options')

# 2. network width
sub1(r'models = \{k: SubPINN\(\)\.to\(device\) for k in subdomains\}',
     'models = {k: SubPINN(n_neurons=args.width).to(device) for k in subdomains}', 'network width')

# 3. collocation (matched total for the single network)
mult = 4 if a.decomp == 'single' else 1
sub1(r'N_colloc = 2500', f'N_colloc = 2500 * {mult}', f'collocation x{mult}')

# 4. pressure term of the data loss
sub1(r"torch\.mean\(\(out_d\[:, ?2:3\] ?- ?sd_d\['p'\]\)\*\*2\)",
     "(torch.mean((out_d[:,2:3]-sd_d['p'])**2) if args.data_vars == 'uvp' else 0.0)",
     'velocity-only switch in data loss')

# 5. eddy-viscosity switch (NACA only)
if is_naca:
    sub1(r'pde_residual = compute_pde_loss_rans if use_rans else compute_pde_loss_laminar',
         'pde_residual = compute_pde_loss_rans if (use_rans and not args.no_nut) else compute_pde_loss_laminar',
         'eddy-viscosity switch')
    sub1(r"if use_rans else 'Laminar NS'\}",
         "if (use_rans and not args.no_nut) else 'Laminar NS (molecular viscosity only)'}",
         'PDE label in log', required=False)

# 5c. interface penalty weight (default 10.0 as in the paper)
sub1(r'lambda_data=10\.0, lambda_intf=10\.0, N_epochs=100000\):',
     'lambda_data=10.0, lambda_intf=args.lambda_intf, N_epochs=100000):',
     'interface penalty option')

# 6. measurement draw
sub1(r'data_rng = np\.random\.RandomState\(999 \+ args\.n_points \+ int\(round\(args\.interface_frac\*1000\)\)\)',
     'data_rng = (np.random.RandomState(999 + args.n_points + int(round(args.interface_frac*1000)))\n'
     '            if args.draw < 0 else np.random.RandomState(50000 + 1000*args.draw))',
     'measurement-draw seed')
sub1(r'xy_rand = sample_sparse_random\(n_random, data_rng\)',
     'xy_rand = sample_sparse_random(max(args.n_points, 1000) if args.draw >= 0 else n_random, data_rng)[:n_random]',
     'nested random points')

# 7. measurement noise
sub1(r"(sparse_u = u_sp\[valid\]; sparse_v = v_sp\[valid\]; sparse_p = p_sp\[valid\]\n)",
     r"""\1if args.noise > 0:
    _nrng = np.random.RandomState(7919 + 1000*max(args.draw, 0))
    sparse_u = sparse_u + args.noise*U_inf*_nrng.standard_normal(sparse_u.shape)
    sparse_v = sparse_v + args.noise*U_inf*_nrng.standard_normal(sparse_v.shape)
    sparse_p = sparse_p + args.noise*U_inf**2*_nrng.standard_normal(sparse_p.shape)
    print(f"  Added Gaussian noise: std {args.noise} U_inf")
print(f"  Measured variables: {args.data_vars}")
""", 'measurement noise')

# 8. save network weights
sub1(r'(\n(\s+)t_train = time\.time\(\) - t0\n)',
     r"""\1\2if args.save_model:
\2    os.makedirs(args.output_dir, exist_ok=True)
\2    torch.save({k: m.state_dict() for k, m in models.items()}, os.path.join(args.output_dir, 'models.pt'))
""", 'save model weights')

# 9. gauge-free pressure error and run settings in the metrics file
sub1(r'\nos\.makedirs\(args\.output_dir, exist_ok=True\)\n', '''
_vm = ~np.isnan(U_ref) & ~np.isnan(Up)
_pr = P_ref[_vm] - np.mean(P_ref[_vm]); _pp = Pp[_vm] - np.mean(Pp[_vm])
p_err_gauge = float(np.sqrt(np.mean((_pp - _pr)**2)) / np.sqrt(np.mean(_pr**2)) * 100)
print(f"    p_error (domain mean removed) = {p_err_gauge:.4f}%")
os.makedirs(args.output_dir, exist_ok=True)
''', 'gauge-free pressure error')
sub1(r'(\n(\s+)sparse_xy=sparse_xy,\n)',
     rf"""\1\2p_err_gauge=p_err_gauge, draw=args.draw, data_vars=args.data_vars, noise=args.noise,
\2no_nut=args.no_nut, lambda_intf=args.lambda_intf, width=args.width, decomp='{a.decomp}',
""", 'run settings in metrics')

# 10. decomposition
if a.decomp == 'single':
    sub1(r'subdomains\s*=\s*\{.*?\n\}', "subdomains = {\n    0: {'name': 'Single', 'x_lo': x_min_d, 'x_hi': x_max_d, 'y_lo': y_min_d, 'y_hi': y_max_d},\n}",
         'single subdomain', flags=re.S)
    sub1(r'interfaces\s*=\s*\[.*?\]', 'interfaces = []', 'no interfaces', flags=re.S)
    sub1(r'\nargs = parser\.parse_args\(\)\n',
         "\nargs = parser.parse_args()\nassert args.interface_frac == 0.0, 'single network: use --interface-frac 0.0'\n",
         'single network requires f = 0')
elif a.decomp == 'offset':
    if a.xs is None or a.ys is None:
        sys.exit('ABORT: --decomp offset needs --xs and --ys')
    ok = sub1(r'x_split = 0\.5 \* chord; y_split = 0\.0;',
              f'x_split = {a.xs}; y_split = {a.ys};', 'offset split (NACA)', required=False)
    if not ok:
        sub1(r'x_split = cx\ny_split = cy\n', f'x_split = {a.xs}\ny_split = {a.ys}\n', 'offset split (cylinder)')

open(a.out, 'w').write(code)
print(f"Wrote {a.out}")
