"""Shared helpers for the post-processing scripts: find a run's settings, rebuild its case without training,
load its saved networks and evaluate the reconstructed field exactly as the case scripts do (mean of the
networks whose evaluation region contains a point)."""
import sys, os, glob, io, contextlib, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'offline'))
import weighting as W


def run_line(tag):
    for f in sorted(glob.glob(os.path.join(ROOT, 'tier*.txt'))) + sorted(glob.glob(os.path.join(ROOT, '*local*.txt'))):
        for line in open(f):
            parts = [p.strip() for p in line.split('|')]
            if len(parts) == 5 and parts[0] == tag:
                return parts[1], parts[2], parts[4]
    return None


def finished_runs(results, prefix):
    """(tag, case_dir, script, args, run_dir) for every run under results/ whose name starts with prefix and that
    has saved networks; runs not listed in any run list are skipped with a note."""
    out = []
    for p in sorted(glob.glob(os.path.join(results, prefix + '*', 'models.pt'))):
        run_dir = os.path.abspath(os.path.dirname(p)); tag = os.path.basename(run_dir)
        rl = run_line(tag)
        if rl is None:
            print(f'  skip {tag}: not in any run list', file=sys.stderr); continue
        out.append((tag,) + rl + (run_dir,))
    return out


def load_run(cdir, script, args, run_dir, with_nets=True):
    os.chdir(os.path.join(ROOT, 'cases', cdir))
    argv = args.split() + ['--output-dir', '/tmp/_post_probe']
    with contextlib.redirect_stdout(io.StringIO()):
        g = W.load(script, argv)
    if not with_nets:
        return g, None
    width = int(argv[argv.index('--width') + 1]) if '--width' in argv else 128
    state = torch.load(os.path.join(run_dir, 'models.pt'), map_location='cpu', weights_only=True)
    dev = g.get('device', torch.device('cpu'))
    nets = {}
    for k in g['subdomains']:
        m = g['SubPINN'](n_neurons=width); m.load_state_dict(state[k]); m.to(dev).eval(); nets[k] = m
    return g, nets


def predict(g, nets, X, Y):
    dev = g.get('device', torch.device('cpu'))
    acc = np.zeros((len(X), 3)); cnt = np.zeros(len(X))
    xy = torch.tensor(np.column_stack([X, Y]), dtype=torch.float32, device=dev)
    with torch.no_grad():
        for k, sd in g['subdomains'].items():
            m = g['point_in_subdomain'](X, Y, sd)
            if m.any():
                acc[m] += nets[k](xy[torch.from_numpy(m).to(dev)]).cpu().numpy(); cnt[m] += 1
    out = np.full((len(X), 3), np.nan); ok = cnt > 0; out[ok] = acc[ok] / cnt[ok, None]
    return out


def metrics_file(run_dir):
    f = sorted(glob.glob(os.path.join(run_dir, 'metrics*.npz')))
    return f[0] if f else None
