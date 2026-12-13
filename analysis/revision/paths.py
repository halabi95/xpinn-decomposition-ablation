"""Locations of the inputs and outputs of the revision analysis, relative to the repository root.
Per-run output directories are not part of the repository; point RUNS and RUNS_RE10K at them (environment
variables) for the scripts that need the predicted fields, and REFCHECK_OUT at the outputs of revision/refcheck
and revision/refcheck2 for the reference-check analyses."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CASES = os.path.join(ROOT, 'cases')
DATA = os.path.join(ROOT, 'data', 'revision')
FIGS = os.environ.get('FIG_OUT', os.path.join(ROOT, 'figures'))
ACTIVE = True       # Re = 10,000 results are those on the mesh-converged reference
FINAL = os.path.join(DATA, 'runs.csv')
SURF = os.path.join(DATA, 'surfaces')
REF10K = os.path.join(CASES, 'naca0012_re10k', 'naca0012_re10k_aoa5_reference.npz')
REF10K_ORIGINAL = os.path.join(CASES, 'naca0012_re10k', 'naca0012_re10k_aoa5_reference_original.npz')
REF = {'cyl': os.path.join(CASES, 'cylinder_re40', 'cylinder_re40_reference.npz'),
       're1k': os.path.join(CASES, 'naca0012_re1k', 'naca0012_re1000_aoa5_reference.npz'),
       're10k': REF10K}
RUNS = os.environ.get('RUNS', os.path.join(ROOT, 'results_rev'))
RUNS_RE10K = os.environ.get('RUNS_RE10K', os.path.join(ROOT, 'results_re10k_v2'))
REFCHECK_OUT = os.environ.get('REFCHECK_OUT', os.path.join(ROOT, 'refcheck_out'))
os.makedirs(FIGS, exist_ok=True)
