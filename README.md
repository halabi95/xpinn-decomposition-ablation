# Near-body zoning and interface overlap in domain-decomposed physics-informed neural networks for sparse-data flow reconstruction

Code, reference solutions and results accompanying the manuscript of the same
name by H. El Halabi and Y. Takahashi (under review).

The study is a controlled 2x2 ablation crossing subdomain zoning (near-body
versus quadrant) with interface overlap (overlapping versus non-overlapping)
in extended physics-informed neural networks, evaluated at a matched
measurement budget for u, v and p.

Release v1.2.0 accompanies the revised manuscript. It adds the experiments of
the revision (three independent measurement draws per configuration, control
configurations, velocity-only and noisy measurements, measurements without
the eddy viscosity, an interface-penalty sweep), the mesh-converged reference
solution for NACA 0012 at Re = 10,000, the mesh study of every reference, and
the per-run results behind every table and figure of the revised manuscript
and its Supplementary Information. Earlier releases: v1.1.0
(https://doi.org/10.5281/zenodo.23095950) and v1.0.0
(https://doi.org/10.5281/zenodo.21858723).

## Layout

    cases/<case>/                 one directory per benchmark
      sphinx_<case>.py              earlier study: overlapping, near-body zoning
      sphinx_<case>_A.py            earlier study: overlapping, quadrant zoning
      sphinx_<case>_D.py            earlier study: non-overlapping, near-body zoning
      sphinx_<case>_nonoverlap.py   earlier study: non-overlapping, quadrant zoning
      sphinx_<case>_*_rev.py        revision: the same scripts with repeated measurement draws, and the controls
      make_*.py                     generators that derive the earlier variants from the base script
      *_reference*.npz              CFD reference solutions
    cases/cylinder_re40/xpinn_nonoverlap_cylinder.py
                                  earlier study: non-overlapping quadrant run for the cylinder (see Scope)
    revision/                     how the revision runs were generated, launched and post-processed (revision/README.md)
    analysis/                     earlier study: post-processing, region-resolved and surface analyses, RBF baseline
    analysis/revision/            revision: surface metrics and figures from the files in data/revision
    data/                         earlier study: results not contained in all_results.csv
    data/revision/                revision: every per-run result (data/revision/README.md)
    jobs/                         example PBS submission script
    all_results.csv               earlier study: one row per run

The revised manuscript reports two sets of runs. The main comparison
(Table 2 onwards) uses the revision scripts with three independent
measurement draws per configuration. The sweeps of the earlier study
(placement fraction, overlap width, measurement budget) appear in the
Supplementary Information as "earlier sweeps".

## Benchmarks and reference solvers

| case | Re | reference solver |
|---|---|---|
| cylinder_re40 | 40 | FEniCS, laminar |
| naca0012_re1k | 1,000 | FEniCS, laminar |
| naca0012_re10k | 10,000 | SU2, k-omega SST (eddy viscosity supplied to the reconstruction) |
| fsi1_re20 | 20 | turtleFSI, final converged snapshot |

The three external-flow references are stored on structured evaluation grids;
the fluid-structure reference is stored on its unstructured mesh. For both
airfoil cases the airfoil is at zero geometric incidence and the 5 degree
angle of attack is imposed through the freestream direction (U_x, U_y in the
reference file).

**Re = 10,000 reference.** The mesh study of the revision (Supplementary
Table S13) showed that the original SU2 solution (15,877 mesh points) was not
mesh-converged. `cases/naca0012_re10k/naca0012_re10k_aoa5_reference.npz` is now
the solution on the finest mesh of that study (1,128,912 points, sizes 1/8 of
the original, otherwise the original settings), sampled onto the same
evaluation grid by `revision/re10k_v2/make_ref_v2.py`. Every Re = 10,000 value
in the revised manuscript uses it, including the earlier sweeps, which were
rerun on it. The original solution is kept as
`naca0012_re10k_aoa5_reference_original.npz`; the Re = 10,000 rows of
`all_results.csv` were computed against it.

## Running a case

Earlier-study scripts (one measurement set per setting, shared by the seeds):

    python3 sphinx_naca_re1k.py --interface-frac 0.1 --seed 42 \
        --n-epochs 100000 --output-dir results/frac_0.1/seed_42

Revision scripts (run from the case directory; the airfoil scripts take
`--re 1000` (default) or `--re 10000`):

    python3 sphinx_naca_re1k_D_rev.py --interface-frac 0.0 --seed 42 --draw 0 \
        --n-epochs 100000 --output-dir results_rev/base__re1k__nn__s42

The revision scripts were derived from the earlier scripts by
`revision/make_revision_variant.py`, and with their defaults they reproduce
the earlier scripts exactly. Their additional options:

| option | meaning |
|---|---|
| `--draw D` | measurement draw; -1 is the fixed draw of the earlier scripts. Draw D depends on D and N only, so all configurations share its points, and the set at f > 0 keeps the first (1 - f)N points of the set at f = 0 |
| `--data-vars uv` | velocity-only measurements (default `uvp`) |
| `--noise S` | Gaussian noise, standard deviation S U_inf on u and v (S U_inf^2 on p) |
| `--no-nut` | Re = 10,000 only: molecular viscosity only, no reference eddy viscosity |
| `--width W` | neurons per hidden layer (default 128) |
| `--lambda-intf L` | interface penalty weight (default 10) |
| `--strict-partition` | `_D_rev.py` only: collocation and wall points of each network restricted to the region where it receives data and is evaluated |
| `--save-model` | save the network weights (`models.pt`), used by the post-processing in `revision/offline` |

Runs write `metrics.npz` (`metrics_nonoverlap.npz` for the `_nonoverlap`
scripts) with the relative L2 errors, the pressure error with the domain mean
removed (`p_err_gauge`), the predicted fields and the run settings.

Notes on what the scripts do:

- Each measurement supplies u, v and p (u and v only with `--data-vars uv`).
  For the grid cases the locations are drawn at random and the values
  interpolated linearly from the reference grid; for FSI1 they are taken at
  random fluid nodes.
- `--interface-frac f` places a fraction f of the budget inside the subdomain
  shared regions for the cylinder and airfoil cases. In the `fsi1_re20`
  scripts it instead draws that fraction, with replacement, from the
  fluid-structure interface nodes on the cylinder and beam surfaces.
- Errors are relative L2 errors over the fluid points of the evaluation grid.
  The earlier study and `all_results.csv` normalize the pressure error by the
  raw reference pressure; the revision tables use the pressure with each
  field's domain mean removed (`p_gauge` in `data/revision`).

## Revision runs

Run names are `experiment__case__configuration__s<seed>`, with seeds 42, 123
and 456 paired with measurement draws 0, 1 and 2. Every run uses N = 200
measurements and 100,000 epochs; the overlapping configurations use the
allocation fraction f = 0.1, fixed in advance, and the others f = 0.

| configuration | script | network |
|---|---|---|
| `on` overlapping, near-body zoning | `_rev.py` | four networks, 8 x 128 |
| `oq` overlapping, quadrant zoning | `_A_rev.py` | four networks, 8 x 128 |
| `nn` non-overlapping, near-body zoning | `_D_rev.py` | four networks, 8 x 128 |
| `nq` non-overlapping, quadrant zoning | `_nonoverlap_rev.py` | four networks, 8 x 128 |
| `nnstrict` near-body zoning as a strict partition | `_D_rev.py --strict-partition` | four networks, 8 x 128 |
| `offq` quadrant split moved off the body | `_offset_rev.py` | four networks, 8 x 128 |
| `offqov` the same, overlapping | `_A_offset_rev.py` | four networks, 8 x 128 |
| `single` single network | `_single_rev.py --width 256` | one network, 8 x 256, collocation matched (4 x 2,500) |
| `single128` single network, half width | `_single_rev.py --width 128` | one network, 8 x 128 |

| experiment | measurements and settings |
|---|---|
| `base`, `single`, `single128`, `offq`, `offqov`, `nnstrict` | u, v and p; interface penalty 10 |
| `uv`, `uvstrict` | u and v only |
| `uvnoise2` | u and v only, 2% Gaussian noise |
| `nonut` | Re = 10,000 without the reference eddy viscosity |
| `lam1`, `lam100` | Re = 1,000, interface penalty 1 and 100 |

The complete run lists are `revision/tier1.txt` to `tier4.txt` (cylinder and
Re = 1,000) and `revision/re10k_v2/re10k_v2.txt` (all Re = 10,000 runs), one
line per run: name | case directory | script | wall time (h) | arguments.
The revision case scripts and the scripts and run lists in `revision/` are
byte-identical to the copies that ran on SQUID, apart from the exceptions
listed in `revision/README.md`, which also describes how the runs were
launched and post-processed.

## Data

- `all_results.csv`: earlier study, one row per run. Columns: `path`,
  `case_tag`, `interface_frac`, `seed`, `n_points`, `u`, `v`, `p` (errors in %).
  The configuration is identified from the path: `sensitivity_sweep`
  overlapping near-body, `A_quadov` overlapping quadrant, `D_partition`
  non-overlapping near-body, `nonoverlap` non-overlapping quadrant,
  `width_sweep/<zoning>/w0XXX` the matched-width study, `n_scaling_f01` the
  budget sweep, `rbf_baseline` the interpolation baseline. Not used in the
  paper: the 12 `width_sweep` rows without a `nearbody` or `quadrant` folder (a
  superseded first sweep) and the 15 `n_scaling_f03_legacy` rows (an earlier
  sweep at f = 0.3). Generated from the per-run outputs by
  `analysis/dump_results.py`.
- `data/xpinn_nonoverlap_cylinder_random_results.npz`: the cylinder
  non-overlapping quadrant configuration of the earlier study, run by
  `cases/cylinder_re40/xpinn_nonoverlap_cylinder.py` in an earlier campaign
  with the same architecture, epoch count, seeds and measurement budget, under
  the `SPHINX_X_N200` keys (a legacy name); the stored fields are those of its
  lowest-error seed (456).
- `data/regional_errors.txt` and `data/surface_cp.npz`: region-resolved errors
  and surface pressures of the earlier study (first submission), produced by
  `analysis/regional_analysis.py` and `analysis/compute_forces.py`. The revised
  manuscript reports these quantities from the revision runs instead
  (`data/revision`).
- `data/revision/`: every result of the revision runs, described in
  `data/revision/README.md`, with `results_revision.xlsx`, a workbook that
  rebuilds every table of the revised manuscript and Supplementary
  Information with formulas from the per-run rows.

## Where the values of the revised manuscript come from

| item | data | produced by |
|---|---|---|
| Tables 2 and 3, Fig. 2, Supplementary Table S9 | `data/revision/runs.csv` | case scripts; `revision/collect.py`; `analysis/revision/fig2.py` |
| Table 4 | `data/revision/rbf_baseline.txt` and `runs.csv` | `revision/offline/rbf_draws_mask005.py`, `revision/re10k_v2/rbf_re10k.py` |
| Fig. 1 | geometry of the case scripts | `analysis/revision/fig1_geometry.py` |
| Fig. 3, Supplementary Figs. S4 to S10 | predicted fields of the runs (not included) | `analysis/revision/fig3_fields.py` |
| Fig. 4, Supplementary Table S5 | `data/revision/surfaces/`, `surface_metrics.csv` | `revision/offline/evaluate_saved.py`; `analysis/revision/surface.py`, `fig4.py` |
| Fig. 5, Supplementary Table S10 | `runs.csv` (`lam1`, `base`, `lam100`), `surfaces/` | `analysis/revision/fig5.py` |
| Supplementary Table S4 | `data/revision/near_body.csv` | `revision/offline/post4.py` |
| Supplementary Tables S1 to S3 and S6 to S8, Fig. S2 | `all_results.csv`, `data/xpinn_nonoverlap_cylinder_random_results.npz`; Re = 10,000: `data/revision/earlier_sweeps_re10k.csv` | earlier-study scripts; `revision/earlier_v2/earlier_v2.py` |
| Supplementary Table S11 | `data/revision/weighting.json` | `revision/offline/weighting.py` |
| Supplementary Table S12 | Re = 10,000: `data/revision/reference_check/refcheck2_values.json` | `revision/offline/residual_check.py` (run from `cases/`), `analysis/revision/refcheck2_analysis.py` |
| Supplementary Table S13 | `data/revision/reference_check/` | `revision/refcheck`, `revision/refcheck2`; `analysis/revision/refcheck_analysis.py`, `refcheck2_analysis.py` |
| Supplementary Table S14 | `data/revision/loss_components.csv` | `revision/offline/loss_components.py` |
| Supplementary Figs. S11 and S13 | geometry | `analysis/revision/figS11_junction.py`, `figS13.py` |

The scripts in `analysis/revision` run from that directory and write to
`figures/` (or to `FIG_OUT`). From the files in this repository they redraw
Figs. 1, 2, 4 and 5 and Supplementary Figs. S11 and S13, and regenerate
`data/revision/surface_metrics.csv` exactly.

## Scope

Together with `data/` and `data/revision/`, these files contain every value
reported in the paper, or the input from which an included script computes it
(the equation residuals of Supplementary Table S12 and the anchored FSI1
measurements, `revision/offline/fsi_anchor.py`, are computed from the reference
files). Not included because of their size: the per-run output
directories (predicted fields, saved networks and logs), which the case
scripts regenerate and from which the scripts in `revision/offline` recompute
the files in `data/revision`; and the meshes and flow fields of the reference
check, which `revision/refcheck` and `revision/refcheck2` regenerate (gmsh
4.15, FEniCS, SU2 8.3).

Requires PyTorch, NumPy, SciPy and Matplotlib. The production runs used single
NVIDIA A100 (40 GB) GPUs on the SQUID supercomputer (revision runs: Python
3.10.19, PyTorch 2.5.1, CUDA 12.1). The velocity-only, half-width and
strict-partition runs for the cylinder and Re = 1,000 ran on a workstation
with an NVIDIA GeForce RTX 4060 (Python 3.12.16, PyTorch 2.14.1, CUDA 13.0);
the machine of every run is recorded in `data/revision/runs.csv`.

## Citation and license

If you use this code or the reference solutions, please cite the archived
software (`CITATION.cff`) and the accompanying paper. Released under the MIT
license (`LICENSE`).
