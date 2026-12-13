# Revision runs: generation, launch and post-processing

These are the files that generated, launched and post-processed the runs of
the revision on the SQUID supercomputer (Osaka University). There they sat in
one working folder next to `cases/`, and the scripts find the case scripts as
`cases/<case>/` and their helpers as `offline/`, relative to that folder. To
run them, copy the contents of this folder to the repository root
(`cp -r revision/* .`) and run them from there. The PBS headers and the conda
paths in the `.sh` files are those of SQUID.

The scripts and run lists in this folder and the 21 revision case scripts
(`cases/*/*_rev.py`) are byte-identical to their copies on SQUID (MD5
checksums), with these exceptions: `offline/fsi_anchor.py`, the `__main__` part of
`offline/weighting.py` and `offline/rbf_draws_mask005.py` were run on another
machine, and the absolute paths of the first two are now relative to the
working folder; `run_local.py` ran on the workstation (SQUID holds an earlier
version of it).

The start-up message of the revision case scripts reports the network size as
8 x 128 whatever `--width` is; the networks are built with `--width`.

## Case scripts

| file | purpose |
|---|---|
| `make_revision_variant.py` | derives `cases/<case>/*_rev.py` from the earlier scripts (`--decomp keep`, `single`, or `offset` with the split position); every edit aborts if its target is not found, and the defaults reproduce the earlier scripts exactly |
| `add_strict_partition.py` | adds `--strict-partition` to the `_D_rev.py` scripts |
| `speedup_D_interface.py` | replaces the interface sampler of the `_D_rev.py` scripts by a vectorized version that draws the same random numbers in the same order and returns identical points; the loop version it replaced is the `sample_interface()` of the earlier `_D.py` scripts |
| `test_speedup_D.py` | bit-for-bit check of the vectorized sampler against the loop version (kept by `speedup_D_interface.py` as `<script>.bak_slowsampler`) |

## Run lists and launch

| file | purpose |
|---|---|
| `make_runlists.py` | writes `tier1.txt` to `tier4.txt`, one run per line: name, case directory, script, wall time (h), arguments |
| `tier1.txt` | main comparison (`base`), single network, offset quadrant, velocity only (`uv`), no eddy viscosity (`nonut`) |
| `tier2.txt` | velocity only with 2% noise (`uvnoise2`), offset quadrant with overlap, penalty 1 and 100 for the overlapping configurations, half-width single network |
| `tier3.txt` | strict near-body partition, with u, v, p and with u, v only |
| `tier4.txt` | penalty 1 and 100 for the non-overlapping configurations |
| `re10k_v2/re10k_v2.txt` | every Re = 10,000 run of the lists above, rerun on the mesh-converged reference |
| `sanity.sh` | two-epoch CPU check of every script and option combination in a list |
| `submit.sh` | one PBS job per run (results in `results_rev/<name>`); skips finished runs |
| `submit2.sh`, `pack_submit.py` | the same with a choice of results folder, and up to eight runs per GPU node |
| `run_local.py` | runs a list on a local GPU (used for the velocity-only, half-width and strict-partition runs of the cylinder and Re = 1,000; results in `results_local/<name>`) |
| `collect.py` | summary of finished runs, and the per-run table (`--csv`) behind `data/revision/runs.csv` (which adds the machine of each run) |

The Re = 10,000 runs in `tier1.txt` to `tier4.txt` were first run on the
original-mesh reference (their results are in
`data/revision/runs_re10k_original_reference.csv`). After the mesh study they
were all rerun from `re10k_v2/re10k_v2.txt` on the converged reference; the
revised manuscript reports only the reruns.

## Reference solutions

| file | purpose |
|---|---|
| `refcheck/make_meshes.py`, `cyl_levels.py`, `naca1k_levels.py`, `su2_levels.py`, `run_refcheck.sh` | mesh study of the three references: cylinder with the original gmsh recipe at four sizes, NACA 0012 at Re = 1,000 with one to three refinement passes, NACA 0012 at Re = 10,000 with SU2 on the original mesh, the regenerated original recipe, a coarser and a finer mesh, plus continued iterations of the original run |
| `refcheck2/make_meshes2.py`, `su2_levels2.py`, `su2tools.py`, `run_refcheck2.sh`, `original_naca0012_re10k.cfg`, `evalgrid.npz`, `meshes/sizes.json` | two further SU2 levels at Re = 10,000 (sizes 1/4 and 1/8 of the original), each sampled onto the evaluation grid |
| `re10k_v2/make_ref_v2.py` | installs the finest level as `cases/naca0012_re10k/naca0012_re10k_aoa5_reference.npz`, keeping the original as `naca0012_re10k_aoa5_reference_original.npz` |
| `earlier_v2/earlier_v2.py` | reruns the 69 runs of the earlier sweeps at Re = 10,000 (placement fraction, overlap width, budget, physics only) with the earlier scripts on the converged reference; with `--src cases/naca0012_re10k` it regenerates the eight scripts of those reruns byte for byte (`--dry` prepares them without submitting) |

The meshes are not included; the `make_meshes*.py` scripts regenerate them
(gmsh 4.15).

## Post-processing

These scripts read the per-run output folders (`metrics*.npz`, the saved
networks `models.pt` and the logs `job.o`), which are not included.

| file | output in `data/revision` |
|---|---|
| `offline/evaluate_saved.py` | `surfaces/<name>.csv`: surface pressure by direct evaluation of the saved networks |
| `offline/post4.py` | `near_body.csv` |
| `offline/loss_components.py` | `loss_components.csv` |
| `offline/loss_history.py` | `loss_history.csv` |
| `offline/rbf_draws_mask005.py` (cylinder, Re = 1,000), `re10k_v2/rbf_re10k.py` (Re = 10,000) | `rbf_baseline.txt` |
| `offline/weighting.py` | `weighting.json` |
| `offline/residual_check.py` | equation residuals of the references (printed when run from `cases/`) |
| `offline/fsi_anchor.py` | measurements actually drawn by the anchored FSI1 placement (printed) |
| `re10k_v2/su2_offset_check.py` | `su2_surface_offset.csv` and `.txt` |
| `post4_job.sh`, `post_v2.sh` | the PBS jobs that ran the scripts above |

`offline/runtools.py` holds the helpers these scripts share. `offline/rbf_draws.py`
is a first version of the RBF baseline with wider body masks (0.1 for the
cylinder, 0.02 for the airfoils); `rbf_draws_mask005.py` uses the 0.005 mask
of the earlier study (`analysis/sphinx_rbf_baseline.py`) and gives the values
reported. `rbf_baseline.txt` was regenerated from the files in
this repository with `python3 offline/rbf_draws_mask005.py 3` and matches the
values computed on SQUID.
