# Results of the revision runs

Errors are relative L2 errors in % over the fluid points of the evaluation
grid. `p` normalizes the pressure error by the raw reference pressure;
`p_gauge` removes each field's domain mean first, as in the tables of the
revised manuscript. For velocity-only runs only `p_gauge` is meaningful (the
pressure is then fixed only up to a constant). Run names are
`experiment__case__configuration__s<seed>` (see the main README); seeds 42,
123 and 456 use measurement draws 0, 1 and 2. All Re = 10,000 values are on
the mesh-converged reference unless the file name says otherwise.

| file | content |
|---|---|
| `runs.csv` | every run of the revision (219): `tag`, `exp`, `case`, `conf`, `seed`, `draw`, `u`, `v`, `p`, `p_gauge`, `hours` (training time), `machine` (`SQUID`: NVIDIA A100; `PC`: NVIDIA GeForce RTX 4060) |
| `runs_re10k_original_reference.csv` | the 75 Re = 10,000 runs of `runs.csv` as first run, on the original-mesh reference (same scripts, draws and seeds); superseded, kept for comparison |
| `earlier_sweeps_re10k.csv` | the 69 runs of the earlier sweeps at Re = 10,000 rerun on the converged reference with the earlier scripts: `conf` is the configuration with the allocation fraction (`on_f0.1`), the overlap half-width (`on_w050`) or the budget (`on_N100`; `on_N0` is physics only); `draw` -1 is the fixed measurement set of the earlier scripts, shared by the three seeds; `p_gauge` is not recorded by those scripts |
| `near_body.csv` | per run of the main comparison and its controls (at Re = 10,000 also the velocity-only, noisy and closure-free runs): `u`, `v`, `p_gauge` recomputed from the stored grids (a check of `runs.csv`); `nb_u`, `nb_v`, `nb_p` near-body region errors (RMS error in the region over the RMS reference value of the whole domain; region: disk r < 1.5D about the cylinder centre, box -0.3 < x/c < 1.8, abs(y/c) < 0.35 for the airfoil); `peak_direct` suction peak by direct network evaluation (airfoil upper side, whole cylinder surface); `peak_grid` the same extracted from the stored grid; `rms_dg`, `max_dg` RMS and largest difference between the two; `peak_ref_grid` reference peak extracted from the grid |
| `surfaces/<tag>.csv` | surface pressure of every run by direct evaluation of the saved networks, 0.005 (chord or diameter) outside the wall along the outward normal: `side`, `s` (x/c for the airfoil, angle in degrees from the rear stagnation point for the cylinder), `x`, `y`, `u`, `v`, `p`, `p_aligned` (p shifted by the domain-mean difference to the reference field) |
| `surface_metrics.csv` | per run, from `surfaces/` against the reference (`analysis/revision/surface.py`): `rms`, `maxabs` deviation; `peak`, `peak_ref`, `peak_dev` suction peak and its error; `peak_s`, `peak_s_ref` its position; airfoils also `rms_le` (x/c < 0.1) and `rms_aft` |
| `loss_components.csv` | cylinder and Re = 1,000 runs (Supplementary Table S14 uses Re = 1,000): final loss terms recomputed from the saved networks on fresh samples: `pde`, `bc`, `data`, interface `val` and `grad`, `total` = pde + lambda_bc bc + lambda_data data + lambda_intf (val + grad), the weighted terms `w_bc`, `w_data`, `w_intf`, the RMS misfit at the measurements `rms_u`, `rms_v`, `rms_p`, and `final_loss_logged` from the run itself |
| `loss_history.csv` | total training loss logged every 20,000 epochs: `tag`, `epoch`, `loss` |
| `rbf_baseline.txt` | thin-plate-spline RBF interpolation of the same measurements, per draw and mean [range] over draws 0 to 2, for f = 0 (the measurement set of the non-overlapping configurations) and f = 0.1 (that of the overlapping near-body configuration) |
| `weighting.json` | effective weighting of the measurements and collocation density implied by each decomposition (Supplementary Table S11), per case, configuration and draw (-1: earlier fixed draw, 0: draw 0) |
| `su2_surface_offset.csv`, `.txt` | Re = 10,000: SU2 solution on the finest mesh interpolated directly at the surface evaluation points (`p_su2`), against the evaluation grid interpolated there (`p_grid`) |
| `reference_check/refcheck_summary.txt`, `refcheck_metrics.csv` | mesh study of the three references (cylinder, NACA 0012 at Re = 1,000, first SU2 levels at Re = 10,000): forces, wall pressure, and the differences between levels in the error metric of the paper (`case`, `a`, `b`, `u`, `v`, `p` in %, `n` points, `note`) |
| `reference_check/refcheck2_summary.json` | the six SU2 levels at Re = 10,000 (`levels`: size factor `s`, points, iterations, residuals, lift and drag, separation, wall pressure, eddy viscosity) and the differences between them (`pairs`, in %) |
| `reference_check/refcheck2_report.txt`, `refcheck2_values.json` | Re = 10,000 converged reference: equation residuals (Supplementary Table S12), eddy viscosity on the grid, and stationarity of lift and drag on the two finest levels |
| `reference_check/su2_history_<level>.csv.gz` | SU2 convergence histories of the levels: `coarse` (sizes x2), `original` (x1), `original_regenerated` (x1, recipe regenerated), `half`, `quarter`, `eighth` (finest, the reference) |
| `results_revision.xlsx` | workbook with the per-run rows of the files above and every table of the revised manuscript and Supplementary Information rebuilt from them with formulas (sheet `Paper_tables`); its README sheet lists the sheets |
