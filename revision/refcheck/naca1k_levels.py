#!/usr/bin/env python3
"""Mesh-refinement check of the NACA 0012 Re = 1,000, alpha = 5 deg reference (Reviewer 2, point 3).

Identical to New_Files/naca0012/naca0012_cfd_fenics_aoa5.py (geometry, far-field circle, mshr base mesh at
resolution 80, Taylor-Hood P2/P1 elements, Reynolds-number continuation, force integration, evaluation grid and
surface points), except for the number of local refinement passes near the airfoil and in the wake:
level 0 (coarse) 1 pass, level 1 (the original mesh) 2 passes, level 2 (fine) 3 passes. Each pass halves the cell
size in the refined region. Adds: the Newton log, the Reynolds number actually reached, the final residual norm of the
discrete equations and the mesh statistics.

usage: python naca1k_levels.py LEVEL OUT_DIR     solve one level, write OUT_DIR/naca1k_L{LEVEL}.npz
       python naca1k_levels.py --mesh-only       mesh sizes of the three levels, no solve
"""
from dolfin import *
import mshr
import os, sys, time
import numpy as np

PASSES = {0: 1, 1: 2, 2: 3}
chord = 1.0
Re = 1000.0
AoA_deg = 5.0
AoA_rad = np.radians(AoA_deg)
U_inf = 1.0
nu = U_inf * chord / Re
U_x = U_inf * np.cos(AoA_rad)
U_y = U_inf * np.sin(AoA_rad)
R_far = 20.0 * chord
cx_domain = 0.5 * chord
cy_domain = 0.0


def naca0012_coords(n_pts=200, chord=1.0):
    t = 0.12
    beta = np.linspace(0, np.pi, n_pts)
    xc = 0.5 * (1 - np.cos(beta))
    yt = 5.0 * t * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc**2 + 0.2843 * xc**3 - 0.1015 * xc**4) * chord
    x = xc * chord
    x_all = np.concatenate([x[::-1], x[1:]])
    y_all = np.concatenate([yt[::-1], -yt[1:]])
    return x_all, y_all


def make_meshes(max_passes):
    """Base mshr mesh and the meshes after 1..max_passes refinement passes (pass k is level k-1)."""
    x_af, y_af = naca0012_coords(n_pts=150, chord=chord)
    outer_circle = mshr.Circle(Point(cx_domain, cy_domain), R_far, 128)
    airfoil_poly = mshr.Polygon([Point(x_af[i], y_af[i]) for i in range(len(x_af))])
    mesh = mshr.generate_mesh(outer_circle - airfoil_poly, 80)
    out = [mesh]
    for pass_num in range(max_passes):
        cell_markers = MeshFunction("bool", mesh, mesh.topology().dim(), False)
        for cell in cells(mesh):
            mp = cell.midpoint()
            x, y = mp.x(), mp.y()
            dist = np.sqrt((x - 0.5 * chord)**2 + y**2)
            if dist < 2.0 * chord:
                cell_markers[cell] = True
            if chord < x < 6.0 * chord and abs(y) < 1.0 * chord:
                cell_markers[cell] = True
        mesh = refine(mesh, cell_markers)
        out.append(mesh)
    return out, x_af, y_af


class FarField(SubDomain):
    def inside(self, x, on_boundary):
        r = np.sqrt((x[0] - cx_domain)**2 + (x[1] - cy_domain)**2)
        return on_boundary and r > R_far * 0.9

class Airfoil(SubDomain):
    def inside(self, x, on_boundary):
        r = np.sqrt((x[0] - cx_domain)**2 + (x[1] - cy_domain)**2)
        return on_boundary and r < R_far * 0.9


def inside_airfoil(x, y):
    if x < 0 or x > chord:
        return False
    xc = x / chord
    yt = 5.0 * 0.12 * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc**2 + 0.2843 * xc**3 - 0.1015 * xc**4) * chord
    return abs(y) < yt


def solve_level(level, out_dir):
    set_log_level(20)
    t0 = time.time()
    meshes, x_af, y_af = make_meshes(PASSES[level])
    mesh = meshes[-1]
    stats = dict(cells=mesh.num_cells(), vertices=mesh.num_vertices(), hmin=mesh.hmin(), hmax=mesh.hmax(),
                 base_cells=meshes[0].num_cells())
    print('level', level, 'passes', PASSES[level], stats, flush=True)

    P2 = VectorElement('P', mesh.ufl_cell(), 2)
    P1 = FiniteElement('P', mesh.ufl_cell(), 1)
    W = FunctionSpace(mesh, MixedElement([P2, P1]))
    stats['dofs'] = W.dim()
    print('dofs', W.dim(), flush=True)

    farfield_bc = DirichletBC(W.sub(0), Expression(('Ux', 'Uy'), Ux=U_x, Uy=U_y, degree=2), FarField())
    airfoil_bc = DirichletBC(W.sub(0), Constant((0.0, 0.0)), Airfoil())
    bcs = [farfield_bc, airfoil_bc]

    w = Function(W)
    (u, p) = split(w)
    (v_test, q_test) = TestFunctions(W)
    nu_c = Constant(nu)
    F = (nu_c * inner(grad(u), grad(v_test)) * dx + inner(dot(grad(u), u), v_test) * dx
         - p * div(v_test) * dx + q_test * div(u) * dx)

    w_stokes = Function(W)
    (u_s, p_s) = split(w_stokes)
    (v_s, q_s) = TestFunctions(W)
    F_stokes = nu_c * inner(grad(u_s), grad(v_s)) * dx - p_s * div(v_s) * dx + q_s * div(u_s) * dx
    print('Stokes initial guess', flush=True)
    solve(F_stokes == 0, w_stokes, bcs, solver_parameters={"newton_solver": {"maximum_iterations": 20,
                                                                               "relative_tolerance": 1e-6}})
    w.assign(w_stokes)

    Re_reached, relaxed = 0, []
    for Re_step in [100, 300, 600, 1000]:
        nu_c.assign(U_inf * chord / Re_step)
        print('continuation Re = %d' % Re_step, flush=True)
        try:
            solve(F == 0, w, bcs, solver_parameters={"newton_solver": {
                "maximum_iterations": 50, "relative_tolerance": 1e-6, "absolute_tolerance": 1e-8,
                "relaxation_parameter": 1.0}})
            Re_reached = Re_step
        except RuntimeError:
            print('  retrying with relaxation', flush=True)
            try:
                solve(F == 0, w, bcs, solver_parameters={"newton_solver": {
                    "maximum_iterations": 100, "relative_tolerance": 1e-5, "absolute_tolerance": 1e-7,
                    "relaxation_parameter": 0.7}})
                Re_reached = Re_step
                relaxed.append(Re_step)
            except RuntimeError:
                print('  FAILED at Re = %d' % Re_step, flush=True)
                break
    print('Re reached', Re_reached, 'relaxed steps', relaxed, flush=True)

    bcs_h = [DirichletBC(bc) for bc in bcs]
    for bc in bcs_h:
        bc.homogenize()
    b = assemble(F)
    for bc in bcs_h:
        bc.apply(b)
    r_final = b.norm('l2')
    print('final residual norm %.3e' % r_final, flush=True)

    (u_sol, p_sol) = w.split(deepcopy=True)
    boundary_markers = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
    boundary_markers.set_all(0)
    Airfoil().mark(boundary_markers, 2)
    ds_airfoil = Measure("ds", domain=mesh, subdomain_data=boundary_markers)(2)
    n = FacetNormal(mesh)
    sigma = -p_sol * Identity(2) + 2.0 * nu * sym(grad(u_sol))
    drag_dir = Constant((np.cos(AoA_rad), np.sin(AoA_rad)))
    lift_dir = Constant((-np.sin(AoA_rad), np.cos(AoA_rad)))
    Cd = 2.0 * (-assemble(dot(dot(sigma, n), drag_dir) * ds_airfoil))
    Cl = 2.0 * (-assemble(dot(dot(sigma, n), lift_dir) * ds_airfoil))
    print('Cd %.6f Cl %.6f' % (Cd, Cl), flush=True)

    nx, ny = 350, 300
    x_grid = np.linspace(-0.5, 3.0, nx)
    y_grid = np.linspace(-1.5, 1.5, ny)
    X, Y = np.meshgrid(x_grid, y_grid)
    U_field = np.full(X.shape, np.nan); V_field = np.full(X.shape, np.nan); P_field = np.full(X.shape, np.nan)
    for j in range(ny):
        for i in range(nx):
            x, y = X[j, i], Y[j, i]
            if inside_airfoil(x, y):
                continue
            pt = Point(x, y)
            try:
                uv = u_sol(pt); pp = p_sol(pt)
                U_field[j, i], V_field[j, i], P_field[j, i] = uv[0], uv[1], pp
            except RuntimeError:
                pass

    n_surf = 300
    beta_surf = np.linspace(0, np.pi, n_surf)
    xc_surf = 0.5 * (1 - np.cos(beta_surf))
    yt_surf = 5.0 * 0.12 * (0.2969 * np.sqrt(xc_surf) - 0.1260 * xc_surf - 0.3516 * xc_surf**2
                            + 0.2843 * xc_surf**3 - 0.1015 * xc_surf**4) * chord
    Cp_upper = np.full(n_surf, np.nan); Cp_lower = np.full(n_surf, np.nan)
    offset = 0.005
    for k in range(n_surf):
        try:
            Cp_upper[k] = p_sol(Point(xc_surf[k] * chord, yt_surf[k] + offset)) / (0.5 * U_inf**2)
        except Exception:
            pass
        try:
            Cp_lower[k] = p_sol(Point(xc_surf[k] * chord, -yt_surf[k] - offset)) / (0.5 * U_inf**2)
        except Exception:
            pass

    out = os.path.join(out_dir, 'naca1k_L%d.npz' % level)
    np.savez(out, U=U_field, V=V_field, P=P_field, x_grid=x_grid, y_grid=y_grid, x_surf=xc_surf * chord,
             Cp_upper=Cp_upper, Cp_lower=Cp_lower, Cd=Cd, Cl=Cl, passes=PASSES[level], Re_reached=Re_reached,
             relaxed_steps=np.array(relaxed), residual_final=r_final, seconds=time.time() - t0, **stats)
    print('saved', out, '%.0f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--mesh-only':
        set_log_level(30)
        meshes, _, _ = make_meshes(3)
        print('airfoil base mesh: cells', meshes[0].num_cells(), flush=True)
        for level in (0, 1, 2):
            m = meshes[PASSES[level]]
            print('airfoil level', level, 'passes', PASSES[level], 'cells', m.num_cells(), 'vertices',
                  m.num_vertices(), 'hmin %.5f' % m.hmin(), flush=True)
    else:
        solve_level(int(sys.argv[1]), sys.argv[2])
