#!/usr/bin/env python3
"""Mesh-refinement check of the cylinder Re = 40 reference (Reviewer 2, point 3).

Identical to New_Files/step1_cfd/cylinder_cfd_fenics.py (domain, boundary conditions, Taylor-Hood P2/P1 elements,
Newton settings, evaluation grid and wall points), except that the gmsh sizes lc_near and lc_far are multiplied by s
(meshes made with the original gmsh recipe by make_meshes.py, gmsh 4.15, shipped in refcheck/meshes):
level 0 (coarse) s = 2, level 1 (the original mesh) s = 1, level 2 (fine) s = 0.5, level 3 (finest) s = 0.25.
Adds: the final residual norm of the discrete equations, the recirculation length and the mesh statistics.

usage: python cyl_levels.py LEVEL OUT_DIR     solve one level, write OUT_DIR/cyl_L{LEVEL}.npz
       python cyl_levels.py --mesh-only       mesh sizes of the four levels, no solve
"""
from dolfin import *
import os, sys, time, tempfile
import numpy as np

SCALE = {0: 2.0, 1: 1.0, 2: 0.5, 3: 0.25}
MESHDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'meshes')
Re = 40.0
U_inf = 1.0
D = 1.0
R = D / 2.0
nu = U_inf * D / Re
x_min, x_max = -15.0, 25.0
y_min, y_max = -15.0, 15.0
cx, cy = 0.0, 0.0


def make_mesh(level):
    """The gmsh mesh of this level (made by make_meshes.py with the original recipe), as legacy-DOLFIN XML."""
    return Mesh(os.path.join(MESHDIR, 'cyl_L%d.xml.gz' % level))


class Inlet(SubDomain):
    def inside(self, x, on_boundary):
        return on_boundary and near(x[0], x_min, 1e-10)

class TopWall(SubDomain):
    def inside(self, x, on_boundary):
        return on_boundary and near(x[1], y_max, 1e-10)

class BottomWall(SubDomain):
    def inside(self, x, on_boundary):
        return on_boundary and near(x[1], y_min, 1e-10)

class CylinderSurface(SubDomain):
    def inside(self, x, on_boundary):
        r = np.sqrt((x[0] - cx)**2 + (x[1] - cy)**2)
        return on_boundary and r < R + 0.1


def solve_level(level, out_dir):
    set_log_level(20)
    t0 = time.time()
    mesh = make_mesh(level)
    stats = dict(cells=mesh.num_cells(), vertices=mesh.num_vertices(), hmin=mesh.hmin(), hmax=mesh.hmax())
    print('level', level, 'scale', SCALE[level], stats, flush=True)

    V_elem = VectorElement("CG", mesh.ufl_cell(), 2)
    Q_elem = FiniteElement("CG", mesh.ufl_cell(), 1)
    W = FunctionSpace(mesh, MixedElement([V_elem, Q_elem]))
    stats['dofs'] = W.dim()
    print('dofs', W.dim(), flush=True)

    u_inlet = Constant((U_inf, 0.0))
    u_noslip = Constant((0.0, 0.0))
    bcs = [DirichletBC(W.sub(0), u_inlet, Inlet()),
           DirichletBC(W.sub(0), u_inlet, TopWall()),
           DirichletBC(W.sub(0), u_inlet, BottomWall()),
           DirichletBC(W.sub(0), u_noslip, CylinderSurface())]

    w = Function(W)
    (u, p) = split(w)
    (v, q) = TestFunctions(W)
    nu_const = Constant(nu)
    F = (inner(grad(u) * u, v) * dx + nu_const * inner(grad(u), grad(v)) * dx - p * div(v) * dx + q * div(u) * dx)
    J = derivative(F, w)

    bcs_h = [DirichletBC(bc) for bc in bcs]
    for bc in bcs_h:
        bc.homogenize()
    def residual_norm():
        b = assemble(F)
        for bc in bcs_h:
            bc.apply(b)
        return b.norm('l2')
    for bc in bcs:                      # the solver applies these to the initial guess as well
        bc.apply(w.vector())
    r0 = residual_norm()

    problem = NonlinearVariationalProblem(F, w, bcs, J)
    solver = NonlinearVariationalSolver(problem)
    prm = solver.parameters
    prm['newton_solver']['maximum_iterations'] = 50
    prm['newton_solver']['relative_tolerance'] = 1e-8
    prm['newton_solver']['absolute_tolerance'] = 1e-10
    prm['newton_solver']['linear_solver'] = 'mumps'
    n_it, converged = solver.solve()
    r_final = residual_norm()
    print('newton iterations', n_it, 'converged', converged, 'residual initial %.3e final %.3e' % (r0, r_final), flush=True)

    (u_sol, p_sol) = w.split(deepcopy=True)

    boundary_markers = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
    boundary_markers.set_all(0)
    CylinderSurface().mark(boundary_markers, 1)
    ds_cyl = Measure("ds", domain=mesh, subdomain_data=boundary_markers, subdomain_id=1)
    n = FacetNormal(mesh)
    sigma = -p_sol * Identity(2) + nu * (grad(u_sol) + grad(u_sol).T)
    traction = dot(sigma, n)
    Cd = 2.0 * (-assemble(traction[0] * ds_cyl)) / (U_inf**2 * D)
    Cl = 2.0 * (-assemble(traction[1] * ds_cyl)) / (U_inf**2 * D)
    print('Cd %.6f Cl %.6f' % (Cd, Cl), flush=True)

    # recirculation length: last point of u < 0 on the wake centerline, measured from the rear of the cylinder
    xs = np.arange(R + 0.02, 8.0, 0.0005)
    ux = np.array([u_sol(Point(x, 0.0))[0] for x in xs])
    k = np.argmax(ux >= 0.0) if ux[0] < 0 else 0
    Lr = float(np.interp(0.0, [ux[k - 1], ux[k]], [xs[k - 1], xs[k]]) - R) if k > 0 else 0.0
    print('recirculation length L/D %.4f' % Lr, flush=True)

    nx_grid, ny_grid = 300, 200
    x_grid = np.linspace(-3.0, 10.0, nx_grid)
    y_grid = np.linspace(-4.0, 4.0, ny_grid)
    X, Y = np.meshgrid(x_grid, y_grid)
    xf, yf = X.flatten(), Y.flatten()
    u_d = np.full_like(xf, np.nan); v_d = np.full_like(xf, np.nan); p_d = np.full_like(xf, np.nan)
    for i in range(len(xf)):
        xi, yi = xf[i], yf[i]
        if np.sqrt((xi - cx)**2 + (yi - cy)**2) < R + 0.01:
            continue
        try:
            uv = u_sol(Point(xi, yi)); pv = p_sol(Point(xi, yi))
            u_d[i], v_d[i], p_d[i] = uv[0], uv[1], pv
        except RuntimeError:
            continue

    n_cyl_pts = 200
    theta = np.linspace(0, 2 * np.pi, n_cyl_pts, endpoint=False)
    x_cyl = cx + R * np.cos(theta)
    y_cyl = cy + R * np.sin(theta)
    p_cyl = np.zeros(n_cyl_pts)
    for i in range(n_cyl_pts):
        try:
            p_cyl[i] = p_sol(Point(x_cyl[i], y_cyl[i]))
        except RuntimeError:
            p_cyl[i] = p_sol(Point(cx + R * 1.01 * np.cos(theta[i]), cy + R * 1.01 * np.sin(theta[i])))

    out = os.path.join(out_dir, 'cyl_L%d.npz' % level)
    np.savez(out, U=u_d.reshape(ny_grid, nx_grid), V=v_d.reshape(ny_grid, nx_grid), P=p_d.reshape(ny_grid, nx_grid),
             x_grid=x_grid, y_grid=y_grid, theta_cyl=theta, p_cyl=p_cyl, Cd=Cd, Cl=Cl, Lr=Lr,
             scale=SCALE[level], lc_near=0.05 * SCALE[level], lc_far=1.0 * SCALE[level],
             newton_iterations=n_it, residual_initial=r0, residual_final=r_final, seconds=time.time() - t0, **stats)
    print('saved', out, '%.0f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--mesh-only':
        set_log_level(30)
        for level in (0, 1, 2, 3):
            m = make_mesh(level)
            print('cylinder level', level, 'scale', SCALE[level], 'cells', m.num_cells(), 'vertices', m.num_vertices(),
                  'hmin %.4f' % m.hmin(), flush=True)
    else:
        solve_level(int(sys.argv[1]), sys.argv[2])
