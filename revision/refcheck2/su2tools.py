"""Readers and diagnostics for SU2 outputs (no SU2 needed): binary VTU reader, upper-surface reversed-flow onset,
wall pressure, and linear sampling onto the paper's evaluation grid."""
import re
import numpy as np


def read_su2_vtu(path):
    """SU2 VTU with appended raw data and UInt64 block headers: points and point arrays."""
    raw = open(path, 'rb').read()
    head, _, rest = raw.partition(b'<AppendedData encoding="raw">')
    base = rest.index(b'_') + 1
    dt = {'Float32': '<f4', 'Float64': '<f8', 'Int32': '<i4', 'Int64': '<i8', 'UInt8': 'u1'}
    out = {}
    for m_ in re.finditer(rb'<DataArray type="(\w+)" Name="([^"]*)" NumberOfComponents= "(\d+)" offset="(\d+)"', head):
        typ, name, nc, off = m_.group(1).decode(), m_.group(2).decode(), int(m_.group(3)), int(m_.group(4))
        start = base + off
        nbytes = int(np.frombuffer(rest[start:start + 8], '<u8')[0])
        a = np.frombuffer(rest[start + 8:start + 8 + nbytes], dt[typ])
        out[name or 'Points'] = a.reshape(-1, nc) if nc > 1 else a
    return out


def wall_nodes(V, tol=1e-9):
    """Wall nodes: zero velocity (no-slip) inside the airfoil's bounding box."""
    P = V['Points'][:, :2].astype(float)
    U = V['Velocity'][:, :2].astype(float)
    on = (np.abs(U).sum(1) < tol) & (P[:, 0] > -0.01) & (P[:, 0] < 1.01) & (np.abs(P[:, 1]) < 0.07)
    return np.where(on)[0]


def reversed_onset(V, xmin=0.02):
    """x/c where the upper-surface wall shear first points upstream (Cf . t < 0), from the leading edge."""
    idx = wall_nodes(V)
    P = V['Points'][idx, :2].astype(float)
    cf = V['Skin_Friction_Coefficient'][idx, :2].astype(float)
    up = P[:, 1] > 0
    P, cf = P[up], cf[up]
    o = np.argsort(P[:, 0]); P, cf = P[o], cf[o]
    t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    ct = (cf * t).sum(1)
    k = np.where((ct < 0) & (P[:, 0] > xmin))[0]
    return (float(P[k[0], 0]) if len(k) else float('nan')), P[:, 0], ct


def wall_cp(V, p_far):
    idx = wall_nodes(V)
    P = V['Points'][idx, :2].astype(float)
    cp = 2.0 * (V['Pressure'][idx].astype(float) - p_far)
    up = P[:, 1] > 0
    i = np.argmin(np.where(up, cp, np.inf))
    return float(cp[i]), float(P[i, 0]), float(cp.max())


def p_far(V):
    P = V['Points'][:, :2].astype(float)
    r = np.hypot(P[:, 0] - 0.5, P[:, 1])
    return float(V['Pressure'][r > 25].astype(float).mean())


def sample(V, x_grid, y_grid, mask):
    """Linear interpolation of u, v, p and nu_t onto the evaluation grid (as for the stored reference)."""
    from scipy.interpolate import griddata
    X, Y = np.meshgrid(x_grid, y_grid)
    xi = np.column_stack([X.ravel(), Y.ravel()])
    xy = V['Points'][:, :2].astype(float)
    rho = V['Density'].astype(float) if 'Density' in V else 1.0
    out = {'X': X, 'Y': Y, 'x_grid': x_grid, 'y_grid': y_grid}
    for k, f in (('U', V['Velocity'][:, 0]), ('V', V['Velocity'][:, 1]), ('P', V['Pressure']),
                 ('nu_t', V['Eddy_Viscosity'] / rho)):
        g = griddata(xy, np.asarray(f, float), xi, method='linear').reshape(X.shape)
        g[mask] = np.nan
        out[k] = g
    return out
