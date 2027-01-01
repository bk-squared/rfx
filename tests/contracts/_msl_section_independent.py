"""Independent sparse construction of the transverse discrete Maxwell pencil."""

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu, eigs, LinearOperator, spsolve

from rfx.core.yee import EPS_0, MU_0


def solve(section, frequency, epsilon=None, *, sigma=None, mu=None, ratios=None, centre=None, capture=False):
    """Solve each mode independently, optionally recovering the small finite change.

    For P(k) = (Ch + k Cx) M (Ce + k Cx) - B, subtract the centre
    equation before forming products. Solve P(k) de + D e0 dk = -deltaP e0
    with the exact divided difference D of the perturbed quadratic between
    k0 and k. This retains the finite step, including changes to both curls.
    With centre supplied return changes in Z and q, using divided differences
    for the quotient and trigonometric functions as well.
    """
    eps = np.asarray(section.eps if epsilon is None else epsilon, dtype=float)
    sigma = np.asarray(section.sigma if sigma is None else sigma, dtype=float)
    mu = np.asarray(section.mu if mu is None else mu, dtype=float)
    ratios = section.ratios if ratios is None else ratios
    ny, nz = eps.shape[1:]
    n = ny * nz
    omega = 2 * np.pi * frequency
    temporal = 2 * np.sin(omega * section.dt / 2) / section.dt
    pairs = []
    for forward in (False, True):
        matrices = []
        profiles = section.parameters.magnetic if forward else section.parameters
        ratio = np.asarray(ratios[int(forward)], dtype=float)
        metrics = section.differences[int(forward)] if section.differences else section.widths
        for target, axis in ((0, 0), (0, 1), (1, 1), (2, 0)):
            stretch = np.ones((ny, nz), complex)
            axis_name = (section.span['width_axis'], 'z')[axis]
            for side in ('lo', 'hi'):
                depth = int(getattr(section.grid, f'pad_{axis_name}_{side}'))
                if depth == 0:
                    continue
                profile = getattr(profiles, f'{axis_name}_{side}')
                take = slice(0, depth) if side == 'lo' else slice(-depth, None)
                b, c, kappa = [np.asarray(getattr(profile, key), float)[take] for key in ('b', 'c', 'kappa')]
                factor = 1 / kappa + c / (1 - b * np.exp(-1j * omega * section.dt))
                window = (take, slice(None)) if axis == 0 else (slice(None), take)
                stretch[window] += ratio[target][window] * (factor.reshape((-1, 1) if axis == 0 else (1, -1)) - 1)
            matrix = sp.lil_matrix((n, n), dtype=complex)
            for y in range(ny):
                for z in range(nz):
                    row = y * nz + z
                    step = 1 if forward else -1
                    yy, zz = (y + step, z) if axis == 0 else (y, z + step)
                    sign = 1 if forward else -1
                    coefficient = sign * stretch[y, z] / metrics[axis][(y, z)[axis]]
                    matrix[row, row] = -coefficient
                    if 0 <= yy < ny and 0 <= zz < nz:
                        matrix[row, yy * nz + zz] = coefficient
            matrices.append(matrix.tocsc())
        pairs.append(matrices)
    by, bz, bzy, byz = pairs[0]
    fy, fz, fzy, fyz = pairs[1]
    zero, identity = sp.csc_matrix((n, n)), sp.eye(n, format='csc')
    ce = sp.bmat([[zero, -fz, fy], [fzy, zero, zero], [-fyz, zero, zero]], format='csc')
    ch = sp.bmat([[zero, -bz, by], [bzy, zero, zero], [-byz, zero, zero]], format='csc')
    cx = sp.bmat([[zero, zero, zero], [zero, zero, 1j * identity], [zero, -1j * identity, zero]], format='csc')
    keep = ~np.asarray(section.pec, bool).copy()
    keep[0, (0, -1), :] = keep[0, :, (0, -1)] = False
    keep[1, :, (0, -1)] = keep[2, (0, -1), :] = False
    keep[1, -1, :] = keep[2, :, -1] = False
    hkeep = np.ones_like(keep)
    hkeep[0, -1, :] = hkeep[0, :, -1] = False
    hkeep[1, :, -1] = hkeep[2, -1, :] = False
    inverse = sp.diags((hkeep / (MU_0 * mu)).ravel())
    mass = sp.diags((temporal**2 * EPS_0 * eps - 1j * temporal * np.cos(omega * section.dt / 2) * sigma).ravel())
    ids = np.flatnonzero(keep.ravel())
    p0, p1, p2 = [(a[ids][:, ids]).tocsc() for a in
        (ch @ inverse @ ce - mass, ch @ inverse @ cx + cx @ inverse @ ce, cx @ inverse @ cx)]
    nx = keep[0].sum()
    longitudinal = splu(p0[:nx, :nx])
    xt, tx = p1[:nx, nx:], p1[nx:, :nx]
    left, right = p0[nx:, nx:], p2[nx:, nx:]
    fixed = np.zeros((ny, nz), bool)
    potential = np.zeros((ny, nz), complex)
    for y, z in np.argwhere(section.pec[1]):
        fixed[y:min(y + 2, ny), z], potential[y:min(y + 2, ny), z] = True, 1
    for y, z in np.argwhere(section.pec[2]):
        fixed[y, z:min(z + 2, nz)], potential[y, z:min(z + 2, nz)] = True, 1
    fixed[(0, -1), :] = fixed[:, (0, -1)] = True
    potential[(0, -1), :] = potential[:, (0, -1)] = 0
    laplace = by @ sp.diags(eps[1].ravel()) @ fy + bz @ sp.diags(eps[2].ravel()) @ fz
    free = np.flatnonzero(~fixed.ravel())
    potential = potential.ravel()
    potential[free] = spsolve(laplace[free][:, free], -(laplace @ potential)[free])
    selector = np.r_[-fy @ potential, -fz @ potential][keep[1:].ravel()]
    weight = (eps[1:] * section.widths[0][:, None] * section.widths[1][None, :]).ravel()[keep[1:].ravel()]
    span, trace = section.span, section.trace
    w = np.sum(section.widths[0][np.flatnonzero(section.pec[1, :, trace[0]])])
    h = np.sum(section.widths[1][span['n_lo']:trace[0]])
    u, er = w / h, eps[2, span['w_centre'], trace[0] - 1]
    a = 1 + np.log((u**4 + (u / 52)**2) / (u**4 + .432)) / 49 + np.log(1 + (u / 18.1)**3) / 18.7
    b = .564 * ((er - .9) / (er + 3))**.053
    effective = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u)**(-a * b)
    shift = (2 * np.sin(omega * np.sqrt(effective * EPS_0 * MU_0) * section.ds / 2) / section.ds)**2
    lu = splu(sp.bmat([[left + shift * right, shift * tx], [xt, p0[:nx, :nx]]], format='csc'))
    def apply_mass(v):
        return -right @ v + tx @ longitudinal.solve(xt @ v)
    def inverse_shift(v):
        return lu.solve(np.r_[apply_mass(v), np.zeros(nx)])[:left.shape[0]]
    roots, fields = eigs(LinearOperator(left.shape, matvec=inverse_shift, dtype=complex), k=6,
                        which='LM', tol=1e-13, maxiter=10000,
                        v0=np.linspace(1, 2, left.shape[0]).astype(complex))
    eigenvalues = shift + 1 / roots
    overlaps = abs(fields.conj().T @ (weight * selector)) / np.sqrt(
        np.sum(abs(fields)**2 * weight[:, None], axis=0) * np.sum(abs(selector)**2 * weight))
    selected = int(np.argmax(overlaps))
    k2, et = eigenvalues[selected], fields[:, selected]
    auxiliary = -longitudinal.solve(xt @ et)
    gauge = weight * selector / np.linalg.norm(weight * selector)
    for _ in range(3):
        matrix = sp.bmat([[left + k2 * right, k2 * tx], [xt, p0[:nx, :nx]]], format='csc')
        slope = np.r_[right @ et + tx @ auxiliary, np.zeros(nx)]
        normal = np.r_[gauge.conj(), np.zeros(nx)]
        border = sp.bmat([[matrix, slope[:, None]], [normal[None, :], sp.csc_matrix((1, 1))]], format='csc')
        values = np.r_[et, auxiliary]
        correction = spsolve(border, np.r_[-matrix @ values, 1 - normal @ values])
        et, auxiliary, k2 = et + correction[:len(et)], auxiliary + correction[len(et):-1], k2 + correction[-1]
    k = np.sqrt(k2)
    if k.real < 0:
        k = -k
    e = np.zeros(3 * n, complex)
    e[ids] = np.r_[k * auxiliary, et]
    if centre is None:
        magnetic = inverse @ ((ce + k * cx) @ e)
    else:
        k0, e0, magnetic0, ce0, ch0, inverse0, mass0 = centre
        curl_e = ce + k * cx
        curl_h = ch + k * cx
        delta = (inverse - inverse0) @ ((ce0 + k0 * cx) @ e0) + inverse @ ((ce - ce0) @ e0)
        residual = (ch - ch0) @ magnetic0 + (ch + k0 * cx) @ delta - (mass - mass0) @ e0
        secant = cx @ (magnetic0 + delta) + curl_h @ (inverse @ (cx @ e0))
        pencil = (curl_h @ inverse @ curl_e - mass)[ids][:, ids]
        anchor = e0[ids].conj()
        system = sp.bmat([[pencil, secant[ids, None]],
                          [anchor[None, :], sp.csc_matrix((1, 1))]], format='csc')
        increment = spsolve(system, np.r_[-residual[ids], 0])
        de = np.zeros_like(e0)
        de[ids] = increment[:-1]
        dk = increment[-1]
        dmagnetic = delta + inverse @ (curl_e @ de + dk * (cx @ e0))
    if capture:
        return (k, e, magnetic, ce, ch, inverse, mass), (eigenvalues, selected)

    def readout(e, magnetic):
        hfield = (-magnetic / (1j * temporal)).reshape(3, ny, nz)
        e = e.reshape(3, ny, nz)
        voltage = np.sum(e[2, span['w_centre'], span['n_lo']:trace[0]] * section.widths[1][span['n_lo']:trace[0]])
        j0, j1, k0, k1 = span['w_lo'], span['w_hi'], trace[0], trace[1]
        across, upright = ((d[lo - 1:hi] + d[lo:hi + 1]) / 2 for d, lo, hi in
                           zip(section.widths, (j0, k0), (j1, k1)))
        current = (np.sum((hfield[1, j0:j1 + 1, k1] - hfield[1, j0:j1 + 1, k0 - 1]) * across)
            + np.sum((hfield[2, j0 - 1, k0:k1 + 1] - hfield[2, j1, k0:k1 + 1]) * upright))
        return voltage, current

    if centre is None:
        voltage, current = readout(e, magnetic)
        angle = np.arcsin(k * section.ds / 2)
        result = voltage / (current * np.cos(angle)), 2 * angle / section.ds
    else:
        voltage0, current0 = readout(e0, magnetic0)
        dv, di = readout(de, dmagnetic)
        x0, dx = k0 * section.ds / 2, dk * section.ds / 2
        a0, a = np.arcsin(x0), np.arcsin(x0 + dx)
        dc = -dx * (2 * x0 + dx) / (np.cos(a0) + np.cos(a))
        dq = 4 * np.arcsin(dx / (2 * np.cos((a0 + a) / 2))) / section.ds
        z0 = voltage0 / (current0 * np.cos(a0))
        dz = (dv - z0 * (di * np.cos(a) + current0 * dc)) / ((current0 + di) * np.cos(a))
        result = dz, dq
    return np.array(result), (eigenvalues, selected)
