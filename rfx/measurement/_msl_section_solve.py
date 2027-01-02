"""Host discrete Yee section pencil and its gauge-bordered differential."""

from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
import os

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigs, splu

from rfx.core.yee import EPS_0, MU_0
from rfx.errors import RfxUnsupported
from rfx.measurement._msl_section_masks import electric_keep
from rfx.measurement._msl_section_condition import factor_border, sparse_condition_ratio
from rfx.sources.msl_half_strip import msl_node_widths


def _refuse(code, detail):
    raise RfxUnsupported(f"{code}: {detail}")


def _propagation_root(k2, distance):
    """Principal discrete propagation root with the declared cut refusals."""
    if k2.imag == 0 and k2.real <= 0:
        _refuse('msl_reference_singular', 'principal square-root branch cut')
    k = complex(np.sqrt(k2))
    if k.real < 0:
        k = -k
    z = k * distance / 2
    if z.imag == 0 and abs(z.real) >= 1 or abs(1 - z*z) <= 1e-10:
        _refuse('msl_reference_singular', 'principal arcsine branch or derivative singularity')
    return k, 2 * np.arcsin(z) / distance, 1 / (2 * k * distance**2 * np.sqrt(1 - z*z))


def _difference(shape, axis, widths, forward):
    ids = np.arange(np.prod(shape)).reshape(shape)
    valid = np.ones(shape, bool)
    cut: list[slice | int] = [slice(None)] * 2
    cut[axis] = -1 if forward else 0
    valid[tuple(cut)] = False
    width = np.broadcast_to(np.asarray(widths).reshape((-1, 1) if axis == 0 else (1, -1)), shape).ravel()
    rows = ids.ravel()
    neighbor = np.roll(ids, -1 if forward else 1, axis).ravel()
    live = valid.ravel()
    sign = 1 if forward else -1
    return sparse.coo_matrix((np.r_[-sign / width, sign / width[live]],
        (np.r_[rows, rows[live]], np.r_[rows, neighbor[live]])), shape=(len(rows), len(rows))).tocsc()


def _gap(section):
    """First and last node of the voltage path, the node on the return, and the sign of E along the path."""
    span, trace = section.span, section.trace
    if span.get('strip_below'):
        return trace[1], span['n_hi'], span['n_hi'], -1
    return span['n_lo'], trace[0], span['n_lo'], 1


def _conductor_nodes(section, pec):
    shape = pec.shape[1:]
    ny, nz = shape
    parent = np.arange(ny * nz)
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def join(a, b):
        parent[find(a)] = find(b)
    nodes = np.zeros(shape, bool)
    for axis, component in ((0, 1), (1, 2)):
        for y, z in np.argwhere(pec[component]):
            other = (y + 1, z) if axis == 0 else (y, z + 1)
            if other[0] < ny and other[1] < nz:
                nodes[y, z] = nodes[other] = True
                join(y * nz + z, other[0] * nz + other[1])
    nodes |= pec[0]
    nodes[(0, -1), :] = nodes[:, (0, -1)] = True
    rim = np.flatnonzero((np.indices(shape)[0] == 0) | (np.indices(shape)[0] == ny - 1) |
                         (np.indices(shape)[1] == 0) | (np.indices(shape)[1] == nz - 1))
    for i in rim:
        join(int(rim[0]), int(i))
    span, trace = section.span, section.trace
    signal = find(span['w_centre'] * nz + trace[0])
    ground = find(span['w_centre'] * nz + _gap(section)[2])
    if signal == ground:
        _refuse('msl_mode_unresolved', 'the realized signal and ground are one conductor')
    if any(find(int(i)) not in (signal, ground) for i in np.flatnonzero(nodes)):
        _refuse('msl_section_multiconductor', 'a conductor is connected to neither signal nor ground; use an isolated feed')
    values = np.zeros(ny * nz, complex)
    for i in np.flatnonzero(nodes):
        if find(int(i)) == signal:
            values[i] = 1
    return nodes, values


def static_conductors(section):
    """Validate the conductor topology before staging any material callbacks."""
    if section.conductor_edges is not None and np.any(section.conductor_edges != section.pec):
        _conductor_nodes(section, section.conductor_edges)
    return _conductor_nodes(section, section.pec)


def absorber_transfer(section, frequency, axis, magnetic, xp=np):
    """``1/s - 1`` of the absorber's stretch along the width (0) or the height (1), as the field update holds it.

    At the nodes for the electric update, at the cells for the magnetic one. ``xp`` is ``jax.numpy`` where the cells or
    the absorber's coefficients may be traced. ``1 - b exp(-i angle)`` is formed without a difference of near-equal
    numbers, so that single precision keeps its digits at low frequency.
    """
    name = (section.span['width_axis'], 'z')[axis]
    profiles = section.parameters.magnetic if magnetic else section.parameters
    count = len(section.widths[axis])
    transfer = xp.zeros(count, complex)
    angle = 2 * np.pi * frequency * section.dt
    turn = 2 * xp.sin(angle / 2) ** 2 + 1j * xp.sin(angle)
    for side in ('lo', 'hi'):
        depth = int(getattr(section.grid, f'pad_{name}_{side}'))
        if not depth:
            continue
        profile = getattr(profiles, f'{name}_{side}')
        sl = slice(0, depth) if side == 'lo' else slice(-depth, None)
        b, c, kappa = [xp.asarray(getattr(profile, key), dtype=float)[sl] for key in ('b', 'c', 'kappa')]
        denominator = (1 - b) + b * turn
        held = denominator != 0
        value = 1 / kappa + xp.where(held, c / xp.where(held, denominator, 1), 0) - 1
        rest = xp.zeros(count - depth, complex)
        transfer = transfer + xp.concatenate([value, rest] if side == 'lo' else [rest, value])
    return transfer


class _Operator:
    def __init__(self, section, frequency, values):
        self.section, self.values = section, values
        self.eps, self.sigma, self.mu, self.re, self.rh = values
        self.shape = self.eps.shape[1:]
        self.n = int(np.prod(self.shape))
        self.omega = 2 * np.pi * frequency
        self.temporal = 2 * np.sin(self.omega * section.dt / 2) / section.dt
        self.ds = section.ds
        self.area = section.widths[0][:, None] * section.widths[1][None, :]
        self.terms = ((0, 2, 0, 1), (0, 1, 1, -1), (1, 0, 1, 1), (2, 0, 0, -1))
        self.diff, self.factors = [], []
        for magnetic in (False, True):
            metrics = section.differences[int(magnetic)] if section.differences else section.widths
            ds = [_difference(self.shape, a, metrics[a], magnetic) for a in (0, 1)]
            self.diff.append(ds)
            along = [absorber_transfer(section, frequency, axis, magnetic) for axis in (0, 1)]
            self.factors.append([np.broadcast_to(along[axis].reshape((-1, 1) if axis == 0 else (1, -1)),
                                                 self.shape).ravel() for _, _, axis, _ in self.terms])
        self.ch = self._curl(False, self.re)
        self.ce = self._curl(True, self.rh)
        zero = sparse.csc_matrix((self.n, self.n), dtype=complex)
        eye = sparse.eye(self.n, dtype=complex, format='csc')
        self.cx = sparse.bmat([[zero, zero, zero], [zero, zero, 1j * eye],
                              [zero, -1j * eye, zero]], format='csc')
        keep = electric_keep(section.pec)
        self.keep, self.ids = keep, np.flatnonzero(keep.ravel())
        hkeep = np.ones_like(keep)
        hkeep[0, -1, :] = hkeep[0, :, -1] = False
        hkeep[1, :, -1] = hkeep[2, -1, :] = False
        self.inverse_mu = (hkeep / (MU_0 * self.mu)).ravel()
        self.d = sparse.diags(self.inverse_mu)
        mass = (self.temporal**2 * EPS_0 * self.eps -
                1j * self.temporal * np.cos(self.omega * section.dt / 2) * self.sigma).ravel()
        self.a0 = self.ch @ self.d @ self.ce - sparse.diags(mass)
        self.a1 = self.ch @ self.d @ self.cx + self.cx @ self.d @ self.ce
        self.a2 = self.cx @ self.d @ self.cx
        self._static()

    def _curl(self, magnetic, ratios, differential=False):
        blocks = [[sparse.csc_matrix((self.n, self.n), dtype=complex) for _ in range(3)] for _ in range(3)]
        for t, (target, source, axis, sign) in enumerate(self.terms):
            multiplier = ratios[target].ravel() * self.factors[int(magnetic)][t]
            if not differential:
                multiplier = multiplier + 1
            blocks[target][source] = sign * sparse.diags(multiplier) @ self.diff[int(magnetic)][axis]
        return sparse.bmat(blocks, format='csc')

    def _static(self):
        nodes, values = static_conductors(self.section)
        self.fixed, self.free = nodes.ravel(), np.flatnonzero(~nodes.ravel())
        self.grad = [sparse.diags(1 + self.rh[0].ravel() * self.factors[1][t]) @ self.diff[1][t] for t in (0, 1)]
        self.div = [sparse.diags(1 + self.re[0].ravel() * self.factors[0][t]) @ self.diff[0][t] for t in (0, 1)]
        self.fixed_potential = values
        self.static_lu, self.phi = self._potential(self.eps[1:])
        self.static_full = np.r_[-self.grad[0] @ self.phi, -self.grad[1] @ self.phi]
        self.tids = np.flatnonzero(self.keep[1:].ravel())
        self.static = self.static_full[self.tids]
        self.weight = (self.eps[1:] * self.area).ravel()[self.tids]
        if np.any(~np.isfinite(self.weight)) or np.any(self.weight <= 0):
            _refuse('msl_mode_unresolved', 'nonpositive or nonfinite overlap weights')
        a = self.weight * self.static
        self.static_norm = np.linalg.norm(a)
        if self.static_norm == 0 or not np.isfinite(self.static_norm):
            _refuse('msl_mode_unresolved', 'zero or nonfinite static selector norm')
        self.gauge = a / self.static_norm

    def _strip_sides(self, span, k0, k1):
        """The outer nodes of the strip as the grid holds it, so that the current loop does not run inside its metal."""
        bare = np.flatnonzero(~self.fixed_potential.reshape(self.shape)[:, k0:k1 + 1].any(axis=1))
        centre = span['w_centre']
        return (min(span['w_lo'], int(bare[bare < centre].max()) + 1),
                max(span['w_hi'], int(bare[bare > centre].min()) - 1))

    def _potential(self, eps):
        laplace = sum(self.div[t] @ sparse.diags(eps[t].ravel()) @ self.grad[t] for t in (0, 1)).tocsc()
        lu, phi = splu(laplace[self.free][:, self.free]), self.fixed_potential.copy()
        phi[self.free] = lu.solve(-(laplace @ phi)[self.free])
        return lu, phi

    def _static_index_squared(self):
        """Capacitance of the section over that with 1/mu in place of eps: the line's index squared at low frequency."""
        dual = 1 / self.mu[[2, 1]]
        _, phi = self._potential(dual)
        field = np.r_[self.grad[0] @ phi, self.grad[1] @ phi][self.tids]
        return (np.sum(self.weight * abs(self.static)**2)
                / np.sum((dual * self.area).ravel()[self.tids] * abs(field)**2))

    def _overlap(self, fields):
        return np.abs(fields.conj().T @ (self.weight * self.static)) / np.sqrt(
            np.sum(np.abs(fields)**2 * self.weight[:, None], axis=0) * np.sum(abs(self.static)**2 * self.weight))

    def _refine(self, blocks, state, k2):
        """Newton steps on the bordered pencil until one changes the mode by less than 1e-7."""
        a, tt, tx, xt, xx = blocks
        nx = xx.shape[0]
        normal = np.r_[self.gauge.conj(), np.zeros(nx, complex)]
        for _ in range(REFINE_STEPS):
            pencil = sparse.bmat([[a + k2 * tt, k2 * tx], [xt, xx]], format='csc')
            et, ufield = np.split(state, [len(self.tids)])
            slope = np.r_[tt @ et + tx @ ufield, np.zeros(nx, complex)]
            border = sparse.bmat([[pencil, sparse.csc_matrix(slope[:, None])],
                [sparse.csc_matrix(normal[None]), sparse.csc_matrix((1, 1))]], format='csc')
            try:
                delta = splu(border).solve(np.r_[-pencil @ state, 1 - normal @ state])
            except RuntimeError:
                break
            state, k2 = state + delta[:-1], k2 + delta[-1]
            change = max(np.linalg.norm(delta[:-1]) / np.linalg.norm(state), abs(delta[-1] / k2))
            if not np.isfinite(change):
                break
            if change <= 1e-7:
                return state, k2
        return None, k2

    def _search(self, blocks):
        """The candidate near the static line of this section that holds more than half of its static field's energy."""
        a, tt, tx, xt, xx = blocks
        nx = xx.shape[0]
        xlu = splu(xx)
        beta = self.omega * np.sqrt(self._static_index_squared() * EPS_0 * MU_0)
        shift = (2 * np.sin(beta * self.ds / 2) / self.ds)**2
        aug = sparse.bmat([[a + shift * tt, shift * tx], [xt, xx]], format='csc')
        lu = splu(aug)
        def mass(v):
            return -tt @ v + tx @ xlu.solve(xt @ v)
        def inverse(v):
            return lu.solve(np.r_[mass(v), np.zeros(nx, complex)])[:a.shape[0]]
        for count in CANDIDATES:
            count = min(count, a.shape[0] - 2)
            roots, vectors = eigs(LinearOperator(a.shape, matvec=inverse, dtype=complex),
                k=count, which='LM', tol=1e-8, maxiter=10000, v0=np.linspace(1, 2, a.shape[0]).astype(complex))
            values = shift + 1 / roots
            if len(values) != count or not np.isfinite(values).all() or not np.isfinite(vectors).all():
                _refuse('msl_mode_unresolved', f'{count} finite candidate pairs are required')
            overlaps = self._overlap(vectors)
            if max(overlaps) >= LEAST_OVERLAP:
                break
        order = np.argsort(-overlaps)
        if overlaps[order[0]] - overlaps[order[1]] <= 1e-8:
            _refuse('msl_mode_ambiguous', 'static-overlap gap is at most 1e-8')
        self.selected = int(order[0])
        et = vectors[:, self.selected]
        return overlaps, values, np.r_[et, -xlu.solve(xt @ et)] / (self.gauge.conj() @ et)

    def solve(self, start=None):
        """Refine the mode from a neighbouring frequency's, or search for it."""
        w0, w1, w2 = [a[self.ids][:, self.ids].tocsc() for a in (self.a0, self.a1, self.a2)]
        nx = int(self.keep[0].sum())
        blocks = (w0[nx:, nx:], w2[nx:, nx:], w1[nx:, :nx], w1[:nx, nx:], w0[:nx, :nx])
        found = None
        if start is not None:
            state, k2 = self._refine(blocks, start[:-1], start[-1] * self.omega**2)
            if state is not None:
                overlaps, values = self._overlap(state[:len(self.tids), None]), np.array([k2])
                if overlaps[0] >= LEAST_OVERLAP:
                    found, self.selected = state, 0
        if found is None:
            overlaps, values, state = self._search(blocks)
            found, k2 = self._refine(blocks, state, values[self.selected])
            if found is None:
                _refuse('msl_mode_unresolved', 'the mode refinement did not converge')
            overlaps[self.selected] = self._overlap(found[:len(self.tids), None])[0]
            if overlaps[self.selected] - max(np.delete(overlaps, self.selected)) <= 1e-8:
                _refuse('msl_mode_ambiguous', 'the refined selected mode no longer wins')
            if overlaps[self.selected] < LEAST_OVERLAP:
                _refuse('msl_mode_unresolved', 'no mode near the static line holds half of the energy of the static field')
        self.state = np.r_[found, k2 / self.omega**2]
        et, ufield = np.split(found, [len(self.tids)])
        self.k, self.q, self.q_lambda = _propagation_root(k2, self.ds)
        self.e = np.zeros(3 * self.n, complex)
        self.e[self.ids] = np.r_[self.k * ufield, et]
        self.e /= self.gauge.conj() @ self.e[self.n:][self.tids]
        self.cek, self.chk = self.ce + self.k * self.cx, self.ch + self.k * self.cx
        self.h = -self.inverse_mu * (self.cek @ self.e) / (1j * self.temporal)
        eta = np.sqrt(MU_0 / EPS_0)
        residuals = []
        norms: list[float] = []
        for component in range(3):
            electric_terms, magnetic_terms = [], []
            for t, (target, source, axis, sign) in enumerate(self.terms):
                if target == component:
                    electric_terms.append(sign * (1 + self.re[target].ravel() * self.factors[0][t]) * (self.diff[0][axis] @ self.h.reshape(3, -1)[source]))
                    magnetic_terms.append(sign * (1 + self.rh[target].ravel() * self.factors[1][t]) * (self.diff[1][axis] @ self.e.reshape(3, -1)[source]))
            if component in (1, 2):
                phase_sign, source = (1j, 2) if component == 1 else (-1j, 1)
                electric_terms.append(phase_sign * self.k * self.h.reshape(3, -1)[source])
                magnetic_terms.append(phase_sign * self.k * self.e.reshape(3, -1)[source])
            je = 1j * self.temporal * EPS_0 * self.eps[component].ravel() * self.e.reshape(3, -1)[component]
            loss = np.cos(self.omega * self.section.dt / 2) * self.sigma[component].ravel() * self.e.reshape(3, -1)[component]
            emask = self.keep[component].ravel()
            residuals.append((je + loss - sum(electric_terms))[emask])
            norms.extend(np.linalg.norm(term[emask]) for term in (je, loss, *electric_terms))
            hmask = self.inverse_mu.reshape(3, -1)[component] != 0
            jh = 1j * self.temporal * MU_0 * self.mu[component].ravel() * self.h.reshape(3, -1)[component] / eta
            residuals.append((jh + sum(magnetic_terms) / eta)[hmask])
            norms.extend(np.linalg.norm(term[hmask]) for term in (jh, *(term / eta for term in magnetic_terms)))
        self.curl_residual = np.linalg.norm(np.concatenate(residuals)) / max(norms)
        span, trace = self.section.span, self.section.trace
        self.voltage_row = np.zeros((3, *self.shape))
        low, high, _, sign = _gap(self.section)
        self.voltage_row[2, span['w_centre'], low:high] = sign * self.section.widths[1][low:high]
        self.current_row = np.zeros_like(self.voltage_row)
        k0, k1 = trace[0], trace[1]
        j0, j1 = self._strip_sides(span, k0, k1)
        across = msl_node_widths(self.section.widths[0], j0, j1)
        upright = msl_node_widths(self.section.widths[1], k0, k1)
        self.current_row[1, j0:j1 + 1, k0 - 1] = -across
        self.current_row[1, j0:j1 + 1, k1] = across
        self.current_row[2, j1, k0:k1 + 1] = -upright
        self.current_row[2, j0 - 1, k0:k1 + 1] = upright
        self.voltage_row, self.current_row = self.voltage_row.ravel(), self.current_row.ravel()
        self.v = self.voltage_row @ self.e
        self.cosine = np.cos(self.q * self.ds / 2)
        self.i = self.cosine * (self.current_row @ self.h)
        if self.i == 0:
            _refuse('msl_reference_singular', 'zero modal current')
        self.z = self.v / self.i
        if self.z == 0 or not np.isfinite([self.q, self.z]).all():
            _refuse('msl_reference_singular', 'zero or nonfinite reference')
        self.overlaps, self.eigenvalues = overlaps, values
        return np.asarray([self.z, self.q])

    def mode(self):
        """Pack Zc, q and the four transverse components per volt."""
        return np.r_[self.z, self.q, self.e[self.n:] / self.v, self.h[self.n:] / self.v]

    @cached_property
    def border(self):
        nx = int(self.keep[0].sum())
        jacobian = self.a0 + self.k * self.a1 + self.k**2 * self.a2
        slope = ((self.a1 + 2 * self.k * self.a2) @ self.e)[self.ids] / (2 * self.k * self.ds**2)
        row = np.r_[np.zeros(nx), self.gauge.conj()]
        return sparse.bmat([[jacobian[self.ids][:, self.ids], sparse.csc_matrix(slope[:, None])],
            [sparse.csc_matrix(row[None]), sparse.csc_matrix((1, 1))]], format='csc')

    @cached_property
    def condition(self):
        return sparse_condition_ratio(self.border, self.k**2 * self.ds**2)

    def _bordered(self):
        """The bordered factorization of a derivative, refused where it is singular."""
        if 'condition' in self.__dict__:
            factor = factor_border(self.border)
        else:
            self.condition, factor = sparse_condition_ratio(self.border, self.k**2 * self.ds**2, with_solve=True)
        if self.condition <= 1e-10:
            _refuse('msl_mode_derivative_singular', 'equilibrated singular-value ratio is at most 1e-10')
        return factor

    def _field_rows(self, cotangent):
        e, h = np.split(cotangent[2:], 2)
        scale = (e @ self.e[self.n:] + h @ self.h[self.n:]) / self.v**2
        zeros = np.zeros(self.n, complex)
        return (np.r_[zeros, e] / self.v - self.voltage_row * scale,
                -np.r_[zeros, h] / (self.v * 1j * self.temporal))

    def transpose_state(self, cotangent):
        """Transpose the bordered implicit state map for a complex output covector."""
        row = self.current_row * self.inverse_mu
        dz_de = self.voltage_row / self.i + self.v * self.cosine / (self.i**2 * 1j * self.temporal) * (row @ self.cek)
        dz_lambda = self.v / self.i**2 * (
            self.cosine * (row @ (self.cx @ self.e)) / (1j * self.temporal * 2 * self.k * self.ds**2)
            + np.sin(self.q * self.ds / 2) * self.ds / 2 * (self.current_row @ self.h) * self.q_lambda)
        covector = np.r_[cotangent[0] * dz_de[self.ids], cotangent[0] * dz_lambda + cotangent[1] * self.q_lambda]
        electric, magnetic = self._field_rows(cotangent)
        row = magnetic * self.inverse_mu
        covector[:-1] += (electric + row @ self.cek)[self.ids]
        covector[-1] += (row @ (self.cx @ self.e)) / (2 * self.k * self.ds**2)
        return self._bordered().solve(covector, trans='T')

    def transpose(self, cotangent):
        """Bordered and static adjoints with all real material/coefficient operands."""
        dual = self.transpose_state(cotangent)
        p = np.zeros(3 * self.n, complex)
        p[self.ids] = dual[:-1]
        curl = self.cek @ self.e
        hrow = -p @ self.chk + cotangent[0] * self.v * self.cosine / (self.i**2 * 1j * self.temporal) * self.current_row
        hrow += self._field_rows(cotangent)[1]
        ge = (p * self.temporal**2 * EPS_0 * self.e).reshape(3, self.n)
        gs = (p * -1j * self.temporal * np.cos(self.omega * self.section.dt / 2) * self.e).reshape(3, self.n)
        gm = (-hrow * curl * self.inverse_mu / self.mu.ravel()).reshape(3, self.n)
        gre, grh = np.zeros_like(ge), np.zeros_like(ge)
        prow, ce_row = p.reshape(3, self.n), (hrow * self.inverse_mu).reshape(3, self.n)
        magnetic, electric = (self.inverse_mu * curl).reshape(3, self.n), self.e.reshape(3, self.n)
        for index, (target, source, axis, sign) in enumerate(self.terms):
            gre[target] -= prow[target] * sign * self.factors[0][index] * (self.diff[0][axis] @ magnetic[source])
            grh[target] += ce_row[target] * sign * self.factors[1][index] * (self.diff[1][axis] @ electric[source])
        a = self.weight * self.static
        et = self.e[self.n:][self.tids]
        covector = (-dual[-1] * et / self.static_norm).conj()
        covector += np.real(dual[-1] * np.vdot(a, et) / self.static_norm**3) * a.conj()
        weights = np.zeros(2 * self.n, complex)
        weights[self.tids] = covector * self.static
        ge[1:] += weights.reshape(2, self.n) * self.area.ravel()
        static = np.zeros(2 * self.n, complex)
        static[self.tids] = covector * self.weight
        static = static.reshape(2, self.n)
        phi_row = -sum(static[t] @ self.grad[t] for t in (0, 1))
        phi_dual = np.zeros(self.n, complex)
        phi_dual[self.free] = self.static_lu.solve(phi_row[self.free], trans='T')
        for t in (0, 1):
            grad_phi = self.grad[t] @ self.phi
            div_row = phi_dual @ self.div[t]
            ge[t + 1] -= div_row * grad_phi
            gre[0] -= phi_dual * self.factors[0][t] * (self.diff[0][t] @ (self.eps[t + 1].ravel() * grad_phi))
            grh[0] -= (static[t] + div_row * self.eps[t + 1].ravel()) * self.factors[1][t] * (self.diff[1][t] @ self.phi)
        return np.stack((ge, gs, gm, gre, grh)).real.reshape(self.values.shape)

    def differential(self, direction):
        depsilon, dsigma, dmu, dre, drh = direction
        dch, dce = self._curl(False, dre, True), self._curl(True, drh, True)
        dinverse = -self.inverse_mu * (dmu / self.mu).ravel()
        mass = (self.temporal**2 * EPS_0 * depsilon -
                1j * self.temporal * np.cos(self.omega * self.section.dt / 2) * dsigma).ravel()
        dcurl = self.cek @ self.e
        df = dch @ (self.inverse_mu * dcurl) + self.chk @ (dinverse * dcurl + self.inverse_mu * (dce @ self.e)) - mass * self.e
        dgrad = [sparse.diags(drh[0].ravel() * self.factors[1][t]) @ self.diff[1][t] for t in (0, 1)]
        ddiv = [sparse.diags(dre[0].ravel() * self.factors[0][t]) @ self.diff[0][t] for t in (0, 1)]
        dlphi = sum(ddiv[t] @ (self.eps[t + 1].ravel() * (self.grad[t] @ self.phi)) +
            self.div[t] @ (depsilon[t + 1].ravel() * (self.grad[t] @ self.phi) +
                          self.eps[t + 1].ravel() * (dgrad[t] @ self.phi)) for t in (0, 1))
        dphi = np.zeros(self.n, complex)
        dphi[self.free] = self.static_lu.solve(-dlphi[self.free])
        dstatic = np.r_[-dgrad[0] @ self.phi - self.grad[0] @ dphi,
                        -dgrad[1] @ self.phi - self.grad[1] @ dphi][self.tids]
        dw = (depsilon[1:] * self.area).ravel()[self.tids]
        a, da = self.weight * self.static, dw * self.static + self.weight * dstatic
        dc = da / self.static_norm - a * np.real(np.vdot(a, da)) / self.static_norm**3
        dgauge = dc.conj() @ self.e[self.n:][self.tids]
        result = self._bordered().solve(np.r_[-df[self.ids], -dgauge])
        de = np.zeros(3 * self.n, complex)
        de[self.ids] = result[:-1]
        dk = result[-1] / (2 * self.k * self.ds**2)
        dq = self.q_lambda * result[-1]
        dh = -(dinverse * dcurl + self.inverse_mu * (dce @ self.e + self.cek @ de + dk * (self.cx @ self.e))) / (1j * self.temporal)
        di = self.cosine * (self.current_row @ dh) - np.sin(self.q * self.ds / 2) * self.ds / 2 * dq * (self.current_row @ self.h)
        dz = (self.voltage_row @ de) / self.i - self.v * di / self.i**2
        scale = (self.voltage_row @ de) / self.v
        return np.r_[dz, dq, (de - scale * self.e)[self.n:] / self.v, (dh - scale * self.h)[self.n:] / self.v]


FREQUENCY_LEVELS = (5, 9, 17, 33)
FREQUENCY_TAIL = 1e-5
LEAST_OVERLAP = .5 ** .5
CANDIDATES = (6, 24)
REFINE_STEPS = 6
WORKERS = 4


def _frequency_nodes(low, high, count):
    angle = np.pi * np.arange(count) / (count - 1)
    centre, half = np.log(high * low) / 2, np.log(high / low) / 2
    nodes = np.exp(centre + half * np.cos(angle))
    nodes[0], nodes[-1], nodes[count // 2] = high, low, np.sqrt(low * high)
    return nodes


def _interpolation(nodes, frequencies):
    """Barycentric weights on logarithmic Chebyshev nodes."""
    x, at = np.log(nodes), np.log(np.asarray(frequencies, dtype=float))
    weight = (-1.) ** np.arange(len(x))
    weight[[0, -1]] /= 2
    gap = at[:, None] - x[None, :]
    exact = gap == 0
    share = weight / np.where(exact, 1, gap)
    result = share / share.sum(axis=1, keepdims=True)
    hit = exact.any(axis=1)
    result[hit] = exact[hit]
    return result


def _tail(modes, nodes):
    """Largest of the last two Chebyshev coefficients relative to the quantity."""
    n = len(nodes)
    order, point = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    transform = np.cos(np.pi * order * point / (n - 1))
    transform[:, [0, -1]] /= 2
    transform[[0, -1]] /= 2
    scaled = modes.copy()
    scaled[1] /= nodes
    coefficients = np.abs(scaled @ transform.T)
    half = (len(modes) - 2) // 2
    groups = coefficients[:1], coefficients[1:2], coefficients[2:2 + half], coefficients[2 + half:]
    return max(np.linalg.norm(group[:, -2:], axis=0).max() / np.linalg.norm(group, axis=0).max() for group in groups)


def _each(function, items):
    """Frequencies are independent and the factorizations leave the interpreter free."""
    items = list(items)
    workers = min(WORKERS, os.cpu_count() or 1, len(items))
    if workers < 2:
        return [function(item) for item in items]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(function, items))


RESIDUAL_BAR = 4.6225730081048065e-7


def _solved(section, frequencies, values, factors, nearby=(), failures=None):
    """One operator per frequency; `nearby` nodes, solved before, start the new ones.

    With ``failures`` a frequency without a mode leaves its reason there and None in the list.
    """
    frequencies = [float(frequency) for frequency in frequencies]
    new = [f for f in dict.fromkeys(frequencies)
           if factors.get(f) is None or not np.array_equal(factors[f].values, values)]
    starts = [None] * len(new)
    if len(nearby) and new:
        states = np.stack([factors[float(f)].state for f in nearby], axis=1)
        starts = list((states @ _interpolation(np.asarray(nearby), new).T).T)
    def one(item):
        try:
            operator = _Operator(section, item[0], values)
            operator.solve(*(() if item[1] is None else (item[1],)))
            if operator.curl_residual > RESIDUAL_BAR / 10:
                _refuse('msl_mode_unresolved', 'the residual of the field equations is above a tenth of its bar')
            return operator
        except (RfxUnsupported, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            if failures is None:
                raise
            failures[item[0]] = str(exc)
            return None
    factors.update(zip(new, _each(one, zip(new, starts))))
    return [factors[f] for f in frequencies]


def _band(section, frequencies, values, factors, failures):
    """The operators to solve and the weights that carry them to the bins, or no weights for one solve per bin."""
    trial = ()
    for count in FREQUENCY_LEVELS:
        if count >= len(set(frequencies)):
            break
        nearby, trial = trial, _frequency_nodes(min(frequencies), max(frequencies), count)
        operators = _solved(section, trial, values, factors, nearby, failures)
        if None in operators:
            trial = nearby
            break
        if _tail(np.stack([operator.mode() for operator in operators], axis=1), trial) <= FREQUENCY_TAIL:
            return trial, operators, _interpolation(trial, frequencies)
    return np.asarray(frequencies), _solved(section, frequencies, values, factors, trial, failures), None


def host_reference(section, frequencies, values, *, direction=None, cotangent=None, factors=None, failures=None):
    """Return Zc, q and the mode per bin with a bordered JVP or adjoint.

    Where fewer solves carry the band to 1e-5, the bins are interpolated. With
    ``failures`` a bin without a mode is NaN, has no derivative and leaves its reason there.
    """
    frequencies = [float(frequency) for frequency in frequencies]
    values = np.asarray(values, dtype=float)
    factors = {} if factors is None else factors
    try:
        nodes, operators, weights = _band(section, frequencies, values, factors, failures)
        found = [k for k, operator in enumerate(operators) if operator is not None]
        solved = [operators[k] for k in found]
        size = 2 + 4 * int(np.prod(section.pec.shape[1:]))

        def columns(each, missing):
            result = np.full((size, len(operators)), missing, dtype=complex)
            if solved:
                result[:, found] = np.stack(each, axis=1)
            return result

        output = columns([operator.mode() for operator in solved], np.nan)
        slope = None if weights is None else weights * np.asarray(frequencies)[:, None] / nodes
        def spread(values):
            if weights is None:
                return values
            result = values @ weights.T
            result[1] = slope @ values[1]
            return result
        differential = None
        if direction is not None:
            differential = spread(columns(_each(lambda operator: operator.differential(direction), solved), 0))
        elif cotangent is not None:
            if weights is not None:
                gathered = cotangent @ weights
                gathered[1] = cotangent[1] @ slope
                cotangent = gathered
            differential = sum(_each(lambda k: operators[k].transpose(cotangent[:, k]), found), np.zeros(values.shape))
    except RfxUnsupported:
        raise
    except MemoryError as exc:
        raise RfxUnsupported('msl_section_condition_undecided: condition decision unavailable') from exc
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        raise RfxUnsupported(f'msl_mode_unresolved: {exc}') from exc
    diagnostics = [dict(overlaps=operator.overlaps, eigenvalues=operator.eigenvalues, selected=operator.selected,
                        condition=operator.__dict__.get('condition'), curl_residual=operator.curl_residual) for operator in solved]
    if differential is not None and not np.isfinite(differential).all():
        _refuse('msl_reference_singular', 'nonfinite implicit derivative')
    return spread(output), differential, diagnostics
