"""Local self-field model for a declared thin-probe radius.

For a square transverse Yee lattice, its static Green function gives the
filament radius c*d, c = exp(-EulerGamma)/sqrt(8). Four equal circulating
H edges store inductance per length L' = mu/4. Replacing their permeability by

    mu * (1 + (2/pi)*log(c*d/a))

therefore adds exactly (mu/2pi)*log(c*d/a) of inductance per length.
This is an energy correction to the COMPLETE curl on each affected H edge,
not a rescaling of just its wire-E term (which would break reciprocity).

The port observes the current through its dual-face Ampere contour. The
electric storage inside that contour is on the driven edge, on the source
side of this current measurement. Represent its exterior contribution by
equal quarter-area electric storage on the four neighbouring parallel E
edges. This nearest-neighbour quadrature is a low-frequency approximation;
the parallel-plate Hankel oracle, not a claimed exact contour integration,
sets its tested accuracy. No S-parameter postprocessing is changed.

The magnetic increments scale the local harmonic face permeability. The
electric increments use the existing per-E-component lumped record. The
storage is that of the medium at the frequency of the field: its
conductivity is shared in the same record, and each of its poles by the
pole's weight on the four edges.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxUnsupported
from rfx.core.yee import face_permeability, lumped_components
from rfx.model.materials import e_update_material_at


LATTICE_RADIUS = math.exp(-np.euler_gamma) / math.sqrt(8.0)
MAX_RADIUS_RATIO = 0.2


def validate_radius(radius):
    if radius is None:
        return
    if is_tracer(radius):
        raise RfxUnsupported("wire-port radius must be a static declaration")
    if not np.isscalar(radius) or not math.isfinite(float(radius)) or radius <= 0:
        raise ValueError("wire-port radius must be a finite positive length in metres")


RADIUS_SUPPORTED_PATHS = frozenset({
    "run_uniform", "run_nonuniform", "fwd_uniform", "fwd_nonuniform",
    "s_matrix_scan", "mixed_s_matrix", "topology_optimize",
    "run_distributed", "run_distributed_nu", "fwd_distributed_nu",
})


def require_radius_support(sim, lane):
    """Admission for declarations; never inspect a traced material array."""
    if not any(getattr(p, "radius", None) is not None for p in sim._ports):
        return
    reason = None
    if lane not in RADIUS_SUPPORTED_PATHS:
        reason = lane
    elif sim._solver != "yee" or sim._mode != "3d" or sim._stencil_order != 2:
        reason = "only the 3-D second-order Yee solver carries this radius model"
    elif sim._refinement is not None:
        reason = "subgridding does not carry the radius stamps"
    if reason is not None:
        raise NotImplementedError(
            f"wire-port radius is not implemented for {reason}. "
            "Use a supported 3-D Yee run()/forward(), or "
            "resolve the pin geometrically (for example a coax feed or a volume wire).")


@jax.tree_util.register_pytree_node_class
class _RadiusContours(tuple):
    """Carry stamped E-edge indices, port owners and the edges that share a pin edge's storage with H arrays."""

    edges: tuple
    ports: tuple
    shares: tuple

    h_edges: tuple

    def __new__(cls, parts, edges=(), ports=(), shares=(), h_edges=()):
        result = super().__new__(cls, parts)
        result.edges = edges
        result.ports = ports
        result.shares = shares
        result.h_edges = h_edges
        return result

    def tree_flatten(self):
        return tuple(self), (self.edges, self.ports, self.shares, self.h_edges)

    @classmethod
    def tree_unflatten(cls, metadata, parts):
        return cls(parts, *metadata)


def _pin_edges(contours):
    return tuple(dict.fromkeys((axis, pin) for axis, pin, _ in contours.shares))


def _port_at(contours, edge):
    return next((label for label, owned in contours.ports if edge in owned), "the wire port")


def share_pole_weights(weights, contours, shape, poles):
    """Give the edges beside a pin a quarter of each pole the pin's own edge holds.

    The radius rule puts a quarter of the pin edge's electric storage on each
    of them, and the poles are part of that storage. ``weights`` holds, per
    pole, the fraction of every edge that carries it; None is the pole everywhere.
    """
    if contours is None:
        return weights
    if not isinstance(contours, _RadiusContours):
        raise NotImplementedError(
            "wire-port radius with Debye/Lorentz poles needs its stamped edge "
            "indices; rebuild the port with setup_wire_port")
    if not contours.shares:
        return weights
    from rfx.materials.pole_map import is_map
    result = []
    for pole, fractions in zip(poles, weights, strict=True):
        volume = (jnp.ones(shape, jnp.float32),) * 3 if fractions is None else fractions
        if is_map(pole):
            for axis, pin in _pin_edges(contours):
                held = volume[axis][pin]
                if is_tracer(held) or held > 0:
                    raise NotImplementedError(
                        f"wire-port radius at {_port_at(contours, (axis, pin))}: a pole whose "
                        f"strength or damping varies in space reaches {('ex', 'ey', 'ez')[axis]} "
                        f"pin edge {_index(pin)}. Declare a constant pole around the pin.")
            result.append(fractions)
            continue
        shared = list(volume)
        for axis, pin, beside in contours.shares:
            shared[axis] = shared[axis].at[beside].add(volume[axis][pin] / 4)
        result.append(tuple(shared))
    return tuple(result)


def refuse_radius_poles(materials, *specs, lane):
    """Refuse a pole on a pin edge where the lane does not carry its share to the edges beside it."""
    contours = materials.mu_r_wire
    if contours is None:
        return
    for poles, masks in (spec for spec in specs if spec is not None):
        for mask in masks if isinstance(masks, (tuple, list)) else [masks] * len(poles):
            for axis, pin in _pin_edges(contours):
                around = tuple(slice(i if a == axis else max(i - 1, 0), i + 1) for a, i in enumerate(pin))
                if mask is None or is_tracer(mask) or np.any(np.asarray(mask[around])):
                    raise NotImplementedError(
                        f"wire-port radius at {_port_at(contours, (axis, pin))}: a Debye/Lorentz "
                        f"material reaches {('ex', 'ey', 'ez')[axis]} pin edge {_index(pin)}, which "
                        f"{lane} does not support. Use one device.")


def _index(cell):
    return tuple(int(i) for i in cell)


_PLAIN_STENCIL_REMEDY = (
    "Move the pin at least one averaging cell from the dielectric face, "
    "declare radius=None, or turn subpixel smoothing off.")


def _coupled_edge(nodes, axis, cell, periodic):
    """Read the two endpoint rows used by core.node_tensor.off_diagonal."""
    from rfx.geometry.triplet_tensor import PAIRS
    if nodes is None or not np.asarray(nodes.active[axis])[cell]:
        return False
    reverse = nodes.cross if nodes.cross_reverse is None else nodes.cross_reverse
    for end in (0, 1):
        node = list(cell)
        node[axis] += end
        if node[axis] == nodes.active[axis].shape[axis]:
            if not periodic[axis]:
                continue
            node[axis] = 0
        for pair, (a, b) in enumerate(PAIRS):
            if axis == a:
                row = np.asarray(nodes.cross[pair])[(end, slice(None)) + tuple(node)]
            elif axis == b:
                row = np.asarray(reverse[pair])[(slice(None), end) + tuple(node)]
            else:
                continue
            if np.any(row != 0):
                return True
    return False


def require_radius_tensor(materials, contours, *, unloaded=None):
    """Check the volume means before loading and the finished operands at setup.

    Addition can round distinct means to the same value. Only the pre-load
    check can establish the four-ULP bound. At setup the loaded edge must
    still lie in the rounded image of that interval.
    """
    components = getattr(materials, "components", None)
    tensor = unloaded if unloaded is not None else getattr(components, "tensor", None)
    if components is None or tensor is None:
        return
    if tensor.inv_eps is not None:
        raise NotImplementedError(
            "wire-port radius is not implemented with an inverse-permittivity operand "
            "(subpixel_smoothing='kottke_pec' or pec_occupancy_model='kottke'): "
            "the inverse is formed before the radius stamps, so the step would not "
            "read them. Use subpixel_smoothing=True, radius=None, or no smoothing.")
    if tensor.conformal_weights is not None:
        raise NotImplementedError(
            "wire-port radius is not implemented with conformal PEC: the conformal "
            "update rescales the permeability on the H edges the radius stamp "
            "writes. Turn conformal PEC off (conformal_pec and conformal domain "
            "faces) or declare radius=None.")
    if tensor.eps is None:
        return
    edges = getattr(contours, "edges", None)
    if edges is None:
        raise NotImplementedError(
            "wire-port radius with a permittivity tensor needs its stamped edge "
            "indices; rebuild the port with setup_wire_port")
    owners: dict = {}
    for label, owned in getattr(contours, "ports", ()):
        for edge in owned:
            owners.setdefault(edge, label)
    names = ", ".join(dict.fromkeys(owners.values())) or "the wire port"
    nodes = tensor.node_smoothing
    with jax.ensure_compile_time_eval():
        operands = (tensor.eps, components.eps,
                    components.eps_lumped if unloaded is None else None,
                    None if nodes is None else (nodes.active, nodes.cross, nodes.cross_reverse))
        if any(is_tracer(value) for value in jax.tree.leaves(operands)):
            raise NotImplementedError(
                f"wire-port radius at {names}: the permittivity tensor is traced "
                "(for example a traced eps_r under subpixel smoothing), so its stamped "
                "edges cannot be shown to equal the plain operand the radius stamp "
                "assumes. Declare a concrete eps_r, radius=None, or no smoothing.")
        for axis, cell in edges:
            if _coupled_edge(nodes, axis, cell, components.periodic):
                raise NotImplementedError(
                    f"wire-port radius at {owners.get((axis, cell), names)}: "
                    f"subpixel_smoothing='full_tensor' couples stamped "
                    f"{('ex', 'ey', 'ez')[axis]} edge {_index(cell)} to the other "
                    "components through an interface node; the radius model is "
                    "validated on a diagonal update. " + _PLAIN_STENCIL_REMEDY)
        for axis, cell in edges:
            smoothed = float(np.asarray(tensor.eps[axis])[cell])
            plain = float(np.asarray(components.eps[axis])[cell])
            tol = 4 * float(np.spacing(np.float32(abs(plain))))
            if unloaded is None and components.eps_lumped[axis] is not None:
                stamp = float(np.asarray(components.eps_lumped[axis])[cell])
                low, high = np.asarray([plain - tol + stamp, plain + tol + stamp],
                                       dtype=tensor.eps[axis].dtype)
                if not low <= smoothed <= high:
                    raise NotImplementedError(
                        f"wire-port radius at {owners.get((axis, cell), names)}: "
                        f"loaded {('ex', 'ey', 'ez')[axis]} edge {_index(cell)} is "
                        "inconsistent with the radius stamp. " + _PLAIN_STENCIL_REMEDY)
            elif not abs(smoothed - plain) <= tol:
                raise NotImplementedError(
                    f"wire-port radius at {owners.get((axis, cell), names)}: subpixel "
                    f"smoothing gives stamped {('ex', 'ey', 'ez')[axis]} edge "
                    f"{_index(cell)} the permittivity {smoothed:.9g}, while the radius "
                    f"stamp assumes the plain {plain:.9g}. " + _PLAIN_STENCIL_REMEDY)


def require_radius_permeability(materials, mu):
    """The pin's increment holds only where averaging leaves the permeability it was formed from."""
    from rfx._traced_check import traced_check
    from rfx.model.volume_medium import volume_samples

    _, plain_mu = volume_samples(materials.components)
    contours = materials.mu_r_wire
    names = ", ".join(dict.fromkeys(label for label, _ in getattr(contours, "ports", ()))) or "the wire port"
    remedy = _PLAIN_STENCIL_REMEDY.replace("dielectric", "magnetic")
    edges = tuple(contours.h_edges)

    def check(averaged, plain):
        for (axis, edge), actual, expected in zip(edges, averaged, plain):
            if abs(actual - expected) <= 4 * np.spacing(np.float32(expected)):
                continue
            raise NotImplementedError(
                f"wire-port radius at {names}: subpixel smoothing gives {('hx', 'hy', 'hz')[axis]} edge "
                f"{edge} beside the pin the permeability {actual:.9g}, while the radius assumes "
                f"the plain {expected:.9g}. " + remedy)

    def samples(values):
        return jnp.asarray([values[axis][edge] for axis, edge in edges])

    traced_check("wire-port radius", "pin permeability", check, samples(mu), samples(plain_mu))


def require_radius_update(materials, *, lane, unsupported=False):
    """Defense for low-level runners taking already-stamped materials."""
    if getattr(materials, "wire_factors", None) is not None and unsupported:
        raise NotImplementedError(f"PEC PolylineWire radius is not implemented on {lane}")
    if getattr(materials, "mu_r_wire", None) is not None and unsupported:
        raise NotImplementedError(
            f"wire-port radius material records are not implemented on {lane}; "
            "resolve the pin geometrically (for example a coax feed or a volume wire).")
    contours = getattr(materials, "mu_r_wire", None)
    if contours is not None:
        require_radius_tensor(materials, contours)


def stamp_wire_radius(grid, materials, component, radius, cells, *, port=None):
    """Stamp live probe edges once, before sources/coefficients are built.

    The transverse mesh must be locally square and uniform; spacing along
    the live port must also be uniform. Axial grading did not retain the
    plate oracle's 1% resistance bound in the measured profiles. Grading
    away from this stencil is allowed, including declared traced ranges
    separated from it by a one-cell margin. The stamp reads only widths
    and indices, and the pin index is resolved on the nominal profile:
    a moving range elsewhere may shift node positions without
    changing the stamp.
    Because the stamp uses nominal widths, a whole-profile gradient has no
    stamp term for the stencil's own cells; those cells are declared fixed
    (the run stops if they move), so their gradient entries are not meaningful.
    Material differentiation stays in JAX throughout the stamping itself.

    A port on a PMC face is declared as in the whole model. The stencil edges
    beyond the face are images of those inside, so only the latter are
    stamped, and a magnetic face centred on the wall lies in one material.
    On a periodic seam both sides are stored, with wrapped indices.
    """
    validate_radius(radius)
    from rfx.boundaries.pmc import magnetic_image_faces
    from rfx.sources.sources import stamp_lumped_eps, stamp_lumped_sigma

    axis = {"ex": 0, "ey": 1, "ez": 2}[component]
    transverse = [t for t in range(3) if t != axis]
    contours = materials.mu_r_wire
    edges = set(getattr(contours, "edges", ()))
    shares = list(getattr(contours, "shares", ()))
    h_edges = set(getattr(contours, "h_edges", ()))
    if hasattr(grid, "dx_arr"):
        from rfx.model.graded_ports import port_metric_axes
        spine = (grid.dx_arr_f64, grid.dy_arr_f64, grid.dz_f64)
        if all(v is not None for v in spine):
            widths = [np.asarray(v) for v in spine]
        else:
            metrics = port_metric_axes(grid)
            from rfx.model.graded_admission import nominal_cells, traced_cell_mask
            widths = []
            for a, (v, host) in enumerate(metrics):
                if host:
                    widths.append(np.asarray(v))
                    continue
                if spine[a] is not None:
                    widths.append(np.asarray(spine[a]))
                    continue
                w = nominal_cells(grid, a, padded=True)
                m = traced_cell_mask(grid, a, padded=True)
                if w is None or m is None:
                    raise NotImplementedError(
                        "wire-port radius does not support traced mesh metrics; "
                        "a nominal profile with traced_cells is needed")
                widths.append(np.asarray(w, dtype=np.float64))
                for cell in cells:
                    i = cell[a]
                    lo, hi = (i, i + 1) if a == axis else (i - 2, i + 2)
                    if np.any(m[max(0, lo - 1):hi + 1]):
                        raise NotImplementedError(
                            f"wire-port radius at port cell {cell}, axis {'xyz'[a]} "
                            f"reads stencil cells {lo}..{hi - 1} (padded); "
                            f"declared traced range {grid.traced_cells['xyz'[a]]} "
                            "(half-open interior) overlaps the stencil or its margin. "
                            "A pin inside or next to a moving range needs the "
                            "off-square Hankel bound and AD-vs-FD work, "
                            "which is not implemented.")
    else:
        widths = [grid.cells(t) for t in range(3)]

    pad_lo = getattr(grid, f"pad_{'xyz'[axis]}_lo", 0)
    pad_hi = getattr(grid, f"pad_{'xyz'[axis]}_hi", 0)
    duplicate = int('xyz'[axis] not in getattr(grid, "periodic_axes", ""))
    if any(c[axis] < pad_lo or c[axis] >= grid.shape[axis]-pad_hi-duplicate for c in cells):
        raise ValueError("wire-port radius must occupy live axial cells outside axial CPML")
    axial = np.asarray([widths[axis][c[axis]] for c in cells])
    if len(axial) and not np.allclose(axial, axial[0], rtol=2e-6, atol=0):
        raise NotImplementedError(
            "wire-port radius requires uniform spacing along the port; "
            "axial grading is not implemented for this model")

    h_parts = list(materials.mu_r_wire or (None, None, None))
    volume = materials
    if materials.eps_r_lumped is not None:
        volume = materials._replace(eps_r_lumped=None, components=None)
    own_sigma = lumped_components(materials.sigma_lumped)[axis]
    periodic = tuple(a in getattr(grid, "periodic_axes", "") for a in "xyz")
    medium = materials._replace(sigma_film=None, components=None)
    eps = [e_update_material_at(volume, c, component, periodic, grid=grid)[0] for c in cells]
    sigma = [e_update_material_at(medium, c, component, periodic, grid=grid)[1]
             - (0 if own_sigma is None else own_sigma[c]) for c in cells]
    owned = set()
    walls = magnetic_image_faces(getattr(grid, "pmc_faces", None) or (), grid.shape,
                                 tuple(a in getattr(grid, "periodic_axes", "") for a in "xyz"))
    for cell, eps_c, sigma_c in zip(cells, eps, sigma):
        owned.add((axis, tuple(cell)))
        local = []
        outside = {}
        for t in transverse:
            i = cell[t]
            letter = "xyz"[t]
            pad_lo = getattr(grid, f"pad_{letter}_lo", 0)
            pad_hi = getattr(grid, f"pad_{letter}_hi", 0)
            outside[t] = (-1 if i == 0 and f"{letter}_lo" in walls
                          else 1 if i == grid.shape[t] - 1 and f"{letter}_hi" in walls else 0)
            if periodic[t]:
                local.extend(np.take(widths[t], range(i-2, i+2), mode="wrap"))
                continue
            if not outside[t] and (i < pad_lo + 2 or i >= grid.shape[t] - pad_hi - 2):
                raise ValueError(
                    "wire-port radius stencil must be at least two cells from transverse "
                    "boundaries/CPML, or the port must stand on a PMC face")
            local.extend(widths[t][i if outside[t] < 0 else i-2:i if outside[t] > 0 else i+2])
        d = float(local[0])
        if not np.allclose(local, d, rtol=2e-6, atol=0):
            raise NotImplementedError("wire-port radius requires a locally uniform square transverse mesh")
        if radius / d > MAX_RADIUS_RATIO * (1 + 1e-7):
            raise ValueError(
                f"wire-port radius/d = {radius/d:g} exceeds the supported "
                f"bound {MAX_RADIUS_RATIO:g}; resolve the pin geometrically "
                "(for example a coax feed or a volume wire).")
        delta = (2 / math.pi) * math.log(LATTICE_RADIUS * d / radius)
        for t in transverse:
            h_axis = 3 - axis - t
            if h_parts[h_axis] is None:
                h_parts[h_axis] = jnp.zeros_like(materials.mu_r)
            face = [cell[h_axis] - 1, cell[h_axis]]
            if outside[h_axis]:
                face = [face[outside[h_axis] < 0]] * 2
            face_widths = None
            if hasattr(grid, "dx_arr"):
                sizes = (grid.dx_arr, grid.dy_arr, grid.dz)[h_axis]
                face_widths = tuple(sizes[i] for i in face)
            for offset in (-1, 0):
                if outside[t] == 2 * offset + 1:
                    continue
                h_index = list(cell)
                h_index[t] += offset
                if periodic[t]:
                    h_index[t] %= grid.shape[t]
                h_edges.add((h_axis, tuple(h_index)))
                lower, upper = (tuple(i if a == h_axis else v for a, v in enumerate(h_index)) for i in face)
                mu_face = face_permeability(materials.mu_r[lower], materials.mu_r[upper], face_widths)
                h_parts[h_axis] = h_parts[h_axis].at[tuple(h_index)].add(mu_face * delta)
            for offset in (-1, 1):
                if offset == outside[t]:
                    continue
                e_cell = list(cell)
                e_cell[t] += offset
                if periodic[t]:
                    e_cell[t] %= grid.shape[t]
                owned.add((axis, tuple(e_cell)))
                shares.append((axis, tuple(cell), tuple(e_cell)))
                materials = stamp_lumped_eps(materials, tuple(e_cell), eps_c / 4, component)
                if is_tracer(sigma_c) or sigma_c != 0:
                    materials = stamp_lumped_sigma(materials, tuple(e_cell), sigma_c / 4, component)
    label = port or f"the {component} wire port at cell {_index(cells[0]) if len(cells) else ()}"
    ports = tuple(getattr(contours, "ports", ())) + ((label, tuple(sorted(owned))),)
    return materials._replace(mu_r_wire=_RadiusContours(
        h_parts, tuple(sorted(edges | owned)), ports, tuple(shares), tuple(sorted(h_edges))))
