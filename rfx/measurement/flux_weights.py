"""Flux quadrature on realized nodes, including full-plane storage conventions."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.scale import over_power_of_two
from rfx.measurement.waveguide_power import finite_wave_ratio
from rfx.model.graded_admission import host_cells, refuse_window_cells
from rfx.model.host_assembly import commit_to_device, single_committed_device


def axis_weights(nodes, lo, hi, *, nodal, periodic=False, extrusion=None):
    """Integrate a cell window; full planes retain a zero-weight high ghost.

    Periodic coordinates include the closing node, supplied by the grid adapter.
    A collapsed axis carries only its extruded width and is not a quadrature axis.
    """
    if extrusion is not None:
        return np.asarray([extrusion], dtype=float)
    nodes = np.asarray(nodes, dtype=float)
    size = len(nodes) - int(periodic)
    widths = np.diff(nodes)
    if periodic and lo == 0 and hi == size:
        return .5 * (np.roll(widths, 1) + widths) if nodal else widths
    full = hi == size and not periodic
    end = hi - 1 if full else hi
    cells = widths[lo:end]
    if nodal:
        return np.r_[.5*cells[0], .5*(cells[:-1]+cells[1:]), .5*cells[-1]]
    return np.r_[cells, 0.] if full else cells


def flux_weights(nodes, bounds, tangential, components,
                 periodic_axes='', extrusions=(None, None)):
    """Return one area array for each E/H product.

    Magnetic-face window endpoints use the same clipped dual widths as every
    other endpoint; they require no second halving of the trapezoid.
    """
    areas = []
    for component in components:
        weights = [axis_weights(x, lo, hi, nodal=component != axis,
                                periodic='xyz'[axis] in periodic_axes, extrusion=extrusion)
                   for x, (lo, hi), axis, extrusion in
                   zip(nodes, bounds, tangential, extrusions)]
        areas.append(weights[0][:, None] * weights[1][None, :])
    return tuple(areas)


def _power(e1, e2, h1, h2, area1, area2):
    if area2 is None:
        return jnp.real(jnp.sum((e1 * jnp.conj(h2) - e2 * jnp.conj(h1)) * area1, axis=(-2, -1)))
    return jnp.real(jnp.sum(e1 * jnp.conj(h2) * area1, axis=(-2, -1))
                    - jnp.sum(e2 * jnp.conj(h1) * area2, axis=(-2, -1)))


def _scaled_pair(first, second):
    """Both fields over one power of two per frequency, and that power."""
    (first, second), exponent = over_power_of_two(first, second, axis=(-2, -1))
    power = jnp.ldexp(jnp.ones(exponent.shape, dtype=first.real.dtype), exponent)
    return first, second, power[..., 0, 0]


def _power_of_two(exponent, dtype):
    limits = jnp.finfo(dtype)
    return jnp.ldexp(jnp.ones(exponent.shape, dtype=dtype), jnp.clip(exponent, limits.minexp, limits.maxexp - 1))


class ScaledPower(NamedTuple):
    """Power per frequency as ``value * 2**exponent``.

    In watts the power of a weak drive lies below the smallest normal number of
    its precision. The ratio of two powers does not, so it is formed from these.
    """
    value: jax.Array
    exponent: jax.Array

    def minus(self, other):
        shift = _power_of_two(other.exponent - self.exponent, other.value.dtype)
        return ScaledPower(self.value - other.value * shift, self.exponent)

    def over(self, other, defined):
        """The ratio of the two magnitudes where ``defined``; elsewhere, and over no power, 0."""
        shift = _power_of_two(self.exponent - other.exponent, self.value.dtype)
        return finite_wave_ratio(jnp.abs(self.value), jnp.abs(other.value), defined) * shift


def scaled_flux(monitor):
    """The power of :func:`flux_integral` through a flux monitor, before it is put in watts."""
    (e1, e2), electric = over_power_of_two(monitor.e1_dft, monitor.e2_dft, axis=(-2, -1))
    (h1, h2), magnetic = over_power_of_two(monitor.h1_dft, monitor.h2_dft, axis=(-2, -1))
    return ScaledPower(_power(e1, e2, h1, h2, monitor.dA, monitor.dA2), (electric + magnetic)[..., 0, 0])


@jax.custom_jvp
def flux_integral(e1, e2, h1, h2, area1, area2):
    """Power through the window, Re of the sum of E x H* times the cell areas, per frequency.

    The products of weak fields lie below the smallest normal number of their precision.
    They are therefore formed from scaled fields, in the value and in its derivative.
    """
    e1, e2, e_scale = _scaled_pair(e1, e2)
    h1, h2, h_scale = _scaled_pair(h1, h2)
    return _power(e1, e2, h1, h2, area1, area2) * e_scale * h_scale


@flux_integral.defjvp
def _flux_integral_jvp(primals, tangents):
    e1, e2, h1, h2, area1, area2 = primals
    de1, de2, dh1, dh2, d_area1, d_area2 = tangents
    e1, e2, e_scale = _scaled_pair(e1, e2)
    h1, h2, h_scale = _scaled_pair(h1, h2)
    value = _power(e1, e2, h1, h2, area1, area2) * e_scale * h_scale
    change = (_power(de1, de2, h1, h2, area1, area2) * h_scale
              + _power(e1, e2, dh1, dh2, area1, area2) * e_scale
              + _power(e1, e2, h1, h2, d_area1, d_area2) * e_scale * h_scale)
    return value, change


def normal_weights(nodes, index, *, uniform=False):
    """Distance weights of the H half-cell planes bracketing an E node.

    The uniform arithmetic is retained exactly. At the low outer node the
    weights stay equal; the sampler selects the clamped or wrapped neighbour.
    """
    if uniform or index == 0 or len(nodes) <= 2:
        return (.5, .5)
    left, right = np.diff(np.asarray(nodes, dtype=float)[index-1:index+2])
    return (float(right/(left+right)), float(left/(left+right)))


def grid_flux_monitor(grid, *, axis, index, freqs, pmc_faces=(), periodic=None, **kwargs):
    """Adapt either grid's realized coordinates to the sole monitor constructor."""
    from rfx.geometry.rasterize_grid import coords_from_nonuniform_grid, coords_from_uniform_grid
    from rfx.model.graded_grid import NonUniformGrid
    from rfx.probes.probes import init_flux_monitor

    traced = isinstance(grid, NonUniformGrid) and any(grid.is_traced(a) for a in range(3))
    if traced:
        from rfx.model.waveguide_mesh import _flux_entry
        from rfx._traced_refusal import TracedStructureRefusal
        if not _flux_entry.get() or any(grid.is_traced(a) for a in range(3) if a != axis):
            raise TracedStructureRefusal(
                "A flux monitor on a mesh with traced cell widths cannot assemble "
                "its area and normal weights. Use a concrete mesh; waveguide ports "
                "require nominal_profiles= and fixed monitor cells.")
        refuse_window_cells(grid, axis, slice(max(0, index - 1), index + 1),
                            "waveguide ports flux monitor")
        from rfx.geometry.rasterize_grid import GridCoords, _axis_node_positions
        coords = GridCoords(*(_axis_node_positions(host_cells(grid, a), getattr(grid, f"pad_{a}_lo"))
                              for a in "xyz"), grid.shape)
    else:
        coords = (coords_from_nonuniform_grid(grid) if isinstance(grid, NonUniformGrid)
                  else coords_from_uniform_grid(grid))
    tangential = [a for a in range(3) if a != axis]
    periodic_axes = (getattr(grid, 'periodic_axes', '') if periodic is None else
                     ''.join(a for a, enabled in zip('xyz', periodic) if enabled))
    nodes = []
    for a in tangential:
        x = np.asarray(getattr(coords, 'xyz'[a]), dtype=float)
        if 'xyz'[a] in periodic_axes and len(x) > 1:
            x = np.r_[x, x[-1] + np.asarray(host_cells(grid, a))[-1]]
        nodes.append(x)
    normal = np.asarray(getattr(coords, 'xyz'[axis]), dtype=float)
    normal_cells = np.asarray(host_cells(grid, axis))
    normal = np.r_[normal, normal[-1] + normal_cells[-1]]
    h_weights = normal_weights(normal, index, uniform=np.all(normal_cells == normal_cells[0]))
    return commit_to_device(init_flux_monitor(axis, index, freqs, grid.shape,
                             np.asarray(host_cells(grid, tangential[0])),
                             np.asarray(host_cells(grid, tangential[1])),
                             node_coords=tuple(nodes), periodic_axes=periodic_axes,
                             pmc_faces=pmc_faces, normal_h_weights=h_weights, **kwargs),
                            single_committed_device(freqs))


def flux_regions(mon):
    """Each stored product has its own tangential sampling extent."""
    return tuple((mon.lo1, mon.lo1 + acc.shape[-2], mon.lo2, mon.lo2 + acc.shape[-1])
                 for acc in (mon.e1_dft, mon.e2_dft, mon.h1_dft, mon.h2_dft))


def monitor_periodic_flags(sim, grid):
    """Use the graded topology or the uniform stepper's TF/SF override."""
    from rfx.model.graded_grid import NonUniformGrid
    if isinstance(grid, NonUniformGrid):
        return tuple(a in grid.periodic_axes for a in "xyz")
    from rfx.boundaries.tfsf import run_periodic_flags
    return run_periodic_flags(sim)


def normal_h_neighbor(index, size, periodic):
    """H half-cell immediately before the node, including a periodic seam."""
    return (index-1) % size if periodic else max(index-1, 0)


def build_flux_monitor_cfgs(sim, grid, n_steps, entries=None, *, periodic=None):
    """Materialize ``sim._flux_monitors`` entries into scan monitor configs.

    Shared extraction of the ``run_uniform`` inline block so
    the low-level forward lane (``_forward_from_materials``,
    mixed-family flux magnitude channel) can register the SAME monitors
    the run() lane does. Pure function of (sim registrations, grid,
    n_steps). Finite regions resolve to interior cells via the same geometry
    resolver used by preflight; ``size=None`` keeps the legacy full plane.

    ``entries`` overrides the entry list (same ``_FluxMonitorEntry``
    objects ``add_flux_monitor`` registers) without touching the sim's
    own registrations — the ``extra_flux_monitors=`` opt-in on the coax
    extractors passes caller-built
    entries here while the registered-monitor guard stays intact. ``sim``
    is still consulted for ``_freq_max``/``_domain``.
    """
    periodic = monitor_periodic_flags(sim, grid) if periodic is None else periodic
    axis_to_index = {"x": 0, "y": 1, "z": 2}
    from rfx.probes.flux_region import resolve_flux_region
    from rfx.boundaries.pec import resolve_wall_faces
    flux_monitors = []
    if entries is None:
        entries = getattr(sim, '_flux_monitors', [])
    for pe in entries:
        axis_idx = axis_to_index[pe.axis]
        plane_pos = [0.0, 0.0, 0.0]
        plane_pos[axis_idx] = pe.coordinate
        from rfx.measurement.plan import _index
        grid_index = _index(grid, tuple(plane_pos))[axis_idx]
        from rfx.measurement import default_frequency_grid
        freqs_arr = (
            pe.freqs
            if pe.freqs is not None
            else default_frequency_grid(sim._freq_max, pe.n_freqs)
        )
        tangential_axes = [a for a in range(3) if a != axis_idx]
        grid_ns = [grid.shape[a] for a in tangential_axes]
        region = resolve_flux_region(grid, pe, sim._domain)
        if region is not None:
            (lo1, hi1), (lo2, hi2) = region["cell_slices"]
            grid_index = region["normal_index"]
        else:
            lo1, hi1 = 0, grid_ns[0]
            lo2, hi2 = 0, grid_ns[1]
        flux_monitors.append(
            grid_flux_monitor(
                grid, axis=axis_idx, periodic=periodic,
                index=grid_index,
                freqs=freqs_arr,
                dft_total_steps=n_steps,
                dft_window=getattr(pe, 'dft_window', 'rect'),
                dft_window_alpha=getattr(pe, 'dft_window_alpha', 0.25),
                lo1=lo1, hi1=hi1, lo2=lo2, hi2=hi2,
                pmc_faces=resolve_wall_faces(grid, periodic)[1],
            )
        )
    return flux_monitors
