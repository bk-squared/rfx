"""The line mode of a wire port, solved on the realized section at its reference plane."""

from dataclasses import replace
from functools import partial
from typing import Any, NamedTuple, cast
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from rfx._traced_check import traced_check
from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxUnsupported
from rfx.measurement._msl_section_model import _Capture, _Place
from rfx.measurement.msl_planes import readable_values
from rfx.measurement.msl_mode_reader import _finite_mode, _section_key, resolved_frequencies
from rfx.measurement.msl_section_reference import section_reference


class WireLine(NamedTuple):
    """Impedance and propagation constant of a port's line per bin, and the bins where the mode was found."""
    impedance: Any
    wavenumber: Any
    found: Any


class _WireSection(_Capture):
    """The realized operands of the section at one wire port's near reference plane."""

    def __init__(self, sim, spec):
        super().__init__(sim, (), (), ())
        self.spec, self.allow_vi = spec, True

    def places(self, grid, edges, periodic):
        spec = self.spec
        width = 3 - spec.line_axis - spec.comp_axis
        legs = {spec.u_axis: (spec.u_lo_leg + 1, spec.u_hi_leg), spec.v_axis: (spec.v_lo_leg + 1, spec.v_hi_leg)}
        if spec.comp_axis != 2:
            raise RfxUnsupported("the section solve takes the height along z only")
        below = spec.current_sign < 0
        if (legs[2][1] != spec.e_lo) if below else (legs[2][0] != spec.e_hi):
            raise RfxUnsupported("the strip's box does not end the port's gap")
        if periodic[width] or periodic[2]:
            raise RfxUnsupported("the section is periodic")
        walls = [face for face in self.sim._boundary_spec.pmc_faces() if face[0] == 'z']
        if walls:
            raise RfxUnsupported(f"a magnetic wall closes the section at {' and '.join(sorted(walls))}")
        across = legs[width]
        span = dict(prop_axis='xyz'[spec.line_axis], width_axis='xyz'[width], normal_axis='z', sign=spec.outboard_sign,
                    prop_idx=spec.line_axis, width_idx=width, normal_idx=2, w_lo=across[0], w_hi=across[1],
                    w_centre=spec.third_index, w_substrate=spec.third_index, n_lo=spec.e_lo, n_hi=spec.e_hi, half=None,
                    strip_below=below)
        plane = spec.plane_index
        yield _Place(None, span, plane, plane, plane, (plane,), (plane - 1, plane), lambda: legs[2], lambda: 0.)


def _refuse_occupied(port, occupied):
    if np.any(occupied):
        raise RfxUnsupported(
            f"reference_plane_cells: pec_occupancy_override puts conductor on the section of the line of port {port} at "
            "its reference plane, and a compiled call cannot choose the reading of the line by that. Keep the conductor "
            "off that plane, move the plane, or call without jax.jit.")


def _on_plane(spec, region):
    """Whether a design region holds cells beside the near plane."""
    low, high = region.bounds[2 * spec.line_axis:2 * spec.line_axis + 2]
    return low <= spec.plane_index and high >= spec.plane_index


def _with_design_medium(materials, design_box):
    """The cells with the medium of the design region written in, as the step uses it."""
    from rfx.model.overrides import with_design_region, with_region_values

    if isinstance(design_box.sigma, (tuple, list)):
        raise RfxUnsupported("the design box gives a conductivity per edge")
    return with_region_values(with_design_region(materials, design_box), design_box.bounds, sigma=design_box.sigma)


def _edge_factors(section, spec, grid, occupancy, periodic):
    """The factors by which the step multiplies the edges of the section, 1 on metal, and whether any is not 1."""
    from rfx.model.occupancy import build_edge_keep

    axes = section.span['prop_idx'], section.span['width_idx'], 2
    keep = build_edge_keep(occupancy, periodic=periodic, shape=grid.shape)
    k = jnp.stack([jnp.transpose(keep[c], axes)[spec.plane_index] for c in axes])
    k = jnp.where(section.pec, 1., k)
    return k, jnp.any(jax.lax.stop_gradient(k) != 1)


def _with_occupancy(section, port, k, occupied):
    """The section with the slope of its edges by the conductor occupancy, which must be empty here.

    The step multiplies an edge by ``k`` after its update. That is the update with ``a (1/k - 1)`` added to the
    conductivity and ``dt/2`` times as much to the permittivity, where ``a = eps/dt + sigma/2``.
    """
    from rfx.core.yee import EPS_0

    known = readable_values(occupied)
    if known is None:
        traced_check("wire reference planes", "conductor occupancy on the section", _refuse_occupied, port, occupied)
    elif np.any(known):
        raise RfxUnsupported("conductor occupancy lies on the section")
    if not is_tracer(k):
        return section
    added = (EPS_0 * section.eps / section.dt + section.sigma / 2) * (1 / jnp.where(occupied, 1., k) - 1)
    return replace(section, sigma=section.sigma + added, eps=section.eps + added * section.dt / (2 * EPS_0))


def _section_at(sim, product, spec, occupancy, design_box, design_occupancy):
    if design_occupancy is not None and _on_plane(spec, design_occupancy):
        raise RfxUnsupported("the design box of the conductor occupancy lies on the section")
    if design_box is not None and _on_plane(spec, design_box):
        product = replace(product, materials=_with_design_medium(product.materials, design_box))
    capture = _WireSection(sim, spec)
    capture.realize_poles(product)
    with jax.ensure_compile_time_eval():
        capture.finish(product)
        section = cast(list, capture.sections)[0]
        if occupancy is None:
            return section
        factors = _edge_factors(section, spec, product.grid, occupancy, sim._periodic_flags())
    return _with_occupancy(section, spec.port_index, *factors)


def wire_sections(sim, product, specs, declined=(), *, occupancy=None, design_box=None, design_occupancy=None):
    """``{port: section}`` for every port with reference planes, or the reason why there is none."""
    reasons = [name for name, given in declined if given]
    if sim._stencil_order == 4:
        reasons.append("stencil_order=4")
    if occupancy is not None and sim._pec_occupancy_model == "kottke":
        reasons.append("pec_occupancy_model='kottke'")
    sections: dict = {}
    for spec in specs:
        if spec.plane_slot:
            continue
        if reasons:
            sections[spec.port_index] = "the section solve does not take " + ", ".join(reasons)
            continue
        try:
            sections[spec.port_index] = _section_at(sim, product, spec, occupancy, design_box, design_occupancy)
        except RfxUnsupported as exc:
            sections[spec.port_index] = getattr(exc, "remedy", str(exc)).replace("the first probe", "the near plane")
    return sections


def _tell(port, reason):
    from rfx._warning_origin import user_stacklevel
    from rfx.errors import AccuracyWarning
    warnings.warn(
        f"reference-plane port {port}: its line impedance is measured from the two planes, not solved on the line's "
        f"section ({reason}). Where the middle of the planes is a whole number of quarter wavelengths from a total "
        "reflection that measurement fails and the phase of S is wrong; run again with another reference_plane_cells "
        "and compare the complex S.", AccuracyWarning, stacklevel=user_stacklevel())


def _tell_missing(port, frequencies, failures, found):
    missing = ~np.asarray(found)
    if missing.any():
        at = frequencies[np.nonzero(missing)[-1]] / 1e9
        _tell(port, f"no mode at {at.min():.4g} to {at.max():.4g} GHz, {len(set(at))} of {len(frequencies)} frequencies: "
                    f"{next(iter(failures.values()), 'too low for the solve')}")


def _solve_line(section, frequencies, failures):
    """The :class:`WireLine` of one section, or the reason why there is none; a bin without a mode adds to ``failures``."""
    bins = np.flatnonzero(resolved_frequencies([section], frequencies))
    if not len(bins):
        return "every frequency is too low for the solve"
    try:
        z, q, _, found = _finite_mode(section_reference(section, frequencies[bins], failures=failures), bins, len(frequencies))
    except RfxUnsupported as exc:
        return str(exc)
    return WireLine(z, q, found)


def solve_wire_lines(sections, frequencies):
    """``{port: WireLine}``; a port or a bin without a section mode is named and left to the two planes."""
    frequencies = np.asarray(frequencies, dtype=float)
    solved: dict = {}
    lines = {}
    for port, section in sections.items():
        if isinstance(section, str):
            _tell(port, section)
            continue
        key = _section_key(section) or port
        if key not in solved:
            failures: dict = {}
            solved[key] = _solve_line(section, frequencies, failures), failures
        line, failures = solved[key]
        if isinstance(line, str):
            _tell(port, line)
            continue
        lines[port] = line
        traced_check("wire reference planes", "line mode of each frequency",
                     partial(_tell_missing, port, frequencies, failures), line.found)
    return lines


def line_or_planes(line, planes, sign, measured, xp=np):
    """The solved impedance and wavenumber where the mode was found and those ``measured`` at the two planes elsewhere.

    Where the mode was found the measurement reads a matched line in place of ``planes``, ``(V, I)`` at the near and
    the far one, so that a reading that is not used is neither judged nor part of a derivative.
    """
    z, q, found = line
    if not is_tracer(found) and np.all(found):
        return xp.asarray(z), xp.asarray(q)
    ahead = 1., sign, np.exp(-.5j), sign * np.exp(-.5j)
    kept = (xp.where(found, xp.asarray(one, dtype=value.dtype), value) for one, value in zip(ahead, planes))
    return tuple(xp.where(found, a, b) for a, b in zip((z, q), measured(*kept)))
