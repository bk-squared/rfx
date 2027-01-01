"""Complex transmission and reflection of a slab, from a run with it and a run without it."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np

from rfx._traced_check import traced_check
from rfx.core.jax_utils import is_tracer
from rfx.grid import C0

_PLANE_FIELDS = ("component", "axis", "index", "region", "total_steps", "window", "window_alpha", "tilt")
_REFERENCE_TOL = 1e-2
_DIRECTION_FLOOR = .5


class SlabCoefficients(NamedTuple):
    """Complex coefficients per frequency, time convention e^{+jωt}.

    ``transmission`` is the insertion coefficient: the field behind the slab over the field at the
    same place with the slab taken away. ``-angle(transmission)`` is the insertion phase delay.
    ``reflection`` is the reflected over the incident field, both at the front face. Both compare the E
    component along the slab, so at an angle the TM reflection has the sign of the tangential E.
    ``angle_deg`` is the angle of incidence of each frequency, with the sign of the declared one.
    """
    freqs: jnp.ndarray
    transmission: jnp.ndarray
    reflection: jnp.ndarray
    angle_deg: np.ndarray


def _plane(result, name, run):
    planes = result.dft_planes or {}
    if name not in planes:
        raise ValueError(f"the {run} run has no DFT plane {name!r}; it has {sorted(planes)}")
    return planes[name]


def _pair(sample, reference, name):
    """The plane ``name`` of both runs, refused unless both describe the same record."""
    full, empty = _plane(sample, name, "slab"), _plane(reference, name, "reference")
    if any(is_tracer(k_t) for plane in (full, empty) for _, k_t in plane.tilt):
        raise NotImplementedError("slab_coefficients needs a concrete angle of incidence; this one is traced")
    if len(empty.tilt) > 1:
        raise NotImplementedError(
            "slab_coefficients reads one E component, so it takes phi_deg=0 only: at other azimuths the wave or what "
            "the structure makes of it can have two along the slab. Use phi_deg=0")
    for field in _PLANE_FIELDS:
        if getattr(full, field) != getattr(empty, field):
            raise ValueError(f"plane {name!r}: {field} is {getattr(full, field)} in the slab run and "
                             f"{getattr(empty, field)} in the reference run")
    if is_tracer(full.freqs) or is_tracer(empty.freqs):
        raise ValueError(f"plane {name!r}: its frequencies are traced. Inside jax.jit build the result there, or pass "
                         "only the accumulators through it")
    if full.accumulator.shape != empty.accumulator.shape or not np.array_equal(full.freqs, empty.freqs):
        raise ValueError(f"plane {name!r}: the two runs have different frequencies or plane shapes")
    if full.region is not None:
        raise ValueError(f"plane {name!r} is cropped; record the whole plane, one period of the structure")
    return full, empty


def _air_phase(freqs, dt, nodes, distance, across):
    """Phase a plane wave in air gathers from the first node over ``distance``, with the mesh's dispersion.

    ``across`` is ``sin(k_t d / 2) / d`` of the wave along the slab, zero at normal incidence."""
    cells = np.diff(nodes)[:, None]
    along = np.sqrt((np.sin(np.pi * freqs * dt) / (C0 * dt)) ** 2 - across ** 2)
    phase = np.cumsum(2 * np.arcsin(cells * along), axis=0)
    return np.array([np.interp(distance, nodes, np.r_[0., column]) for column in phase.T])


def _check_reference(names, freqs, phase):
    """The check that the reference run is one plane wave from the first plane to the second."""
    def check(*fields):
        planes = [np.asarray(f) for f in fields]
        first, second = (np.mean(f, axis=(1, 2), dtype=np.complex128) for f in planes)
        size = np.abs(first)
        even = [np.max(np.abs(f - m[:, None, None]), axis=(1, 2)) <= _REFERENCE_TOL * size
                for f, m in zip(planes, (first, second))]
        forward = np.abs(second * np.exp(1j * phase) - first) <= 2 * _REFERENCE_TOL * size
        good = (size > 0) & even[0] & even[1] & forward
        if not np.all(good):
            raise ValueError(
                f"the reference run is not one plane wave travelling from {names[0]!r} to {names[1]!r} at "
                f"{', '.join(f'{f:.4g}' for f in freqs[~good] / 1e9)} GHz. Use normal incidence or an oblique Bloch "
                "wave, planes of the E component it drives along the slab, air on both sides, "
                "both planes inside the total-field region, and frequencies the source drives. On a graded mesh "
                "also make the steps in cell size smaller or the cells finer: each step sends part of the wave back.")
    return check


def slab_coefficients(sample: Any, reference: Any, *, transmitted: str, reflected: str,
                      faces: tuple[float, float]) -> SlabCoefficients:
    """Complex T and R of a slab under a plane wave at normal or oblique incidence.

    ``sample`` and ``reference`` are the results of ``run()`` or ``forward()`` with the slab and
    without it, everything else equal, with air on both sides. The mesh may be graded along the
    wave, not across it. ``reflected`` and
    ``transmitted`` name DFT planes of the incident E component, the first before the slab and the
    second behind it, both inside the total-field region. ``faces`` holds the coordinates in metres
    of the slab's two faces, in either order; the phase of the reflection refers to the one the
    wave meets first.

    At an angle (``add_tfsf_source(angle_deg=...)`` with ``phi_deg=0``) record ``ez`` for TE in the xy plane,
    ``ey`` for TM in it (``polarization="p"``) and ``ey`` for TE in the xz plane. The run holds the wavenumber
    along the slab, so each frequency has its own angle, returned as ``angle_deg``; the declared angle is that
    of ``f0``. A frequency at or beyond grazing, every other ``phi_deg``, 90 and 180 among them, and a traced
    angle are refused.

    Both coefficients are averages over the plane with the phase of the incident wave taken off, the zeroth
    diffraction order of a periodic structure. The reflection is moved to the front face with the phase
    of the mesh's own cells, so the mesh's dispersion in air does not enter its phase. The small
    reflection where the cells along the wave change width stays in both coefficients, so keep the cells
    in front of the slab equal.

    A reference run that is not one plane wave travelling from ``reflected`` to ``transmitted`` is
    refused, also inside ``jax.jit``. So is a pair of planes too close to a multiple of half a
    wavelength apart, at every frequency asked, to tell the incident wave from one that comes back.
    The check does not see a returning wave below about 2 % of the incident one, or one present only
    at frequencies near such a multiple while others are asked too. Whether the two records hold the
    whole response is for each run's ``settling_witness`` to say.
    """
    full_r, empty_r = _pair(sample, reference, reflected)
    full_t, empty_t = _pair(sample, reference, transmitted)
    if (empty_r.component, empty_r.axis) != (empty_t.component, empty_t.axis) or not np.array_equal(
            empty_r.freqs, empty_t.freqs):
        raise ValueError(f"planes {reflected!r} and {transmitted!r} differ in component, axis or frequencies")
    axis = "xyz"[empty_r.axis]
    if empty_r.component not in {"e" + a for a in "xyz" if a != axis}:
        raise ValueError(f"the planes record {empty_r.component!r}; an E component along the plane is needed")
    for grid in (sample.grid, reference.grid):
        for a in "xyz":
            if is_tracer(grid.cells(a)):
                raise NotImplementedError(f"slab_coefficients needs concrete cells; those along {a} are traced")
            if a != axis and not grid.is_constant(a):
                raise NotImplementedError(f"slab_coefficients needs equal cells across the wave; those along {a} differ")
    if empty_r.index == empty_t.index:
        raise ValueError(f"planes {reflected!r} and {transmitted!r} lie on the same node")

    def positions(grid):
        step = 1 if empty_t.index > empty_r.index else -1
        return np.array([float(grid.node_of(axis, i)) for i in range(empty_r.index, empty_t.index + step, step)])

    if (sample.grid.shape != reference.grid.shape or sample.dt != reference.dt
            or any(not np.array_equal(sample.grid.cells(a), reference.grid.cells(a)) for a in "xyz" if a != axis)
            or not np.array_equal(positions(sample.grid), positions(reference.grid))):
        raise ValueError("the slab run and the reference run have different grids or time steps")
    nodes = positions(reference.grid)
    x_r, x_t = nodes[0], nodes[-1]
    nodes = np.abs(nodes - x_r)
    span, cell = nodes[-1], np.min(np.diff(nodes))
    front, back = sorted((float(face) - x_r) * np.sign(x_t - x_r) for face in faces)
    if not -1e-6 * cell <= front < back <= span + 1e-6 * cell:
        raise ValueError(f"the faces {tuple(faces)} m are not both between the planes at {x_r:g} m and {x_t:g} m")

    freqs, dt = np.asarray(empty_r.freqs, dtype=np.float64), float(reference.dt)
    k_t, across, untilt = 0., 0., 1.
    if empty_r.tilt:
        (tilted, k_t), = empty_r.tilt
        width = float(reference.grid.cells("xyz"[tilted])[0])
        across = np.sin(k_t * width / 2) / width
        dim = tilted - int(empty_r.axis < tilted)
        untilt = np.exp(1j * k_t * width * np.arange(empty_r.accumulator.shape[1 + dim]))
        untilt = jnp.asarray(untilt[:, None] if dim == 0 else untilt, empty_r.accumulator.dtype)
        grazing = (np.sin(np.pi * freqs * dt) / (C0 * dt) <= abs(across)) | (2 * np.pi * freqs <= abs(k_t) * C0)
        if np.any(grazing):
            raise ValueError(f"at {', '.join(f'{f:.4g}' for f in freqs[grazing] / 1e9)} GHz the wave runs along the "
                             f"slab or decays: this run holds the wavenumber along it, so only frequencies above "
                             f"{abs(k_t) * C0 / 2e9 / np.pi:.4g} GHz arrive at an angle below 90 degrees")
    to_front, whole = (_air_phase(freqs, dt, nodes, d, across) for d in (front, span))
    if np.all(np.abs(np.sin(whole)) < _DIRECTION_FLOOR):
        raise ValueError(f"the {span:g} m between {reflected!r} and {transmitted!r} are close to a multiple of half a "
                         "wavelength at every frequency asked, so the reference run cannot show whether a wave comes "
                         "back. Add a frequency or move one plane.")

    def field(plane):
        return plane.accumulator * untilt if plane.tilt else plane.accumulator

    traced_check("slab_coefficients", "reference run", _check_reference((reflected, transmitted), freqs, whole),
                 field(empty_r), field(empty_t))

    def mean(plane):
        return jnp.mean(field(plane), axis=(1, 2))

    inc_r, inc_t = mean(empty_r), mean(empty_t)
    return SlabCoefficients(empty_r.freqs, mean(full_t) / inc_t,
                            (mean(full_r) - inc_r) / inc_r * np.exp(2j * to_front),
                            np.degrees(np.arcsin(np.sign(x_t - x_r) * k_t * C0 / (2 * np.pi * freqs))) + 0.)
