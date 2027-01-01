"""Reciprocal microstrip waves on the realized Yee section."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxUnsupported
from rfx.measurement import _msl_section_model as model
from rfx.measurement._msl_section_mirror import whole_fields
from rfx.measurement.msl_section_reference import (
    require_section_boundaries,
    section_reference,
)


def _product(left, right, area):
    ew, ez, hw, hz = left
    fw, fz, gw, gz = right
    aw, az = area
    return jnp.sum(aw * (ew * gz - fw * hz) + az * (fz * hw - ez * gw), axis=(-2, -1))


def _wave_pair(mode, q, ds, area):
    """The unit-voltage waves both ways at E node i and H cell i, and their product: minus twice the power per volt squared."""
    ew, ez, hw, hz = mode
    phase = jnp.exp(-0.5j * q * ds)[..., None, None]
    forward = ew, ez, hw * phase, hz * phase
    backward = ew, ez, -hw / phase, -hz / phase
    return forward, backward, _product(forward, backward, area)


def power_scale(mode, z, q, ds, area):
    """The factor on a mode's voltage and current that makes their product the power the mode carries.

    The product has no conjugation, so the network of a reciprocal structure is symmetric, with loss as well.
    With loss it is the real power only nearly: 0.13 % off at 0.3 S/m in the board, up to 3.7 % at 3 S/m.
    Beside an absorber it is the power of the open line, with the part of the field that the absorber cuts off.
    """
    return jnp.sqrt(-_wave_pair(mode, q, ds, area)[2] * z / 2)


def modal_amplitudes(fields, mode, q, ds, area, sign):
    """Project all drives at E node i and H cell i, of length ``ds``, onto unit-voltage waves."""
    forward, backward, norm = _wave_pair(mode, q, ds, area)
    plus = _product(fields, backward, area) / norm
    minus = _product(forward, fields, area) / norm
    return (plus, minus) if sign > 0 else (minus, plus)


LEAST_STEP_PHASE = 1e-4


def resolved_frequencies(sections, frequencies):
    """Bins whose wave turns by ``LEAST_STEP_PHASE`` radian or more in one time step.

    The field equations hold the squared phase over a cell in air against one, so below this the mode is lost in
    double precision. A stable step is no longer than the light time of the smallest cell, so the phase over every cell
    is at least this one, and the step is the same number whether the mesh is traced or not.
    """
    step = max(float(section.dt) for section in sections)
    return 2 * np.pi * np.asarray(frequencies, dtype=float) * step >= LEAST_STEP_PHASE


def _section_key(section):
    """Bytes that decide the mode, or None while an operand is traced."""
    from jax.tree_util import tree_leaves

    span = [section.span[name] for name in ('width_axis', 'w_centre', 'w_lo', 'w_hi', 'n_lo', 'n_hi')]
    span.append(section.span.get('strip_below', False))
    operands = tree_leaves((section.eps, section.sigma, section.mu, section.ratios, section.widths, section.differences,
                            section.parameters, section.pec, section.conductor_edges, section.trace, section.ds, section.dt))
    if any(map(is_tracer, operands)):
        return None
    pads = [int(getattr(section.grid, f'pad_{axis}_{side}')) for axis in (span[0], 'z') for side in ('lo', 'hi')]
    return repr((span, pads)), *((np.shape(a), np.asarray(a).tobytes()) for a in operands)


def _finite_mode(modes, bins, count):
    """The mode at every one of ``count`` bins, a harmless one where it is missing, and where it was found."""
    z, q, fields = modes
    found = jnp.isfinite(z) & jnp.isfinite(q) & jnp.isfinite(fields).all(axis=(1, 2, 3))
    shape = (count, *fields.shape[1:])
    standin = jnp.zeros(shape, fields.dtype).at[:, 1:3].set(1.)

    def full(values, missing):
        kept = jnp.where(found.reshape((-1,) + (1,) * (values.ndim - 1)), values, missing[bins])
        return missing.at[bins].set(kept)

    return (full(z, jnp.ones(count, z.dtype)), full(q, jnp.zeros(count, q.dtype)), full(fields, standin),
            jnp.zeros(count, bool).at[bins].set(found))


def wave_areas(section, frequencies):
    """The cell areas of the product per bin, times the absorber's stretch ``s`` along the width and the height.

    The absorber divides each difference across it by ``s``. Only with this weight is the product of two solutions the
    same at every plane of the line, so that a mode is read free of every other field.
    """
    from rfx.measurement._msl_section_solve import absorber_transfer
    from rfx.model.graded_grid import e_node_dual_spacings

    def lengths(axis, magnetic):
        plain = section.widths[axis] if magnetic else e_node_dual_spacings(section.widths[axis])
        return jnp.stack([plain / (1 + absorber_transfer(section, f, axis, magnetic, jnp)) for f in frequencies])

    return (lengths(0, True)[:, :, None] * lengths(1, False)[:, None, :],
            lengths(0, False)[:, :, None] * lengths(1, True)[:, None, :])


def _port_waves(section, fields, reference, mode, frequencies):
    z, q, profile = mode
    area = wave_areas(section, frequencies)
    profile = jnp.moveaxis(profile, 1, 0)
    plus, minus = modal_amplitudes(fields, profile, q, section.plane_ds, area, section.span['sign'])
    power = power_scale(profile, z, q, section.plane_ds, area)
    scale = 2 * jnp.sqrt(reference)

    def waves(distance):
        ahead, back = plus * jnp.exp(1j * q * distance), minus * jnp.exp(-1j * q * distance)
        voltage, current = power * (ahead + back), power * (ahead - back) / z
        return (voltage + reference * current) / scale, (voltage - reference * current) / scale

    return *waves(section.offset), *waves(0.)


@dataclass
class DriveSolution:
    S: jnp.ndarray
    assembly: str | None
    condition: np.ndarray | None
    fallback_bins: list[int]


def solve_drives(solver, incident, reflected, ratios):
    """Use the per-drive ratio only where the simultaneous solve is undefined."""
    if isinstance(incident, list) and any(wave is None for drive in incident for wave in drive):
        return DriveSolution(ratios, None, None, [])
    solved, condition = solver(incident, reflected)
    usable = jnp.isfinite(solved).all(axis=(0, 1))
    scattering = jnp.where(usable, solved, ratios).astype(ratios.dtype)
    if condition is None:
        return DriveSolution(scattering, None, None, [])
    fallback_bins = np.flatnonzero(~np.asarray(usable)).tolist()
    assembly = "single_ratio_fallback" if fallback_bins else "multi_drive_solve"
    return DriveSolution(scattering, assembly, condition, fallback_bins)


def solve_by_bin(solver, mode, incident, reflected, ratios):
    """Solve the drives from the mode where it was found and from voltage and current elsewhere.

    The second result holds the voltage and current solve, with an isolated,
    matched network in its place where the mode was found, so that a reading
    that is not used enters no derivative.
    """
    modal = mode.drive_waves()
    recorded = tuple(jnp.asarray(value) for value in (incident, reflected, ratios))
    network = solve_drives(solver, *(jnp.where(mode.bins, a, b).astype(b.dtype) for a, b in zip(modal, recorded)))
    unused = jnp.eye(len(modal[0]), dtype=recorded[0].dtype)[..., None], 0., 0.
    return network, solve_drives(solver, *(jnp.where(mode.bins, a, b).astype(b.dtype) for a, b in zip(unused, recorded)))


@dataclass
class ModeWaves:
    """Waves ``[drive, port, bin]`` at the feed planes, and at the first probes. ``bins`` marks where every port has its mode."""
    incident: jnp.ndarray
    reflected: jnp.ndarray
    probe_incident: jnp.ndarray
    probe_reflected: jnp.ndarray
    impedance: jnp.ndarray
    gamma: jnp.ndarray
    bins: jnp.ndarray

    def drive_waves(self):
        """Return the drive matrices and the historical single-ratio backup."""
        from rfx.core.scale import wave_ratio

        index = jnp.arange(len(self.incident))
        drive = self.incident[index, index]
        ratios = wave_ratio(self.reflected, drive[:, None, :])
        return self.incident, self.reflected, jnp.swapaxes(ratios, 0, 1)


class MSLReader:
    """Share one excitation-free section and one mode per port and bin."""

    def __init__(self, sim, grid, entries, probes, stencils, *, drawn=None):
        self.grid, self.drawn = grid, drawn
        self.request = entries, probes, stencils
        self.sections = None
        self.reason = None
        self.names = []
        try:
            require_section_boundaries(sim)
        except RfxUnsupported as exc:
            self.reason = str(exc)

    def drive(self, variant, call, frequencies, **kwargs):
        if self.reason is not None:
            return call(**kwargs)
        from rfx.api._spec import _LineModePlaneEntry
        _, _, stencils = self.request
        names = []
        for p, stencil in enumerate(stencils):
            axis = stencil['axis']
            width = 'y' if axis == 'x' else 'x'
            components = 'e' + width, 'ez', 'h' + width, 'hz'
            region = (0, self.grid.shape['xyz'.index(width)], 0, self.grid.nz)
            port_names = []
            for component, role in zip(components, ('ew', 'ez', 'hw', 'hz'), strict=True):
                name = f'_msl_mode_{p}_{role}'
                variant.add_dft_plane_probe(axis=axis, coordinate=stencil['voltage_coordinate'],
                                            component=component, freqs=frequencies, name=name, region=region)
                variant._dft_planes[-1] = _LineModePlaneEntry(**vars(variant._dft_planes[-1]))
                port_names.append(name)
            names.append(port_names)
        self.names.append(names)
        if self.sections is not None:
            return call(**kwargs)
        result, sections = model.captured_call(variant, call, section_request=self.request,
                                               allow_vi=True, drawn=self.drawn, **kwargs)
        if isinstance(sections, str):
            self.reason = sections
        else:
            self.sections = sections
        return result

    def waves(self, records, frequencies, references):
        if self.reason is not None:
            return None
        if self.sections is None:
            raise RuntimeError("MSL waves requested before a drive was recorded")
        frequencies = np.asarray(frequencies, dtype=float)
        resolved = resolved_frequencies(self.sections, frequencies)
        if not resolved.any():
            self.reason = "msl_mode_low_frequency: every frequency is too low for the solve of the line mode"
            return None
        bins, count = np.flatnonzero(resolved), len(frequencies)
        solved: dict = {}
        failures: dict = {}
        ports, impedance, gamma, found = [], [], [], jnp.ones(count, bool)
        for p, section in enumerate(self.sections):
            key = _section_key(section) or p
            if key not in solved:
                solved[key] = _finite_mode(section_reference(section, frequencies[bins], failures=failures), bins, count)
            *mode, here = solved[key]
            found = found & here
            impedance.append(jnp.where(here, mode[0], jnp.nan))
            gamma.append(jnp.where(here, 1j * mode[1], jnp.nan))
            parity = 1 if section.span['prop_axis'] == 'x' else -1
            fields = []
            for names, (_, _, _, planes) in zip(self.names, records, strict=True):
                ew, ez, hw, hz = (planes[name].accumulator for name in names[p])
                fields.append((ew, ez, parity * hw, parity * hz))
            stacked = section.nominal_fields(tuple(jnp.stack(column) for column in zip(*fields, strict=True)))
            ports.append(_port_waves(section, whole_fields(section.half, stacked), references[p], mode, frequencies))
        if not is_tracer(found) and not np.any(found):
            self.reason = f"no frequency has a solved line mode: {next(iter(failures.values()), 'not finite')}"
            return None
        self.reason = self._partial(count, bins, failures, found)
        incident, reflected, ahead, back = (jnp.stack(wave, axis=1) for wave in zip(*ports, strict=True))
        return ModeWaves(incident, reflected, ahead, back, jnp.stack(impedance), jnp.stack(gamma), found)

    @staticmethod
    def _partial(count, bins, failures, found):
        """Why some bins are read from voltage and current, as far as this call can know it."""
        notes = []
        if len(bins) < count:
            notes.append(f"{count - len(bins)} too low for the solve of the line mode")
        if not is_tracer(found) and int(np.sum(~np.asarray(found)[bins])):
            notes.append(f"{int(np.sum(~np.asarray(found)[bins]))} without a mode ({next(iter(failures.values()), 'not finite')})")
        return f"voltage_current at some of {count} frequencies: " + "; ".join(notes) if notes else None
