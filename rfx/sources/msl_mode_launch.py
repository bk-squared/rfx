"""Two outgoing microstrip waves from one transverse electric current sheet."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.core.yee import e_update_coeffs
from rfx.errors import RfxUnsupported
from rfx.grid import C0
from rfx.measurement._msl_section_masks import electric_keep
from rfx.measurement.msl_section_reference import require_section_boundaries, section_reference
from rfx.model.msl_stamp import launch_lags, launch_waves
from rfx.sources.port_drive import drive_samples


class ModeSheet(NamedTuple):
    """A table column carried entirely by its two transverse edge arrays."""

    i: int
    j: int
    k: int
    component: str
    waveform: object
    rows: tuple
    plane_axis: int


def rear_depth(grid, entry):
    side = "lo" if entry.direction[0] == "+" else "hi"
    return int(getattr(grid, f"pad_{entry.direction[1]}_{side}"))


def defer_launch(sources, sim, product, entry, n_steps, *, occupancy=None, designs=()):
    """Admit the unmodified line and resolve the sheet after all material updates."""
    from rfx.model.line_port_mesh import traced_line_axes
    from rfx._traced_refusal import TracedStructureRefusal

    require_section_boundaries(sim, launch=True)
    if sim._tfsf is not None:
        raise RfxUnsupported("mode='eigenmode' cannot share a simulation with TFSF. Remove TFSF.")
    if sim._mode != "3d":
        raise RfxUnsupported("mode='eigenmode' requires a 3D microstrip section.")
    if axes := traced_line_axes(sim):
        raise TracedStructureRefusal(
            "mode='eigenmode' requires fixed mesh widths. Keep " +
            ", ".join(f"d{axis}_profile" for axis in axes) + " fixed.")
    if not rear_depth(product.grid, entry):
        raise RfxUnsupported("mode='eigenmode' requires an absorber behind the feed. "
                             "Use CPML and extend the strip and substrate to the domain edge.")
    if occupancy is not None or any(spec is not None for spec in designs):
        from rfx.sources.msl_port import msl_cross_section_span, msl_port_from_entry
        span = msl_cross_section_span(product.grid, msl_port_from_entry(entry))
        axis, feed = span["prop_idx"], span["i_feed"]
        lo, hi = (0, feed + 1) if span["sign"] > 0 else (feed - 1, product.grid.shape[axis])
        for name, spec in zip(("design_box", "design_occupancy"), designs):
            if spec is not None and spec.bounds[2 * axis] < hi and spec.bounds[2 * axis + 1] > lo:
                raise RfxUnsupported(f"mode='eigenmode' requires {name} clear of the feed and rear line.")
        if is_tracer(occupancy):
            raise TracedStructureRefusal("mode='eigenmode' requires a fixed pec_occupancy_override.")
        if occupancy is not None and np.any(np.moveaxis(np.asarray(occupancy), axis, 0)[lo:hi]):
            raise RfxUnsupported("Keep pec_occupancy_override off the eigenmode feed and rear line.")
    sources.defer(_launch, sim, product, entry, n_steps)


def above_band_peak(waveform, freq_max, dt):
    """Largest value of the part of a waveform above 1.1 ``freq_max``, over its own largest value.

    The sheet's current is fitted up to ``freq_max``. The part above comes from a windowed low-pass of 32 periods, which
    leaves a tone at ``freq_max`` whole. It is read only where the window lies in the samples, so a drive that is still
    on at the last sample does not count as switched off. The samples cover 200 periods, or a pulse to 6 widths past
    its centre. They stand at steps of the run, so a table read at the nearest step is judged as the run applies it.
    """
    step = dt * max(1, round(1 / (64 * freq_max * dt)))
    reach = int(np.ceil(16 / (freq_max * step)))
    end = 200 / freq_max
    if getattr(waveform, "tau", None) is not None and getattr(waveform, "t0", None) is not None:
        end = max(end, float(waveform.t0) + 6 * float(waveform.tau))
    with jax.ensure_compile_time_eval():
        samples = drive_samples(waveform, step, int(np.ceil(end / step)) + reach, jnp.float32)
    if is_tracer(samples):
        return None
    from scipy.signal import oaconvolve
    samples = np.asarray(samples, dtype=float)
    peak = np.max(np.abs(samples))
    if not peak > 0:
        return 0.
    low = np.sinc(2.2 * freq_max * step * np.arange(-reach, reach + 1)) * np.blackman(2 * reach + 1)
    kept = oaconvolve(np.concatenate((np.zeros(reach), samples)), low / low.sum(), "valid")
    return float(np.max(np.abs(samples[:len(kept)] - kept)) / peak)


def _sheet_current(section, frequencies, sigma=None):
    """Transverse current of the sheet per volt of the outgoing wave, at each frequency."""
    _, q, mode = section_reference(section, frequencies, sigma=sigma)
    scale = (2 * jnp.cos(q * section.ds / 2) / section.ds)[:, None, None]
    keep = electric_keep(section.pec)
    return jnp.stack((-scale * mode[:, 3] * keep[1], scale * mode[:, 2] * keep[2]), axis=1)


def _patterns(section, freq_max):
    """Real currents for the waveform and for its change over each delay of ``launch_waves``.

    A current that ends on no conductor leaves charge, and the field of that charge grows as 1/f. The line's current at
    zero frequency leaves none, so only its size is fitted to the waveform itself. What differs from its shape is fitted
    to the changes alone, which vanish at zero frequency. The mode solver does not converge when a wavelength holds
    many more than 6e4 cells, so the current at zero is extrapolated from two low frequencies: its real part departs from
    it as f squared.
    """
    frequencies = np.linspace(freq_max / 20, freq_max, 20)
    cell = min(section.ds, *(np.min(width) for width in section.widths))
    lowest = np.clip(C0 / (6e4 * cell), freq_max / 500, freq_max / 20)
    low = _sheet_current(section, lowest * np.array([1, 2]), sigma=jnp.zeros_like(section.eps)).real
    static = (4 * low[0] - low[1]) / 3
    static = static.ravel() / jnp.linalg.norm(static)
    current = _sheet_current(section, frequencies)
    shape = current.shape[1:]
    current = current.reshape(len(frequencies), -1)
    size = current @ static
    half = np.pi * frequencies[:, None] * section.dt * launch_lags(section.dt, freq_max)
    changes = 2 * np.sin(half) ** 2 + 1j * np.sin(2 * half)

    def fitted(terms, values, weight=1.):
        design, target = weight * terms, weight * values
        solve = np.linalg.pinv(np.concatenate((design.real, design.imag)))
        return jnp.asarray(solve, dtype=static.dtype) @ jnp.concatenate((target.real, target.imag))

    sizes = fitted(np.concatenate((np.ones_like(changes[:, :1]), changes), axis=1), size[:, None])
    others = fitted(changes, current - size[:, None] * static, 1 + freq_max / (10 * frequencies[:, None]))
    return (sizes * static).at[1:].add(others).reshape(-1, *shape)


def _rows(section, patterns):
    """Restrict a whole mode to the physical side of a magnetic wall."""
    span = section.span
    keep = electric_keep(section.pec)
    for c, axis in ((1, span["width_idx"]), (2, 2)):
        start, stop = 0, len(keep[c])
        middle = stop // 2
        if section.half == "lo":
            start = middle
        elif section.half == "hi":
            stop = middle + int(c == 2)
        w, z = np.nonzero(keep[c, start:stop])
        cells = np.empty((len(w), 3), dtype=np.int32)
        cells[:, span["prop_idx"]] = span["i_feed"]
        cells[:, span["width_idx"]] = w
        cells[:, 2] = z
        cb = e_update_coeffs(section.eps[c], section.sigma[c], section.dt)[1]
        yield "e" + "xyz"[axis], cells, -cb[w + start, z] * patterns[:, c - 1, w + start, z]


def _launch(sim, product, entry, n_steps, *, materials):
    from rfx._internal._precision import resolve_coefficient_dtype
    from rfx.measurement._msl_section_model import feed_section
    from rfx.measurement._msl_section_solve import static_conductors

    if materials.components.tensor is not None:
        raise RfxUnsupported("mode='eigenmode' needs a Yee section without conformal PEC or tensor smoothing.")
    section = feed_section(sim, product, entry, materials)
    if not entry.excite:
        static_conductors(section)
        return []
    rows = tuple(_rows(section, _patterns(section, sim._freq_max)))
    samples = drive_samples(entry.waveform, section.dt, n_steps, resolve_coefficient_dtype(sim._precision))
    waves = launch_waves(samples, section.dt, sim._freq_max)
    i, j, k = map(int, rows[1][1][0])
    return [ModeSheet(i, j, k, "ez", wave, tuple((name, cells, a[order]) for name, cells, a in rows),
                      section.span["prop_idx"]) for order, wave in enumerate(waves)]


def source_metadata(sources):
    """A sheet has no unit-weight point injection at its table owner."""
    return [(s[0], s[1], s[2], None if isinstance(s, ModeSheet) else s[3]) for s in sources]


def sheet_columns(sources):
    """Keep the time table independent of the number of driven edges."""
    return tuple((i, *row) for i, src in enumerate(sources) if isinstance(src, ModeSheet) for row in src.rows)
