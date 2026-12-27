"""Monitor admission and wavelet sources for the uniform spectral adjoint."""
import numpy as np
import jax.numpy as jnp

from rfx.boundaries.axes import absorbing_face_depths
from rfx.core.yee import MU_0, component_h_materials
from rfx.geometry.rasterize_grid import unpadded_high_walls
from rfx.measurement.adjoint_targets import ntff_face_slabs
from rfx.measurement.wavelet import (
    _checked_wavelet_coefficients, _wavelet_basis, _wavelet_sample,
)


def plane_slice(meta, shape):
    _, axis, index, _, region = meta
    transverse = [d for d in range(3) if d != axis]
    if region is None:
        region = (0, shape[transverse[0]], 0, shape[transverse[1]])
    out = [slice(region[0], region[1]), slice(region[2], region[3])]
    out.insert(axis, index)
    return tuple(out)


def monitor_frequencies(ctx):
    """Validate identical bins and every sampled edge, including NTFF halos."""
    bins = [np.asarray(m[3]) for m in ctx.dft_meta]
    slots = [plane_slice(m, ctx.grid.shape) for m in ctx.dft_meta]
    if ctx.use_ntff:
        bins.append(np.asarray(ctx.ntff.freqs))
        slots.extend(ntff_face_slabs(ctx.ntff))
    if not bins:
        raise NotImplementedError("gradient='adjoint' requires DFT monitors; time-domain objectives unsupported")
    for f in bins:
        if (f.ndim != 1 or not len(f) or not np.all(np.isfinite(f))
                or np.any(f <= 0) or np.any(f >= 0.5 / ctx.dt)
                or len(np.unique(f)) != len(f)):
            raise ValueError("gradient='adjoint' requires distinct positive sub-Nyquist bins")
    if any(not np.array_equal(f, bins[0]) for f in bins[1:]):
        if ctx.use_ntff:
            raise NotImplementedError(
                "gradient='adjoint' requires identical monitor frequency bins; "
                "NTFF boxes store bins as float32, so under float64 give DFT planes "
                "the float32-rounded values (np.asarray(freqs, np.float32))")
        raise NotImplementedError("gradient='adjoint' requires identical monitor frequency bins")
    pads = absorbing_face_depths(ctx.grid) if ctx.use_cpml else {}
    for slot in slots:
        for d, s in enumerate(slot):
            axis = "xyz"[d]
            start = max(2, pads.get(f"{axis}_lo", 0) + 1)
            stop = ctx.grid.shape[d] - max(2, pads.get(f"{axis}_hi", 0) + 1)
            lo, hi = (s.start, s.stop) if isinstance(s, slice) else (s, s + 1)
            if lo < start or hi > stop:
                raise NotImplementedError(
                    "gradient='adjoint' requires interior monitor region outside CPML/boundaries"
                    f". The {axis} samples [{lo}, {hi}) must fit in [{start}, {stop}).")
    return bins[0]


def magnetic_wavelet_hook(ctx, targets, freqs, length, dtype):
    """S_H = -Db b_H exp(-i omega dt/2), on the integer-step basis."""
    return adjoint_wavelet_sources(ctx, (), targets, freqs, length, dtype)[1]


def adjoint_wavelet_sources(ctx, electric, magnetic, freqs, length, dtype):
    """Prepare the E and H injections under one spectral accuracy check."""
    targets = [t for _, _, t in electric]
    if magnetic:
        half_step = jnp.asarray(np.exp(-1j * np.pi * np.asarray(freqs, np.float64) * ctx.dt),
                                jnp.result_type(dtype, jnp.complex64))
        targets.extend(t * half_step.reshape((-1,) + (1,) * (t.ndim - 1))
                       for _, _, t in magnetic)
    coefficients = _checked_wavelet_coefficients(freqs, ctx.dt, length, targets, dtype)
    electric_weights = [(name, slot, w)
                        for (name, slot, _), w in zip(electric, coefficients)]
    mu = (ctx.materials.components.mu_update if ctx.materials.components is not None
          else component_h_materials(ctx.materials, ctx.periodic,
                                     high_wall=unpadded_high_walls(ctx.grid)))
    weights = []
    for (name, slot, _), w in zip(magnetic, coefficients[len(electric):]):
        m = mu[("hx", "hy", "hz").index(name)]
        db = ctx.dt / (MU_0 * (m if jnp.ndim(m) == 0 else m[slot]))
        weights.append((name, slot, w, db))

    def inject(frame):
        basis = _wavelet_basis(freqs, ctx.dt, length, frame.step_idx, dtype)
        for name, slot, w, db in weights:
            value = _wavelet_sample(basis, w)
            increment = -db * value
            frame.st = frame.st._replace(**{
                name: getattr(frame.st, name).at[slot].add(increment.astype(dtype))})
    return electric_weights, inject
