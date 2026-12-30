"""Power-wave domain shared by waveguide scattering assemblers."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np

from rfx._traced_check import require_host_callbacks, traced_check
from rfx._warning_origin import user_stacklevel
from rfx.errors import AccuracyWarning, RfxWarning
from rfx.core.jax_utils import is_tracer
from rfx.core.scale import wave_ratio
from rfx.model.waveguide_modes import _compute_beta, _compute_mode_impedance, guided_dispersion, guided_wave_travels
from rfx.model.waveguide_planes import h_offsets, h_weights, longest_cell


def beta_beside(cfg, plane, shift):
    """The mode's phase constant on the cell beside E node ``plane`` on the side of ``shift``."""
    down, up = h_offsets(cfg, plane)
    beta = _compute_beta(cfg.freqs, cfg.f_cutoff, medium=cfg.medium, dt=cfg.dt, dx=2 * (up if shift > 0 else down))
    return jnp.where(power_wave_defined(cfg), beta, 0.)


def mode_impedance(cfg):
    """The mode's wave impedance, which is the same on every cell that carries the mode."""
    return _compute_mode_impedance(
        cfg.freqs, cfg.f_cutoff, cfg.mode_type, medium=cfg.medium, dt=cfg.dt, dx=longest_cell(cfg))


def current_samples(cfg, plane, freqs):
    """Half-cell phasors and their interpolated current, with the cosine resolved at the mesh edge."""
    def phase(half):
        dispersion = guided_dispersion(freqs, cfg.f_cutoff, medium=cfg.medium, dt=cfg.dt, dx=2 * half)
        angle = dispersion.beta.real * half
        cosine = dispersion.half_cos if dispersion.half_cos is not None else jnp.cos(angle)
        return cosine + 1j * jnp.sin(angle)

    below, above = h_weights(cfg, plane)
    down, up = map(phase, h_offsets(cfg, plane))
    return down, up, below * down + above * jnp.conj(up)


def averaged_current(cfg, plane):
    """What the mean of the two H planes beside E node ``plane`` reads of a wave going up the guide.

    In units of that wave's current at the node: cos(beta dx / 2) on equal cells.
    A wave going down reads minus the conjugate. Without a time step the
    impedance is that of the continuum, and so is this factor: 1.
    """
    if not is_tracer(cfg.dt) and cfg.dt <= 0.0:
        return jnp.ones(jnp.shape(cfg.freqs), jnp.result_type(float, 1j))
    _, _, factor = current_samples(cfg, plane, cfg.freqs)
    return jnp.where(power_wave_defined(cfg), factor, 1.)


def modal_waves(cfg, voltage, current, plane):
    """The waves going up and down the guide at E node ``plane``, from the spectra recorded there.

    Each is the wave's voltage times the root of what the averaged current
    reads of it, so that |wave|^2 / Z is its power on cells of any size: of
    two planes with the same power, the one on longer cells has the larger voltage.
    """
    factor = averaged_current(cfg, plane)
    defined = power_wave_defined(cfg)
    voltage = jnp.where(defined, voltage, 0.)
    drop = jnp.where(defined, current, 0.) * jnp.where(defined, mode_impedance(cfg), 1.)
    both = 2 * jnp.sqrt(factor.real)
    return (jnp.conj(factor) * voltage + drop) / both, (factor * voltage - drop) / both


def driven_waveguide_indices(ports, *, amplitude_field="amplitude"):
    """Only a declared, concrete zero amplitude makes a port undriven."""
    amplitudes = (getattr(port, amplitude_field) for port in ports)
    return [i for i, amplitude in enumerate(amplitudes)
            if is_tracer(amplitude) or amplitude != 0.0]


class WaveguideCutoffWarning(RfxWarning):
    """A requested scattering channel has no propagating power wave."""


def power_wave_defined(cfg):
    """A mode carries a power wave above its cutoff on this time step and where the longest cell it crosses carries it."""
    return guided_wave_travels(cfg.freqs, cfg.f_cutoff, medium=cfg.medium, dt=cfg.dt, dx=longest_cell(cfg))


def power_wave_pair(receiving, driving):
    return power_wave_defined(receiving) & power_wave_defined(driving)


def finite_wave_ratio(numerator, denominator, defined, *, xp=jnp):
    """Divide where a power wave is defined; 0 elsewhere, NaN without an incident wave."""
    return wave_ratio(xp.where(defined, numerator, 0), xp.where(defined, denominator, 1), xp=xp)


def mask_power_wave(value, defined, *, xp=jnp):
    return xp.where(defined, value, xp.nan)


def wave_launched(incident, defined, *, xp=jnp):
    """Where a power wave is defined and an incident one was measured."""
    return defined & xp.isfinite(finite_wave_ratio(incident, incident, defined, xp=xp))


def flux_scattering(magnitude, outgoing, incident, defined, *, xp=jnp):
    """A transmitted entry: a magnitude from power fluxes with the phase of ``outgoing / incident``.

    NaN where no incident wave was measured, on every mesh. An outgoing wave of
    zero has no phase and takes 0.
    """
    ratio = finite_wave_ratio(outgoing, incident, defined, xp=xp)
    present = wave_launched(incident, defined, xp=xp) & xp.isfinite(ratio) & xp.isfinite(magnitude)
    phase = xp.angle(xp.where(present & (xp.abs(ratio) > 0), ratio, 1))
    return mask_power_wave(xp.where(present, magnitude, 0) * xp.exp(1j * phase), present, xp=xp)


REFLECTION_FROM_POWER = 0.03


def flux_reflection(power, change, incident, defined, *, xp=jnp):
    """A reflected entry: the size from the power, the phase from ``change / incident``.

    ``change`` is the wave leaving the driven port less the one of the
    reference run, which holds the port's own reflection; ``power`` is the
    reflected over the incident power. A power near zero carries neither a
    slope nor digits, so well below ``REFLECTION_FROM_POWER`` in ``|S|`` the
    size is that of the wave as well. Size and phase stay one complex product:
    formed apart, S has no slope at an exact match.
    """
    wave = finite_wave_ratio(change, incident, defined, xp=xp)
    present = wave_launched(incident, defined, xp=xp) & xp.isfinite(wave) & xp.isfinite(power)
    wave, power = xp.where(present, wave, 0), xp.abs(xp.where(present, power, 0))
    size2 = wave.real ** 2 + wave.imag ** 2
    floor = REFLECTION_FROM_POWER ** 4
    return mask_power_wave(wave * xp.sqrt((floor + size2 * power) / (size2 ** 2 + floor)), present, xp=xp)


def _same_mode(a, b):
    """Equal wave impedances, known before the run; a traced cutoff is never taken as equal."""
    if is_tracer(a.f_cutoff) or is_tracer(b.f_cutoff):
        return False
    return (a.mode_type, a.f_cutoff, a.medium) == (b.mode_type, b.f_cutoff, b.medium)


def between_modes(receiving, driving, defined):
    """Ratio of two modes' voltage waves times this is their power-wave ratio; 1 where not ``defined``."""
    zi, zj = mode_impedance(receiving), mode_impedance(driving)
    return jnp.sqrt(finite_wave_ratio(zj, zi, defined) + jnp.where(defined, 0, 1))


def power_wave_ratio(numerator, denominator, receiving, driving, *, xp=jnp):
    """Power-wave ratio of two modes' voltage waves; NaN where either mode carries no power."""
    defined = power_wave_pair(receiving, driving)
    ratio = finite_wave_ratio(numerator, denominator, defined, xp=xp)
    if not _same_mode(receiving, driving):
        ratio = ratio * xp.asarray(between_modes(receiving, driving, defined))
    return mask_power_wave(ratio, defined, xp=xp)


def warn_other_modes(cfgs, names):
    """Name the ports where a mode beside the driven one travels at a requested frequency.

    ``normalize="flux"`` takes |S| from the whole power through a port's plane, that of every mode.
    """
    from rfx.measurement.waveguide_s import _mode_indices_from_config, port_light_speed

    for cfg, name in zip(cfgs, names):
        if is_tracer(cfg.freqs) or is_tracer(cfg.f_cutoff):
            continue
        top, own = float(np.max(np.asarray(cfg.freqs))), (cfg.mode_type, *_mode_indices_from_config(cfg))
        cutoffs = {}
        for m, n in np.ndindex(12, 12):
            for kind in ("TE", "TM") if m and n else ("TE",) if m or n else ():
                cutoffs[kind, m, n] = 0.5 * port_light_speed(cfg) * float(np.hypot(m / cfg.a, n / cfg.b))
        others = {key: f for key, f in cutoffs.items() if f < top and key != own}
        if not others:
            continue
        (kind, m, n), first = min(others.items(), key=lambda item: item[1])
        needed = max(2, sum(f <= cutoffs[own] for f in cutoffs.values()))
        warnings.warn(AccuracyWarning(
            f"compute_waveguide_s_matrix(normalize='flux') takes |S| from the whole power through a port's plane. At "
            f"port {name!r} {kind}{m}{n} travels as well as {own[0]}{own[1]}{own[2]}, from {first / 1e9:.4g} GHz: above "
            "that, power the device puts into it is counted as that of the port's own mode. Give the ports "
            f"n_modes={needed} to have S mode by mode, lowest cutoff first, or read the wave of the port's own mode with "
            "normalize=False (normalize=True on a graded mesh)."), stacklevel=user_stacklevel())


def warn_power_waves(cfgs, *, port_indices=None):
    """One notice per extraction call, listing all undefined channels/bins."""
    from rfx.measurement.waveguide_s import _mode_indices_from_config

    cfgs = tuple(cfgs)
    indices = range(len(cfgs)) if port_indices is None else port_indices
    labels = [
        f"port {i}, {cfg.mode_type}{''.join(map(str, _mode_indices_from_config(cfg)))}"
        for i, cfg in zip(indices, cfgs)
    ]
    masks = tuple(power_wave_defined(cfg) for cfg in cfgs)
    freqs = tuple(cfg.freqs for cfg in cfgs)

    def emit(masks, freqs):
        rows = []
        for label, defined, bins in zip(labels, masks, freqs):
            bad = np.flatnonzero(~np.asarray(defined))
            if bad.size:
                rows.append(f"{label}: bins {bad.tolist()} ({np.asarray(bins)[bad].tolist()} Hz)")
        if rows:
            warnings.warn(
                "Waveguide S entries set to NaN: at or below cutoff or at or above the mesh limit, no power wave; " + "; ".join(rows),
                WaveguideCutoffWarning, stacklevel=user_stacklevel(),
            )

    if any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves((masks, freqs))):
        try:
            require_host_callbacks("waveguide S", "below-cutoff notice")
        except (NotImplementedError, RuntimeError):
            warnings.warn(
                "Waveguide S: an entry whose mode is outside its propagation band is NaN; this backend "
                "cannot list those ports and bins inside compiled code",
                WaveguideCutoffWarning, stacklevel=user_stacklevel())
            return
    traced_check("waveguide S", "below-cutoff notice", emit, masks, freqs)
