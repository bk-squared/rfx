"""Power waves of a resistive port, formed from its gap voltage and its drive.

The load of port ``j`` is a series voltage ``W_j`` behind ``R_j``. At the
mid-step time where the solver applies both, the resistor sees the average
``c V`` of the two neighbouring gap voltages, ``c = cos(pi f dt)``. Hence

    a_j = W_j / (2 sqrt(R_j c)),  b_i = (2 c V_i - W_i) / (2 sqrt(R_i c)),
    S_ij = 2 c (V_i / W_j) sqrt(R_j / R_i) - delta_ij.

``|a_j|^2 / 2`` is ``|W_j|^2 / (8 R_j c)``, the drive's available power up to ``1/c``. The port cell's own
displacement current and any element on the port's edge stay on the network
side, so S does not depend on where such an element is drawn.
"""
import jax.numpy as jnp
import numpy as np


class NoDriveRecord(ValueError):
    """A driven port without the samples of its source voltage."""


def mid_step_average(freqs, dt):
    """``cos(pi f dt)``: host float64 for concrete bins and dt, else traced."""
    from rfx.core.jax_utils import is_tracer
    if is_tracer(freqs) or is_tracer(dt):
        return jnp.cos(jnp.pi * jnp.ravel(jnp.asarray(freqs)) * dt)
    return np.cos(np.pi * np.asarray(freqs, dtype=np.float64).ravel() * float(dt))


def port_metadata(meta):
    """``(impedance, excite, source)`` of a uniform spec or a graded tuple."""
    if hasattr(meta, "impedance"):
        return meta.impedance, meta.excite, meta.source
    return meta[4], meta[7], meta[15]


def source_spectrum(source, freqs, dt, dtype):
    """H-clock drive DFT, signed as the gap voltage, zero within sum rounding.

    Use 8 accumulator epsilons times dt Σ|source|. A balanced 256-term
    dot has eight addition levels (4 eps to first order), compensated
    block addition costs another eps, and 3 eps allow for the phase and
    products. This estimates roundoff, not a bound on every backend's
    reduction order or on the error in a traced phase.
    """
    from rfx.measurement.dft import transform
    if source is None:
        raise NoDriveRecord(
            "Port S needs the source voltage of the driven port; this record does not carry it.")
    real = jnp.finfo(dtype).dtype
    samples = jnp.asarray(source, dtype=real)
    drive = -transform(samples, freqs, dt, "H").astype(dtype)
    rounding = 8 * jnp.finfo(real).eps * jnp.sum(jnp.abs(samples)) * jnp.asarray(dt, dtype=real)
    return jnp.where(jnp.abs(drive) <= rounding, 0, drive)


def power_wave_column(voltages, source, impedances, drive, average):
    """Column ``drive`` of S, ``(ports, frequencies)``; NaN where ``W`` is zero.

    ``voltages`` are the ports' whole-gap spectra on the E clock, ``source``
    the driven port's :func:`source_spectrum` over the same steps and
    ``average`` the bins' :func:`mid_step_average`. Host arrays stay on the host.
    """
    from rfx.core.scale import times_measured, wave_ratio
    host = all(isinstance(value, np.ndarray) for value in (voltages, source, average))
    xp = np if host else jnp
    voltages = xp.asarray(voltages)
    real = xp.real(voltages).dtype
    impedances = xp.asarray(impedances, dtype=real)
    scale = (2. * xp.asarray(average, dtype=real)[None, :]
             * xp.sqrt(impedances[drive] / impedances)[:, None])
    own = xp.asarray(np.arange(len(voltages)) == drive, dtype=real)[:, None]
    return times_measured(wave_ratio(voltages, source[None, :], xp=xp), scale, xp=xp) - own


def power_wave_matrix(voltages, sources, impedances, average):
    """S from one isolated drive per port: ``voltages[drive, receive, f]``, ``sources[drive, f]``."""
    columns = [power_wave_column(voltages[j], sources[j], impedances, j, average)
               for j in range(len(sources))]
    host = all(isinstance(column, np.ndarray) for column in columns)
    return (np if host else jnp).stack(columns, axis=1)


def incident_wave(meta, freqs, dt, dtype):
    """``a = W / (2 sqrt(R c))`` of a driven port, in sqrt(W) s."""
    impedance, _, source = port_metadata(meta)
    average = jnp.asarray(mid_step_average(freqs, dt), dtype=jnp.finfo(dtype).dtype)
    return source_spectrum(source, freqs, dt, dtype) / (2. * jnp.sqrt(impedance * average))
