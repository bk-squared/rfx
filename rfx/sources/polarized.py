"""The two component waveforms of a polarized point source."""

import cmath
import dataclasses
import math

import jax.numpy as jnp

from rfx.sources.sources import CustomWaveform, CWSource, GaussianPulse, ModulatedGaussian

_JONES = {"circular": (1.0, -1j), "rhcp": (1.0, -1j), "lhcp": (1.0, 1j), "slant45": (1.0, 1.0)}
_CARRIER = (ModulatedGaussian, CWSource)


def _weighted(waveform, weight, polarization):
    if weight.imag == 0:
        scale = float(weight.real)
        if isinstance(waveform, (GaussianPulse, *_CARRIER)):
            return dataclasses.replace(waveform, amplitude=waveform.amplitude * scale)
        return CustomWaveform(func=lambda t: scale * waveform(t))
    if not isinstance(waveform, _CARRIER):
        raise ValueError(
            f"polarization={polarization!r} shifts the phase of a carrier, and "
            f"{type(waveform).__name__} has none. Pass a ModulatedGaussian or a CWSource, or call "
            "add_source on 'ex' and on 'ey' with your own two waveforms.")
    amplitude, phase = waveform.amplitude * abs(weight), cmath.phase(weight)
    return CustomWaveform(func=lambda t: amplitude * waveform.envelope(t)
                          * jnp.sin(2.0 * jnp.pi * waveform.f0 * t + phase))


def polarized_components(polarization, waveform, default_f0):
    """Return ``(component, waveform)`` pairs for a name or an ``(Ex, Ey)`` pair of weights.

    Each waveform is the caller's times its weight, normalized so that the
    squared magnitudes sum to one. The phase of a complex weight is added to the
    carrier's, under the same envelope, so ``Ey / Ex`` is the ratio of the weights
    with rfx's ``exp(-j 2 pi f t)`` transform. A weight below 1e-15 of the pair is
    the rounding of a cosine or sine and gives no source. A ``ModulatedGaussian`` of bandwidth B
    adds about ``exp(-4 f / (f0 B**2))`` to each component, its image at -f0.
    """
    if isinstance(polarization, str):
        if polarization in ("ex", "ey", "ez"):
            weights = {polarization: 1.0 + 0j}
        elif polarization in _JONES:
            weights = dict(zip(("ex", "ey"), map(complex, _JONES[polarization])))
        else:
            raise ValueError(f"Unknown polarization: {polarization!r}")
    else:
        pair = tuple(map(complex, polarization))
        if len(pair) != 2:
            raise ValueError(f"polarization needs two weights (Ex, Ey), got {len(pair)}")
        weights = dict(zip(("ex", "ey"), pair))
    norm = math.hypot(*map(abs, weights.values()))
    if norm < 1e-30:
        raise ValueError("Jones vector magnitude is zero")
    weights = {c: w / norm for c, w in weights.items() if abs(w / norm) > 1e-15}
    if all(abs(w.imag) < 1e-10 * abs(w) for w in weights.values()):
        weights = {c: complex(w.real) for c, w in weights.items()}
    if waveform is None:
        waveform = (ModulatedGaussian(f0=default_f0, bandwidth=0.5) if any(w.imag for w in weights.values())
                    else GaussianPulse(f0=default_f0, bandwidth=0.8))
    if list(weights.values()) == [1.0]:
        return [(component, waveform) for component in weights]
    return [(c, _weighted(waveform, w, polarization)) for c, w in weights.items()]
