"""Bloch-periodic field updates and Floquet source injection."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.yee import FDTDState


def apply_bloch_periodic_x(
    state: FDTDState,
    phase_x: jnp.ndarray,
) -> FDTDState:
    """Copy each field from one x face to the other, times a real phase factor.

    The fields are real, so only a real factor can be applied: +1 for a
    periodic boundary, -1 for a half-wave phase shift per cell. A factor with an
    imaginary part needs complex fields and is refused, and so is a traced
    complex factor, whose imaginary part cannot be read.

    Parameters
    ----------
    state : FDTDState
        Current field state.
    phase_x : scalar
        Bloch phase factor exp(j * kx * Lx).

    Returns
    -------
    Updated FDTDState with periodic x boundaries.
    """
    if jnp.iscomplexobj(phase_x):
        traced = isinstance(phase_x, jax.core.Tracer)
        if traced or np.any(np.abs(np.imag(phase_x)) > 4 * np.finfo(np.asarray(phase_x).dtype).eps * np.abs(phase_x)):
            given = "a traced complex value" if traced else f"{complex(phase_x):.6g}"
            raise NotImplementedError(
                f"apply_bloch_periodic_x(phase_x={given}): the fields are real, so the imaginary part of the Bloch "
                "phase would be dropped and the wrapped field scaled by cos(kx*Lx) instead of rotated. Pass a real "
                "factor (+1 or -1) with a real dtype under tracing. For an oblique wave on a periodic cell use Simulation.add_tfsf_source("
                "angle_deg=...), which steps complex fields.")
    phase_re = jnp.real(phase_x)

    def _wrap(f):
        f = f.at[0, :, :].set(f[-1, :, :] * phase_re)
        f = f.at[-1, :, :].set(f[0, :, :] * phase_re)
        return f

    return state._replace(
        ex=_wrap(state.ex),
        ey=_wrap(state.ey),
        ez=_wrap(state.ez),
        hx=_wrap(state.hx),
        hy=_wrap(state.hy),
        hz=_wrap(state.hz),
    )


def inject_floquet_source(
    state: FDTDState,
    port_index: int,
    axis: int,
    dt: float,
    dx: float,
    step: int,
    f0: float,
    bandwidth: float,
    amplitude: float,
    polarization: str = "te",
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    Lx: float = 0.0,
    Ly: float = 0.0,
) -> FDTDState:
    """Inject a Floquet plane-wave source at the port plane.

    Adds a spatially uniform Gaussian derivative pulse at normal incidence.
    A nonzero scan angle raises NotImplementedError before injection.

    Parameters
    ----------
    state : FDTDState
    port_index : int
        Grid index along the normal axis.
    axis : int
        Normal axis (0=x, 1=y, 2=z).
    dt, dx : float
        Timestep and cell size. The uniform pulse is independent of dx.
    step : int
        Current timestep index.
    f0 : float
        Center frequency (Hz).
    bandwidth : float
        Fractional bandwidth.
    amplitude : float
        Source amplitude (V/m).
    polarization : str
        "te" or "tm".
    theta_deg, phi_deg : float
        Static scan angles (degrees). Both must be zero.
    Lx, Ly : float
        Unit cell periods, unused at normal incidence.
    """
    if theta_deg != 0.0 or phi_deg != 0.0:
        raise NotImplementedError(
            "inject_floquet_source supports only normal incidence "
            "(theta_deg=0, phi_deg=0)."
        )

    t = step * dt
    tau = 1.0 / (f0 * bandwidth * jnp.pi)
    t0 = 3.0 * tau

    arg = (t - t0) / tau
    pulse = amplitude * (-2.0 * arg) * jnp.exp(-(arg ** 2))

    if axis == 2:
        if polarization == "te":
            field = state.ex
            field = field.at[:, :, port_index].add(pulse)
            state = state._replace(ex=field)
        else:
            field = state.ey
            field = field.at[:, :, port_index].add(pulse)
            state = state._replace(ey=field)
    elif axis == 0:
        if polarization == "te":
            field = state.ey
            field = field.at[port_index, :, :].add(pulse)
            state = state._replace(ey=field)
        else:
            field = state.ez
            field = field.at[port_index, :, :].add(pulse)
            state = state._replace(ez=field)
    else:
        if polarization == "te":
            field = state.ex
            field = field.at[:, port_index, :].add(pulse)
            state = state._replace(ex=field)
        else:
            field = state.ez
            field = field.at[:, port_index, :].add(pulse)
            state = state._replace(ez=field)

    return state
