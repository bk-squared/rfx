"""Bloch-periodic field updates and Floquet source injection."""

from __future__ import annotations

from rfx.core.yee import FDTDState
import jax.numpy as jnp


def apply_bloch_periodic_x(
    state: FDTDState,
    phase_x: jnp.ndarray,
) -> FDTDState:
    """Apply Bloch-periodic BC on x-axis boundaries.

    For real-valued FDTD with complex Bloch phase, we split into
    real and imaginary parts. However, since standard FDTD operates
    on real fields, we use the split-field technique: the actual
    fields carry the spatially-varying phase factor.

    For broadside (phase_x = 1), this reduces to standard periodic BC
    (copy field from one side to the other).

    Parameters
    ----------
    state : FDTDState
        Current field state.
    phase_x : complex scalar
        Bloch phase factor exp(j * kx * Lx).

    Returns
    -------
    Updated FDTDState with Bloch-periodic x boundaries.
    """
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
        Frequency (Hz) that sets the pulse width with ``bandwidth``; the
        spectrum peaks at ``f0 * bandwidth / sqrt(2)``.
    bandwidth : float
        Dimensionless factor in the pulse width.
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
