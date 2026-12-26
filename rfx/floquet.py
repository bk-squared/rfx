"""Floquet port for periodic structure excitation and mode extraction.

For a unit cell with periodic boundary conditions, the Floquet port
injects a plane wave at a specified scan angle and extracts
reflected/transmitted Floquet modes.

The Bloch-periodic boundary condition relates fields on opposite
faces of the unit cell:

    F(x + Lx, y, z) = F(x, y, z) * exp(j * kx * Lx)
    F(x, y + Ly, z) = F(x, y, z) * exp(j * ky * Ly)

where:
    kx = k0 * sin(theta) * cos(phi)
    ky = k0 * sin(theta) * sin(phi)
    k0 = 2 * pi * freq / c0

For broadside (theta=0), the phase shift is zero and Bloch-periodic
reduces to standard periodic BC. For off-broadside scan angles, the
complex phase shift enables phased-array unit cell analysis without
simulating the full array.

Reference:
    - Taflove & Hagness, Ch. 13 (Periodic Structures)
    - CST/HFSS Floquet port theory documentation
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from rfx.grid import C0
from rfx.core.scale import wave_ratio
from rfx.core.yee import FDTDState, EPS_0, MU_0


def floquet_wave_vector(
    freq: float,
    theta_deg: float,
    phi_deg: float,
) -> tuple[float, float, float]:
    """Compute the Floquet wave vector components.

    Parameters
    ----------
    freq : float
        Frequency (Hz).
    theta_deg : float
        Scan angle theta from broadside (degrees).
    phi_deg : float
        Scan angle phi in the xy-plane (degrees).

    Returns
    -------
    kx, ky, kz : float
        Wave vector components (rad/m).
    """
    theta = math.radians(theta_deg)
    phi = math.radians(phi_deg)
    k0 = 2.0 * math.pi * freq / C0

    kx = k0 * math.sin(theta) * math.cos(phi)
    ky = k0 * math.sin(theta) * math.sin(phi)
    kz = k0 * math.cos(theta)

    return kx, ky, kz


class FloquetDFTAccumulator(NamedTuple):
    """Running DFT accumulators for Floquet mode extraction.

    Accumulates field DFTs on the injection/extraction planes to
    compute incident, reflected, and transmitted Floquet mode amplitudes.

    Fields are stored as complex arrays: (n_freqs, ny, nz) for a
    z-normal port, or similar for other orientations.
    For a z-normal port, ``e_tang1_dft`` and ``e_tang2_dft`` contain Ex and Ey, respectively."""
    e_tang1_dft: jnp.ndarray
    e_tang2_dft: jnp.ndarray
    h_tang1_dft: jnp.ndarray
    h_tang2_dft: jnp.ndarray


def init_floquet_dft(
    n_freqs: int,
    plane_shape: tuple[int, int],
) -> FloquetDFTAccumulator:
    """Initialize zero-valued Floquet DFT accumulators.

    Parameters
    ----------
    n_freqs : int
        Number of frequency points.
    plane_shape : (nu, nv)
        Shape of the 2D extraction plane.
    """
    shape = (n_freqs,) + plane_shape
    zeros = jnp.zeros(shape, dtype=jnp.complex64)
    return FloquetDFTAccumulator(
        e_tang1_dft=zeros,
        e_tang2_dft=zeros,
        h_tang1_dft=zeros,
        h_tang2_dft=zeros,
    )


def _specular_te_waves(acc, theta_deg):
    e1_avg = jnp.mean(acc.e_tang1_dft, axis=(1, 2))
    h2_avg = jnp.mean(acc.h_tang2_dft, axis=(1, 2))

    theta = math.radians(theta_deg)
    eta0 = jnp.sqrt(MU_0 / EPS_0)

    cos_theta = max(math.cos(theta), 1e-10)
    eta_te = eta0 / cos_theta

    a_te = (e1_avg + eta_te * h2_avg) / 2.0
    b_te = (e1_avg - eta_te * h2_avg) / 2.0
    return a_te, b_te


def extract_floquet_modes(
    acc: FloquetDFTAccumulator,
    dx: float,
    Lx: float,
    Ly: float,
    freqs: jnp.ndarray,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    n_modes: int = 1,
) -> dict:
    """Extract Floquet mode amplitudes from accumulated DFT data.

    Only the specular ``(0,0)`` mode with **TE** polarization is implemented (the
    extractor reads the (Ex, Hy) tangential pair and the TE wave impedance
    ``eta0/cos(theta)``). ``n_modes > 1`` (higher-order grating lobes) and TM
    polarization are NOT implemented and are rejected fail-loud rather than
    silently returning wrong results.

    Parameters
    ----------
    acc : FloquetDFTAccumulator
        Accumulated field DFTs on the port plane.
    dx : float
        Grid cell size (metres).
    Lx, Ly : float
        Unit cell periods (metres).
    freqs : (n_freqs,) array
        Frequencies.
    theta_deg, phi_deg : float
        Scan angles (degrees).
    n_modes : int
        Number of Floquet modes to extract.

    Returns
    -------
    dict with keys:
        'S' : (n_modes, n_freqs) complex array of Floquet S-parameters
        'modes' : list of (m, n) mode index tuples
        'freqs' : frequency array
    A zero forward amplitude or a nonfinite operand gives NaN in that S bin.
    For the specular TE mode traveling in +z, Hy has the sign of Ex and satisfies ``Hy = Ex / eta_te``."""
    if int(n_modes) != 1:
        raise NotImplementedError(
            f"extract_floquet_modes only implements the specular (0,0) mode "
            f"(n_modes=1); got n_modes={n_modes}. Higher-order Floquet grating "
            f"lobes are not yet extracted — this fails loud instead of silently "
            f"returning only the (0,0) mode."
        )

    a_te, b_te = _specular_te_waves(acc, theta_deg)
    modes_list = [(0, 0)]
    S_00 = wave_ratio(b_te, a_te, missing=np.nan)

    result = {
        'S': S_00[None, :],
        'modes': modes_list,
        'freqs': freqs,
        'forward_amplitude': a_te,
        'backward_amplitude': b_te,
    }

    return result


@dataclass(frozen=True)
class FloquetPort:
    """Floquet port for periodic structure excitation and mode extraction.

    For a unit cell with periodic BC, the Floquet port injects a
    plane wave at a specified scan angle and extracts reflected
    and transmitted Floquet modes.

    Parameters
    ----------
    position : float
        Position along the propagation axis (z typically), in metres.
    axis : str
        Normal axis of the port plane ("x", "y", or "z").
    scan_theta : float
        Scan angle theta from broadside (degrees). Default 0 (broadside).
    scan_phi : float
        Scan angle phi in the xy-plane (degrees). Default 0.
    polarization : str
        Polarization: "te" or "tm". Default "te".
    n_modes : int
        Number of Floquet modes to extract (default 1 = specular only).
    freqs : array-like or None
        Analysis frequencies (Hz). If None, auto-generated.
    n_freqs : int
        Number of frequencies if freqs is None.
    f0 : float or None
        ``f0`` of the ``GaussianPulse`` (Hz), which sets its width; the
        spectrum peaks at ``f0 * bandwidth / sqrt(2)``. If None, uses freq_max / 2.
    bandwidth : float
        Source bandwidth. Default 0.5.
    amplitude : float
        Source amplitude. Default 1.0.
    """
    position: float
    axis: str = "z"
    scan_theta: float = 0.0
    scan_phi: float = 0.0
    polarization: str = "te"
    n_modes: int = 1
    freqs: object = None
    n_freqs: int = 50
    f0: float | None = None
    bandwidth: float = 0.5
    amplitude: float = 1.0


def floquet_drive_component(entry):
    """Electric field selected by the port orientation and polarization."""
    if entry.polarization == "te":
        return {"z": "ex", "x": "ey", "y": "ex"}[entry.axis]
    return {"z": "ey", "x": "ez", "y": "ez"}[entry.axis]


def floquet_port_source(grid, entry, freq_max, domain, n_steps, *, dtype):
    """The field source a Floquet port declaration drives: ``(center, FloquetSheet)``.

    A GaussianPulse on every edge of the port plane, on the first (TE) or
    second (TM) tangential E component. The uniform run() and forward()
    runners inject it; the source-end collector reads its table.
    """
    from rfx.model.source_coefficients import uniform_source_table
    from rfx._internal._grid_metric import field_index
    from rfx.model.floquet_source import FloquetSheet
    from rfx.sources.sources import GaussianPulse

    f0 = entry.f0 if entry.f0 is not None else freq_max / 2
    waveform = GaussianPulse(f0=f0, bandwidth=entry.bandwidth, amplitude=entry.amplitude)
    center = [domain[i] / 2.0 for i in range(3)]
    center["xyz".index(entry.axis)] = entry.position
    component = floquet_drive_component(entry)
    cell = field_index(grid, tuple(center), component)
    table = uniform_source_table(grid, cell, component, waveform, n_steps, None, dtype=dtype)
    return tuple(center), FloquetSheet(cell[0], cell[1], cell[2], component, table, "xyz".index(entry.axis))


def warn_unread_analysis(*, freqs, n_freqs, scan_phi):
    """Name the analysis settings of ``add_floquet_port`` that no run reads."""
    from rfx.errors import ConfigurationWarning
    from rfx._warning_origin import user_stacklevel
    from rfx.runners._admission import _differs

    given = [f"{name}={value}" for name, value, default in (
        ("freqs", freqs, None), ("n_freqs", n_freqs, 50), ("scan_phi", scan_phi, 0.0))
        if _differs(value, default)]
    if given:
        warnings.warn(
            f"add_floquet_port({', '.join(given)}): not read. run() and forward() return the fields under "
            "a Floquet port at normal incidence and form no Floquet S-parameters. For S-parameters accumulate "
            "the planes with init_floquet_dft() and update_floquet_dft() at your own frequencies and pass them "
            "to compute_floquet_s_params(), which also takes phi_deg.",
            ConfigurationWarning, stacklevel=user_stacklevel())


FLOQUET_TAIL_REASON = (
    "cannot judge: the Floquet planes are accumulated DFT sums with no time "
    "record, so no poles after the source ends can be identified and the "
    "record-end tail cannot be bounded; a probe's record-end verdict judges "
    "that point, not this plane's mode"
)


def compute_floquet_s_params(
    acc_inc: FloquetDFTAccumulator,
    acc_ref: FloquetDFTAccumulator,
    acc_trans: FloquetDFTAccumulator | None,
    dx: float,
    Lx: float,
    Ly: float,
    freqs: jnp.ndarray,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
) -> dict:
    """Compute Floquet S-parameters from DFT accumulators.

    .. warning:: **Experimental.** This pipeline carries an E0 contract test
        (``tests/unit/ports/test_floquet_s_params_contract.py``) — the first real pytest
        caller, a passivity check on pre-isolated pure-wave input, and a
        finite-grad AD smoke (the path is jnp-pure and AD-traceable) — but **no
        accuracy validation against an external periodic-cell solver**.

        On a uniform soft TE sheet drive at normal incidence, the excess
        reflection came from splitting E and H at different positions and
        times. ``update_floquet_dft`` centres H on E before that split.
        Empty-cell, PEC-sheet and dielectric-slab checks support this
        correction. Put the reflection plane between the source and the
        structure: a plane on the far side of the source reads the source's
        own backward wave. A bidirectional source does not prevent the
        forward/backward split on the structure side. These checks do not
        establish accuracy for oblique incidence or higher-order modes.

    Uses incident, reflected, and (optionally) transmitted plane
    DFT data to compute S11 (reflection) and S21 (transmission).
    S11 uses the forward amplitude on acc_ref and S21 uses the one on
    acc_inc. A zero denominator or nonfinite operand gives NaN only
    for the affected ratio. A transmitted null with finite nonzero
    incidence gives zero.

    Parameters
    ----------
    acc_inc : FloquetDFTAccumulator
        DFT at the source/reference plane (incident side).
    acc_ref : FloquetDFTAccumulator
        DFT at the reflection measurement plane.
    acc_trans : FloquetDFTAccumulator or None
        DFT at the transmission measurement plane (if present).
    dx : float
        Cell size.
    Lx, Ly : float
        Unit cell periods.
    freqs : (n_freqs,) array
        Frequencies.
    theta_deg, phi_deg : float
        Scan angles.

    Returns
    -------
    dict with 'S11', 'S21' (if transmission plane exists), 'freqs', and the
    record-end tail judgement beside them: 'tail_status' is always
    ``"cannot judge"`` and 'tail_reason' says why. The accumulators hold
    running DFT sums, not the time record, so the poles of the signal after
    the source ends cannot be identified and the tail beyond the record cannot
    be bounded; the S here carries no witness that the record was long enough.
    The two entries are Python strings: a function transformed by ``jax.jit``
    or ``jax.vmap`` returns only the numeric entries of this dict.
    """
    ref_modes = extract_floquet_modes(
        acc_ref, dx, Lx, Ly, freqs, theta_deg, phi_deg)

    result = {
        'S11': ref_modes['S'][0, :],
        'freqs': freqs,
    }

    if acc_trans is not None:
        incident, _ = _specular_te_waves(acc_inc, theta_deg)
        transmitted, _ = _specular_te_waves(acc_trans, theta_deg)
        result['S21'] = wave_ratio(transmitted, incident, missing=np.nan)

    result['tail_status'] = 'cannot judge'
    result['tail_reason'] = FLOQUET_TAIL_REASON
    return result


_LAZY_EXPORTS = {
    "floquet_phase_shift": "rfx.measurement.floquet",
    "inject_floquet_source": "rfx.stepping.floquet",
    "update_floquet_dft": "rfx.measurement.floquet",
}


def __getattr__(name):
    from rfx._moved_names import resolve_moved
    return resolve_moved(__name__, _LAZY_EXPORTS, name)
