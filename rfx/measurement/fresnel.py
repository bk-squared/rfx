"""Fresnel reflection extraction from field records."""

from __future__ import annotations

from rfx.probes.fresnel import _C0
import jax.numpy as jnp
import numpy as np


def extract_fresnel_coefficient(
    ez_plane_dft: jnp.ndarray,
    angle_deg: float,
    dx: float,
    freq: float,
    axis: str = "y",
) -> complex:
    """Project a native single-frequency DFT onto a signed plane-wave order.

    At positive frequency a real wave travelling towards increasing u has
    spatial factor exp(-i k_t u). Remove it with exp(+i k_t u), taking the
    first retained sample as u = 0. Distinct orders separate exactly on
    commensurate spans when the sampled orders do not alias.

    Parameters
    ----------
    ez_plane_dft : array
        DFT of field component on a yz-plane (at fixed x).
        Shape ``(ny, nz)`` for a full plane, or ``(n,)`` for a line.
    angle_deg : float
        Signed angle in degrees. Positive angles propagate towards
        increasing indices along the selected transverse axis.
    dx : float
        Cell size in metres.
    freq : float
        Frequency in Hz.
    axis : str
        Transverse axis label (``"y"`` or ``"z"``).

    Returns
    -------
    complex
        De-rotated plane-wave amplitude.
    """
    theta = np.radians(angle_deg)
    k0 = 2.0 * np.pi * freq / _C0
    k_t = k0 * np.sin(theta)

    arr = jnp.asarray(ez_plane_dft)

    if arr.ndim not in (1, 2):
        raise ValueError(f"ez_plane_dft must be 1D or 2D, got shape {arr.shape}")
    transverse = 0 if arr.ndim == 1 or axis == "y" else 1
    u = jnp.arange(arr.shape[transverse], dtype=jnp.float32) * dx
    weight = jnp.exp(1j * k_t * u)
    if arr.ndim == 2:
        weight = weight[:, None] if transverse == 0 else weight[None, :]
    return complex(jnp.mean(arr * weight))


def _reflection_phasors(total_series, incident_series, f0, dt, n_gate, *, oblique):
    """Use cycles per sample so the common integration factor cancels.

    Shift the E clock back one slot to keep the first recorded sample at
    zero. Negative turns select the positive temporal sign for oblique waves.
    One scale for both histories and all probes leaves the ratios unchanged.
    """
    from jax import lax
    from rfx.measurement.dft import _traced, transform

    total = jnp.asarray(total_series)
    inc = jnp.asarray(incident_series)
    if total.ndim != 2 or inc.shape != total.shape:
        raise ValueError(
            "total_series and incident_series must both be (n_steps, n_probes) and "
            f"equal-shaped; got {total.shape} and {inc.shape}"
        )
    ns = total.shape[0] if n_gate is None else int(n_gate)
    if not 0 < ns <= total.shape[0]:
        raise ValueError("n_gate must select a nonempty prefix of the records")
    dtype = jnp.result_type(total, inc, f0, dt, jnp.float32)
    total = total[:ns].astype(dtype)
    inc = inc[:ns].astype(dtype)
    pair = jnp.stack((total - inc, inc), axis=1)
    peak = jnp.max(jnp.abs(pair.real), initial=0.)
    if dtype.kind == "c":
        peak = jnp.maximum(peak, jnp.max(jnp.abs(pair.imag), initial=0.))
    scale = lax.stop_gradient(jnp.where(peak == 0, 1., peak))
    if dtype.kind == "c":
        pair = lax.complex(pair.real / scale, pair.imag / scale)
    else:
        pair = pair / scale
    if _traced(f0, dt):
        real = jnp.finfo(dtype).dtype
        turns = jnp.asarray(f0, real) * jnp.asarray(dt, real)
    else:
        turns = np.asarray(f0, np.float64) * np.asarray(dt, np.float64)
    signed = -turns if oblique else turns
    reflected, incident = transform(pair, signed, 1., time_shift=-1.)[0]
    return reflected, incident


def fresnel_reflection_coefficient(
    total_series: jnp.ndarray,
    incident_series: jnp.ndarray,
    *,
    f0: float,
    dt: float,
    probe_distances: jnp.ndarray,
    n_gate: int | None = None,
    background_index: float = 1.0,
) -> jnp.ndarray:
    """Differentiable COMPLEX reflection coefficient Γ(f0) from two probe-line runs.

    Unlike the numpy siblings above (magnitude-only, DFT-plane, concretizing),
    this is **jax.numpy-native and grad-safe**: the returned Γ stays on the AD
    tape, so ``jax.grad`` flows from a scatterer permittivity (via
    ``Simulation.forward(eps_override=…)``) through this extractor to a
    reflection-amplitude/phase objective. It is the primitive behind
    differentiable RIS / FSS / coating design.

    Method (the validated recipe; see the physics protocol below):
    two-run reference subtraction of a spatial **plateau** — a line of probes in
    the scattered-field-free total-field region in front of the scatterer. The
    reflected phasor ``T - I`` (scatterer run minus vacuum run) is a pure
    traveling wave whose |amplitude| is flat along the line; averaging the
    per-probe, reference-plane-de-embedded Γ suppresses discretization noise::

        Γ = mean_p[ (T_p - I_p) / I_p · exp(+j·2k·d_p) ],   k = 2π·f0·n_bg / c

    where ``T_p``/``I_p`` are the f0 DFT phasors at probe ``p`` and ``d_p`` is its
    distance in front of the reference plane.

    Physics protocol the CALLER must satisfy (this function does only the
    extraction math — it cannot see the geometry):

    1. **Finite scatterer ending before the absorber.** A CPML filled with
       dielectric is not impedance-matched and reflects; keep the slab/scatterer
       clear of the CPML.
    2. **Time-gate** ``n_gate`` to the FRONT-face reflection only (stop before the
       back-face reflection reaches the plateau) ⇒ a half-space Fresnel Γ with no
       Fabry–Pérot ripple. For a spectrum, drop the gate and place the absorber to
       swallow the transmitted wave instead.
    3. **Broadband source** (e.g. ``bandwidth≈0.5``) so the pulse develops within
       the short gated window — this resolves the narrowband↔time-gating tension.
    4. **Plateau probes** in the total-field region, clear of the scatterer's
       evanescent near-field.

    Parameters
    ----------
    total_series : (n_steps, n_probes) real array
        Probe time series from the run WITH the scatterer.
    incident_series : (n_steps, n_probes) real array
        Probe time series from the vacuum reference run (same probes).
    f0 : float
        Extraction frequency in Hz.
    dt : float
        Time step in seconds.
    probe_distances : (n_probes,) float array
        Distance from each probe to the reference plane, in metres, positive when
        the probe is in FRONT of (before) the plane. This is where you choose the
        reference plane — Γ's phase is reported relative to it. A residual ~half-
        cell (Yee) offset remains: it is an εr-independent constant, calibratable
        against a known reference, not a physics error.
    n_gate : int, optional
        DFT window length (time-gate). Defaults to the full series.
    background_index : float
        Refractive index of the medium the probes sit in (1.0 for vacuum), used
        for the de-embedding wavenumber ``k``.

    Returns
    -------
    jnp.ndarray
        Complex scalar Γ(f0) de-embedded to the reference plane. Differentiable
        in ``total_series`` (and hence in the scatterer permittivity upstream).

    Notes
    -----
    The time-domain difference and incident wave share a transform precision
    and a common amplitude scale. The common integration factor cancels.
    For weak returns, enable JAX x64 while generating both float64 records
    and while reading them. A rounded-away difference cannot be restored.

    See Also
    --------
    fresnel_r_te : analytic |R_TE| ground-truth for validation.
    extract_fresnel_from_planes : numpy magnitude-only DFT-plane extractor.
    """
    reflected, incident = _reflection_phasors(
        total_series, incident_series, f0, dt, n_gate, oblique=False,
    )
    distances = jnp.asarray(probe_distances)
    real = jnp.result_type(incident.real, distances, background_index)
    k = 2.0 * jnp.pi * jnp.asarray(f0, real) * jnp.asarray(background_index, real) / _C0
    deembed = jnp.exp(2j * k * distances.astype(real))
    return jnp.mean(reflected / incident * deembed)


def oblique_reflection_coefficient(
    total_series: jnp.ndarray,
    incident_series: jnp.ndarray,
    *,
    f0: float,
    dt: float,
    probe_index: jnp.ndarray,
    interface_index: float,
    n_gate: int | None = None,
) -> jnp.ndarray:
    """Differentiable COMPLEX Γ(θ) (amplitude AND phase) for OBLIQUE incidence.

    Supersedes :func:`oblique_reflection_magnitude` (magnitude-only) by also recovering the
    reflected PHASE — the RIS phase-steering knob. The obstacle at oblique incidence is that
    the reflected phase varies by many π across the plateau, so a de-embedded complex mean
    cancels unless the EXACT discrete k_x is used (the nominal ``k0·cosθ`` is dispersion-
    shifted and wrong). The fix here is SELF-CALIBRATING: the de-rotation slope is measured
    from the INCIDENT wave itself (its phase slope along the probe line = the true discrete
    ``k_x``), so no analytic k_x / dispersion model is needed::

        ratio_p = (T_p - I_p) / I_p                       # |ratio|≈|Γ|, ∠ = ∠Γ + 2·k_x·x_p
        S       = -2 · d(∠I_p)/d(x_p)                     # from the incident (design-independent)
        Γ       = conj( mean_p[ ratio_p · e^{-j S x_p} ] · e^{+j S x_iface} )

    The conjugate states Γ for the phasor convention exp(+jωt) that DFT planes, port
    S-parameters and :func:`fresnel_reflection_coefficient` use: a reflector moved back
    by d changes the phase by -2 k_x d.

    Because ``S`` is derived from the incident (vacuum) reference it is a CONSTANT w.r.t. the
    scatterer, so ``Γ`` stays differentiable in ``total_series``. Uses the +j (conjugate) DFT
    kernel for complex Bloch envelopes and reconstructed real fields. Same oblique physics
    protocol as :func:`oblique_reflection_magnitude` (narrowband, thick slab, time-gate, plateau).

    Parameters
    ----------
    total_series, incident_series : (n_steps, n_probes) arrays
        Reconstructed real probe series (scatterer / vacuum) from oblique
        ``run()`` or ``forward()``, or complex Bloch envelopes.
        ``incident_series`` is the design-independent reference (its phase sets ``S``).
    f0, dt : float
    probe_index : (n_probes,) array
        One x cell index per column. The fit uses spatial order and retains
        repeat measurements. Use at least two distinct locations, nonzero
        incident phasors and a phase advance below π between neighbours.
    interface_index : float
        Cell index of the reference plane (the scatterer front face) the phase is reported at.
        A residual ~half-cell Yee offset remains (an εr-independent constant; calibratable).
    n_gate : int, optional
        DFT window (time-gate). Defaults to the full series.

    Returns
    -------
    jnp.ndarray
        Complex scalar Γ(f0) at the injected oblique angle, de-embedded to the reference plane.
        Differentiable in ``total_series``. Validated vs analytic ``fresnel_r_te`` at θ=30°/45°:
        |Γ| ~4-7%, phase ~180° up to the ~11° Yee reference-plane offset.

    See Also
    --------
    oblique_reflection_magnitude : magnitude-only oblique |Γ| (no phase).
    fresnel_reflection_coefficient : normal-incidence complex Γ.
    """
    rp, ip = _reflection_phasors(
        total_series, incident_series, f0, dt, n_gate, oblique=True,
    )
    idx = jnp.asarray(probe_index)
    idx = idx.astype(jnp.result_type(ip.real, idx, interface_index))
    if idx.shape != ip.shape:
        raise ValueError("probe_index must contain one x index per probe column")
    order = jnp.argsort(idx, stable=True)
    idx, ip, rp = idx[order], ip[order], rp[order]
    ph = jnp.unwrap(jnp.angle(ip))
    xm = idx - jnp.mean(idx)
    slope_inc = jnp.sum(xm * (ph - jnp.mean(ph))) / jnp.sum(xm * xm)
    s = -2.0 * slope_inc
    face = jnp.asarray(interface_index, idx.dtype)
    return jnp.conj(jnp.mean((rp / ip) * jnp.exp(-1j * s * (idx - face))))


def oblique_reflection_magnitude(
    total_series: jnp.ndarray,
    incident_series: jnp.ndarray,
    *,
    f0: float,
    dt: float,
    n_gate: int | None = None,
) -> jnp.ndarray:
    """Differentiable |Γ|(θ) MAGNITUDE for OBLIQUE incidence from probe traces.

    ``Simulation.run()`` and ``Simulation.forward()`` return reconstructed real
    fields for oblique TFSF. This helper also accepts complex Bloch envelopes.
    Two differences from the normal-incidence :func:`fresnel_reflection_coefficient`:

    * **+j (conjugate) DFT kernel** — for a complex envelope, ``P(t) ∝ exp(-j2πf0t)`` has its f0 content
      at ``-f0``, so it is extracted with ``exp(+j2πf0t)``. A ``-j`` kernel averages the
      incident to noise ⇒ nonphysical |Γ|≫1 (the trap).
    * **magnitude ratio, de-embed-free** — ``mean|T−I| / mean|I|``. At oblique the reflected
      phase varies by many π across the plateau, so a de-embedded COMPLEX mean cancels
      (a wrong/nominal k_x gives |Γ|→0). The magnitude ratio is robust; the reflected phase
      is NOT recovered here (see Notes).

    Same physics protocol as :func:`fresnel_reflection_coefficient` but OBLIQUE-specific:
    narrowband source (``bandwidth≲0.15`` — the Bloch phase ``k_y=k0 sinθ`` is single-f0),
    finite THICK slab before the CPML, time-gate to the front-face, plateau probes.

    Parameters
    ----------
    total_series, incident_series : (n_steps, n_probes) arrays
        Reconstructed real probe series from the scatterer and vacuum runs,
        or complex Bloch envelopes.
    f0, dt : float
    n_gate : int, optional
        DFT window (time-gate). Defaults to the full series.

    Returns
    -------
    jnp.ndarray
        Real scalar |Γ|(f0) at the injected oblique angle, differentiable in ``total_series``.

    Notes
    -----
    MAGNITUDE ONLY. The reflected PHASE (complex Γ, the RIS phase-steering knob) is not
    provided: de-embedding to the interface needs the exact DISCRETE k_x (the injected angle
    is dispersion-shifted from the nominal, e.g. 29.5° for a 30° request), which is an open
    follow-up. Validated vs analytic ``fresnel_r_te`` at θ=30°/45° to ~4–7%.

    See Also
    --------
    fresnel_reflection_coefficient : normal-incidence COMPLEX Γ (amplitude + phase).
    fresnel_r_te : analytic |R_TE|(θ) ground truth.
    """
    rp, ip = _reflection_phasors(
        total_series, incident_series, f0, dt, n_gate, oblique=True,
    )
    return jnp.mean(jnp.abs(rp)) / jnp.mean(jnp.abs(ip))
