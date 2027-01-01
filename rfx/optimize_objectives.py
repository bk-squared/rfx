"""Pre-built objective functions for ``rfx.optimize.optimize()``.

Each factory returns a callable ``objective(result) -> scalar`` that
is compatible with :func:`rfx.optimize.optimize` and differentiable
through JAX.

**S-parameter vs time-domain objectives**

The frequency-domain objectives (``minimize_s11``, ``maximize_s21``,
``target_impedance``, ``maximize_bandwidth``) require ``result.s_params``
to be populated.  This happens automatically when running a simulation
via ``Simulation.run()`` with ports, but the lightweight forward pass
used inside ``optimize()`` and ``topology_optimize()`` does **not**
compute S-parameters (it would break JAX traceability).

For gradient-based optimization, use the **time-domain proxy**
objectives instead:

- ``minimize_reflected_energy`` -- proxy for minimizing S11
- ``maximize_transmitted_energy`` -- proxy for maximizing S21

These operate directly on ``result.time_series`` and are fully
JAX-differentiable through the FDTD scan loop.

Typical usage
-------------
>>> from rfx import Simulation, optimize, DesignRegion
>>> from rfx.optimize_objectives import minimize_reflected_energy
>>> sim = Simulation(freq_max=10e9, domain=(0.05, 0.05, 0.025))
>>> # ... add geometry, ports, probes ...
>>> obj = minimize_reflected_energy(port_probe_idx=0)
>>> result = optimize(sim, region, obj, n_iters=50)
"""

from __future__ import annotations

import operator
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from rfx._traced_check import traced_check


def _require_time_series(result, objective_name: str) -> None:
    ts = getattr(result, "time_series", None)
    if ts is None or ts.ndim < 2 or ts.shape[1] == 0:
        raise ValueError(
            f"{objective_name} requires time-series probe data, but the "
            "forward result has none. Re-run forward() with "
            "emit_time_series=True (the default)."
        )


def _channel_index(value, count: int, objective: str, argument: str):
    """Check against this result's channels before JAX can clamp a gather."""
    type_error = f"{objective} requires {argument} to be an integer index"

    def validate(index):
        try:
            i = operator.index(index)
        except TypeError as error:
            raise TypeError(type_error) from error
        if not -count <= i < count:
            raise IndexError(
                f"{objective} received {argument}={i} for {count} channels"
            )
        return i + count if i < 0 else i

    if isinstance(value, jax.core.Tracer):
        if value.ndim != 0 or not jnp.issubdtype(value.dtype, jnp.integer):
            raise TypeError(type_error)
        return traced_check(
            objective, argument, lambda i: np.int32(validate(i)), value,
            ordered=False, result_shape=jax.ShapeDtypeStruct((), jnp.int32),
        )
    if isinstance(value, (bool, np.bool_)) or getattr(value, "dtype", None) == np.bool_:
        raise TypeError(type_error)
    return validate(value)


def _probe_window(ts, index, start: int = 0):
    if isinstance(index, jax.core.Tracer):
        ts = jnp.asarray(ts)
    window = jnp.asarray(ts[start:, index])
    return window.astype(jnp.result_type(window, jnp.float32))


def _db_to_linear(db: float) -> float:
    """Convert dB power to linear scale: 10^(dB/10)."""
    return 10.0 ** (db / 10.0)


def _port_s(s_params, name: str, receive: int, drive: int) -> jnp.ndarray:
    """``S[receive, drive, :]``, or a ValueError naming the shape it got."""
    shape = tuple(getattr(s_params, "shape", ()))
    if len(shape) != 3 or shape[0] != shape[1]:
        raise ValueError(
            f"{name} expects result.s_params of shape (n_ports, n_ports, n_freqs); "
            f"got {shape}.")
    if max(receive, drive) >= shape[0]:
        raise ValueError(
            f"{name} reads S[{receive}, {drive}] but result.s_params has shape {shape} "
            f"({shape[0]} port(s)); declare port {max(receive, drive)} to measure it.")
    return jnp.asarray(s_params[receive, drive, :])


def _snapshot_frequencies(values):
    """Keep host precision and copy mutable inputs without materializing tracers."""
    return jax.tree.map(lambda x: x.copy() if isinstance(x, np.ndarray) else x, values)


def _frequency_axis(values, samples, *queries):
    """Compare host frequencies in float64 even when JAX x64 is disabled."""
    device = any(isinstance(x, (jax.Array, jax.core.Tracer))
                 for x in jax.tree.leaves((values, queries)))
    xp = jnp if device else np
    dtype = xp.float32 if device and not jax.config.x64_enabled else xp.float64
    labels = xp.asarray(values, dtype=dtype)
    if labels.ndim != 1 or labels.shape != samples.shape:
        raise ValueError(
            f"Expected result.freqs of shape {samples.shape} for the S-parameter "
            f"samples, got {labels.shape}."
        )
    return xp, labels


def _find_freq_indices(result_freqs, target_freqs, samples) -> jnp.ndarray:
    """Select the first nearest bin for each target."""
    xp, labels = _frequency_axis(result_freqs, samples, target_freqs)
    targets = xp.asarray(target_freqs, dtype=labels.dtype)
    diffs = xp.abs(targets[:, None] - labels[None, :])
    return jnp.asarray(xp.argmin(diffs, axis=1))


def _check_reference_impedance(z0):
    value = np.asarray(z0)
    if not (value.ndim == 0 and value.dtype.kind in "iuf" and np.isfinite(value) and value > 0):
        raise ValueError(f"target_impedance z0 must be a positive and finite real scalar, got {z0}")


def _first_port_reference(result, n_ports: int, z0):
    """The impedance S[0, 0] is referred to, from the record of the port it belongs to."""
    from rfx.measurement.port_records import port_record_pairs

    pairs = port_record_pairs(result)
    if len(pairs) == n_ports:
        if z0 is not None:
            raise ValueError(
                "target_impedance takes z0 only for a result without port records; "
                "this result states the impedance its port was declared with. Omit z0.")
        meta = pairs[0][0]
        return meta.impedance if hasattr(meta, "impedance") else meta[4]
    if z0 is None:
        raise ValueError(
            "target_impedance needs the impedance S[0, 0] is referred to, and this result "
            "holds no record of that port. Pass z0= with the impedance the port was "
            "declared with, for example target_impedance(freq, z_target, z0=50.0).")
    return z0


def minimize_s11(
    freqs: jnp.ndarray | np.ndarray,
    target_db: float = -10.0,
) -> Callable:
    """Minimize |S11|² over specified frequencies.

    Returns a callable ``objective(result) -> scalar`` that computes the
    mean |S11|² across the nearest frequency bins.  If the mean S11 is
    already below *target_db* the loss is clamped to zero.

    Parameters
    ----------
    freqs : array-like, shape (n,)
        Target frequencies (Hz) over which to minimize S11.
    target_db : float
        Threshold in dB.  When mean |S11|² is below this, loss = 0.

    Returns
    -------
    callable(Result) -> scalar (JAX-differentiable)
    """
    target_freqs = _snapshot_frequencies(freqs)
    threshold_linear = _db_to_linear(target_db)

    def objective(result) -> jnp.ndarray:
        s_params = result.s_params
        if s_params is None:
            raise ValueError(
                "minimize_s11 requires result.s_params but got None. "
                "forward() computes port S-parameters only when asked: pass "
                "port_s11_freqs=... to the forward pass, or use "
                "minimize_reflected_energy() as a time-domain proxy objective."
            )
        result_freqs = result.freqs

        s11 = _port_s(s_params, "minimize_s11", 0, 0)
        mag_sq = jnp.abs(s11) ** 2

        indices = _find_freq_indices(result_freqs, target_freqs, s11)
        selected = mag_sq[indices]
        mean_mag_sq = jnp.mean(selected)

        return jnp.maximum(mean_mag_sq - threshold_linear, 0.0)

    return objective


def maximize_s21(
    freqs: jnp.ndarray | np.ndarray,
) -> Callable:
    """Maximize |S21|² (transmission) over specified frequencies.

    Returns ``-mean|S21|²`` so that *minimizing* this objective
    maximizes transmission.

    Parameters
    ----------
    freqs : array-like, shape (n,)
        Target frequencies (Hz).

    Returns
    -------
    callable(Result) -> scalar (JAX-differentiable)
    """
    target_freqs = _snapshot_frequencies(freqs)

    def objective(result) -> jnp.ndarray:
        s_params = result.s_params
        if s_params is None:
            raise ValueError(
                "maximize_s21 requires result.s_params but got None. "
                "forward() computes port S-parameters only when asked: pass "
                "port_s11_freqs=... to the forward pass, or use "
                "maximize_transmitted_energy() as a time-domain proxy objective."
            )
        result_freqs = result.freqs

        s21 = _port_s(s_params, "maximize_s21", 1, 0)
        mag_sq = jnp.abs(s21) ** 2

        indices = _find_freq_indices(result_freqs, target_freqs, s21)
        selected = mag_sq[indices]
        return -jnp.mean(selected)

    return objective


def target_impedance(
    freq: float,
    z_target: float = 50.0,
    z0: float | None = None,
) -> Callable:
    """Minimize |Z_in − z_target|² at a specific frequency.

    Computes input impedance from S11: ``Z_in = Z0 * (1 + S11) / (1 − S11)``
    where Z0 is the impedance the first port was declared with, read from the
    port records of the result.

    Parameters
    ----------
    freq : float
        Target frequency (Hz).
    z_target : float
        Desired input impedance (Ω).
    z0 : float or None
        Reference impedance (Ω) of ``S[0, 0]`` for a result without port
        records, such as a coaxial port or S-parameters assembled by hand.
        Without it such a result raises ``ValueError``; a result that has the
        records refuses it.

    Returns
    -------
    callable(Result) -> scalar (JAX-differentiable)
    """
    freq_arr = _snapshot_frequencies([freq])
    if z0 is not None:
        traced_check("target_impedance", "z0", _check_reference_impedance, z0)

    def objective(result) -> jnp.ndarray:
        s_params = result.s_params
        if s_params is None:
            raise ValueError(
                "target_impedance requires result.s_params but got None. "
                "forward() computes port S-parameters only when asked: pass "
                "port_s11_freqs=... to the forward pass, or use a time-domain "
                "proxy objective."
            )
        result_freqs = result.freqs

        s11 = _port_s(s_params, "target_impedance", 0, 0)
        reference = _first_port_reference(result, s_params.shape[0], z0)

        idx = _find_freq_indices(result_freqs, freq_arr, s11)
        s11_at_f = s11[idx[0]]

        denom = 1.0 - s11_at_f
        denom = jnp.where(jnp.abs(denom) < 1e-12, 1e-12 + 0j, denom)
        z_in = reference * (1.0 + s11_at_f) / denom

        return jnp.abs(z_in - z_target) ** 2

    return objective


def maximize_bandwidth(
    f_center: float,
    f_bw: float,
    s11_threshold: float = -10.0,
) -> Callable:
    """Maximize the bandwidth where |S11| < threshold.

    Evaluates S11 over a frequency band ``[f_center − f_bw/2, f_center + f_bw/2]``
    and returns a soft loss that is lower when more frequency bins satisfy
    ``|S11|_dB < s11_threshold``.

    The loss is computed as the mean of ``max(|S11|²_dB − threshold, 0)``
    across the band, so it drives the optimizer to push all bins below
    threshold simultaneously, effectively maximizing matched bandwidth.
    Both endpoints count. Check the loss for NaN if the band might contain
    no samples. Samples outside the band do not affect the loss or gradient.

    Parameters
    ----------
    f_center : float
        Center frequency (Hz).
    f_bw : float
        Bandwidth span (Hz).
    s11_threshold : float
        Threshold in dB (default −10 dB).

    Returns
    -------
    callable(Result) -> scalar (JAX-differentiable)
    """
    center, width = _snapshot_frequencies((f_center, f_bw))

    def objective(result) -> jnp.ndarray:
        s_params = result.s_params
        if s_params is None:
            raise ValueError(
                "maximize_bandwidth requires result.s_params but got None. "
                "forward() computes port S-parameters only when asked: pass "
                "port_s11_freqs=... to the forward pass, or use "
                "minimize_reflected_energy() as a time-domain proxy objective."
            )
        s11 = _port_s(s_params, "maximize_bandwidth", 0, 0)
        xp, result_freqs = _frequency_axis(result.freqs, s11, center, width)
        if any(isinstance(x, (jax.Array, jax.core.Tracer)) for x in (center, width)):
            midpoint, span = (xp.asarray(x, dtype=result_freqs.dtype) for x in (center, width))
        else:
            midpoint, span = np.float64(center), np.float64(width)
        f_lo = xp.asarray(midpoint - span / 2.0, dtype=result_freqs.dtype)
        f_hi = xp.asarray(midpoint + span / 2.0, dtype=result_freqs.dtype)

        mask = (result_freqs >= f_lo) & (result_freqs <= f_hi)
        selected = jnp.where(mask, s11, jnp.ones_like(s11))
        mag_sq = jnp.abs(selected) ** 2
        mag_sq_safe = jnp.maximum(mag_sq, 1e-30)
        s11_db = 10.0 * jnp.log10(mag_sq_safe)

        excess = jnp.maximum(s11_db - s11_threshold, 0.0)

        n_in_band = jnp.sum(mask)
        total = jnp.sum(jnp.where(mask, excess, 0.0))
        mean = total / jnp.maximum(n_in_band, 1).astype(total.dtype)
        return jnp.where(n_in_band > 0, mean, jnp.full_like(mean, jnp.nan))

    return objective


def maximize_directivity(
    theta_target: float,
    phi_target: float,
    *,
    n_theta: int = 37,
    n_phi: int = 73,
    log_ratio: bool = True,
    eps: float | None = None,
) -> Callable:
    """Maximize directivity in a target direction (ratio-based, scale-invariant).

    Computes the directivity ratio ``U(θ_target, φ_target) / P_rad`` where
    ``U = |E_θ|² + |E_φ|²`` is the radiation intensity and ``P_rad`` is
    the total radiated power integrated over the FULL sphere (the same
    coverage as ``farfield.directivity()`` and ``antenna._total_radiated_power``,
    with the same φ weights as ``farfield.directivity()`` — so the
    optimized quantity is the true directivity, not an upper-hemisphere proxy
    that would inflate D for antennas with any back radiation). The ratio is
    scale-invariant, so the absolute magnitude of the NTFF spectral integral
    drops out — gradients reflect pattern shape only.

    For a periodic cell the power is that of its lobes, and the target must be
    broadside or a grating lobe at every frequency of the NTFF box.

    Prior versions used absolute ``|E|²`` at the target direction, which
    is ~1e-27 in rfx's spectral NTFF convention and produces zero
    gradients in ``topology_optimize``.

    Parameters
    ----------
    theta_target : float
        Polar angle in radians [0, π].
    phi_target : float
        Azimuthal angle in radians [0, 2π].
    n_theta : int, optional
        Number of polar samples in [0, π] for the full-sphere P_rad
        integration (default 37 → 5° spacing).
    n_phi : int, optional
        Number of azimuthal samples in [0, 2π] (default 73 → 5° spacing).

    Returns
    -------
    callable(Result) -> scalar (JAX-differentiable)

    Parameters (continued)
    ----------------------
    log_ratio : bool, optional
        Default ``True``: optimize ``-(log U - log P)`` — the full, sign-correct
        quotient gradient ``U'/U - P'/P`` that is right for every degree of
        freedom (including power-changing ones). ``log_ratio=False`` is refused
        because it gives wrong-sign gradients for power-changing variables.
    eps : float, optional
        Floor for the intensity and the power inside the logarithms, in their
        own unit. Default ``None``: no floor but the one that guards ``log(0)``,
        so the value and its slope do not depend on the strength of the drive.

    Notes
    -----
    The removed ``log_ratio=False`` mode omitted the denominator derivative,
    giving wrong-sign gradients for power-changing variables. Use the default.
    """
    if not log_ratio:
        raise ValueError(
            "maximize_directivity(log_ratio=False) gives wrong-sign gradients "
            "for power-changing variables; use the default log_ratio=True."
        )
    theta_arr = np.array([theta_target])
    phi_arr = np.array([phi_target])
    theta_sphere = np.linspace(0.0, np.pi, n_theta)
    phi_full = np.linspace(0.0, 2.0 * np.pi, n_phi)

    def objective(result) -> jnp.ndarray:
        from rfx.core.scale import over_power_of_two, times_power_of_two
        from rfx.measurement.farfield import compute_far_field
        from rfx._radiated_power import integrate_radiated_power

        ntff_data = result.ntff_data
        ntff_box = result.ntff_box

        if ntff_data is None or ntff_box is None:
            raise ValueError(
                "maximize_directivity requires a simulation with an NTFF box. "
                "Use sim.add_ntff_box(...) before running."
            )

        grid = getattr(result, "grid", None)
        if grid is None:
            grid = getattr(getattr(result, "state", None), "grid", None)
        if grid is None:
            raise ValueError(
                "maximize_directivity requires result.grid so the far-field "
                "can be evaluated from NTFF data."
            )

        ff_tgt = compute_far_field(ntff_data, ntff_box, grid, theta_arr, phi_arr)
        target = (ff_tgt.E_theta[:, :, 0], ff_tgt.E_phi[:, :, 0])

        if ff_tgt.array_lobes is not None:
            _require_array_lobe(
                (np.sin(theta_target) * np.cos(phi_target), np.sin(theta_target) * np.sin(phi_target),
                 np.cos(theta_target)), ntff_box, grid)
            lobes = ff_tgt.array_lobes
            leaves = lobes.solid_angle > 0
            scaled, exponent = over_power_of_two(
                *(jnp.where(leaves, field, 0) for field in (lobes.E_theta, lobes.E_phi)), *target, axis=1)
            p_rad = lobes._replace(E_theta=scaled[0], E_phi=scaled[1]).power
        else:
            ff_sphere = compute_far_field(ntff_data, ntff_box, grid, theta_sphere, phi_full)
            scaled, exponent = over_power_of_two(
                ff_sphere.E_theta, ff_sphere.E_phi, *(field[:, :, None] for field in target), axis=(1, 2))
            u_sphere = sum(jnp.abs(field) ** 2 for field in scaled[:2])
            p_rad = integrate_radiated_power(
                u_sphere, theta_sphere, phi_full, jax_trapezoid=True)

        u_target = sum(jnp.abs(field.reshape(field.shape[0])) ** 2 for field in scaled[2:])
        floor = jnp.finfo(u_target.dtype).tiny
        if eps is not None:
            given = jnp.full(u_target.shape, eps, u_target.dtype)
            given = times_power_of_two(given, -2 * exponent.reshape(-1))
            floor = jnp.clip(given, floor, jnp.finfo(u_target.dtype).max)
        log_dir = (jnp.log(jnp.maximum(u_target, floor))
                   - jnp.log(jnp.maximum(p_rad, floor)))
        return -jnp.mean(log_dir)

    return objective


def _require_array_lobe(target, ntff_box, grid):
    """Refuse a target direction in which an array of the periodic cell radiates nothing."""
    from rfx.measurement.farfield import _lobe_directions

    with jax.ensure_compile_time_eval():
        directions, weights = (np.asarray(v) for v in _lobe_directions(ntff_box, grid, jnp.float32))
        freqs = np.asarray(ntff_box.freqs)
    axes = [a for a in range(3) if "xyz"[a] in grid.periodic_axes]
    miss = np.max(np.abs(directions[..., axes] - np.asarray(target)[axes]), axis=-1)
    dark = freqs[~np.any((miss < 1e-3) & (weights > 0), axis=1)]
    if dark.size:
        raise ValueError(
            "maximize_directivity: the target direction is neither broadside nor a grating lobe of the periodic cell at "
            + ", ".join(f"{f / 1e9:.6g}" for f in dark[:4]) + (", ..." if dark.size > 4 else "")
            + " GHz, so the array radiates nothing there. result.ntff_data gives the lobes through "
            "compute_far_field(...).array_lobes.direction.")


maximize_directivity_ratio = maximize_directivity


def maximize_directivity_logratio(
    theta_target: float,
    phi_target: float,
    *,
    n_theta: int = 37,
    n_phi: int = 73,
    eps: float | None = None,
) -> Callable:
    """Directivity objective with the full, sign-correct quotient gradient.

    .. deprecated:: 2.0
        Use :func:`maximize_directivity`; its default already uses the full,
        sign-correct log-ratio gradient. This wrapper remains until 3.0.

    Equivalent to ``maximize_directivity(..., log_ratio=True)``.
    """
    return maximize_directivity(
        theta_target, phi_target,
        n_theta=n_theta, n_phi=n_phi, log_ratio=True, eps=eps,
    )


def _energy_ratio(signal, reference):
    """Scale both windows by the reference peak before squaring."""
    peak = jax.lax.stop_gradient(jnp.max(jnp.abs(reference), initial=0.))
    valid = jnp.isfinite(peak) & (peak > 0)
    scale = jnp.where(valid, peak, 1.0)
    energy = jnp.sum((jnp.where(valid, reference, 0.0) / scale) ** 2)
    norm = jnp.sqrt(jnp.where(valid, energy, 1.0))
    ratio = jnp.sum(((jnp.where(valid, signal, 0.0) / scale) / norm) ** 2)
    return jnp.where(valid, ratio, jnp.full_like(ratio, jnp.nan))


def minimize_reflected_energy(
    port_probe_idx: int = 0,
    *,
    late_fraction: float = 0.5,
) -> Callable:
    """Time-domain S11 proxy: minimize late-time reflected energy at port.

    Computes the ratio of energy in the second half of the probe time
    series (dominated by reflections) to energy in the first half
    (dominated by the incident pulse).  Minimizing this ratio drives
    the optimizer toward better impedance matching. An empty, silent or
    nonfinite incident window gives NaN.

    This objective works with ``optimize()`` and ``topology_optimize()``
    because it uses only ``result.time_series`` (no S-parameters needed).

    .. warning::
        The "late half = reflection" split is only valid when the round trip
        from the port to the reflecting feature and back arrives *after* the
        split (``1 - late_fraction`` of the series) and *before* the run ends.
        On a short round-trip geometry (thin substrate, feature near the port)
        the reflection lands in the early window and the late window is nearly
        empty, so this ratio collapses toward 0 and its gradient is numerical
        noise -- with no error raised. Sanity-check the returned magnitude (a
        meaningfully reflecting design sits near 1e-2--1e-1, not ~1e-7), then fix
        an empty window by its mode: enlarge ``n_steps`` if the reflection
        arrives after the run ends; RAISE ``late_fraction`` (which moves the
        split earlier) if it arrives before the split; if the incident pulse and
        reflection overlap in time on a very short round trip, no split separates
        them -- narrow the source bandwidth or use an impedance-referenced port.
        An AD-vs-finite-difference check does NOT catch this: both differentiate
        the same empty window and agree.

    Parameters
    ----------
    port_probe_idx : int
        Index into ``result.time_series`` columns identifying the probe
        co-located with the excitation port (default 0).
    late_fraction : float
        Fraction of the time series considered "late" (default 0.5).
        A value of 0.5 means the second half is treated as reflection.

    Returns
    -------
    callable(Result) -> scalar (JAX-differentiable)
    """
    def objective(result) -> jnp.ndarray:
        _require_time_series(result, "minimize_reflected_energy")
        index = _channel_index(
            port_probe_idx, result.time_series.shape[1],
            "minimize_reflected_energy", "port_probe_idx",
        )
        ts = _probe_window(result.time_series, index)
        n = ts.shape[0]
        split = int(n * (1.0 - late_fraction))
        return _energy_ratio(ts[split:], ts[:split])

    return objective


def minimize_s11_at_freq(*args, **kwargs):
    """Retired time-gated objective; fail immediately with its replacement."""
    raise AttributeError(
        "minimize_s11_at_freq was removed; use minimize_s11_at_freq_wave_decomp "
        "with forward(port_s11_freqs=...)."
    )


def minimize_s11_at_freq_wave_decomp(
    target_freq: float,
    port_idx: int = 0,
) -> Callable:
    """Single-frequency |S11|² objective.

    Reads ``result.s_params`` populated by
    ``Simulation.forward(port_s11_freqs=...)`` (which uses the
    JIT-integrated lumped port DFT path) and returns ``|S11(f)|²`` at the
    nearest stored frequency.  S11 comes from the port's gap voltage and
    its source voltage (``rfx.measurement.port_waves``), with no time
    gating, so it also works where the echo overlaps the pulse (DRA,
    thin-substrate patches).

    Parameters
    ----------
    target_freq : float
        Frequency of interest (Hz).
    port_idx : int
        Index into the port list (default 0 = first lumped port).

    Returns
    -------
    callable(ForwardResult) -> scalar (JAX-differentiable)
    """
    freq_arr = _snapshot_frequencies([target_freq])

    def objective(result) -> jnp.ndarray:
        s_params = getattr(result, "s_params", None)
        freqs = getattr(result, "freqs", None)
        if s_params is None or freqs is None:
            raise ValueError(
                "minimize_s11_at_freq_wave_decomp requires forward(...) "
                "to be called with port_s11_freqs=... so that "
                "result.s_params / result.freqs are populated."
                ""
            )
        if s_params.ndim != 3 or s_params.shape[0] != s_params.shape[1]:
            raise ValueError("expected (n_ports, n_ports, n_freqs) S-parameter shape")
        port = _channel_index(
            port_idx, s_params.shape[0], "minimize_s11_at_freq_wave_decomp", "port_idx",
        )
        s11 = jnp.asarray(s_params)[port, port]
        idx = _find_freq_indices(freqs, freq_arr, s11)
        s_at = s11[idx[0]]
        return jnp.real(s_at) ** 2 + jnp.imag(s_at) ** 2

    return objective


def maximize_transmitted_energy(
    output_probe_idx: int = -1,
) -> Callable:
    """Time-domain S21 proxy: maximize energy at an output probe.

    Returns the negated total squared energy at the output probe, so
    that *minimizing* this objective maximizes transmission.

    This objective works with ``optimize()`` and ``topology_optimize()``
    because it uses only ``result.time_series`` (no S-parameters needed).

    Parameters
    ----------
    output_probe_idx : int
        Index into ``result.time_series`` columns for the output probe.
        Default -1 (last probe).

    Returns
    -------
    callable(Result) -> scalar (JAX-differentiable)
    """
    def objective(result) -> jnp.ndarray:
        _require_time_series(result, "maximize_transmitted_energy")
        index = _channel_index(
            output_probe_idx, result.time_series.shape[1],
            "maximize_transmitted_energy", "output_probe_idx",
        )
        ts = _probe_window(result.time_series, index)
        return -jnp.sum(ts ** 2)

    return objective


def steer_probe_array(
    target_probe_idx: int,
    suppress_probe_idx: int = 0,
    *,
    late_fraction: float = 0.5,
) -> Callable:
    """Steer radiation toward *target_probe_idx* and away from *suppress_probe_idx*.

    Uses a near-field probe array as a differentiable surrogate for
    far-field beam steering.  Place probes at different spatial positions
    around the antenna (e.g., above-left and above-right), then this
    objective maximizes the power ratio between target and suppressed
    probe.

    The ratio is invariant to a common drive scale. Check the loss for NaN
    before using its gradient. An empty, silent or nonfinite suppressed
    window gives an undefined ratio.

    Setup example::

        # Probes at different angles in the near field
        sim.add_probe((x_center - 0.02, y_center, z_above), "ez")  # probe 0: left
        sim.add_probe((x_center + 0.02, y_center, z_above), "ez")  # probe 1: right

        # Steer toward probe 1 (right), suppress probe 0 (left)
        obj = steer_probe_array(target_probe_idx=1, suppress_probe_idx=0)

    Parameters
    ----------
    target_probe_idx : int
        Column index in ``result.time_series`` to maximize.
    suppress_probe_idx : int
        Column index to suppress (default 0).
    late_fraction : float
        Fraction of time series to use (late portion, after source decays).

    Returns
    -------
    callable(Result) -> scalar (JAX-differentiable)
    """
    def objective(result) -> jnp.ndarray:
        _require_time_series(result, "steer_probe_array")
        ts = result.time_series
        target = _channel_index(
            target_probe_idx, ts.shape[1], "steer_probe_array", "target_probe_idx",
        )
        suppress = _channel_index(
            suppress_probe_idx, ts.shape[1], "steer_probe_array", "suppress_probe_idx",
        )
        n = ts.shape[0]
        start = int(n * (1.0 - late_fraction))
        t = _probe_window(ts, target, start)
        s = _probe_window(ts, suppress, start)
        return -_energy_ratio(t, s)

    return objective
