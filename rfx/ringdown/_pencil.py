"""Identification numerics used by :mod:`rfx.ringdown`."""

from __future__ import annotations

from rfx.errors import RfxRefusal

from importlib import import_module
import math
from numbers import Number

import numpy as np

from rfx.measurement.matrix_pencil import (
    _decimate as _core_decimate,
    _pencil as _core_pencil,
    _to_original_rate as _core_to_original_rate,
    _fit_residues,
    _residue_memory_bytes,
    _decimation_factors,
    DECIMATION_GUARD,
    _FIR_HALF_OUTPUT_SAMPLES,
    _MIN_PENCIL_SAMPLES,
)

_harminv = import_module("rfx.harminv")

_STAGE1_FACTOR = 1.87
_STAGE2_FACTOR = 1.71


class IdentificationMemoryRefused(RfxRefusal):
    """An identification stage would exceed the configured memory bound."""

    __module__ = "rfx.ringdown"

    def __init__(self, stage, needed_bytes, bound_bytes, *, n_win, Nd, C, L, M, k, r):
        self.stage = stage
        self.needed_bytes = needed_bytes
        self.bound_bytes = bound_bytes
        self.n_win, self.Nd, self.C = n_win, Nd, C
        self.L, self.M, self.k, self.r = L, M, k, r
        self.unresolved, self.cause, self.block = False, "count", None
        name = "pencil" if stage == 1 else "residue fit"
        order = f"k={k}" if stage == 1 else f"rank={r}"
        super().__init__(
            f"identification would need {needed_bytes / 2**30:.2f} GiB "
            f"at stage {stage} ({name}; n_win={n_win}, Nd={Nd}, C={C}, L={L}, "
            f"{order}), above the {bound_bytes / 2**30:.2f} GiB bound; "
            "shorten the identification window, identify on fewer channels, "
            "or raise rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES")

    def _mark_unresolved(self, cause, block):
        """Attach partial-method metadata inside the existing memory span."""
        self.unresolved, self.cause, self.block = True, cause, block
        if cause == "linalg":
            clause = "the partial SVD stopped on a LAPACK error"
        elif cause == "block":
            clause = f"a partial-SVD block of b={block} exceeded the bound"
        else:
            clause = "the partial SVD reached the full SVD's operation count"
        self.args = (self.args[0].replace(
            "(pencil;", f"(pencil, full-SVD fallback after {clause};"),)

    def __reduce__(self):
        dimensions = {name: getattr(self, name) for name in ("n_win", "Nd", "C", "L", "M", "k", "r")}
        return (_restore_memory_refusal, (self.stage, self.needed_bytes, self.bound_bytes,
                                         dimensions, self.unresolved, self.cause, self.block))


def _restore_memory_refusal(stage, needed_bytes, bound_bytes, dimensions,
                            unresolved=False, cause="count", block=None):
    refusal = IdentificationMemoryRefused(stage, needed_bytes, bound_bytes, **dimensions)
    if unresolved:
        refusal._mark_unresolved(cause, block)
    return refusal


def _validate_memory_bound(bound):
    """Keep invalid public settings on the ValueError verdict path."""
    try:
        valid = (isinstance(bound, Number)
                 and not isinstance(bound, (bool, np.bool_, complex, np.complexfloating))
                 and 0 < bound <= math.inf)
    except (TypeError, ArithmeticError):
        valid = False
    if not valid:
        raise ValueError("rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES must be a positive finite number or math.inf")


def _check_identification_memory(n_win, shape, *, r=None, bound, pencil_parameter,
                                 factors=(), itemsize=16):
    """Refuse before the corresponding host stage; D1 keeps its old law."""
    _validate_memory_bound(bound)
    Nd, C = shape
    L = int(_harminv._pencil_columns(Nd, pencil_parameter))
    M = Nd - L
    k = min(M, L * C)
    stage = 1 if r is None else 2
    needed = (_STAGE1_FACTOR * 16 * (3*M*L*C + M*k + 2*k*L*C + 4*k*k)
              if r is None else _residue_memory_bytes(n_win, r, C))
    if factors:
        from rfx.measurement.residue_domain import _host_memory_components

        parts = _host_memory_components(n_win, shape, k if r is None else r, factors, itemsize,
                                        pencil_parameter=pencil_parameter)
        fit_needed = sum(value for name, value in parts.items() if not name.startswith('diagnostic_'))
        if r is None:
            needed += sum(value for name, value in parts.items()
                          if name.startswith(('original_', 'live_', 'retained_', 'filter_')))
            needed = max(needed, fit_needed)
        else:
            needed = fit_needed
    if needed > bound:
        raise IdentificationMemoryRefused(
            stage, needed, bound,
            n_win=n_win, Nd=Nd, C=C, L=L, M=M, k=k, r=r)
    if factors:
        return needed


def _check_run_identification_memory(plan):
    """Bound both host stages of the main window before the first lane step."""
    from rfx import ringdown as rd

    bound = rd.IDENTIFY_MEMORY_BOUND_BYTES
    _validate_memory_bound(bound)
    bins = plan.bins
    if plan.probe_mode:
        from rfx.ringdown._probe_channels import probe_reference
        peak = probe_reference(plan)
    else:
        peak = (float(np.float32(plan.sim._freq_max)) if bins is None else
                float(np.max(np.asarray(bins, dtype=np.float32 if plan.lane == "graded" else np.float64))))
    n_win = plan.n_steps - plan.n_start
    C = 2 * len(plan.wire_entries) + len(plan.identification_keys)
    _, Nd = _identification_plan(n_win, float(plan.dt), max(plan.freq_max, peak), C)
    rd._check_identification_memory(n_win, (Nd, C), bound=bound, pencil_parameter=rd.PENCIL_PARAMETER)
    capacity = rd.static_pole_bound(n_win, C, float(plan.dt), max(plan.freq_max, peak))
    rd._check_identification_memory(n_win, (Nd, C), r=capacity,
                                    bound=bound, pencil_parameter=rd.PENCIL_PARAMETER)


def _witness_identification(identify_window):
    """A long-window refusal is a failed witness, preserving the main result."""
    def identify_long_window(window):
        try:
            return identify_window(window)
        except IdentificationMemoryRefused as exc:
            raise ValueError(str(exc)) from exc
    return identify_long_window


def decimation_plan(n_samples: int, dt: float, freq_max: float) -> tuple:
    """harminv's plan for a window of ``n_samples``: ``(factors, kept samples)``."""
    from rfx.ringdown import HARMINV_MAX_MODES, PENCIL_PARAMETER

    factors, kept = _harminv._decimation_plan(
        int(n_samples), float(dt), float(freq_max), "auto",
        pencil_parameter=PENCIL_PARAMETER, max_modes=HARMINV_MAX_MODES)
    return tuple(int(q) for q in factors), int(kept)


def _identification_plan(n_window, dt, freq_max, n_channels):
    """Keep accepted plans; try capacity-preserving plans only after refusal."""
    from rfx import ringdown as rd

    default = decimation_plan(n_window, dt, freq_max)
    bound = rd.IDENTIFY_MEMORY_BOUND_BYTES
    parameter = rd.PENCIL_PARAMETER
    try:
        _check_identification_memory(
            n_window, (default[1], n_channels), bound=bound, pencil_parameter=parameter)
        return default
    except IdentificationMemoryRefused:
        pass
    if not (1.0 / dt > DECIMATION_GUARD * freq_max):
        return default
    columns = _harminv._pencil_columns(n_window, parameter)
    capacity = min(rd.HARMINV_MAX_MODES + 1, columns, n_window - columns)
    target = int(1.0 / dt / (4.0 * freq_max))
    trim = 2 * _FIR_HALF_OUTPUT_SAMPLES
    target = min(target, (n_window - 1) // (max(_MIN_PENCIL_SAMPLES, capacity) + trim - 1))
    for q in range(target, 1, -1):
        factors = tuple(_decimation_factors(q))
        kept = n_window
        for factor in factors:
            kept = (kept + factor - 1) // factor - trim
            columns = _harminv._pencil_columns(kept, parameter)
            if kept < _MIN_PENCIL_SAMPLES or min(columns, kept - columns) < capacity:
                break
        else:
            try:
                _check_identification_memory(
                    n_window, (kept, n_channels), bound=bound, pencil_parameter=parameter)
                return factors, kept
            except IdentificationMemoryRefused:
                pass
    return default


def _decimate(Y: np.ndarray, factors) -> np.ndarray:
    """Keep the original patchable FIR entry point."""
    return _core_decimate(Y, factors, decimate_fn=_harminv.scipy_decimate)


def _partial_fits(shape, b):
    """Check a block's charge before any partial-method allocation."""
    from rfx import ringdown as rd
    from rfx.measurement._hankel_svd import _partial_memory_bytes

    bound = rd.IDENTIFY_MEMORY_BOUND_BYTES
    _validate_memory_bound(bound)
    columns = int(_harminv._pencil_columns(shape[0], rd.PENCIL_PARAMETER))
    return _partial_memory_bytes(shape, columns, b) <= bound


def _pencil(Yd: np.ndarray, sv_rel: float, unit_tol: float, *, svd="full", n_win=None):
    """Keep ringdown's configured pencil fraction and uncapped rank."""
    from rfx import ringdown as rd

    parameter = rd.PENCIL_PARAMETER
    if svd == "partial":
        from rfx.measurement._hankel_svd import _PartialSVD

        result = _core_pencil(Yd, sv_rel, unit_tol, pencil_parameter=parameter,
                              svd=svd, fits=lambda b: _partial_fits(Yd.shape, b))
        if not isinstance(result, _PartialSVD):
            return result
        result.operator = None
        try:
            rd._check_identification_memory(
                n_win, Yd.shape, bound=rd.IDENTIFY_MEMORY_BOUND_BYTES,
                pencil_parameter=parameter)
        except IdentificationMemoryRefused as exc:
            refusal = IdentificationMemoryRefused(
                exc.stage, exc.needed_bytes, exc.bound_bytes,
                n_win=exc.n_win, Nd=exc.Nd, C=exc.C, L=exc.L, M=exc.M,
                k=exc.k, r=exc.r)
            refusal._mark_unresolved(result.cause, result.b)
            raise refusal from exc

    return _core_pencil(Yd, sv_rel, unit_tol, pencil_parameter=parameter)


def _to_original_rate(lam_dec: np.ndarray, D: int, dt: float, guard):
    """Preserve ringdown's two-value private interface."""
    s, n_guard, _ = _core_to_original_rate(lam_dec, D, dt, guard)
    return s, n_guard


def _on_nearest_bin(s, f_bins, record_s: float) -> np.ndarray:
    """Each pole moved onto the nearest requested bin within ``1 / record_s``.

    A record of length ``T`` places a pole's frequency only to about ``1/T``:
    an unresolved pair is identified as one pole between its members, which
    can sit far from every bin while the members sit on bins. For the floor a
    pole is weighed as if it sat on the nearest bin it could be on; its decay
    and residue are kept. A pole with no bin within ``1/T`` is left in place.
    """
    s = np.asarray(s, dtype=np.complex128)
    fb = np.asarray(f_bins, dtype=np.float64)
    if s.size == 0 or fb.size == 0 or not record_s > 0.0:
        return s
    f = s.imag / (2.0 * np.pi)
    j = np.argmin(np.abs(fb[None, :] - f[:, None]), axis=1)
    near = ((np.abs(fb[j] - f) <= 1.0 / float(record_s))
            & (np.abs(f) >= 1.0 / float(record_s)))
    return np.where(near, s.real + 1j * 2.0 * np.pi * fb[j], s)
