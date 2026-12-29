"""Waveguide travelling waves and S-parameter extraction.

``WAVEGUIDE_PHASE_MAG_FLOOR`` is an absolute magnitude floor on the unit scattering scale.
"""

from __future__ import annotations

from collections.abc import Mapping
from rfx.measurement.calculator_drive import calculator_drive

from rfx.model.waveguide_aperture import validate_uniform_waveguide_ports

from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from numpy.typing import DTypeLike
    from rfx.grid import Grid
    from rfx.core.yee import MaterialArrays

from rfx.model.host_assembly import commit_like, commit_to_device, single_committed_device
import jax.numpy as jnp
import numpy as np
from rfx.boundaries.axes import resolve_cpml_axes
from rfx.core.jax_utils import is_tracer
from rfx.model.waveguide_modes import (
    port_light_speed, propagation_pitch,
    WaveguidePortConfig,
)
from rfx.core.scale import Scaled, over_power_of_two
from rfx.measurement.waveguide_power import (
    beta_beside, modal_waves, mode_impedance, power_wave_defined, power_wave_pair, finite_wave_ratio, flux_reflection, flux_scattering, mask_power_wave, power_wave_ratio,
    warn_power_waves,
)
from rfx.measurement.record_end import echo_delay_bound
from rfx.measurement.settling import (
    S_MATRIX_RECORDS, settling_db_from_port_records,
)


WAVEGUIDE_PHASE_MAG_FLOOR = 0.30

WAVEGUIDE_PHASE_BETA_CONVENTION = "yee_discrete_at_port_f_cutoff"


class _BoundaryKw(TypedDict):
    """The boundary keywords of ``rfx.stepping.uniform_loop.run``, shared by every drive's runs."""

    boundary: str
    cpml_axes: str | None
    pec_axes: str | None
    periodic: tuple[bool, bool, bool] | None


def _commit_run_materials(materials, *sources):
    from rfx.model.host_assembly import assembly_device
    return commit_like(materials, *sources) if assembly_device() is None else materials


def s21_phase_residual_deg_rms(
    s_params,
    freqs,
    *,
    f_cutoff_hz: float,
    dt: float,
    dx: float,
    length_m: float,
    mag_floor: float = WAVEGUIDE_PHASE_MAG_FLOOR, medium=None,
):
    """RMS of ``wrap(angle(S21) + beta(f) * L)`` over the measured bins, degrees.

    Defined for an EMPTY or matched guide between the two reference planes:
    a device between them adds its own transmission phase to ``angle(S21)``,
    and this number then measures the device against ``-beta*L``, not the
    port. The reference assumes constant axial pitch and intact propagation phase.

    The discretization witness for the waveguide port. On the empty
    matched WR-90 guide the |S11| magnitude near cutoff carries a
    dx-independent term set by whether the far-boundary round trip fits inside
    the DFT record, so an order fitted to it is a clipping artefact. This phase
    residual does not pass through the absorber at all: measured invariant to
    absorber thickness (3x), record length (2.5x) and precision, and second
    order in dx at every band down to ``f/f_c = 1.010``
    (``tests/fixtures/waveguide_vi_envelope/s21_phase_residual_witness.json``).
    That is what makes it able to answer "is the port the problem?" when a
    reflection number looks wrong.

    ``beta`` is the EXTRACTOR'S OWN: ``_compute_beta`` at the port config's
    discrete ``f_cutoff``, ``dt`` and normal pitch ``dx`` — the same call
    ``_shift_modal_waves`` uses to move a wave between reference planes. A
    continuous-medium ``sqrt(k^2 - kc^2)`` would fold the Yee dispersion of the
    grid into the residual and stop it being a statement about the port.

    ``length_m`` is the de-embedded separation of the two reference planes
    along the propagation axis, read off the result's ``reference_planes``.

    Bins whose ``|S21|`` falls below ``mag_floor`` carry no usable phase and
    are dropped from the RMS; ``masked_bins`` in the returned metadata says how
    many. Returns ``(None, meta)`` — never a vacuous zero — when the S-matrix
    is not 2x2, when a value is traced, or when no bin survives the mask. Pure
    host-side NumPy on arrays the caller already has; it perturbs nothing.
    """
    meta = {
        "beta_convention": WAVEGUIDE_PHASE_BETA_CONVENTION,
        "f_cutoff_hz": None,
        "L_m": None,
        "n_bins": 0,
        "masked_bins": 0,
    }
    if is_tracer(s_params) or is_tracer(freqs):
        meta["reason"] = "traced arrays (AD path); the witness is host-side"
        return None, meta
    s = np.asarray(s_params)
    if s.ndim != 3 or s.shape[0] != 2 or s.shape[1] != 2:
        meta["reason"] = (
            f"S-matrix shape {tuple(s.shape)} is not a two-port (2, 2, n_freqs)"
        )
        return None, meta
    f = np.asarray(freqs, dtype=float).ravel()
    s21 = np.asarray(s[1, 0], dtype=complex).ravel()
    if f.size == 0 or f.size != s21.size:
        meta["reason"] = "frequency grid and S21 column have different lengths"
        return None, meta

    f_c = float(f_cutoff_hz)
    L = float(length_m)
    meta["f_cutoff_hz"] = f_c
    meta["L_m"] = L
    if not np.isfinite(L) or L <= 0.0:
        meta["reason"] = "reference-plane separation is not a positive length"
        return None, meta

    from rfx.model.waveguide_modes import _compute_beta, PortMedium

    beta = np.real(np.asarray(_compute_beta(
        jnp.asarray(f), f_c, dt=float(dt), dx=float(dx), medium=medium or PortMedium()),
        dtype=complex))
    keep = np.isfinite(np.abs(s21)) & (np.abs(s21) >= float(mag_floor))
    keep &= np.isfinite(beta)
    meta["masked_bins"] = int((~keep).sum())
    meta["n_bins"] = int(keep.sum())
    if not keep.any():
        meta["reason"] = (
            f"every bin's |S21| fell below the phase mask floor "
            f"{float(mag_floor):g}; a fully masked band would report a "
            f"vacuous 0 degrees"
        )
        return None, meta
    resid = np.angle(s21[keep]) + beta[keep] * L
    resid = (resid + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.degrees(np.sqrt(np.mean(resid ** 2)))), meta


def _waveguide_s21_phase_residual(s_params, freqs, reference_planes, cfgs,
                                  *, normalize=None, announce: bool = True):
    """The S21 phase residual for one assembled two-port waveguide result.

    Reads the beta ingredients off the port configs the extractor itself ran
    with (``f_cutoff``, ``dt``, normal pitch) and the length off the reference planes
    the result reports, then prints ONE banner line after the settling line.

    Post-solve and report-only: no gate, no tolerance, no effect on any
    returned number. Silent (and ``None``) whenever the residual is not
    defined — a non-two-port result, a traced AD run, two ports on different
    axes or with different discrete cutoffs, a varying axial pitch, or a fully
    masked band. All
    normalization lanes retain propagation phase and report the residual.

    Scope of the claim: a port witness only for an EMPTY or matched guide
    between the two reference planes. A device between them adds its own
    transmission phase to ``angle(S21)``, and the same number then reads the
    device against ``-beta*L``. The banner says so.
    """
    meta = {
        "beta_convention": WAVEGUIDE_PHASE_BETA_CONVENTION,
        "f_cutoff_hz": None,
        "L_m": None,
        "n_bins": 0,
        "masked_bins": 0,
        "normalize": normalize,
    }
    cfgs = [c[0] if isinstance(c, list) else c for c in cfgs]
    if len(cfgs) != 2:
        meta["reason"] = f"{len(cfgs)} waveguide ports; the residual is two-port"
        return None, meta
    axes = {str(getattr(c, "normal_axis", "") or "") for c in cfgs}
    if len(axes) != 1:
        meta["reason"] = f"ports on different normal axes {sorted(axes)}"
        return None, meta
    if any(getattr(c, "h_offsets", ()) for c in cfgs) or propagation_pitch(cfgs[0]) != propagation_pitch(cfgs[1]):
        meta["reason"] = "The S21 phase residual needs constant axial pitch. Use a uniform guide for this check."
        return None, meta
    fc = [float(c.f_cutoff) for c in cfgs]
    if fc[0] <= 0.0 or abs(fc[1] - fc[0]) > 1e-9 * fc[0]:
        meta["reason"] = (
            f"the two ports carry different discrete cutoffs "
            f"({fc[0]:.6g} Hz, {fc[1]:.6g} Hz), so one -beta*L is not defined"
        )
        return None, meta
    planes = np.asarray(reference_planes, dtype=float).ravel()
    if planes.size != 2:
        meta["reason"] = "reference_planes does not carry one plane per port"
        return None, meta
    rms, meta = s21_phase_residual_deg_rms(
        s_params, freqs,
        f_cutoff_hz=fc[0], dt=float(cfgs[0].dt), dx=float(propagation_pitch(cfgs[0])), medium=cfgs[0].medium,
        length_m=abs(float(planes[1]) - float(planes[0])),
    )
    meta["normalize"] = normalize
    if rms is not None and announce:
        print(
            f"  [WAVEGUIDE S-MATRIX] S21 phase residual vs -beta*L: "
            f"{rms:.4g} deg rms over {meta['n_bins']} bins (beta from the "
            f"port's discrete cutoff {meta['f_cutoff_hz'] / 1e9:.5g} GHz, "
            f"L = {meta['L_m']:.6g} m; port discretization witness for an "
            f"EMPTY or matched guide between the planes -- a device between "
            f"them adds its own transmission phase; not a gate)"
        )
    return rms, meta


def _co_located_current_spectrum(cfg: WaveguidePortConfig, current_dft: jnp.ndarray) -> jnp.ndarray:
    from rfx.measurement.modal import legacy_current_spectrum
    return legacy_current_spectrum(cfg, current_dft)


def _extract_global_waves(
    cfg: WaveguidePortConfig,
    voltage_dft: jnp.ndarray,
    current_dft: jnp.ndarray,
    plane: int | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return global (+x/-x) modal waves from the modal V/I spectra of one plane, by default the reference plane."""
    return modal_waves(cfg, voltage_dft, current_dft, cfg.ref_x if plane is None else plane)


def _rect_dft(time_series: jnp.ndarray, freqs: jnp.ndarray, dt: float,
              n_valid: jnp.ndarray | int, kind: str = 'E') -> jnp.ndarray:
    from rfx.measurement.modal import rect_dft
    return rect_dft(time_series, freqs, dt, n_valid, kind)


def _extract_global_waves_from_time_series(
    cfg: WaveguidePortConfig,
    voltage_t: jnp.ndarray,
    current_t: jnp.ndarray,
    plane: int | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Post-scan: rect-DFT the time series, then run the standard wave decomp.

    Mirrors ``_extract_global_waves`` but takes raw time-series inputs
    and computes the DFT in post-processing — eliminating the in-scan
    windowed/gated accumulator path that integrates partially-decayed
    standing waves and produces ``|S11| → ∞`` as the gate widens.
    """
    n_valid = cfg.n_steps_recorded
    voltage_dft = _rect_dft(voltage_t, cfg.freqs, cfg.dt, n_valid)
    current_dft = _rect_dft(current_t, cfg.freqs, cfg.dt, n_valid, 'H')
    return _extract_global_waves(cfg, voltage_dft, current_dft, plane)


def _extract_port_waves(
    cfg: WaveguidePortConfig,
    voltage_dft: jnp.ndarray,
    current_dft: jnp.ndarray,
    plane: int | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return port-local (incident, outgoing) waves.

    For a positive-direction port (`+x`, `+y`, `+z`), incident is the local
    forward wave and outgoing is the local backward wave. For a negative
    direction port, the mapping is reversed.
    """
    forward, backward = _extract_global_waves(cfg, voltage_dft, current_dft, plane)
    if cfg.direction.startswith("+"):
        return forward, backward
    return backward, forward


def _extract_port_waves_from_time_series(
    cfg: WaveguidePortConfig,
    voltage_t: jnp.ndarray,
    current_t: jnp.ndarray,
    plane: int | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Time-series variant of ``_extract_port_waves`` (post-scan rect DFT)."""
    forward, backward = _extract_global_waves_from_time_series(
        cfg, voltage_t, current_t, plane
    )
    if cfg.direction.startswith("+"):
        return forward, backward
    return backward, forward


def waveguide_plane_positions(cfg: WaveguidePortConfig) -> dict[str, float]:
    """Physical source/reference/probe positions along the port normal axis.

    When `cfg` comes from `rfx.api.Simulation`, these are domain-relative
    physical coordinates along the active port-normal axis. For lower-level
    manual setups without `x_position`,
    they fall back to the padded-grid coordinate origin.
    """
    return {
        "source": cfg.source_x_m,
        "reference": cfg.reference_x_m,
        "probe": cfg.probe_x_m,
    }


def _mode_indices_from_config(cfg: WaveguidePortConfig) -> tuple[int, int]:
    """Best-effort extraction of (m, n) mode indices from a config.

    Uses the cutoff frequency and aperture dimensions to identify the mode.
    """
    if getattr(cfg, "mode_indices", (0, 0)) != (0, 0):
        return cfg.mode_indices
    a, b = cfg.a, cfg.b
    fc = cfg.f_cutoff
    kc = 2 * np.pi * fc / port_light_speed(cfg)
    kc_sq = kc ** 2

    best_err = float('inf')
    best_mn = (0, 0)
    for m in range(0, 8):
        for n in range(0, 8):
            if m == 0 and n == 0:
                continue
            kc_sq_an = (m * np.pi / a) ** 2 + (n * np.pi / b) ** 2
            err = abs(kc_sq - kc_sq_an) / max(kc_sq_an, 1e-30)
            if err < best_err:
                best_err = err
                best_mn = (m, n)
    if best_err < 0.35:
        return best_mn
    return (0, 0)


def _shift_modal_waves(
    forward: jnp.ndarray,
    backward: jnp.ndarray,
    beta: jnp.ndarray,
    shift_m: float,
    step_sign: int = 1,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Shift modal waves to a new reference plane.

    `shift_m` is in GLOBAL coordinates along the port normal axis. For a
    "+x" port (``step_sign=+1``) `shift_m > 0` moves the reporting plane
    downstream (local-forward). For a "-x" port (``step_sign=-1``) the
    local-forward direction is -x in global coords, so the incident-wave
    phase flips: we convert to local via ``local_shift = shift_m *
    step_sign`` and apply the same formula.

    Use ``step_sign`` for the propagation direction: unconditionally applying the "+x" formula gives the wrong sign for
    negative-direction ports and only half-corrects reference-plane phase shifts.
    """
    if shift_m == 0.0:
        return forward, backward
    local_shift = shift_m * step_sign
    shift = jnp.asarray(local_shift, dtype=beta.dtype)
    forward_shifted = forward * jnp.exp(-1j * beta * shift)
    backward_shifted = backward * jnp.exp(+1j * beta * shift)
    return forward_shifted, backward_shifted


def require_probe_medium(cfg):
    """A probe wave can only be split with the medium at its own plane."""
    if not cfg.probe_medium_matches:
        raise ValueError(
            f"Waveguide port {cfg.port_name!r}: probe plane {cfg.probe_x_m} m "
            f"has {cfg.probe_medium_description}; port medium is {cfg.medium}. "
            "S21 requires a matching probe medium.")


def extract_waveguide_sparams(
    cfg: WaveguidePortConfig,
    *,
    ref_shift: float = 0.0,
    probe_shift: float = 0.0,
    v_ref_dft: jnp.ndarray | None = None,
    i_ref_dft: jnp.ndarray | None = None,
    v_probe_dft: jnp.ndarray | None = None,
    i_probe_dft: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Extract (S11, S21) with optional reference-plane shifts.

    Callers can either:

    1. Pass V/I DFT spectra explicitly via the ``*_dft`` keyword args
       (used by direct unit-test mock paths and by callers that have
       precomputed the spectra outside the FDTD scan); OR
    2. Use ``extract_waveguide_port_waves`` /
       ``extract_waveguide_s_matrix`` which run the canonical post-scan
       rectangular full-record DFT on ``cfg.v_ref_t`` / ``cfg.i_ref_t``.

    When the explicit DFTs are not provided this function falls back to
    the post-scan rect-DFT path on the recorded time series.

    Parameters
    ----------
    ref_shift : float
        Metres to shift the reference-plane reporting location relative to the
        stored reference probe. Positive is downstream (+x), negative upstream.
    probe_shift : float
        Metres to shift the probe-plane reporting location relative to the
        stored probe plane. Positive is downstream (+x), negative upstream.
    v_ref_dft, i_ref_dft, v_probe_dft, i_probe_dft : array or None
        Optional precomputed V/I spectra at the reference and probe
        planes. When all are given the wave decomposition runs against
        them directly; otherwise the recorded time-series on ``cfg`` is
        used.
    """
    return _extract_waveguide_sparams(
        cfg,
        ref_shift=ref_shift,
        probe_shift=probe_shift,
        v_ref_dft=v_ref_dft,
        i_ref_dft=i_ref_dft,
        v_probe_dft=v_probe_dft,
        i_probe_dft=i_probe_dft,
        warn_cutoff=True,
    )


def _extract_waveguide_sparams(
    cfg: WaveguidePortConfig,
    *,
    ref_shift: float = 0.0,
    probe_shift: float = 0.0,
    v_ref_dft: jnp.ndarray | None = None,
    i_ref_dft: jnp.ndarray | None = None,
    v_probe_dft: jnp.ndarray | None = None,
    i_probe_dft: jnp.ndarray | None = None,
    warn_cutoff: bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Extract S entries, optionally suppressing an already emitted cutoff notice."""
    require_probe_medium(cfg)
    step_sign = 1 if cfg.direction.startswith("+") else -1
    explicit = (
        v_ref_dft is not None and i_ref_dft is not None
        and v_probe_dft is not None and i_probe_dft is not None
    )
    if explicit:
        a_ref, b_ref = _extract_port_waves(cfg, v_ref_dft, i_ref_dft)
        a_probe, b_probe = _extract_port_waves(cfg, v_probe_dft, i_probe_dft, cfg.probe_x)
    else:
        a_ref, b_ref = _extract_port_waves_from_time_series(
            cfg, cfg.v_ref_t, cfg.i_ref_t,
        )
        a_probe, b_probe = _extract_port_waves_from_time_series(
            cfg, cfg.v_probe_t, cfg.i_probe_t, cfg.probe_x,
        )
    a_ref, b_ref = _shift_modal_waves(a_ref, b_ref, beta_beside(cfg, cfg.ref_x, ref_shift), ref_shift, step_sign)
    a_probe, b_probe = _shift_modal_waves(
        a_probe, b_probe, beta_beside(cfg, cfg.probe_x, probe_shift), probe_shift, step_sign)
    if warn_cutoff:
        warn_power_waves([cfg])
    s11 = power_wave_ratio(b_ref, a_ref, cfg, cfg)
    s21 = power_wave_ratio(a_probe, a_ref, cfg, cfg)
    return s11, s21


def extract_waveguide_s21(cfg: WaveguidePortConfig,
                          dt: float = 0.0,
                          *,
                          ref_shift: float = 0.0,
                          probe_shift: float = 0.0) -> jnp.ndarray:
    """Extract S21 from forward-wave modal amplitudes with optional de-embedding."""
    _, s21 = extract_waveguide_sparams(
        cfg,
        ref_shift=ref_shift,
        probe_shift=probe_shift,
    )
    return s21


def extract_waveguide_s11(cfg: WaveguidePortConfig,
                          *,
                          ref_shift: float = 0.0) -> jnp.ndarray:
    """Extract S11 from backward/forward modal amplitudes with optional de-embedding."""
    a_ref, b_ref = _port_waves(cfg, ref_shift=ref_shift)
    warn_power_waves([cfg])
    return power_wave_ratio(b_ref, a_ref, cfg, cfg)


def extract_waveguide_port_waves(
    cfg: WaveguidePortConfig,
    *,
    ref_shift: float = 0.0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return port-local (incident, outgoing) waves at a shifted reference plane.

    A bin at which the mode does not travel carries no wave: NaN, with a
    ``WaveguideCutoffWarning``.

    The spectra are recomputed POST-SCAN from the per-step modal V/I
    time series via a rectangular full-record DFT (matching OpenEMS's
    ``utilities.DFT_time2freq``).
    """
    warn_power_waves([cfg])
    defined = power_wave_defined(cfg)
    return tuple(mask_power_wave(wave, defined) for wave in _port_waves(cfg, ref_shift=ref_shift))


def _port_waves(cfg, *, ref_shift=0.0):
    """The two waves of every bin; at a bin without a wave the numbers have no meaning and the caller masks them."""
    step_sign = 1 if cfg.direction.startswith("+") else -1
    a_ref, b_ref = _extract_port_waves_from_time_series(
        cfg, cfg.v_ref_t, cfg.i_ref_t,
    )
    return _shift_modal_waves(a_ref, b_ref, beta_beside(cfg, cfg.ref_x, ref_shift), ref_shift, step_sign)


def _s_matrix_dtypes(field_dtype, port_cfgs):
    """Promote field, record, frequency, and JAX default float precision."""
    record_dtype = jnp.result_type(
        jnp.float32 if field_dtype is None else field_dtype,
        jnp.float32,
        jnp.result_type(float),
        *(cfg.v_probe_t.dtype for cfg in port_cfgs),
        *(cfg.freqs.dtype for cfg in port_cfgs),
    )
    return record_dtype, jnp.result_type(record_dtype, 1j)


def _s_matrix_port_waves(cfg, *, ref_shift):
    """Store modal amplitudes with the JAX default float precision floor."""
    waves = _port_waves(cfg, ref_shift=ref_shift)
    complex_dtype = jnp.result_type(
        cfg.v_ref_t.dtype, cfg.freqs.dtype, jnp.result_type(float), 1j,
    )
    return tuple(wave.astype(complex_dtype) for wave in waves)


def _same_mode(a, b):
    """Equal wave impedances, known before the run; a traced cutoff is never taken as equal."""
    if is_tracer(a.f_cutoff) or is_tracer(b.f_cutoff):
        return False
    return (a.mode_type, a.f_cutoff, a.medium) == (b.mode_type, b.f_cutoff, b.medium)


def _between_modes(receiving, driving, defined):
    """Ratio of two modes' voltage waves times this is their power-wave ratio; 1 where not ``defined``."""
    zi, zj = mode_impedance(receiving), mode_impedance(driving)
    return jnp.sqrt(finite_wave_ratio(zj, zi, defined) + jnp.where(defined, 0, 1))


def extract_waveguide_s_column(configs, drive_idx, ref_shifts):
    """Raw power-wave column (receiving port, frequency), on the JAX tape."""
    a_drive, _b_drive = _s_matrix_port_waves(
        configs[drive_idx],
        ref_shift=ref_shifts[drive_idx],
    )
    col_slices: list[jnp.ndarray] = []
    for recv_idx, cfg in enumerate(configs):
        _a_recv, b_recv = _s_matrix_port_waves(
            cfg,
            ref_shift=ref_shifts[recv_idx],
        )
        drive_cfg = configs[drive_idx]
        defined = power_wave_pair(cfg, drive_cfg)
        ratio = finite_wave_ratio(b_recv, a_drive, defined)
        if not _same_mode(cfg, drive_cfg):
            ratio = ratio * _between_modes(cfg, drive_cfg, defined)
        col_slices.append(mask_power_wave(ratio, defined))
    return jnp.stack(col_slices, axis=0)


def extract_waveguide_s_matrix(
    grid: Grid,
    materials: MaterialArrays,
    port_cfgs: list[WaveguidePortConfig],
    n_steps: int,
    *,
    boundary: str = "cpml",
    cpml_axes: str | None = None,
    pec_axes: str = "yz",
    periodic: tuple[bool, bool, bool] | None = None,
    debye: tuple | None = None,
    lorentz: tuple | None = None,
    ref_shifts: list[float] | tuple[float, float] | None = None,
    aniso_eps: tuple | None = None,
    conformal_weights: tuple | None = None,
    aniso_inv_eps: tuple | None = None,
    checkpoint_segments: int | None = None,
    return_settling: bool = False,
    settling_details: list | None = None,
    echo_bound: Mapping[str, float | str | None] | None = None,
    sheet_impedance: object | None = None,
    pec_edge_masks: tuple | None = None,
    field_dtype: DTypeLike | None = None,
) -> "jnp.ndarray | tuple[jnp.ndarray, np.ndarray]":
    """Assemble an x-directed waveguide S-matrix via one-driven-port-at-a-time runs.

    ``field_dtype`` is forwarded to every core run; ``None`` uses float32.
    Modal records preserve their precision and widen for field storage.
    Spectra and S promote the record and frequency dtypes.

    PEC realization: interior ``Box(material='pec')`` walls
    reach this lane as the realized edge masks ``pec_edge_masks``
    (``rfx.boundaries.pec.realized_pec_edge_masks``), applied per step by
    the shared ``apply_pec_edges``.  An empty-guide REFERENCE run gets no interior edge
    masks; per-port reference geometry supplies its own.


    ``return_settling=True`` additionally returns the
    per-driven-run pole-tail amplitude witness: ``(S, settling_db)`` with
    ``settling_db`` shape ``(n_ports,)`` from
    :func:`settling_db_from_port_records` (NaN per run under tracing).
    Default ``False`` keeps the legacy single-array return for existing
    callers, and the S values are identical either way — the witness is
    post-processing of records the scan already produces.

    checkpoint_segments : int or None
        When set, enables segmented gradient checkpointing on each per-port
        FDTD run (forwarded to ``rfx.simulation.run`` as
        ``checkpoint=True, checkpoint_segments=K``).  See
        :meth:`Simulation.compute_waveguide_s_matrix` for full semantics.
    """
    cpml_axes = resolve_cpml_axes(grid, cpml_axes)
    validate_uniform_waveguide_ports(grid, port_cfgs, pec_axes, periodic)
    if len(port_cfgs) < 2:
        raise ValueError(
            "extract_waveguide_s_matrix requires at least two waveguide ports"
        )
    if ref_shifts is None:
        ref_shifts = tuple(0.0 for _ in port_cfgs)
    if len(ref_shifts) != len(port_cfgs):
        raise ValueError("ref_shifts must match the number of waveguide ports when provided")

    from rfx.stepping.uniform_loop import run as run_simulation

    template_cfgs = tuple(port_cfgs)
    warn_power_waves(template_cfgs)
    record_dtype, complex_dtype = _s_matrix_dtypes(field_dtype, template_cfgs)
    n_ports = len(template_cfgs)
    s_cols: list[jnp.ndarray] = []
    settling_runs: list[float] = []

    def _reset_cfg(cfg: WaveguidePortConfig, drive_enabled: bool) -> WaveguidePortConfig:
        zeros_t = jnp.zeros_like(cfg.v_probe_t, dtype=record_dtype)
        return commit_to_device(cfg._replace(
            src_amp=calculator_drive(drive_enabled, amplitude=cfg.src_amp),
            v_probe_t=zeros_t,
            v_ref_t=zeros_t,
            i_probe_t=zeros_t,
            i_ref_t=zeros_t,
            v_inc_t=zeros_t,
            n_steps_recorded=jnp.zeros_like(cfg.n_steps_recorded),
        ), single_committed_device(cfg))

    for drive_idx in range(n_ports):
        driven_cfgs = [
            _reset_cfg(cfg, drive_enabled=(idx == drive_idx))
            for idx, cfg in enumerate(template_cfgs)
        ]
        _wg_checkpoint = checkpoint_segments is not None
        materials = _commit_run_materials(materials, materials, driven_cfgs)
        result = run_simulation(
            grid,
            materials,
            n_steps,
            boundary=boundary,
            cpml_axes=cpml_axes,
            pec_axes=pec_axes,
            periodic=periodic,
            debye=debye,
            lorentz=lorentz,
            waveguide_ports=driven_cfgs,
            aniso_eps=aniso_eps,
            conformal_weights=conformal_weights,
            aniso_inv_eps=aniso_inv_eps,
            pec_edge_masks=pec_edge_masks,
            checkpoint=_wg_checkpoint,
            checkpoint_segments=checkpoint_segments,
            sheet_impedance=sheet_impedance,
            field_dtype=field_dtype,
        )
        final_cfgs = result.waveguide_ports or ()
        if len(final_cfgs) != n_ports:
            raise RuntimeError("waveguide S-matrix extraction expected one final config per port")
        if return_settling:
            from rfx.measurement.record_readers import waveguide_s_reader
            value, detail = settling_db_from_port_records(
                final_cfgs, drive_index=drive_idx,
                echo_bound=(echo_bound if echo_bound is not None else echo_delay_bound(
                    grid, materials=materials, debye=debye, lorentz=lorentz,
                    waveguide_ports=final_cfgs)),
                freq_max=getattr(grid, "freq_max", None),
                return_detail=True, names=S_MATRIX_RECORDS, reader=waveguide_s_reader(final_cfgs, drive_idx))
            settling_runs.append(value)
            if settling_details is not None:
                settling_details.append(detail)


        s_cols.append(extract_waveguide_s_column(final_cfgs, drive_idx, ref_shifts))

    s_matrix = jnp.stack(s_cols, axis=1).astype(complex_dtype)
    if return_settling:
        return s_matrix, np.asarray(settling_runs, dtype=float)
    return s_matrix


def _paired_column_settling(
    device, reference, *, drive_index, device_echo_bound, reference_echo_bound, freq_max, port_of=None,
):
    """Judge the device column and only the reference port used to normalize it."""
    from rfx.sparams._record_selection import _combine_rows

    _, device_detail = settling_db_from_port_records(
        device, drive_index=drive_index, names=S_MATRIX_RECORDS, echo_bound=device_echo_bound,
        freq_max=freq_max, return_detail=True)
    _, reference_detail = settling_db_from_port_records(
        reference, drive_index=drive_index, reference_only=True, names=S_MATRIX_RECORDS, port_of=port_of,
        echo_bound=reference_echo_bound, freq_max=freq_max, return_detail=True)
    bins = np.empty(0) if is_tracer(device[0].freqs) else np.asarray(device[0].freqs)
    column = _combine_rows([device_detail, reference_detail], bins)
    for key in ('eligible_per_port', 'withheld_bins'):
        if key in device_detail:
            column[key] = device_detail[key]
    return (float('nan') if column['db'] is None else column['db']), column


def extract_waveguide_s_matrix_flux(
    grid,
    materials,
    ref_materials,
    port_cfgs: list[WaveguidePortConfig],
    n_steps: int,
    *,
    boundary: str = "cpml",
    cpml_axes: str | None = None,
    pec_axes: str = "yz",
    periodic: tuple[bool, bool, bool] | None = None,
    debye: tuple | None = None,
    lorentz: tuple | None = None,
    ref_debye: tuple | None = None,
    ref_lorentz: tuple | None = None,
    ref_shifts: list[float] | tuple[float, ...] | None = None,
    aniso_eps: tuple | None = None,
    conformal_weights: tuple | None = None,
    ref_aniso_eps: tuple | None = None,
    ref_conformal: tuple | None = None,
    aniso_inv_eps: tuple | None = None,
    ref_aniso_inv_eps: tuple | None = None,
    ref_materials_per_port: "list | None" = None,
    sheet_impedance: object | None = None,
    pec_edge_masks: tuple | None = None,
    ref_pec_edge_masks_per_port: "list | None" = None,
    ref_tensors_per_port: "list | None" = None,
    checkpoint_segments: int | None = None,
    return_settling: bool = False,
    settling_details: list | None = None,
    echo_bound: Mapping[str, float | str | None] | None = None,
    field_dtype=None,
) -> "jnp.ndarray | tuple[jnp.ndarray, np.ndarray]":
    """Hybrid power-flux magnitude + modal phase waveguide S-matrix.

    ``field_dtype`` is forwarded to every core run; ``None`` uses float32.
    Modal records preserve their precision and widen for field storage.
    Spectra and S promote the record and frequency dtypes.

    PEC realization: interior ``Box(material='pec')`` walls
    reach this lane as the realized edge masks ``pec_edge_masks``
    (``rfx.boundaries.pec.realized_pec_edge_masks``), applied per step by
    the shared ``apply_pec_edges``.  Folding a PEC cell mask into ``sigma = 1e10`` would damp only the components
    indexed by the occupied cell, omitting the far face of a one-cell-thick wall or iris.  An empty-guide REFERENCE run
    gets no interior edge
    masks; per-port reference geometry supplies its own.


    ``return_settling=True``: returns ``(S, settling_db)``;
    the witness per drive covers the delivered device entries and the
    driven reference port (the reference run produces the ``P_inc``/``a_inc``
    normalization, so its truncation corrupts the same S values). Scope:
    modal port records only — non-modal power crossing the flux plane
    enters the |S| magnitudes but is orthogonal-projected out of the
    witness. NaN per run under tracing. Default ``False`` keeps the
    legacy single-array return; S is identical either way.

    ``ref_materials_per_port`` (optional): a per-driven-port list of reference
    materials. These must be PEC-FOLDED (walls as sigma≈1e10) exactly like the
    device ``materials`` the caller passes in — NOT raw ``_build_materials``
    output, where interior ``Box(material='pec')`` walls are NOT yet in
    eps/sigma (they are folded from a pec-mask by ``compute_waveguide_s_matrix``
    before this call). For a STRAIGHT guide the device PEC walls also bound the
    homogeneous reference (walls come from ``pec_axes``), so a single matched
    ``ref_materials`` yields the correct guided incident power P_inc. For a
    JUNCTION (T/branch, walls in ``materials`` with ``cpml_axes`` open), a vacuum
    reference radiates into free space and P_inc is mis-powered (all |S| inflate
    hard, non-passive). Passing ``ref_materials_per_port[i]`` = a matched STRAIGHT
    guide for driven arm ``i`` (its walls extended through, no junction) moves
    P_inc toward the true single-mode guided incident power.

    Each reference retains the declared guide medium, which need not be
    vacuum. Without per-port materials, every drive uses ``ref_materials``.

    A matched reference alone cannot guarantee a passive compact junction.
    Leave room for evanescent modes to decay before the measurement section.

    Both runs sample Poynting flux at each port's measured modal reference
    (ref_x). The reference run supplies incident power at the driven port.
    The device run supplies net power at the driven and receiving ports.
    The auxiliary probe can lie beyond a load and miss its dissipation.

    Magnitudes are assembled from power ratios::

        |S_ii|² = |F_ref[i] − F_dev[i]| / |F_ref[i]|   (reflection)
        |S_ji|² = |F_dev[j]|            / |F_ref[i]|   (transmission, j≠i)

    Phase is the device outgoing wave over the reference incident wave,
    retaining propagation between the declared planes as on ``normalize=True``.
    This resolves both the Z_TE impedance-mismatch error that corrupts
    ``normalize=False`` S11 (~3 % at dx/λ=0.07) and the round-trip
    dispersion error in the ``normalize=True`` diagonal formula.

    Parameters mirror ``extract_waveguide_s_params_normalized``; see that
    function for argument documentation.
    """
    cpml_axes = resolve_cpml_axes(grid, cpml_axes)
    validate_uniform_waveguide_ports(grid, port_cfgs, pec_axes, periodic)
    if len(port_cfgs) < 2:
        raise ValueError(
            "extract_waveguide_s_matrix_flux requires at least two waveguide ports"
        )
    if ref_shifts is None:
        ref_shifts = tuple(0.0 for _ in port_cfgs)
    if len(ref_shifts) != len(port_cfgs):
        raise ValueError("ref_shifts must match the number of waveguide ports when provided")

    from rfx.stepping.uniform_loop import run as run_simulation
    from rfx.measurement.flux_weights import scaled_flux
    from rfx.measurement import grid_flux_monitor
    from rfx.measurement.waveguide_planes import waveguide_flux_aperture

    template_cfgs = tuple(port_cfgs)
    warn_power_waves(template_cfgs)
    record_dtype, complex_dtype = _s_matrix_dtypes(field_dtype, template_cfgs)
    n_ports = len(template_cfgs)
    freqs = template_cfgs[0].freqs
    s_columns: list = []
    settling_runs: list[float] = []

    def _reset_cfg(cfg: WaveguidePortConfig, drive_enabled: bool) -> WaveguidePortConfig:
        zeros_t = jnp.zeros_like(cfg.v_probe_t, dtype=record_dtype)
        return commit_to_device(cfg._replace(
            src_amp=calculator_drive(drive_enabled, amplitude=cfg.src_amp),
            v_probe_t=zeros_t,
            v_ref_t=zeros_t,
            i_probe_t=zeros_t,
            i_ref_t=zeros_t,
            v_inc_t=zeros_t,
            n_steps_recorded=jnp.zeros_like(cfg.n_steps_recorded),
        ), single_committed_device(cfg))

    def _make_flux_monitors():
        from rfx.boundaries.pec import resolve_wall_faces
        monitors = [
            grid_flux_monitor(
                grid, freqs=freqs, dft_total_steps=n_steps, periodic=periodic,
                **waveguide_flux_aperture(cfg),
                pmc_faces=resolve_wall_faces(grid, periodic or (False, False, False))[1],
            )
            for cfg in template_cfgs
        ]
        return [commit_to_device(mon._replace(
            e1_dft=mon.e1_dft.astype(complex_dtype),
            e2_dft=mon.e2_dft.astype(complex_dtype),
            h1_dft=mon.h1_dft.astype(complex_dtype),
            h2_dft=mon.h2_dft.astype(complex_dtype),
        ), single_committed_device(freqs)) for mon in monitors]

    common_run_kw = _BoundaryKw(
        boundary=boundary,
        cpml_axes=cpml_axes,
        pec_axes=pec_axes,
        periodic=periodic,
    )

    for drive_idx in range(n_ports):
        ref_cfgs = [
            _reset_cfg(cfg, drive_enabled=(idx == drive_idx))
            for idx, cfg in enumerate(template_cfgs)
        ]
        ref_mat_drive = (
            ref_materials_per_port[drive_idx]
            if ref_materials_per_port is not None else ref_materials
        )
        _flux_checkpoint = checkpoint_segments is not None
        _ref_edges = (
            None if ref_pec_edge_masks_per_port is None
            else ref_pec_edge_masks_per_port[drive_idx])
        from rfx.model.tensor_operands import reference_conformal_materials
        ref_mat = reference_conformal_materials(
            grid, ref_mat_drive, ref_conformal, periodic)
        ref_mat = _commit_run_materials(ref_mat, ref_mat_drive, materials, ref_cfgs)
        ref_eps, ref_inv_eps = ((ref_aniso_eps, ref_aniso_inv_eps) if ref_tensors_per_port is None
                                else ref_tensors_per_port[drive_idx])
        ref_result = run_simulation(
            grid, ref_mat, n_steps,
            debye=ref_debye, lorentz=ref_lorentz,
            waveguide_ports=ref_cfgs,
            flux_monitors=_make_flux_monitors(),
            aniso_eps=ref_eps,
            aniso_inv_eps=ref_inv_eps,
            conformal_weights=None if ref_conformal is None else ref_conformal[0],
            pec_edge_masks=_ref_edges,
            checkpoint=_flux_checkpoint,
            checkpoint_segments=checkpoint_segments,
            field_dtype=field_dtype,
            **common_run_kw,
        )
        ref_final_cfgs = ref_result.waveguide_ports or ()
        ref_final_mons = ref_result.flux_monitors or ()
        if len(ref_final_cfgs) != n_ports:
            raise RuntimeError("waveguide S-matrix extraction expected one final config per port")

        P_inc = scaled_flux(ref_final_mons[drive_idx])

        a_inc_ref, b_own_ref = _s_matrix_port_waves(
            ref_final_cfgs[drive_idx], ref_shift=ref_shifts[drive_idx]
        )

        dev_cfgs = [
            _reset_cfg(cfg, drive_enabled=(idx == drive_idx))
            for idx, cfg in enumerate(template_cfgs)
        ]
        materials = _commit_run_materials(materials, materials, dev_cfgs)
        dev_result = run_simulation(
            grid, materials, n_steps,
            debye=debye, lorentz=lorentz,
            waveguide_ports=dev_cfgs,
            flux_monitors=_make_flux_monitors(),
            aniso_eps=aniso_eps,
            conformal_weights=conformal_weights,
            aniso_inv_eps=aniso_inv_eps,
            pec_edge_masks=pec_edge_masks,
            checkpoint=_flux_checkpoint,
            checkpoint_segments=checkpoint_segments,
            sheet_impedance=sheet_impedance,
            field_dtype=field_dtype,
            **common_run_kw,
        )
        dev_final_cfgs = dev_result.waveguide_ports or ()
        dev_final_mons = dev_result.flux_monitors or ()
        if len(dev_final_cfgs) != n_ports:
            raise RuntimeError("waveguide S-matrix extraction expected one final config per port")
        for idx, (ref_cfg, dev_cfg) in enumerate(zip(ref_final_cfgs, dev_final_cfgs)):
            if ref_cfg.medium != dev_cfg.medium:
                raise ValueError(
                    f"waveguide S-matrix: port {idx}'s reference guide resolved medium {ref_cfg.medium} but the "
                    f"device port resolved {dev_cfg.medium}; a reference run must share its port's medium "
                    "(fill the reference guide like the device's port section)")
        if return_settling:
            value, detail = _paired_column_settling(
                dev_final_cfgs, ref_final_cfgs, drive_index=drive_idx,
                device_echo_bound=(echo_bound if echo_bound is not None else echo_delay_bound(
                    grid, materials=materials, debye=debye, lorentz=lorentz,
                    waveguide_ports=dev_final_cfgs)),
                reference_echo_bound=echo_delay_bound(
                    grid, materials=ref_mat_drive, debye=ref_debye, lorentz=ref_lorentz,
                    waveguide_ports=ref_final_cfgs),
                freq_max=getattr(grid, "freq_max", None))
            settling_runs.append(value)
            if settling_details is not None:
                settling_details.append(detail)

        col_entries = []
        for recv_idx, dev_cfg in enumerate(dev_final_cfgs):
            _, b_recv_dev = _s_matrix_port_waves(
                dev_cfg, ref_shift=ref_shifts[recv_idx]
            )
            defined = power_wave_pair(dev_cfg, ref_final_cfgs[drive_idx])
            P_num = scaled_flux(dev_final_mons[recv_idx])
            if recv_idx == drive_idx:
                col_entries.append(flux_reflection(
                    P_inc.minus(P_num).over(P_inc), b_recv_dev - b_own_ref, a_inc_ref, defined))
            else:
                col_entries.append(flux_scattering(P_num.root_over(P_inc), b_recv_dev, a_inc_ref, defined))

        s_columns.append(jnp.stack(col_entries, axis=0))

    s_matrix = jnp.stack(s_columns, axis=1).astype(complex_dtype)
    if return_settling:
        return s_matrix, np.asarray(settling_runs, dtype=float)
    return s_matrix


def assemble_normalized_waveguide_column(
    b_dev, b_ref, a_inc_ref, drive_idx, *, port_cfgs, xp,
):
    """Assemble one column at the declared planes using reference incidence.

    Arrays have receiving port as their first axis. Only the driven port's
    outgoing reference wave is subtracted; both ratios use its incident wave.
    ``xp`` supplies NumPy-compatible operations without host conversion.
    """
    return xp.stack([
        power_wave_ratio(
            b_dev[i] - b_ref[i] if i == drive_idx else b_dev[i],
            a_inc_ref,
            port_cfgs[i], port_cfgs[drive_idx], xp=xp,
        )
        for i in range(len(b_dev))
    ])


def extract_waveguide_s_params_normalized(
    grid,
    materials,
    ref_materials,
    port_cfgs: list[WaveguidePortConfig],
    n_steps: int,
    *,
    boundary: str = "cpml",
    cpml_axes: str | None = None,
    pec_axes: str = "yz",
    periodic: tuple[bool, bool, bool] | None = None,
    debye: tuple | None = None,
    lorentz: tuple | None = None,
    ref_debye: tuple | None = None,
    ref_lorentz: tuple | None = None,
    ref_shifts: list[float] | tuple[float, ...] | None = None,
    aniso_eps: tuple | None = None,
    conformal_weights: tuple | None = None,
    ref_aniso_eps: tuple | None = None,
    ref_conformal: tuple | None = None,
    aniso_inv_eps: tuple | None = None,
    ref_aniso_inv_eps: tuple | None = None,
    checkpoint_segments: int | None = None,
    return_settling: bool = False,
    settling_details: list | None = None,
    echo_bound: Mapping[str, float | str | None] | None = None,
    sheet_impedance: object | None = None,
    pec_edge_masks: tuple | None = None,
    field_dtype=None,
) -> "jnp.ndarray | tuple[jnp.ndarray, np.ndarray]":
    """Two-run normalized waveguide S-matrix.

    ``field_dtype`` is forwarded to every core run; ``None`` uses float32.
    Modal records preserve their precision and widen for field storage.
    Spectra and S promote the record and frequency dtypes.

    The reference retains the homogeneous port medium and excludes device
    interfaces. Device ``aniso_eps`` does not enter that reference; its
    reference-specific tensor is supplied separately.

    PEC realization: interior ``Box(material='pec')`` walls
    reach this lane as the realized edge masks ``pec_edge_masks``
    (``rfx.boundaries.pec.realized_pec_edge_masks``), applied per step by
    the shared ``apply_pec_edges``.  Folding a PEC cell mask into ``sigma = 1e10`` would damp only the components
    indexed by the occupied cell, omitting the far face of a one-cell-thick wall or iris.  An empty-guide REFERENCE run
    gets no interior edge
    masks; per-port reference geometry supplies its own.


    Returns one scattering matrix at the declared port planes, retaining
    the same one-way Yee dispersion as ``normalize=False``.
    For the empty-guide insertion ratio, divide device S21 by S21 from a
    second call on the same guide without the device, at the same planes.

    For each driven port j:

      1. Run reference (empty guide) with port j driven.
      2. Run device with port j driven.
      3. Off-diagonal (i != j):
           S_ij = b_out_device[i] / a_inc_reference[j]
         The reference incident wave refers every entry to the same planes.
      4. Diagonal (i == j):
           S_jj = (b_out_device[j] - b_out_reference[j]) / a_inc_reference[j]
         The subtraction removes the empty-guide CPML/discretization
         contribution at the driven port so S_jj measures only the
         device-induced reflection.

    **Known limitation — S11 of strong reflectors**: the diagonal formula
    above does NOT cancel dispersion for reflection. The device wave is a
    round-trip (port → obstacle → port) while the reference wave is
    one-way (port → CPML). The dispersion accumulated over these different
    path lengths cannot cancel, and the source-plane impedance mismatch
    (Z_TE_exact vs Z_TE_num, ~3 % at dx/λ=0.07) shows up as coherent
    standing-wave error in b_ref[j] — producing ±10–20 % swings in |S11|.
    For strong reflectors use ``normalize=False`` instead; Yee dispersion
    contributes < 2 % to |S11| magnitude at dx/λ < 0.05.

    A power-flux (Poynting-vector) extraction analogous to Meep's
    ``add_flux`` would eliminate this limitation for both S11 and S21.
    Tracked at https://github.com/bk-squared/rfx/issues.

    Parameters
    ----------
    grid : Grid
        Simulation grid.
    materials : MaterialArrays
        Device material arrays.
    ref_materials : MaterialArrays
        Reference (empty waveguide) material arrays.
    port_cfgs : list[WaveguidePortConfig]
        Port configurations (same for both runs).
    n_steps : int
        Number of timesteps for each run.
    boundary, cpml_axes, pec_axes, periodic : str / tuple
        Boundary conditions (same for both runs).
    debye, lorentz : tuple or None
        Dispersion specs for the device run.
    ref_debye, ref_lorentz : tuple or None
        Dispersion specs for the reference run.
    ref_shifts : list[float] or None
        Optional reference-plane shifts per port.

    Returns
    -------
    jnp.ndarray
        Normalized S-matrix of shape (n_ports, n_ports, n_freqs), complex.
    """
    cpml_axes = resolve_cpml_axes(grid, cpml_axes)
    validate_uniform_waveguide_ports(grid, port_cfgs, pec_axes, periodic)
    if len(port_cfgs) < 2:
        raise ValueError(
            "extract_waveguide_s_params_normalized requires at least two waveguide ports"
        )
    if ref_shifts is None:
        ref_shifts = tuple(0.0 for _ in port_cfgs)
    if len(ref_shifts) != len(port_cfgs):
        raise ValueError("ref_shifts must match the number of waveguide ports when provided")

    from rfx.stepping.uniform_loop import run as run_simulation

    template_cfgs = tuple(port_cfgs)
    warn_power_waves(template_cfgs)
    record_dtype, complex_dtype = _s_matrix_dtypes(field_dtype, template_cfgs)
    n_ports = len(template_cfgs)
    n_freqs = len(template_cfgs[0].freqs)
    s_matrix = np.zeros((n_ports, n_ports, n_freqs), dtype=complex_dtype)

    def _reset_cfg(cfg: WaveguidePortConfig, drive_enabled: bool) -> WaveguidePortConfig:
        zeros_t = jnp.zeros_like(cfg.v_probe_t, dtype=record_dtype)
        return commit_to_device(cfg._replace(
            src_amp=calculator_drive(drive_enabled, amplitude=cfg.src_amp),
            v_probe_t=zeros_t,
            v_ref_t=zeros_t,
            i_probe_t=zeros_t,
            i_ref_t=zeros_t,
            v_inc_t=zeros_t,
            n_steps_recorded=jnp.zeros_like(cfg.n_steps_recorded),
        ), single_committed_device(cfg))

    common_run_kw = _BoundaryKw(
        boundary=boundary,
        cpml_axes=cpml_axes,
        pec_axes=pec_axes,
        periodic=periodic,
    )

    settling_runs: list[float] = []
    for drive_idx in range(n_ports):
        ref_cfgs = [
            _reset_cfg(cfg, drive_enabled=(idx == drive_idx))
            for idx, cfg in enumerate(template_cfgs)
        ]
        _norm_checkpoint = checkpoint_segments is not None
        from rfx.model.tensor_operands import reference_conformal_materials
        ref_mat = reference_conformal_materials(
            grid, ref_materials, ref_conformal, periodic)
        ref_mat = _commit_run_materials(ref_mat, ref_materials, materials, ref_cfgs)
        ref_result = run_simulation(
            grid, ref_mat, n_steps,
            debye=ref_debye, lorentz=ref_lorentz,
            waveguide_ports=ref_cfgs,
            aniso_eps=ref_aniso_eps,
            aniso_inv_eps=ref_aniso_inv_eps,
            conformal_weights=None if ref_conformal is None else ref_conformal[0],
            checkpoint=_norm_checkpoint,
            checkpoint_segments=checkpoint_segments,
            field_dtype=field_dtype,
            **common_run_kw,
        )
        ref_final_cfgs = ref_result.waveguide_ports or ()
        if len(ref_final_cfgs) != n_ports:
            raise RuntimeError(
                "waveguide S-matrix extraction expected one final config per port"
            )

        a_inc_ref, _ = _s_matrix_port_waves(
            ref_final_cfgs[drive_idx],
            ref_shift=ref_shifts[drive_idx],
        )
        a_inc_ref_np = np.array(a_inc_ref)

        b_out_ref = []
        for recv_idx in range(n_ports):
            _, b_ref_i = _s_matrix_port_waves(
                ref_final_cfgs[recv_idx],
                ref_shift=ref_shifts[recv_idx],
                )
            b_out_ref.append(np.array(b_ref_i))

        dev_cfgs = [
            _reset_cfg(cfg, drive_enabled=(idx == drive_idx))
            for idx, cfg in enumerate(template_cfgs)
        ]
        materials = _commit_run_materials(materials, materials, dev_cfgs)
        dev_result = run_simulation(
            grid, materials, n_steps,
            debye=debye, lorentz=lorentz,
            waveguide_ports=dev_cfgs, aniso_eps=aniso_eps,
            conformal_weights=conformal_weights,
            aniso_inv_eps=aniso_inv_eps,
            pec_edge_masks=pec_edge_masks,
            checkpoint=_norm_checkpoint,
            checkpoint_segments=checkpoint_segments,
            sheet_impedance=sheet_impedance,
            field_dtype=field_dtype,
            **common_run_kw,
        )
        dev_final_cfgs = dev_result.waveguide_ports or ()
        if len(dev_final_cfgs) != n_ports:
            raise RuntimeError(
                "waveguide S-matrix extraction expected one final config per port"
            )
        if return_settling:
            value, detail = _paired_column_settling(
                dev_final_cfgs, ref_final_cfgs, drive_index=drive_idx,
                device_echo_bound=(echo_bound if echo_bound is not None else echo_delay_bound(
                    grid, materials=materials, debye=debye, lorentz=lorentz,
                    waveguide_ports=dev_final_cfgs)),
                reference_echo_bound=echo_delay_bound(
                    grid, materials=ref_materials, debye=ref_debye, lorentz=ref_lorentz,
                    waveguide_ports=ref_final_cfgs),
                freq_max=getattr(grid, "freq_max", None))
            settling_runs.append(value)
            if settling_details is not None:
                settling_details.append(detail)

        b_out_dev = []
        for recv_idx, cfg in enumerate(dev_final_cfgs):
            _, b_recv_dev = _s_matrix_port_waves(
                cfg,
                ref_shift=ref_shifts[recv_idx],
            )
            b_out_dev.append(np.array(b_recv_dev))
        s_matrix[:, drive_idx, :] = assemble_normalized_waveguide_column(
            b_out_dev, b_out_ref, a_inc_ref_np, drive_idx,
            port_cfgs=dev_final_cfgs, xp=np,
        )

    if return_settling:
        import numpy as _np
        return commit_like(jnp.asarray(s_matrix), template_cfgs), _np.asarray(settling_runs, dtype=float)
    return commit_like(jnp.asarray(s_matrix), template_cfgs)


def extract_multimode_s_matrix(
    grid,
    materials,
    port_mode_cfgs: list[list[WaveguidePortConfig]],
    n_steps: int,
    *,
    boundary: str = "cpml",
    cpml_axes: str | None = None,
    pec_axes: str = "yz",
    periodic: tuple[bool, bool, bool] | None = None,
    debye: tuple | None = None,
    lorentz: tuple | None = None,
    ref_shifts: list[float] | None = None,
    aniso_eps: tuple | None = None,
    conformal_weights: tuple | None = None,
    aniso_inv_eps: tuple | None = None,
    pec_edge_masks: tuple | None = None,
    field_dtype=None,
    settling_details: list | None = None,
    echo_bound: Mapping[str, float | str | None] | None = None,
) -> tuple[jnp.ndarray, list[tuple[int, int, str, tuple[int, int]]]]:
    """Assemble a multi-mode waveguide S-matrix.

    ``field_dtype`` is forwarded to every core run; ``None`` uses float32.
    Modal records preserve their precision and widen for field storage.
    Spectra and S promote the record and frequency dtypes.

    Each physical port may have multiple modes.  The S-matrix indices
    enumerate (port_index, mode_index) pairs.

    Parameters
    ----------
    grid : Grid
        Simulation grid.
    materials : MaterialArrays
        Material arrays.
    port_mode_cfgs : list of list of WaveguidePortConfig
        ``port_mode_cfgs[p]`` is a list of configs for physical port ``p``,
        one per mode.
    n_steps : int
        Number of timesteps per run.
    ref_shifts : list[float] or None
        Reference-plane shifts per physical port.  Applied to all modes
        of each port.

    Returns
    -------
    s_matrix : jnp.ndarray, shape (N, N, n_freqs)
        S-matrix where N = sum of modes across all ports.
    mode_map : list of (port_idx, mode_idx, mode_type, (m, n))
        Ordering of rows/columns in the S-matrix.
    """
    cpml_axes = resolve_cpml_axes(grid, cpml_axes)
    validate_uniform_waveguide_ports(
        grid, [cfg for modes in port_mode_cfgs for cfg in modes], pec_axes, periodic,
    )
    from rfx.stepping.uniform_loop import run as run_simulation

    flat_cfgs: list[WaveguidePortConfig] = []
    mode_map: list[tuple[int, int, str, tuple[int, int]]] = []

    for port_idx, mode_cfgs in enumerate(port_mode_cfgs):
        for mode_within, cfg in enumerate(mode_cfgs):
            flat_cfgs.append(cfg)
            m_idx = _mode_indices_from_config(cfg)
            mode_map.append((port_idx, mode_within, cfg.mode_type, m_idx))

    warn_power_waves(flat_cfgs, port_indices=[row[0] for row in mode_map])
    record_dtype, complex_dtype = _s_matrix_dtypes(field_dtype, flat_cfgs)
    n_total = len(flat_cfgs)
    n_freqs = len(flat_cfgs[0].freqs)
    s_matrix = np.zeros((n_total, n_total, n_freqs), dtype=complex_dtype)

    n_ports = len(port_mode_cfgs)
    if ref_shifts is None:
        ref_shifts = [0.0] * n_ports
    if len(ref_shifts) != n_ports:
        raise ValueError("ref_shifts must have one entry per physical port")

    flat_ref_shifts = []
    for port_idx, mode_cfgs in enumerate(port_mode_cfgs):
        for _ in mode_cfgs:
            flat_ref_shifts.append(ref_shifts[port_idx])

    def _reset_cfg(cfg: WaveguidePortConfig, drive_enabled: bool) -> WaveguidePortConfig:
        zeros_t = jnp.zeros_like(cfg.v_probe_t, dtype=record_dtype)
        return commit_to_device(cfg._replace(
            src_amp=calculator_drive(drive_enabled, amplitude=cfg.src_amp),
            v_probe_t=zeros_t,
            v_ref_t=zeros_t,
            i_probe_t=zeros_t,
            i_ref_t=zeros_t,
            v_inc_t=zeros_t,
            n_steps_recorded=jnp.zeros_like(cfg.n_steps_recorded),
        ), single_committed_device(cfg))

    for drive_flat_idx in range(n_total):
        driven_cfgs = [
            _reset_cfg(cfg, drive_enabled=(idx == drive_flat_idx))
            for idx, cfg in enumerate(flat_cfgs)
        ]
        orig_amp = calculator_drive(True, amplitude=flat_cfgs[0].src_amp)
        driven_cfgs[drive_flat_idx] = driven_cfgs[drive_flat_idx]._replace(
            src_amp=orig_amp,
        )

        materials = _commit_run_materials(materials, materials, driven_cfgs)
        result = run_simulation(
            grid, materials, n_steps,
            boundary=boundary,
            cpml_axes=cpml_axes,
            pec_axes=pec_axes,
            periodic=periodic,
            debye=debye,
            lorentz=lorentz,
            waveguide_ports=driven_cfgs,
            aniso_eps=aniso_eps,
            conformal_weights=conformal_weights,
            aniso_inv_eps=aniso_inv_eps,
            pec_edge_masks=pec_edge_masks,
            field_dtype=field_dtype,
        )
        final_cfgs = result.waveguide_ports or ()
        if len(final_cfgs) != n_total:
            raise RuntimeError(
                f"Expected {n_total} final waveguide configs, got {len(final_cfgs)}"
            )
        if settling_details is not None:
            from rfx.measurement.record_readers import waveguide_s_reader
            _, detail = settling_db_from_port_records(
                final_cfgs, drive_index=drive_flat_idx,
                echo_bound=(echo_bound if echo_bound is not None else echo_delay_bound(
                    grid, materials=materials, debye=debye, lorentz=lorentz,
                    waveguide_ports=final_cfgs)),
                freq_max=getattr(grid, "freq_max", None), return_detail=True, names=S_MATRIX_RECORDS,
                reader=waveguide_s_reader(final_cfgs, drive_flat_idx))
            settling_details.append(detail)

        driven = final_cfgs[drive_flat_idx]
        a_drive, _ = _s_matrix_port_waves(driven, ref_shift=flat_ref_shifts[drive_flat_idx])

        for recv_idx, cfg in enumerate(final_cfgs):
            _, b_recv = _s_matrix_port_waves(
                cfg,
                ref_shift=flat_ref_shifts[recv_idx],
            )
            column = power_wave_ratio(b_recv, a_drive, cfg, driven)
            if not _same_mode(cfg, driven):
                column = column * _between_modes(cfg, driven, power_wave_pair(cfg, driven))
            s_matrix[recv_idx, drive_flat_idx, :] = np.array(column)

    return commit_like(jnp.asarray(s_matrix), port_mode_cfgs), mode_map


def _modal_net_power(cfg: WaveguidePortConfig) -> Scaled:
    """Per-mode net real power through the reference plane, with its own scale.

    P_m(f) = 0.5 · Re(V_m(f) · conj(I_m(f)))

    where V_m, I_m are the recorded modal voltage/current at the reference
    plane (rect full-record DFT). Because V_m and I_m are independent
    field measurements (E-line integral and H-loop), their product is the
    physical modal power flux — no modal-impedance (Z_TE) assumption,
    which is exactly the discretization bias that corrupts the
    wave-decomposition ``normalize=False`` reflection and the two-run
    ``normalize=True`` cross-mode normalization. Sign follows the port's
    recorded V/I convention; callers use magnitudes / signed differences.
    """
    v_dft = np.array(_rect_dft(cfg.v_ref_t, cfg.freqs, cfg.dt, cfg.n_steps_recorded), dtype=np.complex128)
    i_dft = np.array(_rect_dft(cfg.i_ref_t, cfg.freqs, cfg.dt, cfg.n_steps_recorded, 'H'), dtype=np.complex128)
    (v_dft,), volts = over_power_of_two(v_dft, axis=(), xp=np)
    (i_dft,), amperes = over_power_of_two(i_dft, axis=(), xp=np)
    return Scaled(0.5 * np.real(v_dft * np.conj(i_dft)), volts + amperes)


def extract_multimode_s_matrix_flux(
    grid,
    materials,
    ref_materials,
    port_mode_cfgs: list[list[WaveguidePortConfig]],
    n_steps: int,
    *,
    boundary: str = "cpml",
    cpml_axes: str | None = None,
    pec_axes: str = "yz",
    periodic: tuple[bool, bool, bool] | None = None,
    debye: tuple | None = None,
    lorentz: tuple | None = None,
    ref_debye: tuple | None = None,
    ref_lorentz: tuple | None = None,
    ref_shifts: list[float] | tuple[float, ...] | None = None,
    aniso_eps: tuple | None = None,
    conformal_weights: tuple | None = None,
    ref_aniso_eps: tuple | None = None,
    ref_conformal: tuple | None = None,
    aniso_inv_eps: tuple | None = None,
    ref_aniso_inv_eps: tuple | None = None,
    pec_edge_masks: tuple | None = None,
    field_dtype=None,
    settling_details: list | None = None,
    echo_bound: Mapping[str, float | str | None] | None = None,
) -> tuple[jnp.ndarray, list[tuple[int, int, str, tuple[int, int]]]]:
    """Power-flux multi-mode waveguide S-matrix.

    ``field_dtype`` is forwarded to every core run; ``None`` uses float32.
    Modal records preserve their precision and widen for field storage.
    Spectra and S promote the record and frequency dtypes.

    Multi-mode analogue of :func:`extract_waveguide_s_matrix_flux`. For
    each driven modal channel ``(p, m)``:

      1. Reference run (empty guide, channel ``(p,m)`` driven) → incident
         modal net power ``P_inc`` at the driven channel and the per-channel
         net modal power ``F_ref``.
      2. Device run (channel ``(p,m)`` driven) → per-channel net modal
         power ``F_dev``.

    Magnitudes use per-mode power ratios::

        |S_{qn,pm}|² = |F_ref[qn] − F_dev[qn]| / |P_inc|   (q==p, n==m: reflection)
        |S_{qn,pm}|² = |F_dev[qn]|             / |P_inc|   (otherwise: transmission / mode conversion)

    All ratios are referenced to the incident modal power. The modal
    ``normalize=True`` extractor also uses incident-wave normalization,
    but supports single-mode ports only; its multi-mode assembly is not
    implemented. Phase is taken from the modal V/I wave decomposition of
    the device run and retains propagation between the declared planes.

    Per-mode net power ``F`` comes from :func:`_modal_net_power`
    (``0.5·Re(V·I*)``), avoiding the modal-impedance discretization bias.

    Parameters mirror :func:`extract_waveguide_s_params_normalized`.

    Returns
    -------
    s_matrix : jnp.ndarray, shape (N, N, n_freqs)
    mode_map : list of (port_idx, mode_idx, mode_type, (m, n))
    """
    cpml_axes = resolve_cpml_axes(grid, cpml_axes)
    validate_uniform_waveguide_ports(
        grid, [cfg for modes in port_mode_cfgs for cfg in modes], pec_axes, periodic,
    )
    from rfx.stepping.uniform_loop import run as run_simulation

    flat_cfgs: list[WaveguidePortConfig] = []
    mode_map: list[tuple[int, int, str, tuple[int, int]]] = []
    for port_idx, mode_cfgs in enumerate(port_mode_cfgs):
        for mode_within, cfg in enumerate(mode_cfgs):
            flat_cfgs.append(cfg)
            mode_map.append((
                port_idx,
                mode_within,
                cfg.mode_type,
                _mode_indices_from_config(cfg),
            ))

    if len(flat_cfgs) < 2:
        raise ValueError(
            "extract_multimode_s_matrix_flux requires at least two modal channels"
        )

    warn_power_waves(flat_cfgs, port_indices=[row[0] for row in mode_map])
    record_dtype, complex_dtype = _s_matrix_dtypes(field_dtype, flat_cfgs)
    n_total = len(flat_cfgs)
    n_freqs = len(flat_cfgs[0].freqs)
    s_matrix = np.zeros((n_total, n_total, n_freqs), dtype=complex_dtype)

    n_ports = len(port_mode_cfgs)
    if ref_shifts is None:
        ref_shifts = tuple(0.0 for _ in range(n_ports))
    if len(ref_shifts) != n_ports:
        raise ValueError("ref_shifts must have one entry per physical port")
    flat_ref_shifts: list[float] = []
    for port_idx, mode_cfgs in enumerate(port_mode_cfgs):
        flat_ref_shifts.extend([float(ref_shifts[port_idx])] * len(mode_cfgs))
    port_of = [port_idx for port_idx, mode_cfgs in enumerate(port_mode_cfgs) for _ in mode_cfgs]

    def _reset_cfg(cfg: WaveguidePortConfig, drive_enabled: bool) -> WaveguidePortConfig:
        zeros_t = jnp.zeros_like(cfg.v_probe_t, dtype=record_dtype)
        return commit_to_device(cfg._replace(
            src_amp=calculator_drive(drive_enabled, amplitude=cfg.src_amp),
            v_probe_t=zeros_t,
            v_ref_t=zeros_t,
            i_probe_t=zeros_t,
            i_ref_t=zeros_t,
            v_inc_t=zeros_t,
            n_steps_recorded=jnp.zeros_like(cfg.n_steps_recorded),
        ), single_committed_device(cfg))

    common_run_kw = _BoundaryKw(
        boundary=boundary,
        cpml_axes=cpml_axes,
        pec_axes=pec_axes,
        periodic=periodic,
    )
    orig_amp = calculator_drive(True, amplitude=flat_cfgs[0].src_amp)

    for drive_flat_idx in range(n_total):
        ref_cfgs = [
            _reset_cfg(cfg, drive_enabled=(idx == drive_flat_idx))
            for idx, cfg in enumerate(flat_cfgs)
        ]
        ref_cfgs[drive_flat_idx] = ref_cfgs[drive_flat_idx]._replace(src_amp=orig_amp)
        from rfx.model.tensor_operands import reference_conformal_materials
        ref_mat = reference_conformal_materials(
            grid, ref_materials, ref_conformal, periodic)
        ref_mat = _commit_run_materials(ref_mat, ref_materials, materials, ref_cfgs)
        ref_result = run_simulation(
            grid, ref_mat, n_steps,
            debye=ref_debye, lorentz=ref_lorentz,
            waveguide_ports=ref_cfgs,
            aniso_eps=ref_aniso_eps,
            aniso_inv_eps=ref_aniso_inv_eps,
            conformal_weights=None if ref_conformal is None else ref_conformal[0],
            field_dtype=field_dtype,
            **common_run_kw,
        )
        ref_final_cfgs = ref_result.waveguide_ports or ()
        if len(ref_final_cfgs) != n_total:
            raise RuntimeError("multimode flux extraction expected one final config per channel")

        F_ref = [_modal_net_power(cfg) for cfg in ref_final_cfgs]
        P_inc = F_ref[drive_flat_idx]
        a_inc_ref, _ = _s_matrix_port_waves(
            ref_final_cfgs[drive_flat_idx],
            ref_shift=flat_ref_shifts[drive_flat_idx],
        )
        a_inc_ref = np.array(a_inc_ref)

        dev_cfgs = [
            _reset_cfg(cfg, drive_enabled=(idx == drive_flat_idx))
            for idx, cfg in enumerate(flat_cfgs)
        ]
        dev_cfgs[drive_flat_idx] = dev_cfgs[drive_flat_idx]._replace(src_amp=orig_amp)
        materials = _commit_run_materials(materials, materials, dev_cfgs)
        dev_result = run_simulation(
            grid, materials, n_steps,
            debye=debye, lorentz=lorentz,
            waveguide_ports=dev_cfgs,
            aniso_eps=aniso_eps,
            conformal_weights=conformal_weights,
            aniso_inv_eps=aniso_inv_eps,
            pec_edge_masks=pec_edge_masks,
            field_dtype=field_dtype,
            **common_run_kw,
        )
        dev_final_cfgs = dev_result.waveguide_ports or ()
        if len(dev_final_cfgs) != n_total:
            raise RuntimeError("multimode flux extraction expected one final config per channel")
        if settling_details is not None:
            _, detail = _paired_column_settling(
                dev_final_cfgs, ref_final_cfgs, drive_index=drive_flat_idx, port_of=port_of,
                device_echo_bound=(echo_bound if echo_bound is not None else echo_delay_bound(
                    grid, materials=materials, debye=debye, lorentz=lorentz,
                    waveguide_ports=dev_final_cfgs)),
                reference_echo_bound=echo_delay_bound(
                    grid, materials=ref_materials, debye=ref_debye, lorentz=ref_lorentz,
                    waveguide_ports=ref_final_cfgs),
                freq_max=getattr(grid, "freq_max", None))
            settling_details.append(detail)

        F_dev = [_modal_net_power(cfg) for cfg in dev_final_cfgs]

        for recv_idx, dev_cfg in enumerate(dev_final_cfgs):
            _, b_recv_dev = _s_matrix_port_waves(
                dev_cfg, ref_shift=flat_ref_shifts[recv_idx]
            )
            defined = power_wave_pair(dev_cfg, ref_final_cfgs[drive_flat_idx])
            if port_of[recv_idx] == port_of[drive_flat_idx]:
                _, b_recv_ref = _s_matrix_port_waves(
                    ref_final_cfgs[recv_idx], ref_shift=flat_ref_shifts[recv_idx]
                )
                change = np.array(b_recv_dev) - np.array(b_recv_ref)
                if recv_idx != drive_flat_idx:
                    change = change * np.array(_between_modes(dev_cfg, ref_final_cfgs[drive_flat_idx], defined))
                entry = flux_reflection(F_ref[recv_idx].minus(F_dev[recv_idx], xp=np).over(P_inc, xp=np),
                                        change, a_inc_ref, np.asarray(defined), xp=np)
            else:
                entry = flux_scattering(F_dev[recv_idx].root_over(P_inc, xp=np), np.array(b_recv_dev),
                                        a_inc_ref, np.asarray(defined), xp=np)
            s_matrix[recv_idx, drive_flat_idx, :] = entry

    return commit_like(jnp.asarray(s_matrix), port_mode_cfgs), mode_map
