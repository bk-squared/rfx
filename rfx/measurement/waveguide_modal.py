"""Waveguide modal projections and overlap records."""

from __future__ import annotations

from typing import NamedTuple
import jax.numpy as jnp
from rfx.core.jax_utils import is_tracer
from rfx.model.waveguide_modes import (
    WaveguidePortConfig,
    component_areas,
    _compute_mode_impedance,
    port_dispersion,
)
from rfx.measurement.waveguide_power import current_samples
from rfx.model.waveguide_medium import follow_amplitudes, follow_waves
from rfx.model.waveguide_planes import h_weights
from rfx.measurement.waveguide_s import (
    _shift_modal_waves,
)
from rfx.stepping.waveguide_source import (
    _plane_indexer,
)


def _plane_field(field, cfg: WaveguidePortConfig, plane_index: int):
    """Extract a tangential E/H field slice on the port plane."""
    return field[_plane_indexer(cfg, plane_index)]


def _plane_h_field(field, cfg: WaveguidePortConfig, plane_index: int):
    """Extract a tangential H field slice interpolated to the E plane along the normal."""
    prev_index = plane_index - 1
    if cfg.h_weights:
        below, above = h_weights(cfg, plane_index)
        return above * _plane_field(field, cfg, plane_index) + below * _plane_field(field, cfg, prev_index)
    return 0.5 * (
        _plane_field(field, cfg, plane_index)
        + _plane_field(field, cfg, prev_index)
    )


def modal_voltage(state, cfg: WaveguidePortConfig, x_idx: int,
                  dx: float) -> jnp.ndarray:
    """Modal voltage: V = integral E_t . e_mode dA."""
    e_u_sim = _plane_field(getattr(state, cfg.e_u_component), cfg, x_idx)
    e_v_sim = _plane_field(getattr(state, cfg.e_v_component), cfg, x_idx)
    area_u, area_v = component_areas(cfg)
    return jnp.sum(e_u_sim * cfg.ey_profile * area_u + e_v_sim * cfg.ez_profile * area_v)


def modal_current(state, cfg: WaveguidePortConfig, x_idx: int,
                  dx: float) -> jnp.ndarray:
    """Modal current: I = integral H_t . h_mode dA.

    H is interpolated between x_idx-1 and x_idx to co-locate with E
    on the Yee grid (H sits at x+1/2, E sits at x).
    """
    h_u_sim = _plane_h_field(getattr(state, cfg.h_u_component), cfg, x_idx)
    h_v_sim = _plane_h_field(getattr(state, cfg.h_v_component), cfg, x_idx)
    area_u, area_v = component_areas(cfg)
    return jnp.sum(h_u_sim * cfg.hy_profile * area_v + h_v_sim * cfg.hz_profile * area_u)


def mode_self_overlap(cfg: WaveguidePortConfig, dx: float) -> float:
    """Mode self-overlap: C = ∫∫ (e_mode × h_mode) · n̂ dA, positive for each guide axis.

    The two transverse axes of the profiles and the guide axis are
    right-handed for guides along x and z and left-handed along y.
    """
    area_u, area_v = component_areas(cfg)
    turn = -1. if cfg.normal_axis == "y" else 1.
    overlap = turn * jnp.sum(
        cfg.ey_profile * cfg.hz_profile * area_u - cfg.ez_profile * cfg.hy_profile * area_v)
    return overlap if is_tracer(overlap) else float(overlap)


def overlap_modal_amplitude(
    state, cfg: WaveguidePortConfig, x_idx: int, dx: float, *, freq: float | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Modal voltages at one instant of the waves that travel up and down the guide axis.

    With V = ∫ E · e_mode dA, I = ∫ H · h_mode dA and the wave impedance Z of
    the mode on this mesh:

      a_forward  = (V + Z I) / (2 C_mode)
      a_backward = (V - Z I) / (2 C_mode)

    One instant holds no frequency, so Z is taken at ``freq`` in Hz, by
    default the centre frequency of the port's drive. The state holds H half
    a time step before E; the slope of the voltage along the guide brings I to
    the instant of V. The split is exact for a wave of that frequency.
    Outside the propagation band no wave travels: a ``ValueError``, or NaN where ``freq``
    is traced.
    """
    freq = cfg.src_fcen if freq is None else freq
    freqs = jnp.asarray([freq], dtype=jnp.result_type(cfg.freqs, jnp.float32))
    dispersion = port_dispersion(cfg, freqs, plane=x_idx)
    travels = dispersion.travels[0]
    if not is_tracer(travels) and not travels:
        reason = ("at or above the mesh propagation limit" if dispersion.at_mesh_limit[0] else
                  f"not above the mode's cutoff of {float(cfg.f_cutoff):g} Hz")
        raise ValueError(
            f"overlap_modal_amplitude: freq={float(freq):g} Hz is {reason}, so no wave of this mode travels. "
            "Choose a frequency in the propagation band or refine the axial mesh.")
    down, up, mean = current_samples(cfg, x_idx, freqs)
    down, up, mean = down[0]**2, up[0]**2, mean[0].real
    z_mode = jnp.real(_compute_mode_impedance(
        freqs, cfg.f_cutoff, cfg.mode_type, medium=cfg.medium, dt=cfg.dt, dx=dispersion.pitch, dispersion=dispersion)[0])
    voltage = modal_voltage(state, cfg, x_idx, dx)
    late = jnp.where(travels, z_mode, 0.) / jnp.where(travels, mean, 1.) * modal_current(state, cfg, x_idx, dx)
    slope = (modal_voltage(state, cfg, x_idx + 1, dx) - modal_voltage(state, cfg, x_idx - 1, dx)
             - voltage * (up.real - down.real))
    turn = jnp.where(travels, jnp.pi * freqs[0] * cfg.dt, 0.)
    along = jnp.where(travels, up.imag + down.imag, 1.)
    current = (late - jnp.sin(turn) * slope / along) / jnp.cos(turn)
    scale = 2.0 * mode_self_overlap(cfg, dx)
    forward, backward = follow_amplitudes(cfg, (voltage + current) / scale, (voltage - current) / scale, x_idx, freqs)
    return jnp.where(travels, forward, jnp.nan), jnp.where(travels, backward, jnp.nan)


def update_waveguide_port_probe(cfg: WaveguidePortConfig, state,
                                dt: float, dx: float) -> WaveguidePortConfig:
    from rfx.measurement.modal import record_waveguide
    return record_waveguide(cfg, state, dt, dx)


class OverlapDFTAccumulators(NamedTuple):
    """DFT accumulators for overlap-based modal extraction.

    Stores the two raw cross-product DFTs (P1 = modal voltage, P2 = modal
    current) at the reference and probe planes. ``update_overlap_dft``
    accumulates a rect-window streaming DFT every step (Phase 2 cleanup
    removed the windowed/gated path that previously lived on
    ``WaveguidePortConfig``).
    """
    p1_ref_dft: jnp.ndarray
    p2_ref_dft: jnp.ndarray
    p1_probe_dft: jnp.ndarray
    p2_probe_dft: jnp.ndarray


def init_overlap_dft(freqs: jnp.ndarray) -> OverlapDFTAccumulators:
    """Initialize zero-valued overlap DFT accumulators."""
    nf = len(freqs)
    zeros_c = jnp.zeros(nf, dtype=jnp.array(0j).dtype)
    return OverlapDFTAccumulators(
        p1_ref_dft=zeros_c,
        p2_ref_dft=zeros_c,
        p1_probe_dft=zeros_c,
        p2_probe_dft=zeros_c,
    )


def _overlap_cross_products(
    state, cfg: WaveguidePortConfig, x_idx: int, dx: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute the two raw overlap cross-product integrals at a plane.

    P1 = ∫(E_sim × h_mode) · n̂ dA  (= modal voltage V)
    P2 = ∫(e_mode × H_sim) · n̂ dA  (= modal current I)

    Returns (P1, P2) as scalars.
    """
    area_u, area_v = component_areas(cfg)
    e_u_sim = _plane_field(getattr(state, cfg.e_u_component), cfg, x_idx)
    e_v_sim = _plane_field(getattr(state, cfg.e_v_component), cfg, x_idx)
    h_u_sim = _plane_h_field(getattr(state, cfg.h_u_component), cfg, x_idx)
    h_v_sim = _plane_h_field(getattr(state, cfg.h_v_component), cfg, x_idx)

    p1 = jnp.sum(e_u_sim * cfg.ey_profile * area_u + e_v_sim * cfg.ez_profile * area_v)
    p2 = jnp.sum(h_u_sim * cfg.hy_profile * area_v + h_v_sim * cfg.hz_profile * area_u)

    return p1, p2


def update_overlap_dft(
    acc: OverlapDFTAccumulators,
    cfg: WaveguidePortConfig,
    state,
    dt: float,
    dx: float,
) -> OverlapDFTAccumulators:
    """Accumulate overlap cross-product DFTs at reference and probe planes.

    Computes P1 and P2 at each timestep and accumulates into running DFTs.
    At extraction time these are combined with frequency-dependent mode
    impedance to yield forward/backward modal amplitudes.

    This interface accumulates directly; Simulation.run() and
    Simulation.forward() use compensated accumulation.
    """
    p1_ref, p2_ref = _overlap_cross_products(state, cfg, cfg.ref_x, dx)
    p1_probe, p2_probe = _overlap_cross_products(state, cfg, cfg.probe_x, dx)

    from rfx.measurement.dft import phase as dft_phase
    phase = dft_phase(state.step-1, cfg.freqs, dt, 'E')
    h_phase = dft_phase(state.step-1, cfg.freqs, dt, 'H')

    return OverlapDFTAccumulators(
        p1_ref_dft=acc.p1_ref_dft + p1_ref * phase,
        p2_ref_dft=acc.p2_ref_dft + p2_ref * h_phase,
        p1_probe_dft=acc.p1_probe_dft + p1_probe * phase,
        p2_probe_dft=acc.p2_probe_dft + p2_probe * h_phase,
    )


def _overlap_to_waves(
    p1_dft: jnp.ndarray,
    p2_dft: jnp.ndarray,
    cfg: WaveguidePortConfig,
    plane: int,
    c_stored: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Convert the overlap cross-product DFTs of one plane to forward/backward modal amplitudes.

    The voltage waves of ``modal_waves`` over the self-overlap C_stored of the mode.
    """
    from rfx.measurement.waveguide_power import modal_waves
    safe_c = max(abs(c_stored), 1e-30)
    a_fwd, a_bwd = modal_waves(cfg, p1_dft, p2_dft, plane)
    return a_fwd / safe_c, a_bwd / safe_c


def extract_waveguide_sparams_overlap(
    acc: OverlapDFTAccumulators,
    cfg: WaveguidePortConfig,
    *,
    ref_shift: float = 0.0,
    probe_shift: float = 0.0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Extract (S11, S21) from overlap-integral DFT accumulators.

    Combines the stored cross-product DFTs with frequency-dependent mode
    impedance and mode self-overlap normalization to produce S-parameters.

    Parameters
    ----------
    acc : OverlapDFTAccumulators
        Accumulated overlap DFTs from the simulation.
    cfg : WaveguidePortConfig
        Port configuration (for frequency, cutoff, and mode profile info).
    ref_shift : float
        Metres to shift the reference-plane reporting location.
    probe_shift : float
        Metres to shift the probe-plane reporting location.

    Returns
    -------
    (s11, s21) : tuple of jnp.ndarray
        S-parameters at the (optionally shifted) planes.
    """
    from rfx.measurement.waveguide_s import require_probe_medium
    from rfx.measurement.waveguide_power import beta_beside, power_wave_ratio, warn_power_waves
    require_probe_medium(cfg)
    c_stored = mode_self_overlap(cfg, cfg.dx)
    p2_ref = acc.p2_ref_dft
    p2_probe = acc.p2_probe_dft

    fwd_ref, bwd_ref = _overlap_to_waves(
        acc.p1_ref_dft, p2_ref, cfg, cfg.ref_x, c_stored
    )
    fwd_probe, bwd_probe = _overlap_to_waves(
        acc.p1_probe_dft, p2_probe, cfg, cfg.probe_x, c_stored
    )

    if cfg.direction.startswith("+"):
        a_inc_ref, a_out_ref = fwd_ref, bwd_ref
        a_inc_probe = fwd_probe
    else:
        a_inc_ref, a_out_ref = bwd_ref, fwd_ref
        a_inc_probe = bwd_probe

    step_sign = 1 if cfg.direction.startswith("+") else -1
    a_inc_ref, a_out_ref = _shift_modal_waves(
        a_inc_ref, a_out_ref, beta_beside(cfg, cfg.ref_x, ref_shift), ref_shift, step_sign)
    a_inc_ref, a_out_ref = follow_waves(cfg, a_inc_ref, a_out_ref, cfg.ref_x, ref_shift)
    a_inc_probe, a_out_probe = _shift_modal_waves(
        a_inc_probe,
        bwd_probe if step_sign > 0 else fwd_probe,
        beta_beside(cfg, cfg.probe_x, probe_shift),
        probe_shift,
        step_sign,
    )
    a_inc_probe, _ = follow_waves(cfg, a_inc_probe, a_out_probe, cfg.probe_x, probe_shift)

    warn_power_waves([cfg])
    s11 = power_wave_ratio(a_out_ref, a_inc_ref, cfg, cfg)
    s21 = power_wave_ratio(a_inc_probe, a_inc_ref, cfg, cfg)

    return s11, s21

