"""Modal record adapters; projection remains in the waveguide source module."""
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rfx.model.waveguide_modes import WaveguidePortConfig

import jax.numpy as jnp

from .dft import transform


def record_waveguide(cfg: WaveguidePortConfig, state,
                     dt: float, dx: float) -> WaveguidePortConfig:
    """Record per-step modal V and I at ref and probe planes.

    The S-parameter spectra are computed POST-SCAN by
    ``_extract_global_waves_from_time_series`` via a rectangular
    full-record DFT on the recorded arrays. No in-scan windowed DFT
    accumulators are kept. In-scan windowed/gated accumulation
    integrates partially-decayed
    standing waves and produced ``|S11| → ∞`` as the gate widened.
    """
    from rfx.measurement.waveguide_modal import modal_voltage, modal_current

    v_ref = modal_voltage(state, cfg, cfg.ref_x, dx)
    v_probe = modal_voltage(state, cfg, cfg.probe_x, dx)
    i_ref = modal_current(state, cfg, cfg.ref_x, dx)
    i_probe = modal_current(state, cfg, cfg.probe_x, dx)

    return write_waveguide_record(cfg, (v_probe, i_probe, v_ref, i_ref), state.step, dt)


def write_waveguide_record(cfg: WaveguidePortConfig, values, step, dt: float) -> WaveguidePortConfig:
    """Write completed-step values in owner channel order at their physical stamp."""
    v_probe, i_probe, v_ref, i_ref = values
    completed_step = step
    t = step * dt
    arg = (t - cfg.src_t0) / cfg.src_tau
    v_inc = cfg.src_amp * (-2.0 * arg) * jnp.exp(-(arg ** 2))

    n_t = cfg.v_probe_t.shape[0]
    step = jnp.where((completed_step >= 1) & (completed_step <= n_t),
                     jnp.asarray(completed_step, dtype=jnp.int32)-1, n_t)
    return cfg._replace(
        dt=float(dt),
        v_probe_t=cfg.v_probe_t.at[step].set(
            jnp.asarray(v_probe, cfg.v_probe_t.dtype), mode='drop'),
        v_ref_t=cfg.v_ref_t.at[step].set(
            jnp.asarray(v_ref, cfg.v_ref_t.dtype), mode='drop'),
        i_probe_t=cfg.i_probe_t.at[step].set(
            jnp.asarray(i_probe, cfg.i_probe_t.dtype), mode='drop'),
        i_ref_t=cfg.i_ref_t.at[step].set(
            jnp.asarray(i_ref, cfg.i_ref_t.dtype), mode='drop'),
        v_inc_t=cfg.v_inc_t.at[step].set(
            jnp.asarray(v_inc, cfg.v_inc_t.dtype), mode='drop'),
        n_steps_recorded=jnp.maximum(cfg.n_steps_recorded, jnp.minimum(
            jnp.asarray(completed_step, dtype=jnp.int32), n_t)),
    )


def waveguide_results(metadata, accumulators, *, get_dt=None):
    """Attach recorded channels to each port, retaining the graded mesh clock."""
    return tuple(
        cfg._replace(
            **({} if get_dt is None else {"dt": float(get_dt())}),
            v_probe_t=accs[0],
            v_ref_t=accs[1],
            i_probe_t=accs[2],
            i_ref_t=accs[3],
            v_inc_t=accs[4],
            n_steps_recorded=accs[5],
        )
        for cfg, accs in zip(metadata, accumulators)
    )


def recorded(cfg, name):
    """A port's time record cut to the samples written (no unwritten tail).

    A full scan fills every slot. A record stopped early can have unwritten
    slots; concrete readers trim them so the settling witness and source-end
    search do not mistake padding for a source that has ended.
    """
    from rfx.core.jax_utils import is_tracer
    record, count = getattr(cfg, name), getattr(cfg, 'n_steps_recorded', None)
    if count is None or is_tracer(count) or is_tracer(record):
        return record
    count = int(count)
    return record[:count] if 0 < count < len(record) else record



def rect_dft(time_series, freqs, dt, n_valid, kind='E'):
    """Waveguide single-sided spectrum of physical slot-n records."""
    return 2 * transform(time_series, freqs, dt, kind, n_valid=n_valid)


def legacy_current_spectrum(cfg, current_dft):
    """An E-stamped current spectrum turned to the H stamp.

    No production caller since S2 M2 (records are stamped by the kernel).
    Kept behind ``waveguide_port._co_located_current_spectrum`` because
    tests/unit/sparams/test_rf_audit_fixes.py and the diagnostics scripts
    convert spectra they formed at E's time with it.
    """
    from rfx.core.dft_utils import half_step_current_phase
    return current_dft * half_step_current_phase(cfg.freqs, cfg.dt).astype(current_dft.dtype)
