"""Waveguide source injection on the Yee grid."""

from __future__ import annotations

import jax.numpy as jnp
from rfx._internal._axis_frame import Direction
from rfx.core.yee import EPS_0, MU_0
from rfx.model.waveguide_medium import source_node_change, source_step_change
from rfx.model.waveguide_modes import (
    WaveguidePortConfig,
)


def _plane_indexer(cfg: WaveguidePortConfig, plane_index: int | None = None):
    """Return an indexer for the tangential aperture plane."""
    idx = cfg.x_index if plane_index is None else plane_index
    if cfg.normal_axis == "x":
        return (idx, slice(cfg.u_lo, cfg.u_hi), slice(cfg.v_lo, cfg.v_hi))
    if cfg.normal_axis == "y":
        return (slice(cfg.u_lo, cfg.u_hi), idx, slice(cfg.v_lo, cfg.v_hi))
    if cfg.normal_axis == "z":
        return (slice(cfg.u_lo, cfg.u_hi), slice(cfg.v_lo, cfg.v_hi), idx)
    raise ValueError(f"normal_axis must be 'x', 'y', or 'z', got {cfg.normal_axis!r}")


def _soft_pulse(cfg, t):
    tt = t - cfg.src_t0
    arg = tt / cfg.src_tau
    if cfg.waveform == "modulated_gaussian":
        value = cfg.src_amp * jnp.cos(2.0 * jnp.pi * cfg.src_fcen * tt) * jnp.exp(-(arg ** 2))
        return jnp.where(jnp.abs(tt) > cfg.src_t0, 0.0, value)
    return cfg.src_amp * (-2.0 * arg) * jnp.exp(-(arg ** 2))


def _h_coefficient(cfg, dt, dx):
    from rfx.core.yee import MaterialArrays, component_h_materials
    mu_abs = component_h_materials(MaterialArrays(None, None, cfg.medium.mu_r), high_wall=(False, False, False))[0] * MU_0
    return dt / (mu_abs * dx) * (1 - source_step_change(cfg))


def _e_coefficient(cfg, dt, dx):
    return dt / (EPS_0 * cfg.medium.eps_r * dx) * (1 - source_node_change(cfg, dt))


def guard_waveguide_drive(cfg, dt, dx_h, dx_e, n_steps):
    """The E and the H correction each keep a peak that half precision can hold over the steps that run: without
    one of them the port sends its wave both ways."""
    from rfx.api._source_semantics import guard_float16_peak
    from rfx.core.jax_utils import is_tracer

    def peak(a):
        return jnp.max(jnp.abs(a))

    steps = max(1, int(n_steps))
    electric = jnp.maximum(peak(cfg.ey_profile), peak(cfg.ez_profile))
    if cfg.e_inc_table.size > 1:
        h = _h_coefficient(cfg, dt, dx_h) * (cfg.src_amp * peak(cfg.e_inc_table[:steps])) * electric
    if cfg.h_inc_table.size > 1:
        magnetic = jnp.maximum(peak(cfg.hy_profile), peak(cfg.hz_profile))
        e = _e_coefficient(cfg, dt, dx_e) * (cfg.src_amp * peak(cfg.h_inc_table[:steps])) * magnetic
    else:
        times = jnp.arange(steps, dtype=jnp.float32) * dt
        e = peak(_soft_pulse(cfg, times)) * electric
    name, driven = f"waveguide port {cfg.port_name!r}", cfg.src_amp != 0.
    tokens = [guard_float16_peak(jnp.abs(e), name, driven=driven)]
    if cfg.e_inc_table.size > 1:
        tokens.append(guard_float16_peak(jnp.abs(h), f"{name} (magnetic field)", driven=driven))
    return cfg._replace(src_amp=cfg.src_amp + sum(tokens)) if any(map(is_tracer, tokens)) else cfg


def inject_waveguide_port(state, cfg: WaveguidePortConfig,
                          t: float, dt: float, dx: float):
    """Legacy soft-E source (superseded by TFSF-style pair in scan body).

    Retained for backwards compatibility — direct callers still get a soft
    E source. The paired update also uses this pulse when there is no
    usable incident table. With a full table it uses the TFSF correction.

    Dispatches on ``cfg.waveform`` so a user who built the port with
    ``waveform="modulated_gaussian"`` sees a consistent pulse shape
    whether they call this helper manually or rely on the scan-body pair.
    """
    src_val = _soft_pulse(cfg, t)

    field_u = getattr(state, cfg.e_u_component)
    field_v = getattr(state, cfg.e_v_component)
    indexer = _plane_indexer(cfg)

    field_u = _add_on_aperture(field_u, indexer, src_val * cfg.ey_profile)
    field_v = _add_on_aperture(field_v, indexer, src_val * cfg.ez_profile)

    return state._replace(**{cfg.e_u_component: field_u, cfg.e_v_component: field_v})


def _add_on_aperture(field, indexer, increment):
    """Add in the wider precision of the two and round once, to the precision the field is stored in."""
    return field.at[indexer].set((field[indexer] + increment).astype(field.dtype))


def apply_waveguide_port_h(state, cfg: WaveguidePortConfig,
                            step, dt: float, dx: float):
    """TFSF-style H correction at the port's upstream half-cell.

    Half of the one-sided TFSF boundary for a waveguide-mode source.
    Reads the bandpass-filtered source amplitude from ``cfg.e_inc_table``
    (not the raw differentiated Gaussian) so sub-cutoff DC content — which
    cannot propagate in the guide anyway — never reaches the 3D grid.

    Same pattern as ``apply_tfsf_h`` in ``rfx/sources/tfsf.py``.

    When ``cfg.e_inc_table`` is empty (init was called without ``dt``),
    the TFSF pair cannot be computed — this function is a no-op and
    ``apply_waveguide_port_e`` handles source emission via the legacy
    soft-E path instead. This keeps low-level callers that predate the
    TFSF pair working without API changes.
    """
    table = cfg.e_inc_table
    table_size = table.shape[0]
    if table_size <= 1:
        return state
    safe_step = jnp.clip(jnp.asarray(step, dtype=jnp.int32),
                         0, table_size - 1)
    src_val = cfg.src_amp * table[safe_step]
    coeff = _h_coefficient(cfg, dt, dx)

    direction = Direction.parse(cfg.direction)
    _, h_plane_index = direction.launch_planes(cfg.x_index)
    sign = -float(direction.sign * direction.handedness)

    indexer_h = _plane_indexer(cfg, h_plane_index)

    h_u_field = getattr(state, cfg.h_u_component)
    h_v_field = getattr(state, cfg.h_v_component)

    h_u_field = _add_on_aperture(h_u_field, indexer_h, sign * coeff * src_val * cfg.ez_profile)
    h_v_field = _add_on_aperture(h_v_field, indexer_h, -sign * coeff * src_val * cfg.ey_profile)

    return state._replace(**{
        cfg.h_u_component: h_u_field,
        cfg.h_v_component: h_v_field,
    })


def apply_waveguide_port_e(state, cfg: WaveguidePortConfig,
                            step, dt: float, dx: float):
    """TFSF-style E correction at the port source plane.

    Other half of the one-sided TFSF boundary. Adds the incident H-side
    contribution that the Yee curl-H stencil at ``x_src`` expects from a
    forward-only wave; reading from the precomputed ``cfg.h_inc_table``
    so the correction is broadband-accurate with only an O((β·dx)²)
    numerical-dispersion residue.

    Same pattern as ``apply_tfsf_e`` in ``rfx/sources/tfsf.py``. Call AFTER
    ``update_e``, along with the paired ``apply_waveguide_port_h``.

    The magnetic templates are stored for power along the positive axis, so
    along y both corrections carry the handedness of the transverse order.
    """
    coeff = _e_coefficient(cfg, dt, dx)

    table = cfg.h_inc_table
    table_size = table.shape[0]
    if table_size <= 1:
        clock_dtype = jnp.promote_types(cfg.ey_profile.dtype, jnp.float32)
        t = jnp.asarray(step, dtype=clock_dtype) * dt
        return inject_waveguide_port(state, cfg, t, dt, dx)

    safe_step = jnp.clip(jnp.asarray(step, dtype=jnp.int32), 0, table_size - 1)
    h_inc_scalar = cfg.src_amp * table[safe_step]
    drive = getattr(getattr(cfg, "section_change", None), "drive", None)
    if drive is not None:
        h_inc_scalar = h_inc_scalar + cfg.src_amp * drive[safe_step].astype(table.dtype)

    direction = Direction.parse(cfg.direction)
    e_plane_index, _ = direction.launch_planes(cfg.x_index)
    sign = -float(direction.handedness)

    indexer_e = _plane_indexer(cfg, e_plane_index)

    e_u_field = getattr(state, cfg.e_u_component)
    e_v_field = getattr(state, cfg.e_v_component)

    e_v_field = _add_on_aperture(e_v_field, indexer_e, sign * coeff * h_inc_scalar * cfg.hy_profile)
    e_u_field = _add_on_aperture(e_u_field, indexer_e, -sign * coeff * h_inc_scalar * cfg.hz_profile)

    return state._replace(**{
        cfg.e_u_component: e_u_field,
        cfg.e_v_component: e_v_field,
    })
