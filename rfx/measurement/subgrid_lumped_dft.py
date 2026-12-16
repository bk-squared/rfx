from __future__ import annotations

import jax.numpy as jnp
from rfx.probes.probes import _ampere_loop
from rfx.measurement.dft import compensated_add


def _init_lumped_sparam_dft(shape, *, dtype=jnp.complex64):
    """Allocate independent totals and companions only for enabled ports."""
    return {name: jnp.zeros(shape, dtype=dtype) for name in (
        'lumped_sparam_v', 'lumped_sparam_i',
        '_lumped_sparam_v_comp', '_lumped_sparam_i_comp')}


def _subgrid_lumped_terms(voltage, current, phase, dt):
    """Form indexed lumped terms in their original multiplication order."""
    return voltage * phase * dt, current * phase * dt


def accumulate_lumped_sparam_dft(*, carry, dt, dx_f, ex_f_new, ey_f_new, ez_f_new, lumped_sparam_freqs_arr, lumped_sparam_meta, st_f, step_idx):
    """The electric-field sample can precede or follow source injection according to the runner's ``inject_sources_before_e_coupling`` flag."""
    phase = jnp.exp(
        -1j
        * 2.0
        * jnp.pi
        * lumped_sparam_freqs_arr
        * (step_idx.astype(lumped_sparam_freqs_arr.dtype) * dt)
    )
    v_dft = carry["lumped_sparam_v"]
    i_dft = carry["lumped_sparam_i"]
    v_comp = carry["_lumped_sparam_v_comp"]
    i_comp = carry["_lumped_sparam_i_comp"]

    def _sample_lumped_vi(i, j, k, comp):
        _e_new = {"ex": ex_f_new, "ey": ey_f_new, "ez": ez_f_new}
        if comp not in _e_new:
            raise ValueError(f"Unknown lumped S-parameter component: {comp!r}")
        voltage = -_e_new[comp][i, j, k] * dx_f
        current = _ampere_loop(
            st_f, (i, j, k), comp, dx_f, (False, False, False))
        return voltage, current

    for idx_lp, (li, lj, lk, lc, _z0) in enumerate(lumped_sparam_meta):
        voltage, current = _sample_lumped_vi(li, lj, lk, lc)
        v_term, i_term = _subgrid_lumped_terms(voltage, current, phase, dt)
        v_total, vc = compensated_add(v_dft[idx_lp], v_comp[idx_lp], v_term)
        i_total, ic = compensated_add(i_dft[idx_lp], i_comp[idx_lp], i_term)
        v_dft, v_comp = v_dft.at[idx_lp].set(v_total), v_comp.at[idx_lp].set(vc)
        i_dft, i_comp = i_dft.at[idx_lp].set(i_total), i_comp.at[idx_lp].set(ic)
    return v_dft, i_dft, v_comp, i_comp
