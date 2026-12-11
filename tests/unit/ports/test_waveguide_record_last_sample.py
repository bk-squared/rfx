"""A waveguide port's time record does not depend on how long the run is.

Completed steps 1 through N fill slots 0 through N-1 at their physical
stamps. Calls before the first step or after step N leave the record alone.
The z-domain length written as ``11 * 1e-3`` is a whole number of cells of dx, so the solved length equals the declared one.
"""

import numpy as np

from rfx.api import Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec


def _guide():
    kw = {}
    sim = Simulation(
        freq_max=12.4e9, domain=(0.06, 0.02286, 11 * 1e-3), dx=1e-3,
        boundary=BoundarySpec(x=Boundary(lo="cpml", hi="cpml"),
                              y=Boundary(lo="pec", hi="pec"),
                              z=Boundary(lo="pec", hi="pec")),
        cpml_layers=8, **kw)
    sim.add_waveguide_port(0.012, direction="+x", mode=(1, 0), mode_type="TE",
                           freqs=np.linspace(8.2e9, 12.4e9, 3), f0=10.3e9,
                           bandwidth=0.5, name="wg1")
    return sim


def test_out_of_range_step_leaves_the_record_unchanged():
    from rfx.sources.waveguide_port import update_waveguide_port_probe
    from rfx.core.yee import init_state

    sim = _guide()
    result = sim.run(n_steps=40)
    cfg = next(iter(result.waveguide_ports.values()))
    n_t = cfg.v_probe_t.shape[0]
    grid = result.grid
    state = init_state((grid.nx, grid.ny, grid.nz))._replace(step=n_t + 1)
    out = update_waveguide_port_probe(cfg, state, grid.dt, grid.dx)
    assert np.asarray(cfg.v_ref_t)[-1] != 0
    assert np.asarray(cfg.v_probe_t)[-1] != 0
    for name in ("v_probe_t", "v_ref_t", "i_probe_t", "i_ref_t", "v_inc_t"):
        np.testing.assert_array_equal(np.asarray(getattr(out, name)),
                                      np.asarray(getattr(cfg, name)), err_msg=name)
    assert int(out.n_steps_recorded) <= n_t


def test_a_source_still_on_at_the_end_is_not_read_as_ended():
    """The final slot is a sample: the count includes it, and a reader sees
    a drive that is still on through the final completed step.
    The pulse is still rising at step 40.
    """
    from rfx.measurement.modal import recorded
    from rfx.measurement.record_end import source_end_step
    from rfx.sources.waveguide_port import settling_db_from_port_records

    sim = _guide()
    result = sim.run(n_steps=40)
    cfg = next(iter(result.waveguide_ports.values()))
    n_t = cfg.v_inc_t.shape[0]
    assert int(cfg.n_steps_recorded) == n_t
    drive = np.asarray(recorded(cfg, "v_inc_t"))
    assert drive.shape == (n_t,) and drive[-1] != 0
    assert source_end_step([(drive, 0.0)], n_t, cfg.dt) is None
    _, detail = settling_db_from_port_records([cfg], return_detail=True,
                                              echo_bound=result.settling_echo_bound)
    assert detail["status"] == "undetermined"
    assert "source end is unavailable" in detail["reason"], detail["reason"]


def test_before_first_step_leaves_every_record_and_count_unchanged():
    from rfx.sources.waveguide_port import update_waveguide_port_probe
    from rfx.core.yee import init_state

    result = _guide().run(n_steps=2)
    cfg = next(iter(result.waveguide_ports.values()))
    grid = result.grid
    state = init_state((grid.nx, grid.ny, grid.nz))._replace(step=0)
    state = state._replace(ey=state.ey + 1, hz=state.hz + 1)
    assert np.any(np.asarray(state.ey)) and np.any(np.asarray(state.hz)), "Nonzero fixture fields make an erroneous last-slot write observable"
    names = ('v_probe_t', 'v_ref_t', 'i_probe_t', 'i_ref_t', 'v_inc_t')
    before = {name: np.asarray(getattr(cfg, name)).copy() for name in names}
    count = np.asarray(cfg.n_steps_recorded).copy()
    out = update_waveguide_port_probe(cfg, state, grid.dt, grid.dx)
    for name in names:
        np.testing.assert_array_equal(np.asarray(getattr(out, name)), before[name], err_msg=name)
    np.testing.assert_array_equal(np.asarray(out.n_steps_recorded), count)


def test_the_first_completed_step_writes_slot_zero():
    """Step 1 is the first sample and lands in slot 0 (a guard of `> 1` would drop it)."""
    from rfx.sources.waveguide_port import update_waveguide_port_probe
    from rfx.core.yee import init_state

    result = _guide().run(n_steps=2)
    cfg = next(iter(result.waveguide_ports.values()))
    grid = result.grid
    blank = cfg._replace(v_inc_t=cfg.v_inc_t * 0, n_steps_recorded=cfg.n_steps_recorded * 0)
    state = init_state((grid.nx, grid.ny, grid.nz))._replace(step=1)
    out = update_waveguide_port_probe(blank, state, grid.dt, grid.dx)
    arg = (float(grid.dt) - float(cfg.src_t0)) / float(cfg.src_tau)
    expected = float(cfg.src_amp) * (-2.0 * arg) * np.exp(-(arg ** 2))
    assert expected != 0
    np.testing.assert_allclose(np.asarray(out.v_inc_t)[0], expected, rtol=1e-5)
    assert int(out.n_steps_recorded) == 1


def test_incident_tables_hold_last_sample_after_their_end():
    import jax.numpy as jnp
    from rfx.core.yee import EPS_0, MU_0, init_state
    from rfx.stepping.waveguide_source import apply_waveguide_port_e, apply_waveguide_port_h

    result = _guide().run(n_steps=2)
    cfg = next(iter(result.waveguide_ports.values()))
    cfg = cfg._replace(e_inc_table=jnp.array([1., 3.]), h_inc_table=jnp.array([2., 5.]))
    state = init_state(result.grid.shape)
    dt, dx = result.grid.dt, result.grid.dx
    e = apply_waveguide_port_e(state, cfg, 10, dt, dx)
    h = apply_waveguide_port_h(state, cfg, 10, dt, dx)
    aperture = (cfg.x_index, slice(cfg.u_lo, cfg.u_hi), slice(cfg.v_lo, cfg.v_hi))
    upstream = (cfg.x_index - 1, slice(cfg.u_lo, cfg.u_hi), slice(cfg.v_lo, cfg.v_hi))
    ce = dt / (EPS_0 * cfg.medium.eps_r * dx) * cfg.src_amp * 5.
    ch = dt / (MU_0 * cfg.medium.mu_r * dx) * cfg.src_amp * 3.
    np.testing.assert_allclose(np.asarray(getattr(e, cfg.e_v_component)[aperture]),
                               np.asarray(-ce * cfg.hy_profile), rtol=1e-6, atol=0)
    np.testing.assert_allclose(np.asarray(getattr(h, cfg.h_u_component)[upstream]),
                               np.asarray(-ch * cfg.ez_profile), rtol=1e-6, atol=0)
    assert np.any(np.asarray(cfg.ez_profile)) and np.any(np.asarray(cfg.hy_profile))
