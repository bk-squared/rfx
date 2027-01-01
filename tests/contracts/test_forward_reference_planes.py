"""forward() returns the S of the wire ports' reference planes that run() returns, with its derivative."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box
from tests.locks.test_refplane_port_waves import _DOMAIN, _H, _build_thru

BAND = np.array([3e9, 5e9, 7e9])
STEPS = 500


def thru(eps_r=1., *, both=False):
    sim = _build_thru(reference_plane_cells=3)
    sim._ports[1] = replace(sim._ports[1], excite=both)
    sim.add_material("board", eps_r=eps_r)
    sim.add(Box((0., 0., 0.), (_DOMAIN[0], _DOMAIN[1], _H)), material="board")
    return sim


def solved(sim, **options):
    return sim.forward(n_steps=STEPS, port_s11_freqs=BAND, skip_preflight=True, **options)


@pytest.mark.parametrize("both", [False, True])
def test_the_whole_matrix_equals_that_of_run(both):
    run = thru(3., both=both).run(n_steps=STEPS, compute_s_params=True, s_param_freqs=BAND, skip_preflight=True)
    forward = solved(thru(3., both=both))
    s = np.asarray(run.s_params)
    np.testing.assert_allclose(np.asarray(forward.s_params), s, rtol=0, atol=1e-4 * np.abs(s).max())
    assert forward.settling_witness["reason"] == run.settling_witness["reason"]


def test_a_record_that_ends_before_the_wave_reaches_a_plane_has_no_s():
    options = dict(n_steps=4, skip_preflight=True)
    run = thru(3., both=True).run(compute_s_params=True, s_param_freqs=BAND, **options)
    forward = thru(3., both=True).forward(port_s11_freqs=BAND, **options)
    assert np.isnan(np.asarray(run.s_params)).all() and np.isnan(np.asarray(forward.s_params)).all()


def test_the_phase_derivative_and_a_compiled_call():
    def phase(eps_r):
        return jnp.sum(jnp.unwrap(jnp.angle(solved(thru(eps_r), checkpoint_segments=20).s_params[1, 0])))

    value, slope = jax.value_and_grad(phase)(3.)
    difference = (float(phase(3.05)) - float(phase(2.95))) / .1
    assert slope < 0
    np.testing.assert_allclose(slope, difference, rtol=1e-2)
    np.testing.assert_allclose(jax.jit(phase)(3.), value, rtol=1e-4)


def test_planes_past_the_other_port_are_refused_before_the_first_step(monkeypatch):
    from rfx.stepping import prepared

    def stepped(*args, **kwargs):
        raise AssertionError("time steps ran before the refusal")

    sim = thru(both=True)
    sim._ports[0] = replace(sim._ports[0], reference_plane_cells=16)
    monkeypatch.setattr(prepared, "advance", stepped)
    with pytest.raises(ValueError, match="reach past another port"):
        solved(sim)


def test_a_part_before_the_planes_is_refused_by_name():
    sim = thru()
    sim.add_material("part", eps_r=4.)
    sim.add(Box((.009, .005, 0.), (.010, .015, _H)), material="part")
    with pytest.raises(ValueError, match="permittivity 4 against 1 just before the plane"):
        solved(sim)


def _occupied(sim, box, value=1.):
    grid = sim._build_grid()
    window = tuple(slice(*ends) for ends in zip(*(grid.position_to_index(at) for at in box)))
    return jnp.zeros(grid.shape).at[window].set(value)


BEFORE = ((.009, .009, 0.), (.010, .011, _H))
BESIDE = ((.009, .017, 0.), (.010, .018, _H))


@pytest.mark.parametrize("value", [1., .3])
def test_conductor_occupancy_before_the_planes_is_refused_by_name(value):
    sim = thru()
    with pytest.raises(ValueError, match="conductor occupancy"):
        solved(sim, pec_occupancy_override=_occupied(sim, BEFORE, value))
    with pytest.raises(ValueError, match="conductor occupancy"):
        solved(sim, design_box=BEFORE, design_occupancy_override=jnp.full(
            _occupied(sim, BEFORE)[_window(sim)].shape, value))


def _window(sim):
    spec = sim._design_box_bounds_from_corners(sim._build_grid(), BEFORE)
    return tuple(slice(spec[2 * d], spec[2 * d + 1]) for d in range(3))


def test_conductor_occupancy_away_from_the_line_is_kept():
    sim = thru()
    empty = solved(sim).s_params
    with_part = solved(sim, pec_occupancy_override=_occupied(sim, BESIDE)).s_params
    assert np.isfinite(np.asarray(with_part)).all()
    np.testing.assert_allclose(with_part, empty, rtol=0, atol=.1)
