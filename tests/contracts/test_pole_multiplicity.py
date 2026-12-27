"""A cell holds a pole as often as its material lists it. Drawing the material twice does not double its strength."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, DebyePole, Simulation, Sphere, lorentz_pole
from rfx.geometry.rasterize_grid import coords_from_uniform_grid, rasterize_geometry


def _cube():
    return Simulation(domain=(.012,) * 3, dx=1e-3, freq_max=8e9, boundary="pec")


@pytest.mark.parametrize("kind", ["debye", "lorentz"])
@pytest.mark.parametrize("traced", [False, True], ids=["plain", "jit"])
def test_two_half_poles_give_the_whole_probe_record(kind, traced):
    def field(strength, count):
        sim = _cube()
        if kind == "debye":
            pole = DebyePole(delta_eps=strength, tau=2e-12)
            sim.add_material("fill", eps_r=2., debye_poles=[pole] * count)
        else:
            oscillator = lorentz_pole(strength, 2 * np.pi * 6e9, 1e9)
            sim.add_material("fill", eps_r=2., lorentz_poles=[oscillator] * count)
        sim.add(Box((0.,) * 3, (.012,) * 3), material="fill")
        sim.add_source((.006,) * 3, "ez", amplitude_kind="field",
                       waveform=lambda t: jnp.where(t == 0, 1., 0.))
        sim.add_probe((.008, .006, .006), "ez")
        return sim.forward(n_steps=60, skip_preflight=True).time_series[:, 0]

    solve = jax.jit(field, static_argnums=1) if traced else field
    whole = np.asarray(solve(4., 1))
    split = np.asarray(solve(2., 2))
    assert np.isfinite(whole).all() and np.abs(whole).max() > 0
    rounding = 1.2e-7 * np.cumsum(np.abs(whole), dtype=np.float64)
    assert np.all(np.abs(split - whole) <= rounding)


@pytest.mark.parametrize("route", ["assembly", "rasterizer"])
def test_repeated_strength_belongs_to_the_last_material_at_each_cell(route):
    sim = _cube()
    sim.add_material("fill", eps_r=2., debye_poles=[
        DebyePole(s, 2e-12) for s in (2., 2., 4.)])
    sim.add_material("insert", eps_r=2., debye_poles=[DebyePole(2., 2e-12)])
    sim.add(Box((0.,) * 3, (.008, .012, .012)), material="fill")
    sim.add(Box((.004, 0., 0.), (.012,) * 3), material="fill")
    sim.add(Box((.009, 0., 0.), (.012,) * 3), material="insert")
    grid = sim._build_grid()
    if route == "assembly":
        _, spec, *_ = sim._assemble_materials(grid)
    else:
        _, spec, *_ = rasterize_geometry(
            sim._geometry, sim._resolve_material, coords_from_uniform_grid(grid))
    strength = sum(p.delta_eps * np.asarray(mask) for p, mask in zip(*spec))
    np.testing.assert_array_equal(strength[[2, 6, 10], 6, 6], [8., 8., 2.])


def _ball(radius, debye, lorentz, options):
    sim = _cube()
    sim.add_material("ball", eps_r=2., debye_poles=[DebyePole(*t) for t in debye],
                     lorentz_poles=[lorentz_pole(s, 2 * np.pi * 6e9, 1e9) for s in lorentz])
    sim.add(Sphere((.006,) * 3, radius), material="ball")
    sim.add_source((.006,) * 3, "ez", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 1., 0.))
    sim.add_probe((.008, .006, .006), "ez")
    return sim.forward(n_steps=24, skip_preflight=True, checkpoint=False, **options).time_series[:, 0]


@pytest.mark.parametrize("devices", [1, 2])
@pytest.mark.parametrize("terms", [[(1., 2e-12)] * 4, [(.1 + .1 * (k % 2), (2 + k % 2) * 1e-12) for k in range(4)]])
def test_repeated_poles_in_a_ball_of_traced_radius_are_their_sums(terms, devices):
    if len(jax.devices("cpu")) < devices:
        pytest.skip("needs two devices")
    options = dict(distributed=True, devices=jax.devices("cpu")[:2]) if devices == 2 else {}
    sums: dict = {}
    for strength, tau in terms:
        sums[tau] = sums.get(tau, 0.) + strength
    radii = jnp.array([.00225, .00325])
    many, one = (np.asarray(jax.vmap(lambda r: _ball(r, debye, lorentz, options))(radii)) for debye, lorentz in (
        (terms, [.5] * 4), ([(s, tau) for tau, s in sums.items()], [2.])))
    assert np.abs(one).max() > .02
    np.testing.assert_allclose(many, one, rtol=0, atol=1e-6 * np.abs(one).max())


def test_every_repetition_counts_toward_the_limit_where_vmap_hides_the_cells():
    with pytest.raises(ValueError, match="9 distinct poles.*summed strength where a material repeats a pole"):
        jax.vmap(lambda r: _ball(r, [(4 / 9, 2e-12)] * 9, [], {}))(jnp.array([.00225]))
    assert np.abs(_ball(.00225, [(4 / 9, 2e-12)] * 9, [], {})).max() > .02


def _profile(x, y, z):
    return 1. + 100. * x


@pytest.mark.parametrize("strength", ["number", "byte", "half", "relative", "traced", "relative traced", "callable",
                                      "relative callable"])
def test_a_pole_of_any_kind_is_held_as_often_as_it_is_listed(strength):
    """Two bodies share the entries of one material, and no strength is changed on the way."""
    from rfx.geometry._pole_keying import accumulate_poles
    from rfx.materials.lorentz import LorentzPole, LorentzPoleMap
    from rfx.materials.relative_strength import RelativeStrength
    mask = np.array([True, False, False])

    def held(value):
        kappa = {"relative": RelativeStrength(1e20, value), "relative traced": RelativeStrength(1e20, value),
                 "callable": _profile, "relative callable": RelativeStrength(1e20, _profile)}.get(strength, value)
        pole = (LorentzPoleMap if "callable" in strength else LorentzPole)(0., 1e9, kappa)
        entries: dict = {}
        for body, times in ((mask, 2), (~mask, 2), (np.array([False, False, True]), 1)):
            accumulate_poles(entries, [pole] * times, body)
        assert all(kept is pole for kept, _ in entries.values())
        return [cells for _, cells in entries.values()]

    value = {"byte": np.uint8(200), "half": np.float16(2.)}.get(strength, 2.)
    first, second = (jax.jit(held) if "traced" in strength else held)(value)
    np.testing.assert_array_equal(first, [True] * 3)
    np.testing.assert_array_equal(second, [True] * 3)


def test_a_covered_repeated_pole_leaves_nothing_in_the_material_above():
    sim = _cube()
    sim.add_material("below", eps_r=2., debye_poles=[DebyePole(np.float16(2.), 2e-12)] * 2)
    sim.add_material("above", eps_r=2., debye_poles=[DebyePole(4., 2e-12)])
    for name in ("below", "above"):
        sim.add(Box((0.,) * 3, (.012,) * 3), material=name)
    _, (poles, masks), *_ = sim._assemble_materials(sim._build_grid())
    assert [(type(p.delta_eps), p.delta_eps) for p, m in zip(poles, masks) if np.any(m)] == [(float, 4.)]


@pytest.mark.parametrize("traced", [False, True])
def test_metal_with_the_repeated_poles_of_the_medium_below_counts_them_once(traced):
    from rfx.materials.lorentz import LorentzPole
    from rfx.materials.relative_strength import RelativeStrength

    def strengths(value, count=2):
        sim = _cube()
        pole = LorentzPole(0., 1e9, RelativeStrength(1e20, value))
        sim.add_material("medium", eps_r=2., lorentz_poles=[pole] * count)
        sim.add_material("metal", eps_r=2., sigma=1e8, lorentz_poles=[pole] * count)
        sim.add(Box((0.,) * 3, (.012,) * 3), material="medium")
        sim.add(Box((.004,) * 3, (.006,) * 3), material="metal")
        _, _, spec, *_ = sim._assemble_materials(sim._build_grid())
        return sum(p.kappa.si * jnp.asarray(mask) for p, mask in zip(*spec))

    np.testing.assert_array_equal((jax.jit(strengths) if traced else strengths)(1.), strengths(2., 1))
