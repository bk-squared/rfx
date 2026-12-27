"""Regression cases for pole admission on cells sharing one pole pattern."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation, drude_pole, drude_pole_map, lorentz_pole
from rfx.materials.pole_map import SampledPoleMap
from rfx.model.pole_stability import (
    C0, CourantBudget, ROOT_TOLERANCE, largest_growth, refuse_unstable_cells,
)


DX = .002
WP = 2 * np.pi * 25e9
GAMMA = 2 * np.pi * 1e9
VAC = DX / (np.sqrt(3.) * C0)
UNSTABLE = "unstable at this model's time step"


def _cavity(q, kind, mu=1 / 3):
    kw = {} if q is None else dict(dz_profile=np.full(8, DX), dt=q * VAC)
    sim = Simulation(domain=(.024, .016, .016), dx=DX, freq_max=5e9, boundary="pec", **kw)

    def pole():
        if kind == "scalar":
            return drude_pole(WP, GAMMA)
        if kind == "lorentz":
            return lorentz_pole(6., 2 * np.pi * 12e9, GAMMA / 2)
        return drude_pole_map(WP, GAMMA)

    a = pole()
    b = a if kind == "shared" else pole()
    sim.add_material("left", eps_r=1., mu_r=1., lorentz_poles=[a])
    sim.add_material("right", eps_r=3., mu_r=mu, lorentz_poles=[b])
    sim.add(Box((0.,) * 3, (.018, .016, .016)), material="left")
    sim.add(Box((.018, 0., 0.), (.024, .016, .016)), material="right")
    sim.add_source((.008,) * 3, "ez", waveform=lambda t: jnp.where(t < 1e-14, 1., 0.),
                   amplitude_kind="field")
    sim.add_probe((.012, .008, .008), "ez")
    return sim


@pytest.mark.parametrize("kind", ["scalar", "shared", "distinct"])
@pytest.mark.parametrize("q", [.40, .572, .65, .90, .97, .985])
def test_host_identity_does_not_change_admission(q, kind):
    dt = q * VAC
    load = max((q*q / mu + (WP * dt / 2)**2) / eps for eps, mu in [(1., 1.), (3., 1 / 3)])
    sim = _cavity(q, kind)
    if load > 1:
        with pytest.raises(ValueError, match=UNSTABLE):
            sim.forward(n_steps=4)
    else:
        sim.forward(n_steps=4)


@pytest.mark.parametrize("mu", [1 / 3, .7, .979, .981])
@pytest.mark.parametrize("kind", ["scalar", "lorentz"])
def test_unsafe_uniform_left_host_cannot_be_hidden(mu, kind):
    with pytest.raises(ValueError, match=UNSTABLE):
        _cavity(None, kind, mu).run(n_steps=4)


def _cells(eps, mu, sigma=0.):
    return SimpleNamespace(eps_r=eps, mu_r=mu, sigma=np.broadcast_to(sigma, eps.shape))


def test_remote_fine_cells_cannot_hide_local_oscillator():
    dz = DX * np.array([3., 3., 3., 2.25, 1.7, 1.3, 1., 1.])
    shape = (2, 2, len(dz))
    eps = np.full(shape, 3.)
    eps[:, :, :2] = .9
    occ = np.zeros(shape, bool)
    occ[:, :, [0, 1, 6, 7]] = True
    dt = 3.7e-12
    wp = 2 * np.pi * 85e9
    widths = [np.full(2, DX), np.full(2, DX), dz]
    assert (C0*dt/DX)**2 * (2 + 1 / 9) < .9 < (C0*dt/DX)**2 * 3
    assert (wp * dt)**2 > 4 * .9
    with pytest.raises(ValueError, match=UNSTABLE):
        refuse_unstable_cells(_cells(eps, None), ([(0., 0., wp**2)], [occ]), dt,
                              CourantBudget(widths), grid_kind="NonUniformGrid")


@pytest.mark.parametrize("transform", ["plain", "jit", "vmap", "grad"])
def test_abstract_admission_uses_paired_primals(transform):
    shape = (4, 2, 2)
    left = np.indices(shape)[0] < 2
    spec = ([(0., GAMMA / 2., WP**2)], None)
    budget = CourantBudget([np.full(n, DX) for n in shape])

    def f(mu, q):
        eps = np.where(left, 1., 3.)
        refuse_unstable_cells(_cells(eps, jnp.where(left, 1., mu)), spec, q * VAC, budget,
                              grid_kind="Grid")
        return mu**2

    def call(q):
        if transform == "vmap":
            result = jax.vmap(f, in_axes=(0, None))(jnp.asarray([1 / 3, .4]), q)
        else:
            invoke = {"jit": jax.jit, "grad": jax.grad, "plain": lambda func: func}[transform]
            result = invoke(f)(1 / 3, q)
        jax.block_until_ready(result)
        jax.effects_barrier()

    call(.65)
    with pytest.raises(Exception, match=UNSTABLE):
        call(.985)


@pytest.mark.parametrize("bad", [False, True])
def test_map_and_debye_against_separate_row_spectra(bad):
    shape = (3, 1, 1)
    dt = 1e-12
    eps = np.array([1., 1.4, 3.]).reshape(shape)
    sigma = np.array([0., .02, .1]).reshape(shape)
    mu = np.array([1., .8, .5]).reshape(shape)
    k = np.array([.35, 3.0 if bad else 1., 4.2]).reshape(shape) / dt**2
    delta = np.array([1., 2., 0.]).reshape(shape) / dt
    centres = (np.arange(3) * DX, np.zeros(1), np.zeros(1))
    mapped = SampledPoleMap(0., delta, k, centres, None)
    debye = (2., 3 * dt)
    budget = .64 / dt**2
    growth = [largest_growth(e, s, [(0., d, v)], dt, 4 * .64 / m, debye=(debye,))
              for e, s, d, v, m in zip(eps.flat, sigma.flat, delta.flat, k.flat, mu.flat)]
    assert [i for i, g in enumerate(growth) if g > 1 + ROOT_TOLERANCE] == ([1] if bad else [])
    def check():
        refuse_unstable_cells(_cells(eps, mu, sigma), ([mapped], None), dt, budget,
                              debye_spec=([debye], None), grid_kind="Grid")
    if bad:
        with pytest.raises(ValueError, match=UNSTABLE) as err:
            check()
        assert "(0.002, 0.0, 0.0)" in str(err.value)
    else:
        check()


def test_wrap_includes_the_neighbour_across_the_seam():
    shape = (5, 2, 2)
    widths = [DX * np.array([2., 2., 2., 1.5, 1.]), np.full(2, DX), np.full(2, DX)]
    cells = _cells(np.ones(shape), None)
    dt = .9 * VAC
    spec = ([(0., 0., 1.2 / dt**2)], [np.indices(shape)[0] == 0])
    refuse_unstable_cells(cells, spec, dt, CourantBudget(widths), grid_kind="Grid")
    with pytest.raises(ValueError, match=UNSTABLE):
        refuse_unstable_cells(cells, spec, dt, CourantBudget(widths, (True, False, False)),
                              grid_kind="Grid")


def test_a_later_tile_still_gets_judged():
    shape = (8193, 1, 1)
    eps, mu = np.full(shape, 3.), np.full(shape, .4)
    eps[-1], mu[-1] = 1., 1.
    with pytest.raises(ValueError, match=UNSTABLE):
        refuse_unstable_cells(_cells(eps, mu), ([(0., GAMMA / 2., WP**2)], None),
                              .99 * VAC, 1 / VAC**2, grid_kind="Grid")


def test_prebuilt_cells_keep_their_own_permeability():
    from rfx.core.yee import init_materials
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    from rfx.grid import Grid
    from rfx.materials.lorentz import init_lorentz
    from rfx.model.pole_stability import judge_prebuilt_poles

    grid = Grid(freq_max=5e9, domain=(.016,) * 3, dx=DX, cpml_layers=0)
    left = np.indices(grid.shape)[0] < 5
    eps = jnp.where(left, 1., 3.)
    mu = jnp.where(left, 1., 1 / 3)
    media = init_materials(grid.shape)._replace(eps_r=eps, mu_r=mu)
    terms = init_lorentz([drude_pole(WP, GAMMA)], media, grid.dt,
                         high_wall=unpadded_high_walls(grid))
    with pytest.raises(ValueError, match=UNSTABLE):
        judge_prebuilt_poles(grid, terms, mu_r=mu)


def test_cells_settled_by_the_quick_bound_have_no_growing_root():
    from rfx.model.pole_hosts import _covered
    rng = np.random.default_rng(11)
    dt, omega = 1e-12, .6e12
    debye = (1.5, 4 * dt)
    n = 300
    eps, mu = rng.uniform(.8, 4., n), rng.uniform(.5, 2., n)
    load = rng.uniform(.3, 1.3, n) * eps
    share = rng.uniform(.05, .95, n)
    rows = np.column_stack([eps, rng.uniform(0., .1, n), mu, share * load * mu / dt**2,
                            rng.uniform(0., 2., n) / dt,
                            (1 - share) * load * (4 - (omega * dt)**2) / dt**2])
    settled = _covered(rows, np.array([[omega, 0., 0.]]), ((0, None),), (debye,), dt)
    growth = np.array([largest_growth(e, s, [(omega, d, k)], dt, 4 * dt**2 * b / m, debye=(debye,))
                       for e, s, m, b, d, k in rows])
    assert 50 < settled.sum() < 250
    assert np.all(growth[settled] <= 1 + ROOT_TOLERANCE)
    assert np.all(growth[~settled] > 1 + ROOT_TOLERANCE)


def test_a_varying_map_on_two_materials_needs_no_spectrum_per_cell(monkeypatch):
    from rfx.model import pole_stability
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return largest_growth(*args, **kwargs)

    monkeypatch.setattr(pole_stability, "largest_growth", counted)
    shape = (12, 12, 12)
    left = np.indices(shape)[0] < 9
    centres = tuple(np.arange(n) * DX for n in shape)
    k = (2 * np.pi * 10e9)**2 * np.random.default_rng(0).uniform(.2, 1., shape)
    mapped = SampledPoleMap(0., np.full(shape, GAMMA / 2), k, centres, None)
    refuse_unstable_cells(_cells(np.where(left, 1., 3.), np.where(left, 1., 1 / 3)), ([mapped], None),
                          .99 * VAC, 1 / VAC**2, grid_kind="Grid")
    assert len(calls) < 10


@pytest.mark.parametrize("axis", range(3))
def test_prebuilt_wall_storage_does_not_set_pole_stability(axis):
    from rfx.core.yee import init_materials
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    from rfx.grid import Grid
    from rfx.materials.lorentz import init_lorentz
    from rfx.model.pole_stability import judge_prebuilt_poles

    grid = Grid(freq_max=5e9, domain=(.016,) * 3, dx=DX, cpml_layers=0)
    media = init_materials(grid.shape)
    terms = init_lorentz([drude_pole(WP, GAMMA)], media, grid.dt,
                         high_wall=unpadded_high_walls(grid))
    indices = np.indices(grid.shape)[axis]
    for depth in (1, 2):
        mu = np.where(indices >= grid.shape[axis] - depth, 1., 2.)
        if depth == 1:
            judge_prebuilt_poles(grid, terms, mu_r=mu)
        else:
            with pytest.raises(ValueError, match=UNSTABLE):
                judge_prebuilt_poles(grid, terms, mu_r=mu)


@pytest.mark.parametrize("patterns", [False, True])
def test_retry_step_covers_all_failed_hosts(patterns):
    import re

    shape = (9, 9, 9)
    dt = .99 * VAC
    left = np.indices(shape)[0] < 5
    cells = _cells(np.ones(shape), np.ones(shape))
    strengths = np.array([.4, 2.]) / dt**2
    if patterns:
        spec = ([(0., 0., k) for k in strengths], [left, ~left])
    else:
        centres = tuple(np.arange(n) * DX for n in shape)
        spec = ([SampledPoleMap(0., np.zeros(shape), np.where(left, *strengths), centres, None)], None)

    def judge(step):
        refuse_unstable_cells(cells, spec, step, 1 / VAC**2, grid_kind="NonUniformGrid")

    with pytest.raises(ValueError, match=UNSTABLE) as err:
        judge(dt)
    retry = float(re.search(r"pass dt=([^ ;]+)", str(err.value))[1])
    expected = 1 / np.sqrt(1 / VAC**2 + strengths.max() / 4)
    assert retry == pytest.approx(expected, rel=1e-6, abs=0)
    judge(retry)


def test_refusal_of_a_varying_map_searches_the_step_once(monkeypatch):
    """Every cell of this map fails; the stable step is searched for the worst one only."""
    import re
    from rfx.model import pole_stability

    shape, dt = (6, 6, 6), .99 * VAC
    strengths = (1 + np.indices(shape).sum(axis=0) / 20) * 2 / dt**2
    centres = tuple(np.arange(n) * DX for n in shape)
    searched = []
    search = pole_stability.largest_stable_step
    monkeypatch.setattr(pole_stability, "largest_stable_step",
                        lambda *args, **kw: searched.append(args) or search(*args, **kw))
    with pytest.raises(ValueError, match=re.escape(f"kappa={strengths.max():.6g}")):
        refuse_unstable_cells(_cells(np.ones(shape), np.ones(shape)),
                              ([SampledPoleMap(0., np.zeros(shape), strengths, centres, None)], None),
                              dt, 1 / VAC**2, grid_kind="NonUniformGrid")
    assert len(searched) == 1
