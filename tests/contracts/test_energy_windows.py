"""One-pass energy and loss against dense fields and the discrete work identity."""
import warnings
from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation, SnapshotSpec
from rfx.api._ad_carry import scan_carry_invars
from rfx.core.yee import EPS_0, MU_0
from rfx.model.conductors import prepare_solve
from rfx.model.materials import with_components
from tests._loops import outermost_scans
from tests.contracts.run_forward_census import BUILDERS, invoke

FILM = "thin_conductor[0]"
FIELDS = ("ex", "ey", "ez", "hx", "hy", "hz")
N = 18
PROFILE = .001 * np.array([1., 1., 1., 1., 1., .9, 1.1, 1., 1., 1.])


def cavity(path, sigma, slab=False, **options):
    if path == "graded":
        options.setdefault("dx_profile", PROFILE)
    flat = path.startswith("2d")
    sim = Simulation(freq_max=10e9, domain=(.010, .008, .006), dx=.001, boundary="pec",
                     mode=path if flat else "3d", snap="declared", **options)
    film = Box((.005, .002, -.0005 if flat else .001), (.005, .006, .001 if flat else .005))
    sim.add_thin_conductor(film, sigma_bulk=sigma, thickness=35e-6)
    if slab:
        sim.add_material("slab", eps_r=4., mu_r=2.)
        sim.add(Box((.006, .001, -.0005 if flat else .001), (.009, .007, .001 if flat else .005)),
                material="slab")
    return sim.add_source((.004, .004, 0. if flat else .003), "ey" if path == "2d_tez" else "ez",
                          waveform=lambda t: jnp.where(t < 4e-12, 1., 0.), amplitude_kind="field")


def realized(sim):
    root = prepare_solve(sim).realized()
    return root, with_components(root.materials, root.grid, periodic=root.periodic).components


def dense(result, components):
    grid = result.grid
    state = np.stack([result.snapshots[name] for name in FIELDS])
    before, after = state[:, :-1], state[:, 1:]
    stored = np.zeros(N - 1)
    loss = np.zeros((N - 1, 3))
    for a in range(3):
        def volume(electric):
            widths = [grid.cells(b) if (a == b) == electric else grid.duals(b) for b in range(3)]
            return np.einsum("i,j,k->ijk", *widths)

        e = before[a]
        h = before[3 + a]
        eps = np.asarray(components.eps_update[a])
        mu = np.asarray(components.mu_update[a])
        sigma = np.asarray(components.sigma_update[a])
        stored += .5 * (EPS_0 * eps * e**2 * volume(True)
                        + MU_0 * mu * h * after[3 + a] * volume(False)).sum((1, 2, 3))
        loss[:, a] = (sigma * ((e + after[a]) / 2)**2 * volume(True)).sum((1, 2, 3))
    return stored, loss


@pytest.mark.parametrize("path", ["uniform", "graded", "2d_tmz", "2d_tez"])
@pytest.mark.parametrize("sigma", [2.9e3, 8.0e4])
def test_dense_and_work_identity(path, sigma):
    with jax.enable_x64():
        sim = cavity(path, sigma, slab=True, precision="float64")
        rows = [(1, 9, np.linspace(.2, 1., 8)), (6, N, np.linspace(1., .2, N-6))]
        assert sim.add_energy_windows("weighted", rows, loss=(FILM,)) is sim
        sim.add_energy_windows("balance", [(5, 6, None), (16, 17, None), (5, 16, None)], (FILM,))
        sim.add_energy_windows("initial", [(0, 1, None)])
        _, components = realized(sim)
        result = sim.run(n_steps=N, skip_preflight=True, snapshot=SnapshotSpec(interval=1, components=FIELDS))
        stored, loss = dense(result, components)
        assert result.energy_windows["initial"].loss == {}
        np.testing.assert_array_equal(result.energy_windows["initial"].stored, [0.])
        values = result.energy_windows["weighted"]
        assert values.stored.shape == (2,) and values.loss[FILM].shape == (2, 3)
        for i, (start, stop, weights) in enumerate(rows):
            frames = slice(start - 1, stop - 1)
            np.testing.assert_allclose(values.stored[i], weights @ stored[frames], rtol=1e-12, atol=0)
            np.testing.assert_allclose(values.loss[FILM][i], weights @ loss[frames], rtol=1e-12, atol=0)
        balance = result.energy_windows["balance"]
        start_w, stop_w = balance.stored[:2]
        work = result.dt * balance.loss[FILM][2].sum()
        assert start_w > 0 and work > 0
        assert abs(stop_w - start_w + work) <= 1e-10 * start_w


def test_graded_dual_average_reads_update_permittivity():
    with jax.enable_x64():
        sim = Simulation(freq_max=10e9, domain=(.010, .008, .006), dx=.001, boundary="pec",
                         dx_profile=PROFILE, interface_eps="dual_average", precision="float64")
        sim.add_material("lossy", eps_r=4., mu_r=2., sigma=.5)
        sim.add(Box((.005, .001, .001), (.009, .007, .005)), material="lossy")
        sim.add_source((.003, .004, .003), "ez", waveform=lambda t: jnp.where(t < 4e-12, 1., 0.),
                       amplitude_kind="field")
        sim.add_energy_windows("balance", [(5, 6, None), (16, 17, None), (5, 16, None)], ("lossy",))
        balance = sim.run(n_steps=N, skip_preflight=True)
        start_w, stop_w = balance.energy_windows["balance"].stored[:2]
        work = balance.dt * balance.energy_windows["balance"].loss["lossy"][2].sum()
        assert start_w > 0 and work > 0
        assert abs(stop_w - start_w + work) <= 1e-10 * start_w


@pytest.mark.parametrize("path", ["uniform", "graded"])
def test_lumped_port_load_is_not_label_loss(path):
    with jax.enable_x64():
        options = {"dx_profile": PROFILE} if path == "graded" else {}
        sim = Simulation(freq_max=10e9, domain=(.010, .008, .006), dx=.001, boundary="pec",
                         precision="float64", **options)
        sim.add_material("block", sigma=.75)
        sim.add(Box((.002, .002, .001), (.007, .006, .005)), material="block")
        sim.add_port((.004, .004, .003), "ez", impedance=50.)
        sim.add_energy_windows("m", [(1, N, None)], ("block",))
        _, unstamped = realized(sim)
        result = sim.run(n_steps=N, skip_preflight=True, compute_s_params=False,
                         snapshot=SnapshotSpec(interval=1, components=FIELDS))
        _, loss = dense(result, unstamped)
        assert loss[:, 2].sum() > 0
        np.testing.assert_allclose(result.energy_windows["m"].loss["block"][0], loss.sum(0),
                                   rtol=1e-12, atol=0)


@pytest.mark.parametrize("sigma, ports", [
    (1e-7, (("ez", 50.), ("ey", 51.), ("ex", 51.))),
    (1e3, (("ez", 52.),) * 12),
])
def test_colocated_port_loads_keep_the_declared_label(sigma, ports):
    sim = Simulation(freq_max=10e9, domain=(.010, .008, .006), dx=.001, boundary="pec")
    sim.add_material("block", sigma=sigma)
    sim.add(Box((.004, .004, .003), (.005, .005, .004)), material="block")
    for i, (component, impedance) in enumerate(ports):
        sim.add_port((.004, .004, .003), component, impedance=impedance, excite=i == 0)
    sim.add_energy_windows("m", [(0, 3, None)], ("block",))
    loss = np.asarray(sim.run(n_steps=3, skip_preflight=True, compute_s_params=False)
                      .energy_windows["m"].loss["block"])
    assert np.all(loss >= 0) and loss.sum() > 0


def test_zero_weight_keeps_its_derivative():
    def solve(weights):
        sim = cavity("uniform", 2.9e3, precision="float64")
        sim.add_energy_windows("weighted", [(5, 7, weights)])
        sim.add_energy_windows("single", [(5, 6, None)])
        result = sim.forward(n_steps=N, skip_preflight=True).energy_windows
        return result["weighted"].stored[0], result["single"].stored[0]

    with jax.enable_x64():
        gradient, single = jax.grad(solve, has_aux=True)(jnp.array([0., 1.]))
        assert single > 0
        np.testing.assert_allclose(gradient[0], single, rtol=1e-12, atol=0)


def test_s_parameter_drive_scans_leave_the_observer_on_the_main_record():
    sim = Simulation(freq_max=10e9, domain=(.010, .008, .006), dx=.001, boundary="pec")
    sim.add_port((.004, .004, .003), "ez", impedance=50.)
    sim.add_energy_windows("late", [(12, N, None)])
    result = sim.run(n_steps=N, compute_s_params=True, s_param_n_steps=10, skip_preflight=True)
    assert result.s_params is not None and result.energy_windows["late"].stored[0] > 0


def test_graded_waveguide_s_matrix_leaves_the_declaration():
    """A drive run that observed the window would refuse it: it stops after the run's 4 steps."""
    from tests.unit.sparams.test_waveguide_solver_precision import _guide

    def solve(sim):
        return sim.compute_waveguide_s_matrix(n_steps=4, normalize=True, skip_preflight=True).s_params

    plain = solve(_guide(nonuniform=True))
    sim = _guide(nonuniform=True).add_energy_windows("past_the_record", [(0, 8, None)])
    windows = sim._energy_windows
    declared = list(windows)
    s_params = solve(sim)
    assert s_params.shape == (2, 2, 2)
    np.testing.assert_array_equal(s_params, plain)
    assert sim._energy_windows is windows and windows == declared


def test_msl_s_matrix_leaves_the_declaration():
    """A drive run that observed the window would refuse it: it stops after the drives' record."""
    from tests.contracts.path_equivalence.test_msl_constant_profile import FREQS, STEPS, _line

    def solve(sim):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(sim.compute_msl_s_matrix(freqs=FREQS, n_steps=STEPS).S)

    plain = solve(_line("uniform", False))
    sim = _line("uniform", False).add_energy_windows("past_the_record", [(0, 2 * STEPS, None)])
    windows = sim._energy_windows
    declared = list(windows)
    np.testing.assert_array_equal(solve(sim), plain)
    assert sim._energy_windows is windows and windows == declared


def test_vmap_sweep_fallback_leaves_the_declaration():
    """The graded sweep runs every value through run(), which would refuse a window past the record."""
    from rfx.vmap_sweep import vmap_material_sweep

    def sweep(sim):
        sim.add_probe((.007, .004, .003), "ez")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return vmap_material_sweep(sim, "slab.eps_r", [3., 4.], n_steps=N).time_series

    plain = sweep(cavity("graded", 2.9e3, slab=True))
    sim = cavity("graded", 2.9e3, slab=True).add_energy_windows("past_the_record", [(0, 2 * N, None)])
    windows = sim._energy_windows
    declared = list(windows)
    np.testing.assert_array_equal(sweep(sim), plain)
    assert sim._energy_windows is windows and windows == declared


@pytest.mark.parametrize("path", ["uniform", "graded"])
def test_run_forward_energy_windows(path):
    def entry(which):
        sim = BUILDERS["O-energy"](path)
        return invoke(sim, which, path, N).energy_windows["periods"]

    run, forward = entry("run"), entry("forward")
    assert np.all(run.stored > 0) and np.any(run.loss["box"] > 0)
    for a, b in zip(jax.tree.leaves(run), jax.tree.leaves(forward), strict=True):
        assert isinstance(b, jax.Array)
        np.testing.assert_array_equal(a, b)


def test_traced_graded_profile():
    @jax.jit
    def solve(widths):
        sim = cavity("graded", 2.9e3, dx_profile=widths, nominal_profiles={"x": PROFILE},
                     dt=1.5e-12, dt_min_cell=.00085)
        sim.add_energy_windows("m", [(1, N, None)], (FILM,))
        return sim.forward(n_steps=N, skip_preflight=True).energy_windows

    acc = solve(jnp.array(PROFILE))["m"]
    assert acc.stored[0] > 0 and acc.loss[FILM][0, 2] > 0


def scan_shapes(sim):
    def solve():
        r = sim.forward(n_steps=N, skip_preflight=True, checkpoint=False)
        return r.time_series, r.energy_windows

    program = jax.make_jaxpr(solve)().jaxpr
    scan, = [eq for eq in outermost_scans(program) if eq.params["length"] == N]
    count = len(scan_carry_invars(scan))
    carry = Counter(v.aval.shape for v in scan.outvars[:count])
    lowered = jax.jit(solve).lower().compiler_ir(dialect="stablehlo")
    loops = []

    def collect(block):
        for op in block.operations:
            if op.operation.name == "stablehlo.while":
                loops.append(Counter(tuple(v.type.shape) for v in op.results))
            for region in op.regions:
                for child in region.blocks:
                    collect(child)

    collect(lowered.body)
    return carry, max(loops, key=lambda loop: sum(loop.values()))


@pytest.mark.parametrize("wide", [True, False])
def test_lowered_carry(wide):
    with jax.enable_x64(wide):
        sim = cavity("uniform", 2.9e3)
        sim.add_probe((.006, .004, .003), "ez")
        sim.add_material("block", sigma=.5)
        sim.add(Box((.002, .002, .002), (.005, .006, .004)), material="block")
        base, plain = scan_shapes(sim)
        sim.add_energy_windows("m", [(0, 1, None), (1, 5, None), (3, N, None)], (FILM, "block"))
        carry, lowered = scan_shapes(sim)
        assert carry == base + Counter({(5, 7): 1 if wide else 2})
        extra = lowered - plain
        assert extra[(5, 7)] == (1 if wide else 2)
        assert all(np.prod(shape) < np.prod(sim._build_grid().shape) for shape in extra)

def test_source_on_film_and_traced_weights():
    @jax.jit
    def weighted(weights):
        sim = Simulation(freq_max=10e9, domain=(.010, .008, .006), dx=.001, boundary="pec", snap="declared")
        sim.add_thin_conductor(Box((.005, .002, .001), (.005, .006, .005)), sigma_bulk=2.9e3)
        sim.add_source((.005, .004, .003), "ez", waveform=lambda t: jnp.ones_like(t), amplitude_kind="field")
        sim.add_energy_windows("pulse", [(0, 1, weights)], (FILM,))
        return sim.forward(n_steps=3, skip_preflight=True).energy_windows["pulse"]

    acc = weighted(jnp.array([2.]))
    power = 2. * (2.9e3 * 35e-6 / .001) * .5**2 * .001**3
    np.testing.assert_allclose(acc.loss[FILM], [[0., 0., power]], rtol=1.e-6)
