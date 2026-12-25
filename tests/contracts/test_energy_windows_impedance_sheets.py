"""Stored energy and loss of surface_impedance_f0 sheets against dense fields and the work identity."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation, SnapshotSpec
from rfx.core.yee import EPS_0, MU_0
from tests.contracts.test_energy_windows import FIELDS, FILM, N, PROFILE, realized

F0 = 5e9
SIGMAS = [5.8e7, .08]
SECOND = "thin_conductor[1]"
BALANCE = [(5, 6, None), (16, 17, None), (5, 16, None)]


def cavity(path, *sigmas, precision="float64", y=(.002, .006)):
    """A sheet at x = 5 mm, on the face of a lossy slab, in a closed box."""
    flat = path.startswith("2d")
    options = {"dx_profile": PROFILE} if path == "graded" else {}
    sim = Simulation(freq_max=10e9, domain=(.010, .008, .006), dx=.001, boundary="pec",
                     mode=path if flat else "3d", precision=precision, snap="declared", **options)
    z = (-.0005, .001) if flat else (.001, .005)
    sim.add_material("slab", eps_r=4., mu_r=2., sigma=.3)
    sim.add(Box((.005, .001, z[0]), (.009, .007, z[1])), material="slab")
    for sigma in sigmas:
        sim.add_thin_conductor(Box((.005, y[0], z[0]), (.005, y[1], z[1])), sigma_bulk=sigma,
                               surface_impedance_f0=F0)
    return sim.add_source((.004, .004, 0. if flat else .003), "ey" if path == "2d_tez" else "ez",
                          waveform=lambda t: jnp.where(t < 4e-12, 1., 0.), amplitude_kind="field")


def solve(sim, labels, entry="run", **options):
    sim.add_energy_windows("balance", BALANCE, labels)
    return getattr(sim, entry)(n_steps=N, skip_preflight=True, **options)


def assert_balance(result, labels):
    window = result.energy_windows["balance"]
    start, stop = window.stored[:2]
    work = sum(result.dt * window.loss[label][2].sum() for label in labels)
    assert start > 0 and all(window.loss[label][2].sum() > 0 for label in labels)
    assert abs(stop - start + work) <= 1e-10 * start


@pytest.mark.parametrize("path", ["uniform", "graded", "2d_tmz", "2d_tez"])
@pytest.mark.parametrize("sigma", SIGMAS)
def test_change_of_energy_is_the_loss(path, sigma):
    with jax.enable_x64():
        labels = (FILM, "slab")
        assert_balance(solve(cavity(path, sigma), labels), labels)


@pytest.mark.parametrize("path", ["uniform", "graded"])
@pytest.mark.parametrize("sigma", SIGMAS)
def test_sums_over_the_drawn_sheet(path, sigma):
    """The off-node y faces add .25 and .35 mm to the Ez rim widths, leaving Ey unchanged."""
    with jax.enable_x64():
        sim = cavity(path, sigma, y=(.00175, .00635))
        _, components = realized(sim)
        result = solve(sim, (FILM, "slab"), snapshot=SnapshotSpec(interval=1, components=FIELDS))
        grid, dt = result.grid, float(result.dt)
        conductance = np.sqrt(sigma / (np.pi * F0 * MU_0))
        eps = [np.array(e) for e in components.eps_update]
        bulk = [np.array(s) for s in components.sigma_update]
        sheet = [np.zeros(grid.shape) for _ in range(3)]
        rim = {1: (range(2, 6), range(1, 6), lambda j, k: .5 if k in (1, 5) else 1.),
               2: (range(2, 7), range(1, 5), lambda j, k: {2: .75, 6: .85}.get(j, 1.))}
        for a, (rows, columns, weight) in rim.items():
            for j in rows:
                for k in columns:
                    inside = k < 5
                    sheet[a][5, j, k] = conductance / grid.duals(0)[5] * weight(j, k)
                    bulk[a][5, j, k] = .3 if inside else 0.
                    total = sheet[a][5, j, k] + bulk[a][5, j, k]
                    x = total * dt / 2
                    eps[a][5, j, k] = x / np.tanh(x / (EPS_0 * (4. if inside else 1.))) / EPS_0
        state = np.stack([result.snapshots[name] for name in FIELDS])
        before, after = state[:, 4:-1], state[:, 5:]
        stored, loss = np.zeros(len(before[0])), {FILM: np.zeros(3), "slab": np.zeros(3)}
        for a in range(3):
            electric, magnetic = (np.einsum("i,j,k->ijk", *(grid.cells(b) if (a == b) == own else grid.duals(b)
                                                              for b in range(3))) for own in (True, False))
            stored += .5 * (EPS_0 * eps[a] * before[a]**2 * electric
                            + MU_0 * np.asarray(components.mu_update[a]) * before[3+a] * after[3+a]
                            * magnetic).sum((1, 2, 3))
            power = ((before[a] + after[a]) / 2)**2 * electric
            loss[FILM][a] = (sheet[a] * power)[:11].sum()
            loss["slab"][a] = (bulk[a] * power)[:11].sum()
        window = result.energy_windows["balance"]
        np.testing.assert_allclose(window.stored, [stored[0], stored[11], stored[:11].sum()], rtol=1e-10)
        for label in loss:
            np.testing.assert_allclose(window.loss[label][2], loss[label], rtol=1e-10, atol=0)


@pytest.mark.parametrize("path", ["uniform", "graded"])
def test_two_sheets_in_one_place_share_the_loss(path):
    with jax.enable_x64():
        labels = (FILM, SECOND, "slab")
        result = solve(cavity(path, .08, .32), labels)
        assert_balance(result, labels)
        loss = result.energy_windows["balance"].loss
        np.testing.assert_allclose(loss[SECOND], 2 * loss[FILM], rtol=1e-12)


def test_rim_inside_another_sheet_preserves_each_loss_label():
    """The inner strip contributes only its own width even on the outer strip's full rows."""
    with jax.enable_x64():
        sim = cavity("uniform", .32)
        sim.add_thin_conductor(Box((.005, .00275, .001), (.005, .005, .005)),
                               sigma_bulk=.08, surface_impedance_f0=F0)
        labels = (FILM, SECOND, "slab")
        result = solve(sim, labels, snapshot=SnapshotSpec(interval=1, components=("ez",)))
        assert_balance(result, labels)
        ez = np.asarray(result.snapshots["ez"])[:, 5, 2:7, 1:5]
        power = (((ez[4:15] + ez[5:16]) / 2) ** 2).sum(axis=(0, 2))
        for label, sigma, widths_mm in ((FILM, .32, [.5, 1., 1., 1., .5]),
                                         (SECOND, .08, [0., .75, 1., .5, 0.])):
            conductance = np.sqrt(sigma / (np.pi * F0 * MU_0))
            expected = conductance * .001**2 * np.dot(widths_mm, power)
            actual = result.energy_windows["balance"].loss[label][2, 2]
            assert expected > 0
            np.testing.assert_allclose(actual, expected, rtol=1e-10)


@pytest.mark.parametrize("path", ["uniform", "graded"])
def test_run_and_forward_agree(path):
    run, forward = (solve(cavity(path, 5.8e7, precision="float32"), (FILM,), entry).energy_windows["balance"]
                    for entry in ("run", "forward"))
    assert np.all(run.stored > 0) and np.any(run.loss[FILM] > 0)
    for a, b in zip(jax.tree.leaves(run), jax.tree.leaves(forward), strict=True):
        np.testing.assert_array_equal(a, b)
