"""Flux through a plane beside a pinned plate, differentiated in the stretch of the mesh."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import GaussianPulse, Simulation
from rfx._traced_refusal import TracedStructureRefusal
from rfx.core.jax_utils import is_tracer
from rfx.probes.probes import flux_spectrum
from tests.unit.autodiff.test_ntff_traced_far_field import DX, FREQS, scene


def _build(delta, case, regional):
    sim = scene(delta, case)
    window = dict(size=(16*DX, 16*DX), center=(14*DX, 14*DX)) if regional else {}
    for axis, at in (("x", 26*DX), ("y", 22*DX)):
        sim.add_flux_monitor(axis=axis, coordinate=at, freqs=FREQS, name=axis, **window)
    return sim


def _flux(delta, case, regional, steps=1200):
    out = _build(delta, case, regional).forward(n_steps=steps, skip_preflight=True)
    return jnp.stack([flux_spectrum(out.flux_monitors[axis]) for axis in "xy"])


@pytest.fixture
def x64():
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)


@pytest.mark.parametrize("regional", [False, True])
@pytest.mark.parametrize("case", ["a", "c"])
def test_the_traced_derivative_meets_the_difference(case, regional, x64):
    """The x plane lies past the cells that move, and the y plane crosses them.

    Both steps of the difference are formed on concrete meshes. They agree with each other
    to 1e-3 of the largest derivative, so the difference is good enough to judge by 1e-2."""
    value, slope = jax.jvp(lambda d: _flux(d, case, regional), (0.,), (1.,))
    concrete = np.asarray(_flux(0., case, regional))
    coarse, fine = ((np.asarray(_flux(h*DX, case, regional)) - np.asarray(_flux(-h*DX, case, regional)))/(2*h*DX)
                    for h in (.02, .01))
    peak = abs(fine).max(axis=1, keepdims=True)
    print("\ncase", case, "region" if regional else "plane")
    print("traced over flux, per DX", (np.asarray(slope)*DX/concrete).tolist())
    print("difference over flux, per DX", (fine*DX/concrete).tolist())
    print("traced against difference", (abs(np.asarray(slope)-fine)/peak).tolist())
    assert np.all(abs(coarse-fine) <= 1e-3*peak)
    assert np.all(abs(np.asarray(slope)-fine) <= 1e-2*peak)
    np.testing.assert_allclose(np.asarray(value), concrete, rtol=1e-5)


CELL = 1e-3
BAND = np.array([6e9, 8e9, 11e9])


def _open_flux(stretch, axis, moves, window):
    """Power through the plane y = 11 mm of an open box with a dipole; ``moves`` says how far each cell of ``axis`` grows."""
    count = dict(x=20, y=16)[axis]
    nominal, shape = np.full(count, CELL), np.zeros(count)
    for cell, share in moves.items():
        shape[cell] = share
    widths = nominal + shape*stretch
    sim = Simulation(freq_max=15e9, domain=(.02, .016, .016), dx=CELL, boundary="cpml", cpml_layers=6, dt=6e-13,
                     dt_min_cell=.4*CELL, precision="float64" if jax.config.jax_enable_x64 else "float32",
                     **{f"d{axis}_profile": widths},
                     nominal_profiles={axis: nominal} if is_tracer(widths) else None)
    sim.add_source((.005, .008, .008), "ez", waveform=GaussianPulse(f0=8e9, bandwidth=.8), amplitude_kind="current")
    sim.add_flux_monitor(axis="y", coordinate=.011, freqs=BAND, name="p", **window)
    return flux_spectrum(sim.forward(n_steps=400, skip_preflight=True, checkpoint=False).flux_monitors["p"])


REGION = dict(size=(.005, .006), center=(.0115, .008))
ALONG = {7: 1., 15: -.5, 16: -.5}


@pytest.mark.parametrize("window", [REGION, dict(size=(.010, .006))], ids=["centre", "default-centre"])
def test_a_region_edge_on_another_node_stops_the_run(window):
    """A region that keeps its nodes reads what a concrete run reads; past half a cell it would read other cells."""
    def flux(stretch):
        return _open_flux(stretch, "x", ALONG, window)
    kept = jax.jvp(flux, (.2*CELL,), (1.,))[0]
    np.testing.assert_allclose(np.asarray(kept), np.asarray(flux(.2*CELL)), rtol=1e-3)
    for call in (lambda: jax.jvp(flux, (.8*CELL,), (1.,)), lambda: jax.jit(flux)(.8*CELL)):
        with pytest.raises(Exception, match="edge of its region") as caught:
            jax.block_until_ready(call())
        assert isinstance(caught.value, TracedStructureRefusal) or "TracedStructureRefusal" in str(caught.value)
    jax.block_until_ready(jax.jvp(lambda d: _open_flux(d, "x", ALONG, {}), (.8*CELL,), (1.,)))


def test_cells_next_to_the_plane_change_its_weights(x64):
    """The plane lies between a cell that grows and one that shrinks, so its area stays and its normal weights move."""
    def flux(stretch):
        return _open_flux(stretch, "y", {10: 1., 11: -1.}, {})
    slope = np.asarray(jax.jvp(flux, (0.,), (1.,))[1])
    coarse, fine = ((np.asarray(flux(h*CELL)) - np.asarray(flux(-h*CELL)))/(2*h*CELL) for h in (.02, .01))
    print("\nweights", (slope*CELL).tolist(), (fine*CELL).tolist())
    assert np.all(abs(coarse-fine) <= 1e-3*abs(fine).max())
    assert np.all(abs(slope-fine) <= 1e-2*abs(fine).max())
