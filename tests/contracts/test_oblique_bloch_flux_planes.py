"""Physical plane samples for the fixed-k_t Bloch source on one uniform mesh."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.errors import RfxUnsupported
from rfx.measurement.accumulators import flux_samples, plane_carry, plane_metadata, planes
from rfx.measurement.oblique import ObliquePhase
from rfx.probes.probes import flux_spectrum, init_dft_plane_probe
from scripts.validation.oblique_slab_airy import (
    ANGLE, BANDWIDTH, DOMAIN, F0, FREQS, FRONT, powers, scene, steps,
)
from tests._multi_device_scene import host_devices

DX = 1e-3
BINS = FREQS[::11]


def _scene(slab=False):
    sim = scene(DX, slab, BINS)
    sim.add_dft_plane_probe(axis="x", coordinate=FRONT, component="ez", freqs=BINS, name="E")
    sim.add_probe((FRONT, .002, 0.), "ez")
    sim.add_probe((FRONT - DX, .002, 0.), "hy")
    sim.add_probe((FRONT, .002, 0.), "hy")
    return sim


@pytest.fixture(scope="module")
def empty():
    return _scene().run(n_steps=steps(DX))


def test_empty_cell_conserves_power(empty):
    front, back = (np.asarray(flux_spectrum(empty.flux_monitors[name]))
                   for name in ("front", "back"))
    assert np.all(front > 0) and np.all(back > 0)
    np.testing.assert_allclose(10 * np.log10(back / front), 0., atol=.01, rtol=0.)


def test_reflection_from_ez_and_flux(empty):
    """At 14 GHz, kx dx <= 0.30 rad in air. Averaging adjacent Hy samples
    scales power by cos(kx dx/2), hence |R| by sqrt(cos(kx dx/2)). The
    single-wave amplitude loss is below 0.006. Allow that absolute error
    even at a null, although the common factor cancels for pure plane waves.
    """
    slab = _scene(True).run(n_steps=steps(DX))
    reflected, _, _ = powers(empty, slab)
    incident = np.asarray(empty.dft_planes["E"].accumulator)
    scattered = np.asarray(slab.dft_planes["E"].accumulator) - incident
    field_ratio = np.linalg.norm(scattered, axis=(1, 2)) / np.linalg.norm(incident, axis=(1, 2))
    assert np.all(reflected >= 0)
    np.testing.assert_allclose(field_ratio, np.sqrt(reflected), atol=.006, rtol=0.)


def test_forward_and_run_read_the_physical_point(empty):
    """Check both physical leapfrog clocks at nonzero y against real point records."""
    out = _scene().forward(n_steps=steps(DX))
    traces = np.asarray(empty.time_series)
    assert np.isrealobj(traces)

    def spectrum(values, offset):
        time = (offset + np.arange(len(values))) * empty.grid.dt
        return empty.grid.dt * (np.exp(-2j * np.pi * BINS.astype(float)[:, None] * time) @ values)

    ez = spectrum(traces[:, 0], 1.)
    hy = spectrum(traces[:, 1:].mean(axis=1), .5)
    assert np.max(abs(ez)) > 0 and np.max(abs(hy)) > 0
    j = empty.grid.index_of("y", .002)
    for result in (empty, out):
        front = result.flux_monitors["front"]
        for actual, ref in ((result.dft_planes["E"].accumulator, ez), (front.e2_dft, ez),
                            (front.h1_dft, hy)):
            np.testing.assert_allclose(np.asarray(actual)[:, j, 0], ref,
                                       atol=1e-4 * np.max(abs(ref)), rtol=0.)
    for actual, ref in zip(out.flux_monitors["back"][:4], empty.flux_monitors["back"][:4]):
        np.testing.assert_allclose(actual, ref, atol=1e-4 * np.max(abs(np.asarray(ref))), rtol=0.)


@pytest.mark.parametrize("transverse", [1, 2])
def test_periodic_image_and_transverse_normal(transverse):
    """Three cells at pi/2 per cell give phases +1, -j, -1, +j, +1."""
    shape = (2, 3, 3)
    field = jnp.full(shape, 1 + 2j, dtype=jnp.complex64)
    state = SimpleNamespace(ez=field, hy=field.at[0].multiply(3))
    phase = ObliquePhase(np.pi / (2 * DX), transverse, DX)
    region = (2, 5, 0, 1) if transverse == 1 else (0, 1, 2, 5)
    ez, hy = flux_samples(state, 0, 1, ("ez", "hy"), (region, region), phase=phase)
    probes = [init_dft_plane_probe(transverse, 1, "ez", np.array([F0]), shape)]
    _, (normal,) = planes(state, plane_carry(probes), plane_metadata(probes, phase=phase), 1e-12, 0)
    for actual, expected in ((ez, [-1., -2., 1.]), (hy, [-2., -4., 2.]), (normal, 2.)):
        peak = np.float32(np.max(np.abs(expected)))
        np.testing.assert_allclose(np.ravel(actual), expected, atol=9 * np.spacing(peak), rtol=0.)


@pytest.mark.parametrize("transverse", [1, 2])
@pytest.mark.parametrize("index", [0, 2])
def test_flux_plane_normal_to_the_bloch_axis_averages_physical_h(transverse, index):
    """The H half-cell below the plane lies one cell back along the Bloch axis.
    Each H sample takes the phase of its own unwrapped index, -1 across the seam,
    before the two are averaged; E takes the phase of the plane's index."""
    rng = np.random.default_rng(4131)
    shape = (3, 4, 4)
    envelope = (rng.normal(size=(2, *shape)) + 1j * rng.normal(size=(2, *shape))).astype(np.complex64)
    names = ("ez", "hx") if transverse == 1 else ("ey", "hx")
    state = SimpleNamespace(**{name: jnp.asarray(field) for name, field in zip(names, envelope)})
    k_t = .3 / DX
    e, h = flux_samples(state, transverse, index, names, (None, None), normal_periodic=True,
                        phase=ObliquePhase(k_t, transverse, DX))

    def physical(field, j):
        return np.real(np.take(field.astype(np.complex128), j % shape[transverse], axis=transverse)
                       * np.exp(-1j * k_t * j * DX))

    for actual, expected in ((e, physical(envelope[0], index)),
                             (h, .5 * (physical(envelope[1], index - 1) + physical(envelope[1], index)))):
        peak = np.float32(np.max(np.abs(expected)))
        np.testing.assert_allclose(actual, expected, atol=9 * np.spacing(peak), rtol=0.)


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_the_upper_periodic_face_is_one_period_on(entry):
    """A plane and a probe on the upper face of one period, or less than half a cell below it, read the inner
    plane of a model with two periods. The lower face read there differs by the phase across the period."""
    period, dx, freqs = 6e-3, 1e-3, np.array([9e9, F0])

    def record(periods, coordinates):
        sim = Simulation(freq_max=14e9, domain=(40e-3, periods * period, 3e-3), dx=dx, cpml_layers=10,
                         boundary=dict(x="cpml", y="periodic", z="periodic"))
        sim.add_material("post", eps_r=4.0)
        for n in range(periods):
            sim.add(Box((18e-3, n * period + 1e-3, 0.), (22e-3, n * period + 4e-3, 3e-3)), material="post")
        sim.add_tfsf_source(f0=F0, bandwidth=BANDWIDTH, polarization="ez", angle_deg=ANGLE)
        for n, y in enumerate(coordinates):
            sim.add_dft_plane_probe(axis="y", coordinate=y, component="ez", freqs=freqs, name=f"p{n}")
            sim.add_flux_monitor(axis="y", coordinate=y, freqs=freqs, name=f"f{n}")
            sim.add_probe((28e-3, y, 1e-3), "ez")
        out = getattr(sim, entry)(n_steps=900, skip_preflight=True)
        planes_ = [np.asarray(out.dft_planes[f"p{n}"].accumulator) for n in range(len(coordinates))]
        fluxes = [[np.asarray(field) for field in out.flux_monitors[f"f{n}"][:4]] for n in range(len(coordinates))]
        return planes_, np.asarray(out.time_series), fluxes

    (lower, upper, near), probes, fluxes = record(1, (0., period, period - .3 * dx))
    (start, inner), inner_probes, inner_fluxes = record(2, (0., period))
    for flux in fluxes[1:]:
        for field, reference in zip(flux, inner_fluxes[1]):
            np.testing.assert_allclose(field, reference, atol=1e-4 * np.abs(reference).max() + 1e-30, rtol=0.)
    peak = np.abs(inner).max()
    np.testing.assert_allclose(lower, start, atol=1e-4 * peak, rtol=0.)
    for plane in (upper, near):
        np.testing.assert_allclose(plane, inner, atol=1e-4 * peak, rtol=0.)
    for column in (1, 2):
        np.testing.assert_allclose(probes[:, column], inner_probes[:, 1], atol=1e-4 * np.abs(inner_probes).max(), rtol=0.)
    assert np.abs(lower - inner).max() > .3 * peak


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_ntff_still_refused(entry):
    sim = _scene()
    sim.add_ntff_box((.010, .001, .001), (.060, .003, .003), freqs=BINS)
    with pytest.raises(NotImplementedError, match=r"Unsupported: NTFF box\."):
        getattr(sim, entry)(n_steps=2, skip_preflight=True)


def test_adjoint_refuses_source():
    with pytest.raises(RfxUnsupported, match="gradient='adjoint' does not support TFSF sources"):
        _scene().forward(n_steps=2, gradient="adjoint")


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("graded,distributed,error,reason", [
    (True, False, ValueError, "TFSF oblique incidence"),
    (False, True, NotImplementedError, "TFSF 2-D Bloch line"),
    (True, True, NotImplementedError, "TFSF.*graded multi-device"),
])
def test_unsupported_lanes_refuse_source(entry, graded, distributed, error, reason):
    mesh = dict(dz_profile=np.array([.001, .0009, .0011, .001])) if graded else {}
    sim = Simulation(freq_max=14e9, domain=DOMAIN, dx=DX, boundary="cpml", **mesh)
    sim.add_tfsf_source(f0=F0, bandwidth=BANDWIDTH, polarization="ez", angle_deg=ANGLE)
    sim.add_flux_monitor(axis="x", coordinate=FRONT, freqs=BINS)
    sim.add_dft_plane_probe(axis="x", coordinate=FRONT, freqs=BINS)
    options = {}
    if distributed:
        options["devices"] = host_devices(2)
        if entry == "forward":
            options["distributed"] = True
    with pytest.raises(error, match=reason):
        getattr(sim, entry)(n_steps=2, skip_preflight=True, **options)


def test_physical_records_obey_faraday_along_the_bloch_axis():
    """In air, Yee steps Hx by -dt/mu0 times the Ez difference along y. The
    physical records obey that real update only if the reconstruction's phase
    has the stepping's sign; the opposite sign misses by about 2 k_t dy of Ez."""
    from rfx.core.yee import MU_0

    sim = scene(DX, False, BINS)
    grid = sim._build_grid()
    x = (DOMAIN[0] - 10e-3) / 2
    ys = [grid.node_of("y", j) for j in (1, 2)]
    for y in ys:
        sim.add_probe((x, y, 0.), "ez")
    sim.add_probe((x, ys[0], 0.), "hx")
    records = np.asarray(sim.run(n_steps=steps(DX), skip_preflight=True).time_series, float)
    ez1, ez2, hx = records.T
    step = hx[1:] - hx[:-1]
    curl = -grid.dt / (MU_0 * DX) * (ez2[:-1] - ez1[:-1])
    assert np.max(np.abs(step)) > 0
    np.testing.assert_allclose(step, curl, atol=1e-4 * np.max(np.abs(step)), rtol=0.)
