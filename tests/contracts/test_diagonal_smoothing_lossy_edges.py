"""subpixel_smoothing=True gives a cut edge the complex permittivity of its layers at half of freq_max."""

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, Simulation
from rfx.stepping import prepared, uniform_loop
from tests._lossy_edge_scenes import (
    MESHES, OPTIONS, PROFILE, SIDE, crossed, edges, host_edges, layer, rod, scene, slab,
)


@pytest.fixture
def operands(monkeypatch):
    """Observe the realized components that the entries send to the stepper."""
    records = []
    advance = prepared.advance

    def read(product, *args, **kwargs):
        records.append(product.materials.components)
        return advance(product, *args, **kwargs)

    monkeypatch.setattr(prepared, "advance", read)
    return records


def edge_values(components):
    return np.asarray(components.tensor.eps), np.asarray(components.sigma_update)


def flat_face(graded, depth, inside, upper):
    """Closed form at a face normal to z: ((eps, sigma), k) of the cut Ez edge and of the cut Ex, Ey plane.

    The dual cell of a node reaches half a cell down and half a cell up, so it is not centred on a graded mesh.
    """
    outside = upper or (1., 0.)
    cells = PROFILE if graded else np.full(8, 0.001)
    nodes = np.concatenate([[0.], np.cumsum(cells)])
    k = int(np.searchsorted(nodes, depth)) - 1
    fill = (depth - nodes[k]) / cells[k]
    plane = k + int(fill > 0.5)
    share = (cells[plane - 1] / 2 + depth - nodes[plane]) / ((cells[plane - 1] + cells[plane]) / 2)
    along = tuple(share * a + (1 - share) * b for a, b in zip(inside, outside))
    return (crossed((fill, *inside), (1 - fill, *outside)), k), (along, plane)


@MESHES
@pytest.mark.parametrize("depth", [0.00325, 0.00375])
@pytest.mark.parametrize("sigma", [0.0025, 0.25, 7.])
@pytest.mark.parametrize("upper", [None, (2., 1.)], ids=["vacuum", "lossy"])
def test_flat_face(graded, depth, sigma, upper):
    """Loss tangents 0.002 to 6.3 at 5 GHz: layers in series across the face, their mean along it."""
    bodies = slab(depth, upper, inside=(4., sigma))
    (across, k), (along, plane) = flat_face(graded, depth, (4., sigma), upper)
    inner = (slice(1, 7), slice(1, 7))
    for (eps, loss), rel in ((host_edges(graded, bodies), 1e-9),
                             (map(np.asarray, edges(scene(graded, *bodies))), 1e-3)):
        for values, normal, tangential, below, above in zip(
                (eps, loss), across, along, (4., sigma), upper or (1., 0.), strict=True):
            np.testing.assert_allclose(values[2][(*inner, k)], normal, rtol=rel, atol=0)
            np.testing.assert_allclose(values[:2][(slice(None), *inner, plane)], tangential, rtol=rel, atol=0)
            for component, cut in ((0, plane), (1, plane), (2, k)):
                np.testing.assert_allclose(values[component][(*inner, slice(1, cut))], below, rtol=3e-7, atol=0)
                np.testing.assert_allclose(values[component][(*inner, slice(cut + 1, 7))], above, rtol=3e-7, atol=0)


@MESHES
def test_edges_along_a_rod_mix_both_media_by_one_fill(graded):
    host = Box((0., 0., 0.), (SIDE,) * 3)
    eps, sigma = host_edges(graded, [(host, 2., 0.05), rod()])
    fill = (eps[2] - 2.) / (4. - 2.)
    inner = (slice(1, 7),) * 3
    assert np.count_nonzero((fill[inner] > 0.01) & (fill[inner] < 0.99)) > 20
    np.testing.assert_allclose(sigma[2][inner], (fill * 0.25 + (1 - fill) * 0.05)[inner], rtol=1e-9, atol=0)


@MESHES
def test_a_vanishing_loss_keeps_the_lossless_permittivity(graded):
    bodies = [*slab(0.00375, (2., 1e-5), inside=(4., 3e-5)), rod(2e-5, 3.)]
    grid = scene(graded, *bodies)._build_realized_grid()
    eps, _ = edges(scene(graded, *bodies), grid)
    lossless, none = edges(scene(graded, *((s, e, 0.) for s, e, _ in bodies)), grid)
    assert none is None
    for a, b in zip(eps, lossless, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


@MESHES
@pytest.mark.parametrize("bodies", [slab(0.00375), [rod()], slab(0.00375, (2., 0.125))],
                         ids=["slab", "rod", "two-lossy"])
def test_run_and_forward_step_one_model(graded, bodies, operands):
    run = scene(graded, *bodies).run(n_steps=60, **OPTIONS)
    forward = scene(graded, *bodies).forward(n_steps=60, **OPTIONS)
    built = edges(scene(graded, *bodies))
    for a, b, c in zip(edge_values(operands[0]), edge_values(operands[1]), built, strict=True):
        assert a.tobytes() == b.tobytes() == np.asarray(c).tobytes()
    assert np.max(np.abs(run.time_series)) > 0
    np.testing.assert_array_equal(run.time_series, forward.time_series)


@MESHES
def test_slabs_of_the_host_build_change_nothing(graded, monkeypatch):
    from rfx.geometry import _smoothing_slabs as slabs

    bodies = [rod(), (layer(0.0055, SIDE), 2., 0.125)]
    whole = host_edges(graded, bodies)
    monkeypatch.setattr(slabs, "slab_width", lambda shape: 3)
    for a, b in zip(host_edges(graded, bodies), whole, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=0)


@MESHES
def test_a_split_body_and_a_moved_seam_change_nothing(graded):
    def seam(z):
        parts = [(0., z), (z, 0.00575)] if z else [(0., 0.00575)]
        return host_edges(graded, [(layer(a, b), 4., 0.25) for a, b in parts])

    whole, *others = (seam(z) for z in (None, 0.0033, 0.0041))
    for other in others:
        for a, b in zip(other, whole, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=0)


def test_a_body_across_the_period_keeps_its_face():
    """The cut edges of the periodic seam plane equal those of the planes beside it."""
    from rfx.boundaries.spec import Boundary, BoundarySpec

    wall = Boundary(lo="pec", hi="pec")
    sim = Simulation(freq_max=10e9, domain=(SIDE, 0.004, SIDE), dx=0.001,
                     boundary=BoundarySpec(x=wall, y="periodic", z=wall))
    sim.add_material("slab", eps_r=4., sigma=0.25)
    sim.add(Box((0., 0., 0.), (SIDE, 0.004, 0.00375)), material="slab")
    eps, sigma = edges(sim)
    expected = crossed((0.75, 4., 0.25), (0.25, 1., 0.))
    np.testing.assert_allclose(eps[2][1:7, :, 3], expected[0], rtol=5e-5, atol=0)
    np.testing.assert_allclose(sigma[2][1:7, :, 3], expected[1], rtol=5e-5, atol=0)


@MESHES
def test_a_supplied_cell_conductivity_stays_as_given(graded, operands):
    sim = scene(graded, *slab(0.00375))
    shape = sim._build_realized_grid().shape
    supplied = jnp.linspace(0.01, 0.2, shape[2]) * jnp.ones(shape)
    for smoothing in (False, True):
        sim.forward(n_steps=1, subpixel_smoothing=smoothing, sigma_override=supplied, skip_preflight=True)
    scene(graded, *slab(0.00375, inside=(4., 0.))).forward(n_steps=1, **OPTIONS)
    plain, smoothed, lossless = operands
    for a, b in zip(plain.sigma_update, smoothed.sigma_update, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    for a, b in zip(lossless.tensor.eps, smoothed.tensor.eps, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


@MESHES
def test_one_medium_keeps_the_cell_arithmetic(graded, operands):
    sim = scene(graded, *slab(SIDE))
    for smoothing in (False, True):
        sim.run(n_steps=1, subpixel_smoothing=smoothing, skip_preflight=True)
    plain, smoothed = (np.asarray(c.sigma_update) for c in operands)
    assert plain.tobytes() == smoothed.tobytes()


def test_a_stamp_adds_to_the_conductivity_of_its_own_edge(operands):
    sim = scene(False, *slab(0.00375), boundary="cpml")
    sim.add_lumped_rlc((0.002, 0.004, 0.0035), "ez", R=50.)
    sim.run(n_steps=1, **OPTIONS)
    (cpml,) = operands
    ((_, normal), _), ((_, tangential), _) = flat_face(False, 0.00375, (4., 0.25), None)
    volume, update = np.asarray(cpml.sigma), np.asarray(cpml.sigma_update)
    pad = (volume.shape[1] - 9) // 2
    np.testing.assert_allclose(volume[2, pad + 4, pad + 4, pad + 3], normal, rtol=5e-5)
    np.testing.assert_allclose(volume[:2, pad + 4, pad + 4, pad + 4], tangential, rtol=5e-5)
    stamped = np.argwhere(update[2] != volume[2])
    assert len(stamped) == 1
    i, j, k = stamped[0]
    assert update[2, i, j, k] == pytest.approx(normal + 1 / (50. * 0.001), rel=1e-5)


def test_edges_cut_by_conformal_metal_keep_the_cell_values(operands):
    for smoothing in (False, True):
        sim = scene(False, *slab(0.00375), at=(0.0065, 0.0065, 0.003))
        sim.add(Cylinder((0.0041, 0.0039, 0.004), 0.00163, SIDE), material="pec")
        sim.run(n_steps=1, subpixel_smoothing=smoothing, conformal_pec=True, skip_preflight=True)
    plain, smoothed = operands
    cut = np.asarray(smoothed.tensor.conformal_weights) < 1
    for a, b in zip(edge_values(plain), edge_values(smoothed), strict=True):
        assert cut.any() and np.any(a[~cut] != b[~cut])
        np.testing.assert_array_equal(a[cut], b[cut])


@MESHES
def test_the_realization_table_reports_the_fill_of_a_lossy_body(graded):
    def filled(sigma):
        result = scene(graded, rod(sigma), (layer(0.0055, SIDE), 2., sigma / 2)).run(n_steps=1, **OPTIONS)
        table = result.realized_geometry.realization_table
        return [table.row(f"geometry[{index}]").filled_volume_m3 for index in (0, 1)]

    assert filled(0.25) == filled(0.)


def test_waveguide_matrix_steps_the_same_edges(monkeypatch):
    """The slab's far face cuts the Ex edge 29 at three quarters; half of freq_max is 6 GHz.

    A reference guide is solved first, with the loss of its own slab.
    """
    class Built(Exception):
        pass

    build_setup = uniform_loop._build_step_setup
    found = []

    def built(*args, **kwargs):
        setup = build_setup(*args, **kwargs)
        components = setup.ctx_kwargs["materials"].components
        if components.tensor is not None:
            found.append(components)
            raise Built
        return setup

    monkeypatch.setattr(uniform_loop, "_build_step_setup", built)

    def guide(sigma=0.25):
        sim = Simulation(freq_max=12e9, domain=(.12, .024, .012), dx=.002, cpml_layers=8,
                         boundary={"x": "cpml", "y": "pec", "z": "pec"})
        sim.add_material("slab", eps_r=4., sigma=sigma)
        sim.add(Box((.05, 0., 0.), (.0595, .024, .012)), material="slab")
        for position, direction, name in ((.02, "+x", "left"), (.10, "-x", "right")):
            sim.add_waveguide_port(position, direction=direction, name=name, mode=(1, 0),
                                   freqs=np.array([8e9, 10e9]), f0=9e9)
        return sim

    sim = guide()
    shape = sim._build_realized_grid().shape
    supplied = jnp.zeros(shape).at[30:45].set(0.01)
    references = {"normalize": "flux", "port_reference_sims": [guide(0.5), guide(0.5)]}
    for options in ({}, references, {"sigma_override": supplied}):
        with pytest.raises(Built):
            sim.compute_waveguide_s_matrix(n_steps=2, **OPTIONS, **options)
    *declared, given = found
    for components, sigma in zip(declared, (0.25, 0.5), strict=True):
        values = tuple(np.asarray(v[0])[37, 5, 3] for v in (components.tensor.eps, components.sigma_update))
        assert values == pytest.approx(crossed((0.75, 4., sigma), (0.25, 1., 0.), freq=6e9), rel=5e-5)
    np.testing.assert_array_equal(np.asarray(given.sigma_update[0])[37, 5, 3], np.float32(0.01))
