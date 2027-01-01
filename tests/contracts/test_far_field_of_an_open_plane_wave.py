"""A far field under an open plane wave: refused for an endless body, the lobes of an array for a declared period (#3855)."""

import warnings

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.errors import RfxRefusal
from rfx.measurement.farfield import compute_far_field, directivity


def _scene(mesh, *, periodic=(), closed_box=False, **source):
    sides = {axis: "periodic" if axis in periodic else "cpml" for axis in "xyz"}
    options = dict(dx_profile=np.full(20, 1e-3), dy_profile=np.full(8, 1e-3),
                   dz_profile=np.full(8, 1e-3)) if mesh == "graded" else {}
    width = .014 if closed_box else .008
    sim = Simulation(freq_max=15e9, domain=(.020, width, width), dx=1e-3, cpml_layers=5,
                     boundary=sides if periodic else "cpml", **options)
    sim.add_material("d", eps_r=4.)
    body = Box((.009, .006, .006), (.011, .008, .008)) if closed_box else Box((.009, 0., 0.), (.011, width, width))
    sim.add(body, material="d")
    sim.add_tfsf_source(f0=10e9, margin=3, closed_box=closed_box, **source)
    return sim


def _far_field(sim, whole="", width=.008):
    y, z = (0. if axis in whole else .001 for axis in "yz")
    sim.add_ntff_box((.001, y, z), (.019, width - y, width - z), freqs=[10e9])
    return sim


@pytest.mark.parametrize("mesh", ["uniform", "graded"])
@pytest.mark.parametrize("entry", ["preflight", "run", "forward"])
@pytest.mark.parametrize("periodic", [(), ("y",)])
def test_an_endless_slab_has_no_far_field(mesh, entry, periodic):
    if periodic and mesh == "uniform":
        pytest.skip("the uniform mesh takes both sides periodic or neither")
    sim = _far_field(_scene(mesh, periodic=periodic))
    if entry == "preflight":
        errors = [str(issue) for issue in sim.preflight() if issue.severity == "error"]
        assert any("endless along" in text and "z='periodic'" in text for text in errors), errors
    else:
        with pytest.raises(RfxRefusal, match="endless along.*closed_box=True"):
            getattr(sim, entry)(n_steps=4, skip_preflight=True)


@pytest.mark.parametrize("mesh", ["uniform", "graded"])
@pytest.mark.parametrize("axis", ["y", "z"])
def test_a_box_across_seam_material_must_span_the_period(mesh, axis):
    sim = _far_field(_scene(mesh, periodic="yz"), whole="yz".replace(axis, ""))
    message = f"whole period along {axis}"
    assert any(issue.severity == "error" and message in str(issue) for issue in sim.preflight())
    for solve in (sim.run, sim.forward):
        with pytest.raises(RfxRefusal, match=message):
            solve(n_steps=4, skip_preflight=True)


@pytest.mark.parametrize("field,value", [("eps_r", 3.), ("mu_r", 2.), ("sigma", 1.)])
@pytest.mark.parametrize("declared", [True, False])
def test_low_level_ntff_uses_realized_material_at_a_periodic_seam(field, value, declared):
    import rfx
    from rfx.core.yee import init_materials
    from rfx.farfield import make_ntff_box
    from rfx.sources.tfsf import tfsf_from_declaration

    sim = _far_field(_scene("uniform", periodic="yz" if declared else ()), whole="z" if declared else "")
    grid = sim.freeze_mesh()
    wave = tfsf_from_declaration(sim._tfsf, grid, sim._freq_max, dtype=np.float32)
    box = make_ntff_box(grid, *sim._ntff)
    materials = init_materials(grid.shape)
    i, _, k = (n // 2 for n in grid.shape)
    slab = getattr(materials, field).at[i-1:i+1, :, k-2:k+2].set(value)
    with pytest.raises(RfxRefusal, match="whole period along y"):
        rfx.run(grid, materials._replace(**{field: slab}), 4, boundary="cpml",
                periodic=(False, declared, declared), cpml_axes="x" if declared else "xyz",
                tfsf=wave, ntff=box)


def test_a_declared_period_gives_the_lobes_at_any_sampling():
    run = _far_field(_scene("uniform", periodic=("y", "z")), whole="yz").run(n_steps=320)
    values = []
    for n in (5, 9, 17):
        field = compute_far_field(run.ntff_data, run.ntff_box, run.grid,
                                  np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n))
        assert field.array_lobes is not None
        values.append(np.asarray(directivity(field)))
    np.testing.assert_array_equal(values[0], values[1])
    np.testing.assert_array_equal(values[0], values[2])


def test_a_closed_box_and_a_slab_without_a_far_field_still_run():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _far_field(_scene("uniform", closed_box=True), width=.014).run(n_steps=4, skip_preflight=True)
        _scene("uniform").run(n_steps=4)


def test_a_post_under_method_b_is_endless_along_z():
    """One post read 9.45 dBi in a cell 8 mm high and 8.89 dBi in one of 16 mm."""
    def post(sides):
        sim = Simulation(freq_max=15e9, domain=(.024, .024, .008), dx=1e-3, cpml_layers=5, boundary=sides)
        sim.add_material("d", eps_r=4.)
        sim.add(Box((.011, .011, 0.), (.013, .013, .008)), material="d")
        sim.add_tfsf_source(f0=10e9, bandwidth=.3, margin=3, angle_deg=20., method="methodB")
        z = .001 if sides == "cpml" else 0.
        sim.add_ntff_box((.001, .001, z), (.023, .023, .008 - z), freqs=[10e9])
        return sim
    with pytest.raises(RfxRefusal, match="endless along z.*z='periodic'"):
        post("cpml").run(n_steps=4, skip_preflight=True)
    post(dict(x="cpml", y="cpml", z="periodic")).run(n_steps=4, skip_preflight=True)


def test_a_bloch_wave_keeps_its_own_refusal():
    sim = _far_field(_scene("uniform", angle_deg=20., method="bloch", bandwidth=.3))
    with pytest.raises(NotImplementedError, match="far-field transform does not apply its phase"):
        sim.run(n_steps=4, skip_preflight=True)
