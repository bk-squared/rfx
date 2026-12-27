"""Magnetic interfaces must keep electric and magnetic placement together."""

import numpy as np
import pytest

from rfx import Box, Simulation, Sphere
from rfx.boundaries.spec import BoundarySpec
from rfx.errors import RfxUnsupported

MM = 1e-3


def _scene(*, graded=False, periodic=False):
    options = {}
    if graded:
        z = np.full(12, MM)
        z[7:9] = (.9 * MM, 1.1 * MM)
        options["dz_profile"] = z
    boundary = BoundarySpec(x="periodic", y="pec", z="pec") if periodic else "pec"
    sim = Simulation(domain=(12 * MM,) * 3, dx=MM, freq_max=12e9,
                     snap="declared", boundary=boundary, **options)
    sim.add_material("matched", eps_r=3., mu_r=3.)
    sim.add_material("magnetic", mu_r=3.)
    sim.add_material("aircut", eps_r=1.)
    sim.add_material("dielectric", eps_r=3.)
    sim.add_source((2 * MM, 6 * MM, 6 * MM), "ez", amplitude_kind="current")
    sim.add_probe((2 * MM, 6 * MM, 6 * MM), "ez")
    return sim


def _slab(end):
    return Box((3 * MM,) * 3, (9 * MM, 9 * MM, end * MM))


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("mode", [True, "full_tensor", "kottke_pec"])
def test_matched_slab_refuses_partial_magnetic_cell(entry, mode):
    sim = _scene()
    sim.add(_slab(8.4), material="matched")
    with pytest.raises(RfxUnsupported, match="matched.*mu_r.*subpixel_smoothing=False"):
        getattr(sim, entry)(n_steps=2, skip_preflight=True, subpixel_smoothing=mode)


def test_magnetic_sphere_refuses_even_without_electric_contrast():
    sim = _scene()
    sim.add(Sphere((6 * MM,) * 3, 2.4 * MM), material="magnetic")
    with pytest.raises(RfxUnsupported, match="Sphere.*mu_r"):
        sim.run(n_steps=2, subpixel_smoothing="full_tensor")


def test_air_inclusion_cuts_an_aligned_magnetic_host():
    sim = _scene()
    sim.add(_slab(8.), material="matched")
    sim.add(Box((4 * MM,) * 3, (6.4 * MM, 7 * MM, 7 * MM)), material="aircut")
    with pytest.raises(RfxUnsupported, match="aircut.*matched.*mu_r"):
        sim.forward(n_steps=2, skip_preflight=True, subpixel_smoothing=True)


def test_magnetic_interface_across_periodic_seam():
    sim = _scene(periodic=True)
    sim.add(Box((10 * MM, 3 * MM, 3 * MM), (14 * MM, 9 * MM, 9 * MM)),
            material="matched")
    sim.add(Box((0., 4 * MM, 4 * MM), (1.6 * MM, 8 * MM, 8 * MM)), material="aircut")
    with pytest.raises(RfxUnsupported, match="aircut.*matched.*mu_r"):
        sim.run(n_steps=2, skip_preflight=True, subpixel_smoothing=True)


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_graded_magnetic_slab_uses_realized_z_nodes(entry):
    sim = _scene(graded=True)
    sim.add(_slab(8.), material="matched")
    with pytest.raises(RfxUnsupported, match="matched.*mu_r"):
        getattr(sim, entry)(n_steps=2, skip_preflight=True, subpixel_smoothing=True)
    aligned = _scene(graded=True)
    aligned.add(_slab(7.9), material="matched")
    result = getattr(aligned, entry)(n_steps=20, skip_preflight=True,
                                     subpixel_smoothing="full_tensor")
    assert np.isfinite(result.time_series).all()


@pytest.mark.parametrize("case", ["off", "disjoint", "replaced"])
def test_ordinary_materials_and_staircase_remain_usable(case):
    sim = _scene()
    sim.add(_slab(6.4 if case == "off" else 6.), material="matched")
    if case == "disjoint":
        sim.add(Sphere((6 * MM, 6 * MM, 9 * MM), 1.7 * MM), material="dielectric")
    if case == "replaced":
        sim.add(_slab(6.), material="dielectric")
        sim.add(Sphere((6 * MM, 6 * MM, 4.5 * MM), 1.3 * MM), material="aircut")
    result = sim.run(n_steps=20, subpixel_smoothing=(case != "off"))
    assert np.isfinite(result.time_series).all()


@pytest.mark.parametrize("pitch_mm", [1., .5, .25])
@pytest.mark.parametrize("mode", [True, "full_tensor"])
@pytest.mark.parametrize("eps", [1., 4.])
def test_periodic_slab_refuses_a_fixed_fractional_magnetic_cut(pitch_mm, mode, eps):
    h = pitch_mm * MM
    w = 4 * h
    sim = Simulation(domain=(50 * MM, w, w), dx=h, freq_max=12e9,
                     cpml_layers=round(16 / max(pitch_mm, .5)),
                     boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"))
    sim.add_material("slab", eps_r=eps, mu_r=4.)
    sim.add(Box((20 * MM, 0., 0.), (28 * MM + .4 * h, w, w)), material="slab")
    sim.add_tfsf_source(f0=8e9, bandwidth=.5, direction="+x")
    sim.add_probe((h, w / 2, w / 2), "ez")
    sim.add_probe((14 * MM, w / 2, w / 2), "ez")
    with pytest.raises(RfxUnsupported, match="slab.*mu_r.*subpixel_smoothing=False"):
        sim.run(n_steps=4, subpixel_smoothing=mode)


@pytest.mark.parametrize("mode", [True, "full_tensor", "kottke_pec"])
def test_uniform_mu_override_removes_the_magnetic_cut(mode):
    import jax.numpy as jnp

    def record(name, **options):
        sim = _scene()
        sim.add(_slab(8.4), material=name)
        return sim.forward(n_steps=20, subpixel_smoothing=mode, **options).time_series

    mu = jnp.ones(_scene()._build_grid().shape)
    np.testing.assert_array_equal(record("matched", mu_r_override=mu), record("dielectric"))
    with pytest.raises(RfxUnsupported, match="matched.*mu_r"):
        record("matched", mu_r_override=mu.at[:, :, :8].set(3.))
