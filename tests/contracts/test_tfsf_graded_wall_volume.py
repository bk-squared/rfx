"""Only physical volume cells determine the extent of a graded wall-filling slab."""

import numpy as np
import pytest

from rfx import Box, DebyePole, Simulation, drude_pole, lorentz_pole
from rfx.boundaries.spec import BoundarySpec
from rfx.boundaries.tfsf import check_arrays
from rfx.core.yee import MaterialArrays
from rfx.model.materials import with_components


POLES = {
    "debye": dict(debye_poles=[DebyePole(delta_eps=1., tau=1e-11)]),
    "lorentz": dict(lorentz_poles=[lorentz_pole(1., 2*np.pi*12e9, 2*np.pi*1e9)]),
    "drude": dict(lorentz_poles=[drude_pole(2*np.pi*6e9, 2*np.pi*1e9)]),
}


def line(y=.006, z=.006, *, pol="ez", direction="+x", pads=False, pole=None, sigma=0., **poles):
    walls = ("pmc", "pec") if pol == "ez" else ("pec", "pmc")
    boundary = "cpml" if pads else BoundarySpec(x="cpml", y=walls[0], z=walls[1])
    sim = Simulation(domain=(.084, .006, .006), dx=.001, freq_max=9e9,
                     cpml_layers=12, boundary=boundary, dx_profile=np.full(84, .001))
    sim.add_material("glass", eps_r=4., sigma=sigma, **POLES.get(pole, {}), **poles)
    sim.add(Box((.039, 0., 0.), (.045, y, z)), material="glass")
    sim.add_tfsf_source(f0=6e9, polarization=pol, direction=direction)
    sim.add_probe((.060 if direction == "+x" else .024, .003, .003), pol)
    return sim


@pytest.mark.parametrize("pol,direction", [("ez", "+x"), ("ey", "-x")])
def test_flush_and_extended_receive_the_same_wave(pol, direction):
    records = []
    for extent in (.006, .007):
        sim = line(extent, extent, pol=pol, direction=direction)
        sim.preflight(check_ntff=False)
        for entry in (sim.run, sim.forward):
            trace = np.asarray(entry(n_steps=1100, skip_preflight=True).time_series[:, 0])
            assert np.isfinite(trace).all() and np.max(np.abs(trace)) > 0
            records.append(trace)
    atol = 9*np.spacing(np.float32(np.max(np.abs(records[0]))))
    for trace in records[1:]:
        np.testing.assert_allclose(trace, records[0], atol=atol, rtol=0.)


@pytest.mark.parametrize("pole,smoothing", [
    ("debye", False), ("lorentz", False), ("drude", False),
    (None, True), ("debye", True), ("lorentz", True),
])
def test_wall_filling_slab_preserves_transmitted_wave(pole, smoothing):
    flush = line(pole=pole)
    extended = line(.007, .007, pole=pole)
    assert not flush.preflight().errors
    options = dict(n_steps=1100, skip_preflight=True, subpixel_smoothing=smoothing)
    actual = np.asarray(flush.forward(**options).time_series)
    expected = np.asarray(extended.run(**options).time_series)
    assert np.isfinite(actual).all() and np.max(np.abs(actual)) > 0
    np.testing.assert_array_equal(actual, expected)


def test_lossy_diagonal_slab_must_fill_the_live_section():
    slab = line(sigma=.001)
    assert not slab.preflight(subpixel_smoothing=True).errors
    for entry in (slab.run, slab.forward):
        entry(n_steps=2, subpixel_smoothing=True, skip_preflight=True)
    slab.add_material("lossless", eps_r=4.)
    slab.add(Box((.039, 0., 0.), (.045, .006, .001)), material="lossless")
    with pytest.raises(ValueError, match="TF/SF z_lo"):
        slab.run(n_steps=2, subpixel_smoothing=True, skip_preflight=True)


@pytest.mark.parametrize("pole", POLES)
@pytest.mark.parametrize("axis", ["y", "z"])
@pytest.mark.parametrize("side", ["lo", "hi"])
def test_only_pole_missing_in_first_or_last_cell_refuses(pole, axis, side):
    sim = line(pole=pole)
    sim.add_material("gap", eps_r=4.)
    lo, hi = [.039, 0., 0.], [.045, .006, .006]
    index = "xyz".index(axis)
    lo[index], hi[index] = (0., .001) if side == "lo" else (.005, .006)
    sim.add(Box(tuple(lo), tuple(hi)), material="gap")
    family = "lorentz" if pole == "drude" else pole
    with pytest.raises(ValueError, match=rf"TF/SF {axis}_lo, {axis}_hi: update\.{family}\."):
        sim.run(n_steps=2, skip_preflight=True)


@pytest.mark.parametrize("axis,row", [("y", -1), ("z", 0), ("z", -2)])
def test_diagonal_ez_still_checks_live_wall_edges(axis, row):
    from rfx.model.tensor_operands import TensorOperands

    sim = line()
    grid = sim.freeze_mesh()
    one = np.ones(grid.shape, dtype=np.float32)
    ez = one.copy()
    if axis == "y":
        ez[grid.nx//2, row, :] = 2.
    else:
        ez[grid.nx//2, :, row] = 2.
    material = with_components(MaterialArrays(one, np.zeros_like(one), one), grid,
                               periodic=grid.step_periodic, tensor=TensorOperands.of((one, one, ez)))
    with pytest.raises(ValueError, match=f"TF/SF {axis}_lo"):
        check_arrays(sim._tfsf, grid, {"materials": material}, nonuniform=True)


@pytest.mark.parametrize("pol,part", [("ez", (.003, .007)), ("ey", (.007, .003))])
def test_part_of_a_slab_drawn_past_the_electric_wall_changes_nothing(pol, part):
    records = []
    for extra in (False, True):
        sim = line(pol=pol)
        if extra:
            sim.add(Box((.039, 0., 0.), (.045, *part)), material="glass")
        records.append(np.asarray(sim.run(n_steps=400, subpixel_smoothing=True, skip_preflight=True).time_series))
    assert np.max(np.abs(records[0])) > 0
    np.testing.assert_array_equal(*records)


@pytest.mark.parametrize("row,live", [(0, False), (2, True), (-1, False)])
def test_edges_held_at_zero_by_the_other_wall_are_not_compared(row, live):
    from rfx.model.tensor_operands import TensorOperands

    sim = line()
    grid = sim.freeze_mesh()
    one = np.ones(grid.shape, dtype=np.float32)
    ex = one.copy()
    ex[grid.nx//2, 1, row] = 2.
    material = with_components(MaterialArrays(one, np.zeros_like(one), one), grid,
                               periodic=grid.step_periodic, tensor=TensorOperands.of((ex, one, one)))
    if live:
        with pytest.raises(ValueError, match="TF/SF y_lo"):
            check_arrays(sim._tfsf, grid, {"materials": material}, nonuniform=True)
    else:
        assert check_arrays(sim._tfsf, grid, {"materials": material}, nonuniform=True) == ("y", "z")


@pytest.mark.parametrize("y,z,axis", [(.005, .007, "y"), (.007, .005, "z")])
@pytest.mark.parametrize("entry", ["run", "forward"])
def test_real_last_cell_gap_refuses(y, z, axis, entry):
    sim = line(y, z)
    with pytest.raises(ValueError, match=f"TF/SF {axis}_lo"):
        getattr(sim, entry)(n_steps=2, skip_preflight=True)


@pytest.mark.parametrize("field", ["eps_r", "sigma", "mu_r"])
def test_two_high_wall_storage_rows_with_attached_components(field):
    import jax.numpy as jnp

    sim = line()
    grid = sim.freeze_mesh()
    assert grid.shape[1:] == (7, 7)
    one = jnp.ones(grid.shape)
    base = MaterialArrays(one, jnp.zeros_like(one), one)
    exterior = getattr(base, field).at[grid.nx//2, -1, 2].add(1.)
    exterior = exterior.at[grid.nx//2, 2, -1].add(2.)

    def admission(data):
        material = with_components(base._replace(**{field: data}), grid, periodic=(False,)*3)
        return check_arrays(sim._tfsf, grid, {"materials": material}, nonuniform=True)

    assert admission(exterior) == ("y", "z")
    with pytest.raises(ValueError, match="TF/SF y_lo"):
        admission(exterior.at[grid.nx//2, -2, 2].add(1.))


def test_live_film_and_padded_rows_still_count():
    for pads in (False, True):
        sim = line(pads=pads)
        grid = sim.freeze_mesh()
        one = np.ones(grid.shape, dtype=np.float32)
        mark = np.zeros_like(one)
        mark[grid.nx//2, -1, :] = 1.
        material = MaterialArrays(one, mark if pads else np.zeros_like(one), one,
                                  sigma_film=None if pads else (mark, None, None))
        with pytest.raises(ValueError, match="TF/SF y_lo"):
            check_arrays(sim._tfsf, grid, {"materials": material}, nonuniform=True)
