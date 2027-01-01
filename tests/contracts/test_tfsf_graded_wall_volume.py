"""Only physical volume cells determine the extent of a graded wall-filling slab."""

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import BoundarySpec
from rfx.boundaries.tfsf import check_arrays
from rfx.core.yee import MaterialArrays
from rfx.model.materials import with_components


def line(y=.006, z=.006, *, pol="ez", direction="+x", pads=False):
    walls = ("pmc", "pec") if pol == "ez" else ("pec", "pmc")
    boundary = "cpml" if pads else BoundarySpec(x="cpml", y=walls[0], z=walls[1])
    sim = Simulation(domain=(.084, .006, .006), dx=.001, freq_max=9e9,
                     cpml_layers=12, boundary=boundary, dx_profile=np.full(84, .001))
    sim.add_material("glass", eps_r=4.)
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
