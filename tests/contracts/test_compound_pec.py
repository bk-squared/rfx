"""A metal Via keeps the dimensionality and edge sets of its parts."""
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation, Via


def _kick(t):
    return jnp.where(t == 0, 1., 0.)


def _history(sim, steps, *, strict=False):
    r = sim.run(n_steps=steps, compute_s_params=False, skip_preflight=not strict)
    a = np.asarray(r.time_series)
    b = np.asarray(sim.forward(n_steps=steps, skip_preflight=not strict).time_series)
    assert a.shape == (steps, 2) and np.isfinite(a).all()
    np.testing.assert_array_equal(a[0], 1.)
    np.testing.assert_array_equal(a, b)
    return a


UNIT = 2.**-10


def _via(explicit, *, graded=False, middle=False, refine=1):
    u = UNIT
    options = {"dz_profile": np.full(18*refine, u/refine)} if graded else {}
    sim = Simulation(domain=(12*u, 12*u, 18*u), dx=u/refine, freq_max=40e9,
                     boundary="pec", snap="declared", **options)
    if explicit:
        sim.add(Box((4*u, 4*u, 6*u), (8*u, 8*u, 12*u)), material="pec")
        for k in ((6, 9, 12) if middle else (6, 12)):
            sim.add(Box((0., 0., k*u), (12*u, 12*u, k*u)), material="pec")
    else:
        layers = [(6*u, 9*u), (9*u, 12*u)] if middle else [(6*u, 12*u)]
        sim.add(Via(center=(6*u, 6*u), drill_radius=2*u, pad_radius=6*u,
                    layers=layers), material="pec")
    for k in (3, 15):
        p = (6*u, 6*u, k*u)
        sim.add_source(p, "ey", amplitude_kind="field", waveform=_kick)
        sim.add_probe(p, "ey")
    return sim


@pytest.mark.parametrize("refine", [1, 2, 3])
def test_only_barrel_owns_volume_and_a_shared_pad_is_unique(refine):
    record = _via(False, middle=True, refine=refine).realized_geometry()
    assert not record.refused and len(record.entities) == 4
    assert sorted(s.plane for s in record.sheets) == [i*refine for i in (6, 9, 12)]
    cells = np.zeros_like(record.pec_mask, dtype=bool)
    xy = slice(4*refine, 8*refine)
    cells[xy, xy, 6*refine:12*refine] = True
    np.testing.assert_array_equal(record.pec_mask, cells)
    assert [e.n_cells for e in record.entities] == [96 * refine**3, 0, 0, 0]
    reference = _via(True, middle=True, refine=refine).realized_geometry()
    for c in range(3):
        np.testing.assert_array_equal(record.edge_masks[c], reference.edge_masks[c])


@pytest.mark.parametrize("graded", [False, True])
def test_two_exterior_cavities_match_explicit_pad_planes(graded):
    reference = _history(_via(True, graded=graded), 96)
    actual = _history(_via(False, graded=graded), 96)
    np.testing.assert_array_equal(actual, reference)
    assert np.min(np.max(np.abs(actual[16:]), axis=0)) > 0.


def test_mesh_resolution_judges_only_the_barrel_as_a_volume():
    def volume_warnings(sim):
        return [str(f) for f in sim.preflight() if "volume under-resolved" in str(f)]

    barrel = volume_warnings(_via(False))
    assert barrel and barrel == volume_warnings(_via(True))
