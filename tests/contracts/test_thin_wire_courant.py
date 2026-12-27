"""The ordinary Yee step at the thin-wire radius limit."""

import re

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, PolylineWire, Simulation
from tests.admission import forbid_steps, solve


def _strip(radius, *, length=.001, wall="periodic", eps=16.):
    span = 12 * length
    profile = np.full(12, length) if length != .001 else None
    sim = Simulation(8e9, (span, .004, .004), dx=.001, dx_profile=profile,
                     boundary=dict(x="pec", y=wall, z=wall))
    sim.add(PolylineWire(((0., .002, .002), (span, .002, .002)), radius), material="pec")
    sim.add_material("strip", eps_r=eps, mu_r=1 / eps)
    sim.add(Box((0., .001, .002), (span, .002, .003)), material="strip")
    source = (5.5 * length, .001, .002)
    sim.add_source(source, "ex", amplitude_kind="field", waveform=lambda t: jnp.where(t < 1e-13, 1., 0.))
    sim.add_probe(source, "ex")
    return sim


@pytest.mark.parametrize("entry", ["Ru", "Fu", "Rg", "Fg", "R2u", "F2u", "R2g", "F2g"])
def test_radius_above_lattice_refused_before_stepping(entry, monkeypatch):
    sim = _strip(.000499, length=.004 if entry.endswith("g") else .001,
                 wall="pmc" if "2" in entry else "periodic")
    forbid_steps(monkeypatch)
    pattern = r"PolylineWire radius 0.000499 m.*largest.*0.000198505904.*5.04 radii.*half a cell.*volume"
    refusal, = sim.preflight().by_code("pec_realization_refused")
    assert refusal.severity == "error" and re.search(pattern, str(refusal))
    with pytest.raises(ValueError, match=pattern):
        solve(sim, entry, skip_preflight=False)
    with pytest.raises(ValueError, match=pattern):
        sim.conductor_mask()


@pytest.mark.parametrize("radius", [5e-6, 50e-6, .0001985])
def test_material_strip_stays_bounded(radius):
    sim = _strip(radius)
    record = solve(sim, "Ru", n_steps=900).time_series[:, 0]
    assert record[0] == 1. and np.max(np.abs(record)) < 5.


def test_sweep_keeps_the_radius_in_the_accepted_step():
    from rfx.vmap_sweep import vmap_material_sweep

    sim = _strip(50e-6, eps=1.)
    swept = vmap_material_sweep(sim, "strip.mu_r", [1., 2.], n_steps=2)
    direct = solve(sim, "Ru")
    np.testing.assert_allclose(swept.time_series[0], direct.time_series, atol=9 * np.spacing(np.float32(1.)), rtol=0.)


@pytest.mark.parametrize("model", ["edge_keep", "kottke"])
@pytest.mark.parametrize("radius", [0., 50e-6])
def test_empty_occupancy_beside_wire(model, radius):
    sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", pec_occupancy_model=model)
    sim.add(PolylineWire(((.006, .006, 0.), (.006, .006, .012)), radius), material="pec")
    sim.add_source((.007, .006, .0065), "ez", amplitude_kind="field", waveform=jnp.ones_like)
    sim.add_probe((.0065, .006, .006), "ex")
    options = dict(pec_occupancy_override=jnp.zeros((13,) * 3), skip_preflight=False)
    if radius:
        with pytest.raises(ValueError, match="PolylineWire radius.*pec_occupancy_override"):
            solve(sim, "Fu", **options)
    else:
        out = solve(sim, "Fu", **options)
        np.testing.assert_allclose(out.time_series[1, 0], -.3267, rtol=1e-6)


@pytest.mark.parametrize("radius", [0., 50e-6])
def test_mask_contact_at_wire_end(radius):
    sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec")
    sim.add(PolylineWire(((.006, .006, .003), (.006, .006, .010)), radius), material="pec")
    sim.add_source((.005, .006, .0035), "ez", amplitude_kind="field", waveform=jnp.ones_like)
    sim.add_probe((.0055, .006, .0035), "hy")
    mask = jnp.zeros((13,) * 3, bool).at[6:9, 6:9, :3].set(True)
    if radius:
        with pytest.raises(ValueError, match="PolylineWire radius.*pec_mask_override"):
            solve(sim, "Fu", pec_mask_override=mask, skip_preflight=False)
    else:
        response = solve(sim, "Fu", pec_mask_override=mask, skip_preflight=False).time_series
        sim.add(Box((.006, .006, 0.), (.009, .009, .003)), material="pec")
        assert response[1, 0] < 0.
        np.testing.assert_array_equal(response, solve(sim, "Fu").time_series)


@pytest.mark.parametrize("length,eps", [(.001, 16.), (.004, 10.)])
@pytest.mark.parametrize("radius", [5e-6, 50e-6, 198.5e-6])
def test_periodic_strip_curl_spectrum(length, eps, radius):
    """The weighted curl on all unconstrained Yee edges at the ordinary step."""
    from scipy.sparse import bmat, diags, eye, kron
    from scipy.sparse.linalg import eigsh
    from rfx.grid import C0
    from rfx.model.materials import assemble_cells, with_components

    sim = _strip(radius, length=length, eps=eps)
    grid = sim._build_realized_grid()
    cells = assemble_cells(sim, grid, pec_wires=[], pec_sheets=[])[0]
    parts = with_components(cells, grid, periodic=(False, True, True)).components
    nx, ny, nz = grid.shape
    x = diags([-1., 1.], [0, 1], shape=(nx - 1, nx)).tocsr()[:, 1:-1] / length

    def periodic(n):
        return diags([-1., 1., 1.], [0, 1, 1-n], shape=(n, n)) / .001

    dx = kron(x, eye(ny*nz))
    dy = kron(periodic(ny), eye(nz))
    dz = kron(eye(ny), periodic(nz))
    ends, interior = eye(nx-1), eye(nx-2)
    curl = bmat([[None, -kron(interior, dz), kron(interior, dy)],
                 [kron(ends, dz), None, -dx],
                 [-kron(ends, dy), dx, None]], format="csr")

    def flatten(values, axial, transverse):
        a, b, c = np.asarray(values, dtype=float)
        return np.concatenate([a[axial].ravel(), b[transverse].ravel(), c[transverse].ravel()])

    electric = flatten(parts.eps_update, slice(-1), slice(1, -1))
    magnetic = flatten(parts.mu_update, slice(1, -1), slice(-1))
    live = np.ones_like(electric, dtype=bool)
    live[:(nx-1)*ny*nz].reshape(-1, ny, nz)[:, 2, 2] = False
    weighted = diags(magnetic**-.5) @ curl[:, live] @ diags(electric[live]**-.5)
    largest, = eigsh(weighted.T @ weighted, k=1, which="LA", tol=1e-10, return_eigenvectors=False)
    assert 0 < (C0 * grid.dt)**2 * largest / 4 <= 1.
