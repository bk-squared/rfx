"""Issue #764 dead-mid-cell witness: the V/I reference cell is the
midpoint of the LIVE wire run, not of the raw extent.

A dead extent cell (inside PEC, issue #318) carries essentially no port
current (measured |I_dead|/|I_mid| = 0.003-0.03 on the #313 thru), so an
all-extent midpoint landing on a dead cell read a QUENCHED Ampere loop
as the port current. Both lanes now pin the reference cell (and the
uniform probe helpers) to the live-run midpoint; with no dead cells this
is bit-identical to the historical all-extent midpoint (covered by the
suite's unchanged no-dead-cell locks).

Fixture: an ez wire port whose extent starts two cells inside a PEC
block — 3 extent cells, the lower two dead, so the all-extent midpoint
(the middle cell) is DEAD and the live run is the single top cell.

The extent is 3 mm, not the 2 mm this fixture carried before the #931 R8
correction: the driven edges are half-open in edges, so 3 mm of extent
from z = 4 mm is the three Ez edges k = 4, 5, 6. Under the old
endpoint-inclusive rule 2 mm gave those same three; it also drove one
edge past every declared end, which is the defect R8 closes.
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp
import pytest

from rfx import Simulation, Box
from rfx.sources.sources import GaussianPulse

DX = 1e-3
DOMAIN = (12e-3, 12e-3, 12e-3)
PORT_X, PORT_Y = 6e-3, 6e-3
Z0_PORT = 4e-3
EXTENT = 3e-3
FREQS = jnp.array([1.0e9])
PULSE = GaussianPulse(f0=2e9, bandwidth=0.9)


def _build(nu: bool):
    kw = {"dz_profile": np.full(12, DX)} if nu else {}
    sim = Simulation(freq_max=10e9, domain=DOMAIN, dx=DX, boundary="pec",
                     **kw)
    sim.add(Box((4e-3, 4e-3, 2e-3), (8e-3, 8e-3, 6e-3)), material="pec")
    sim.add_port(position=(PORT_X, PORT_Y, Z0_PORT), component="ez",
                 impedance=50.0, extent=EXTENT, excite=True, waveform=PULSE)
    return sim


def test_uniform_spec_mid_is_live_run_midpoint():
    import rfx.simulation as sim_mod
    cap = {}
    orig = sim_mod.run

    def spy(grid, materials, n_steps, **kwargs):
        cap["specs"] = kwargs.get("wire_port_sparams")
        return orig(grid, materials, n_steps, **kwargs)

    sim_mod.run = spy
    try:
        _build(False).run(n_steps=8, compute_s_params=True,
                          s_param_freqs=FREQS, skip_preflight=True)
    finally:
        sim_mod.run = orig

    specs = cap["specs"]
    assert specs and len(specs) == 1
    spec = specs[0]
    assert spec.live_cells == ((6, 6, 6),), spec.live_cells
    assert (spec.mid_i, spec.mid_j, spec.mid_k) == (6, 6, 6), (
        "all-extent midpoint (k=5, DEAD — a quenched Ampere loop) leaked "
        f"back in: got mid k={spec.mid_k}")


def test_uniform_wire_load_and_source_exclude_dead_edges(monkeypatch):
    import rfx.runners.uniform as uniform
    import rfx.simulation as simulation

    setup = uniform.setup_wire_port
    make_sources = simulation.make_wire_port_sources
    run = simulation.run
    seen = {}

    def capture_setup(grid, port, materials, **kwargs):
        result = setup(grid, port, materials, **kwargs)
        seen['stamps'] = dict(port._drive_stamps)
        seen['masks'] = tuple(np.asarray(a).copy() for a in kwargs['pec_edge_masks'])
        return result

    def capture_sources(*args, **kwargs):
        result = make_sources(*args, **kwargs)
        seen['sources'] = [(s.i, s.j, s.k) for s in result]
        return result

    def capture_run(*args, **kwargs):
        seen['final_masks'] = tuple(np.asarray(a).copy() for a in kwargs['pec_edge_masks'])
        return run(*args, **kwargs)

    monkeypatch.setattr(uniform, 'setup_wire_port', capture_setup)
    monkeypatch.setattr(simulation, 'make_wire_port_sources', capture_sources)
    monkeypatch.setattr(simulation, 'run', capture_run)
    _build(False).run(n_steps=2, compute_s_params=False, skip_preflight=True)
    assert seen['masks'][2][6, 6, 4] and seen['masks'][2][6, 6, 5]
    assert not seen['masks'][2][6, 6, 6]
    assert set(seen['stamps']) == {(6, 6, 6)}
    assert seen['stamps'][(6, 6, 6)][0] == pytest.approx(1 / (50 * DX))
    assert seen['sources'] == [(6, 6, 6)]
    for before, after in zip(seen['masks'], seen['final_masks']):
        np.testing.assert_array_equal(before, after)


def test_nu_spec_mid_is_live_run_midpoint():
    import rfx.runners.nonuniform as nur
    cap = {}
    orig = nur.run_nonuniform

    def spy(grid, materials, n_steps, **kwargs):
        cap["wire_ports"] = kwargs.get("wire_ports")
        return orig(grid, materials, n_steps, **kwargs)

    nur.run_nonuniform = spy
    try:
        _build(True).run(n_steps=8, compute_s_params=True,
                         s_param_freqs=FREQS, skip_preflight=True)
    finally:
        nur.run_nonuniform = orig

    wps = cap["wire_ports"]
    assert wps and len(wps) == 1
    wp = wps[0]
    assert wp["n_live"] == 1, wp
    assert wp["live_cells"] == ((6, 6, 6),), wp["live_cells"]
    assert (wp["mid_i"], wp["mid_j"], wp["mid_k"]) == (6, 6, 6), (
        "all-extent midpoint (k=5, DEAD) leaked back in: got "
        f"mid k={wp['mid_k']}")


def test_probe_helpers_use_live_run_midpoint():
    """wire_port_voltage / wire_port_current / init_wire_sparam_probe pin
    to the live-run midpoint when given the assembled PEC realization.

    #931 §1.9: the helpers take the REALIZED edge masks (a cell is dead
    iff the port component's own edge is PEC), not a primal-cell mask.
    The fixture still states the geometry as cells and realizes it
    through the single owner."""
    from rfx.grid import Grid
    from rfx.probes.probes import _wire_port_live_mid, init_wire_sparam_probe
    from rfx.sources.sources import WirePort

    grid = Grid(freq_max=10e9, domain=DOMAIN, dx=DX, cpml_layers=0)
    pec_mask = np.zeros(grid.shape, dtype=bool)
    pec_mask[4:8, 4:8, 2:6] = True
    wp = WirePort(start=(PORT_X, PORT_Y, Z0_PORT),
                  end=(PORT_X, PORT_Y, Z0_PORT + EXTENT),
                  component="ez", impedance=50.0, excitation=PULSE)
    from rfx.boundaries.pec import realized_pec_edge_masks
    edges = realized_pec_edge_masks(jnp.asarray(pec_mask))
    mid = _wire_port_live_mid(grid, wp, edges)
    assert tuple(mid) == (6, 6, 6), mid
    probe = init_wire_sparam_probe(grid, wp, np.asarray(FREQS),
                                   pec_edge_masks=edges)
    assert tuple(probe.port_index) == (6, 6, 6), probe.port_index
    assert tuple(_wire_port_live_mid(grid, wp, None)) == (6, 6, 5)


def test_eager_wire_dump_counts_only_live_edges(monkeypatch):
    from rfx.core.yee import init_materials
    from rfx.measurement import probes
    from rfx.sources.sources import wire_port_from_entry
    from rfx.stepping import probe_loop

    sim = _build(False)
    grid = sim._build_grid()
    port = wire_port_from_entry(sim._ports[0])
    mask = [jnp.zeros(grid.shape, dtype=bool) for _ in range(3)]
    mask[2] = mask[2].at[6, 6, 4].set(True).at[6, 6, 5].set(True)
    monkeypatch.setattr(probe_loop, 'run_probe_loop',
                        lambda *a, **kw: (None, kw['sprobes']))
    result = probes.extract_s_matrix_wire(grid, init_materials(grid.shape), [port], FREQS, 1,
                                          pec_edge_masks=tuple(mask), return_vi_dump=True)
    np.testing.assert_array_equal(result.port_cell_counts, [1])


def test_graded_wire_keeps_transverse_pec_edges_and_live_midpoint():
    from rfx.model.conductors import realized_conductors
    from rfx.model.graded_ports import assemble_graded_ports

    sim = _build(True)
    grid = sim._build_nonuniform_grid()
    root = realized_conductors(sim, grid, nonuniform=True)
    before = tuple(np.asarray(edge).copy() for edge in root.pec_edges)
    result = assemble_graded_ports(sim, grid, root.materials, root.materials, root,
                                   pec_edge_masks=root.pec_edges, sizing_n=2,
                                   lane="run_nonuniform", s_param_freqs=FREQS)
    for actual, expected in zip(result.conductors.pec_edges[:2], before[:2]):
        np.testing.assert_array_equal(actual, expected)
    spec, = result.port_specs
    assert spec["live_cells"] == ((6, 6, 6),)
    assert (spec["mid_i"], spec["mid_j"], spec["mid_k"]) == (6, 6, 6)
