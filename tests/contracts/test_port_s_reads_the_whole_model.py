"""Port S on a dispersive cell, with both port kinds in one model, and beside a resistor."""
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.materials.debye import DebyePole
from rfx.measurement.probes import extract_s_matrix, extract_s_matrix_wire
from rfx.sources.sources import LumpedPort, WirePort

PULSE = rfx.GaussianPulse(f0=3e9, bandwidth=0.8)
FREQS = np.array([1e9, 3e9, 5e9])
BOX = (12e-3, 10e-3, 6e-3)


@pytest.mark.parametrize("wire", [False, True])
def test_the_eager_drive_uses_the_dispersive_update(wire):
    sim = rfx.Simulation(freq_max=6e9, domain=BOX, dx=1e-3, boundary="pec")
    grid = sim._build_grid()
    sim.add_material("d", eps_r=2.0, debye_poles=[DebyePole(10.0, 2 * grid.dt)])
    sim.add(rfx.Box((0, 0, 0), BOX), material="d")
    places = ((4e-3, 50.0), (8e-3, 75.0))
    for x, z in places:
        sim.add_port((x, 5e-3, 1e-3), "ez", impedance=z, waveform=PULSE, **({"extent": 3e-3} if wire else {}))
    materials, debye, *_ = sim._assemble_materials(grid)
    ports = [WirePort((x, 5e-3, 1e-3), (x, 5e-3, 4e-3), "ez", z, PULSE) if wire else
             LumpedPort((x, 5e-3, 1e-3), "ez", z, PULSE) for x, z in places]
    eager = (extract_s_matrix_wire if wire else extract_s_matrix)(
        grid, materials, ports, jnp.asarray(FREQS), n_steps=200, debye_spec=debye)
    run = sim.run(n_steps=200, skip_preflight=True, compute_s_params=True, s_param_freqs=FREQS)
    np.testing.assert_allclose(eager, run.s_params, rtol=0, atol=1e-4)


@pytest.mark.parametrize("driven", ["lumped", "wire"])
@pytest.mark.parametrize("order", [("lumped", "wire"), ("wire", "lumped")])
def test_forward_returns_both_port_kinds(order, driven):
    """The uniform mesh gives the graded mesh's driven column, wires first."""
    def solve(**mesh):
        sim = rfx.Simulation(freq_max=6e9, domain=BOX, dx=1e-3, boundary="pec", **mesh)
        ports = {"lumped": dict(position=(5e-3, 5e-3, 2e-3), impedance=50.0),
                 "wire": dict(position=(7e-3, 5e-3, 1e-3), impedance=75.0, extent=3e-3)}
        for kind in order:
            sim.add_port(component="ez", excite=kind == driven, waveform=PULSE, **ports[kind])
        return sim.forward(n_steps=200, skip_preflight=True, port_s11_freqs=FREQS)

    uniform, graded = solve(), solve(dz_profile=np.full(6, 1e-3))
    s, full = np.asarray(uniform.s_params), np.asarray(graded.s_params)
    column = 0 if driven == "wire" else 1
    assert s.shape == full.shape == (2, 2, 3)
    assert np.abs(full[1 - column, column]).max() > 1e-3
    np.testing.assert_allclose(s[:, column], full[:, column], rtol=0, atol=1e-4)
    assert np.isnan(s[:, 1 - column]).all()
    assert sorted(uniform.sparam_read_ids.ids) == ["port:0:mode:0", "port:1:mode:0"]


def test_a_mixed_receiver_counts_only_its_own_resistor():
    """An equal resistor on every edge of the port takes half of the power in its box, none of its wave's."""
    from tests.unit.sparams.test_mixed_port_sparam import _DX, _H_SUB, _add_msl, _base_sim

    sim, y = _base_sim()
    sim.add_port(position=(2e-3, y, 0.0), component="ez", impedance=50.0, extent=_H_SUB)
    for k in range(3):
        sim.add_lumped_rlc((2e-3, y, k * _DX), "ez", R=50.0 / 3)
    _add_msl(sim, y, n_probe_offset=10, n_probe_spacing=4)
    result, raw = sim.compute_mixed_s_matrix(
        freqs=np.array([1e9, 2e9, 3e9]), num_periods=4.0, skip_preflight=True, return_diagnostics=True)
    ratio = np.abs(np.asarray(result.S_wave)[0, 1]) ** 2 / np.abs(np.asarray(result.S)[0, 1]) ** 2
    assert raw["drive_plan"][1] == ("msl", 0)
    np.testing.assert_allclose(ratio, 0.5, atol=0.03)
