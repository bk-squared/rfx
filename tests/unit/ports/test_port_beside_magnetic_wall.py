"""A port on a magnetic wall is the whole port; one beside it is one of two images.

Driving ports on the wall gives the whole structure's S. Driving the other one also
drives its image, so its column is refused instead of returned with both responses.
"""
import jax
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.errors import RfxUnsupported

MM = 1e-3
FREQS = np.linspace(4e9, 12e9, 5)


def _divider(wall, driven, graded=False, along=False):
    """A plate over a ground plane, a pin at its centre and one 3 mm to each side of it.

    ``along`` puts the second pin 3 mm along the plate's centre line instead."""
    centre, size = (0.0, 6.0) if wall else (6.0, 12.0)
    lo = Boundary(lo="pmc", hi="cpml") if wall else "cpml"
    mesh = {"dy_profile": np.full(round(size), MM)} if graded else {}
    sim = Simulation(domain=(16 * MM, size * MM, 4 * MM), dx=MM, freq_max=12e9, cpml_layers=6, snap="declared",
                     boundary=BoundarySpec(x="cpml", y=lo, z=Boundary(lo="pec", hi="cpml")), **mesh)
    sim.add(Box((4 * MM, max(0.0, centre - 4) * MM, MM), (12 * MM, (centre + 4) * MM, MM)), material="pec")
    pins = (("centre", 0.0, 0.0), ("along", 3.0, 0.0)) if along else (
        ("centre", 0.0, 0.0), ("side", 0.0, 3.0), ("image", 0.0, -3.0))
    for name, dx, offset in pins:
        if centre + offset >= 0:
            sim.add_port(((8 + dx) * MM, (centre + offset) * MM, 0.0), "ez", extent=MM, impedance=50.0,
                         excite=name == driven, waveform=GaussianPulse(f0=8e9, bandwidth=0.9))
    return sim


def test_the_wall_port_drives_the_whole_structure():
    half, whole = (np.asarray(_divider(wall, "centre", along=True).forward(
        n_steps=400, port_s11_freqs=FREQS, skip_preflight=True).s_params) for wall in (True, False))
    assert np.isfinite(half).all() and np.isfinite(whole).all()
    assert np.abs(whole[1, 0]).max() > 0.05
    np.testing.assert_allclose(half, whole, rtol=0, atol=1e-4)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_a_drive_beside_the_wall_is_refused(graded):
    beside = r"drives the port at \(0.008, 0.003, 0\) m beside the magnetic wall y_lo on which the port at"
    with pytest.raises(RfxUnsupported, match=beside):
        _divider(True, "side", graded).run(n_steps=4, compute_s_params=True, skip_preflight=True)
    with pytest.raises(RfxUnsupported, match=beside):
        _divider(True, "side", graded).forward(n_steps=4, port_s11_freqs=FREQS, skip_preflight=True)


def test_fields_without_s_keep_running():
    sim = _divider(True, "side")
    sim.add_probe((8 * MM, 4 * MM, 0.0), "ez")
    with pytest.warns(UserWarning, match="beside the magnetic wall y_lo on which"):
        assert sim.run(n_steps=4, skip_preflight=True).s_params is None
    assert sim.run(n_steps=4, compute_s_params=False, skip_preflight=True).time_series.shape[0] == 4


@pytest.mark.parametrize("second", ["strip", "pin"])
def test_microstrip_calculators_refuse_the_same(second):
    sim = Simulation(domain=(16 * MM, 12 * MM, 5 * MM), dx=0.5 * MM, freq_max=10e9, cpml_layers=6, snap="declared",
                     boundary=BoundarySpec(x="cpml", y=Boundary(lo="pmc", hi="cpml"), z=Boundary(lo="pec", hi="cpml")))
    sim.add_material("board", eps_r=4.4)
    sim.add(Box((0, 0, 0), (16 * MM, 12 * MM, MM)), material="board")
    sim.add(Box((2 * MM, 0, MM), (14 * MM, MM, MM)), material="pec")
    sim.add(Box((2 * MM, 5 * MM, MM), (14 * MM, 7 * MM, MM)), material="pec")
    port = dict(width=2 * MM, height=MM, impedance=50, eps_r_sub=4.4, n_probe_offset=4, n_probe_spacing=2, n_probes=3)
    sim.add_msl_port((2 * MM, 0.0, 0.0), direction="+x", **port)
    if second == "strip":
        sim.add_msl_port((14 * MM, 6 * MM, 0.0), direction="-x", **port)
        with pytest.raises(RfxUnsupported, match="beside the magnetic wall y_lo on which the MSL port"):
            sim.compute_msl_s_matrix(n_steps=4, freqs=FREQS)
        sim.add_probe((8 * MM, 2 * MM, 0.5 * MM), "ez")
        assert sim.run(n_steps=4, skip_preflight=True).time_series.shape[0] == 4
    else:
        sim.add_port((14 * MM, 6 * MM, 0.0), "ez", impedance=50, extent=MM)
        with pytest.raises(RfxUnsupported, match="beside the magnetic wall y_lo on which the MSL port"):
            sim.compute_mixed_s_matrix(n_steps=4, freqs=FREQS, magnitude_channel="wave")


def _pins(lo, hi, places, **mesh):
    sim = Simulation(domain=(10 * MM, 6 * MM, 4 * MM), dx=MM, freq_max=12e9, cpml_layers=4, snap="declared",
                     boundary=BoundarySpec(x="cpml", y=Boundary(lo=lo, hi=hi), z=Boundary(lo="pec", hi="cpml")), **mesh)
    for k, (x, y) in enumerate(places):
        sim.add_port((x * MM, y * MM, 0.0), "ez", extent=MM, impedance=50.0, excite=k == 0,
                     waveform=GaussianPulse(f0=8e9, bandwidth=0.9))
    return sim


@pytest.mark.parametrize("hi, places", [("cpml", [(3, 2), (7, 3)]), ("pmc", [(5, 0), (5, 6)])],
                         ids=["all beside the wall", "one on each of two walls"])
def test_ports_without_a_doubled_image_keep_their_s(hi, places):
    s = _pins("pmc", hi, places).forward(n_steps=4, port_s11_freqs=FREQS, skip_preflight=True).s_params
    assert s.shape[:2] == (2, 2) and np.isfinite(np.asarray(s)).all()


def test_opposite_walls_give_the_whole_period():
    """One period of an array of two interleaved pins under a strip, whole and cut by both of its magnetic walls."""
    half = _pins("pmc", "pmc", [(5, 0), (5, 6)])
    half.add(Box((3 * MM, 0, MM), (7 * MM, 6 * MM, MM)), material="pec")
    whole = Simulation(domain=(10 * MM, 12 * MM, 4 * MM), dx=MM, freq_max=12e9, cpml_layers=4, snap="declared",
                       boundary=BoundarySpec(x="cpml", y="periodic", z=Boundary(lo="pec", hi="cpml")))
    whole.add(Box((3 * MM, 0, MM), (7 * MM, 12 * MM, MM)), material="pec")
    for y in (3, 9):
        whole.add_port((5 * MM, y * MM, 0.0), "ez", extent=MM, impedance=50.0, excite=y == 3,
                       waveform=GaussianPulse(f0=8e9, bandwidth=0.9))
    a, b = (np.asarray(sim.forward(n_steps=400, port_s11_freqs=FREQS, skip_preflight=True).s_params)[:, 0]
            for sim in (half, whole))
    assert np.abs(b[1]).max() > 0.05
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-4)


def test_a_traced_mesh_is_admitted():
    def reflected(cell):
        profile = np.full(10, MM) * cell
        sim = _pins("pmc", "cpml", [(5, 0), (8, 0)], dx_profile=profile)
        return abs(sim.forward(n_steps=4, port_s11_freqs=FREQS, skip_preflight=True).s_params[0, 0, 0])

    assert np.isfinite(float(jax.jit(reflected)(1.0)))
