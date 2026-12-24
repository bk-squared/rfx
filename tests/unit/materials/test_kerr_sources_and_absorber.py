"""A source inside a Kerr material, and a Kerr material that runs through the absorber.

Both add to E after the curl. The field must follow D = eps0 (eps_r + chi3 |E|^2) E for the sum.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import BoundarySpec
from rfx.errors import RfxUnsupported

C0, ETA0, EPS_R = 299792458.0, 376.730313668, 2.0
F0, TAU, T0 = 5e9, 0.09e-9, 0.28e-9
DX = 0.5e-3


def _pulse(t, xp):
    return xp.exp(-(((t - T0) / TAU) ** 2)) * xp.cos(2 * xp.pi * F0 * (t - T0))


def _h_of_e(e, q):
    """eta0 H of a wave of field e leaving the sheet: the integral of sqrt(eps_r + 3 chi3 e^2), over sqrt(eps_r)."""
    if q == 0:
        return e
    a = np.sqrt(q)
    return 0.5 * (e * np.sqrt(1 + (a * e) ** 2) + np.arcsinh(a * e) / a)


def _sheet_run(q, length, record, offset):
    """A uniform current sheet in a medium with 3 chi3 E^2 / eps_r = q at E = 1, one-dimensional."""
    current = 2 * np.sqrt(EPS_R) / ETA0 * _h_of_e(1.0, q)
    sim = Simulation(freq_max=15e9, domain=(4 * DX, 4 * DX, length), dx=DX, cpml_layers=12,
                     boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"))
    sim.add_material("medium", eps_r=EPS_R, chi3=q * EPS_R / 3)
    sim.add(Box((-1, -1, -1), (1, 1, 1)), material="medium")
    nx, ny, _ = sim._build_grid().shape
    for i in range(nx):
        for j in range(ny):
            sim.add_source((i * DX, j * DX, length / 2), "ex", amplitude_kind="current",
                           waveform=lambda t: current * DX * DX * _pulse(t, jnp))
    sim.add_probe((0, 0, length / 2 + offset), "ex")
    dt = float(sim._build_grid().dt)
    result = sim.run(n_steps=int(record / dt), skip_preflight=True)
    return dt, np.asarray(result.time_series, float)[:, 0]


def test_a_current_sheet_in_a_kerr_medium_radiates_the_closed_form():
    """At the sheet H = J/2, and a wave leaving into an unexcited Kerr medium has one field for each H."""
    q = 0.1
    dt, field = _sheet_run(q, 0.140, 0.42e-9, 0.0)
    level = _h_of_e(1.0, q)
    e = np.linspace(-2.0, 2.0, 400001)
    want = np.interp(level * _pulse((np.arange(field.size) + 0.5) * dt, np), _h_of_e(e, q), e)
    field = field * np.sign(field[np.argmax(np.abs(field))])
    assert abs(want).max() == pytest.approx(1.0, rel=1e-3)
    np.testing.assert_allclose(field, want, atol=0.01)


def test_a_kerr_medium_that_runs_through_the_absorber_reflects_little():
    """Against a domain so long that its own far end cannot answer within the record."""
    _, near = _sheet_run(0.1, 0.060, 0.80e-9, 0.010)
    _, far = _sheet_run(0.1, 0.240, 0.80e-9, 0.010)
    assert np.abs(far).max() == pytest.approx(1.0, rel=0.05)
    assert np.abs(near - far).max() < 1e-2 * np.abs(far).max()


def _driven_block(entry, drives, amplitude=1.0):
    """A Kerr block with drives on its centre node; 3 chi3 E^2 / eps_r there is about 0.1."""
    sim = Simulation(freq_max=15e9, domain=(12e-3,) * 3, dx=1e-3, cpml_layers=6, boundary="cpml")
    sim.add_material("medium", eps_r=EPS_R, chi3=0.1)
    sim.add(Box((3e-3,) * 3, (9e-3,) * 3), material="medium")
    for component, share in drives:
        sim.add_source((6e-3,) * 3, component, amplitude_kind="current",
                       waveform=lambda t, share=share: amplitude * share * 2e-9 * _pulse(t, jnp))
    sim.add_probe((6e-3,) * 3, "ez")
    sim.add_probe((8e-3, 6e-3, 6e-3), "ez")
    return getattr(sim, entry)(n_steps=300, skip_preflight=True).time_series


def test_drives_that_share_a_kerr_node_act_as_their_sum_on_run_and_forward():
    apart = [("ez", 1.0), ("ez", 0.5), ("ex", 0.3)]
    got = np.asarray(_driven_block("run", apart), float)
    peak = np.abs(got).max()
    summed = np.asarray(_driven_block("run", [("ez", 1.5), ("ex", 0.3)]), float)
    np.testing.assert_allclose(got, summed, rtol=0, atol=1e-5 * peak)
    np.testing.assert_allclose(np.asarray(_driven_block("forward", apart), float), got, rtol=0, atol=9 * 1.2e-7 * peak)
    half = np.asarray(_driven_block("run", apart, 0.5), float)
    assert np.abs(2 * half - got).max() > 0.02 * peak


def test_the_gradient_through_a_driven_kerr_node_matches_the_difference():
    energy = lambda amplitude: jnp.sum(_driven_block("forward", [("ez", 1.5)], amplitude)[:, 0] ** 2)
    slope = float(jax.grad(energy)(1.0))
    assert slope == pytest.approx(float(energy(1.01) - energy(0.99)) / 0.02, rel=1e-2)
    assert abs(slope / (2 * float(energy(1.0))) - 1) > 0.02


ENTRIES = pytest.mark.parametrize("entry", ["run", "forward"])


@ENTRIES
def test_a_kerr_material_under_an_oblique_bloch_wave_is_refused(entry):
    sim = Simulation(freq_max=10e9, domain=(0.30, 0.016, 0.008), dx=2e-3, mode="3d", cpml_layers=16,
                     boundary={"x": "cpml", "y": "periodic", "z": "periodic"})
    sim.add_tfsf_source(f0=5e9, bandwidth=0.15, direction="+x", angle_deg=30.0,
                        waveform="modulated_gaussian", polarization="ez", method="bloch")
    sim.add_material("medium", eps_r=EPS_R, chi3=0.1)
    sim.add(Box((0.12, 0, 0), (0.144, 0.016, 0.008)), material="medium")
    sim.add_probe((0.17, 0.005, 0.004), component="ez")
    with pytest.raises(RfxUnsupported, match="Kerr material"):
        getattr(sim, entry)(n_steps=1, skip_preflight=True)


def test_a_kerr_body_that_ends_on_the_faces_is_continued_into_the_absorber():
    """Drawn to the faces or past them, the solved medium is one: eps_r and chi3 both go on into the pads."""
    solved = []
    for box in (Box((0, 0, 0), (16e-3, 16e-3, 16e-3)), Box((-1, -1, -1), (1, 1, 1))):
        sim = Simulation(freq_max=15e9, domain=(16e-3,) * 3, dx=1e-3, cpml_layers=4, boundary="cpml")
        sim.add_material("medium", eps_r=EPS_R, chi3=0.1)
        sim.add(box, material="medium")
        materials, *_, chi3 = sim._assemble_materials(sim._build_grid())
        solved.append((np.asarray(materials.eps_r), np.asarray(chi3)))
    for to_the_face, through in zip(*solved):
        np.testing.assert_array_equal(to_the_face, through)
    assert (solved[0][1] != 0).all()


@ENTRIES
@pytest.mark.parametrize("end,refused", [(16e-3, True), (12e-3, False)])
def test_a_kerr_material_that_reaches_the_upml_is_refused(entry, end, refused):
    sim = Simulation(freq_max=15e9, domain=(16e-3,) * 3, dx=1e-3, cpml_layers=4, boundary="upml")
    sim.add_material("medium", eps_r=EPS_R, chi3=0.1)
    sim.add(Box((4e-3, 4e-3, 4e-3), (12e-3, 12e-3, end)), material="medium")
    sim.add_probe((8e-3, 8e-3, 8e-3), "ex")
    if refused:
        with pytest.raises(RfxUnsupported, match="inside the UPML"):
            getattr(sim, entry)(n_steps=1, skip_preflight=True)
    else:
        getattr(sim, entry)(n_steps=1, skip_preflight=True)
