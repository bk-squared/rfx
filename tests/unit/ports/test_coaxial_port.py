"""Principled coverage for the coaxial-port abstraction.

These tests exercise the current public/high-level builder plus the low-level
material/source helpers that already define the coaxial-port behavior.
"""

from __future__ import annotations

import pytest

from rfx import CoaxialPort, GaussianPulse, Simulation
from rfx.core.yee import EPS_0
from rfx.sources.coaxial_port import (
    PTFE_EPS_R,
    SMA_OUTER_RADIUS,
    SMA_PIN_RADIUS,
    coaxial_load_reflection,
    coaxial_tem_capacitance_per_m,
    coaxial_tem_characteristic_impedance,
    coaxial_tem_inductance_per_m,
    coaxial_tem_phase_constant,
    coaxial_tem_reference_plane_s11,
    coaxial_tem_reference_plane_vi,
    coaxial_tem_reference_plane_vi_from_cartesian_plane,
)


class ConstantWaveform:
    def __init__(self, amplitude: float):
        self.amplitude = amplitude

    def __call__(self, t: float) -> float:
        return self.amplitude


def test_add_coaxial_port_records_defaults_on_simulation():
    sim = Simulation(freq_max=8e9, domain=(0.020, 0.020, 0.020), boundary="cpml")

    returned = sim.add_coaxial_port((0.010, 0.010, 0.015))

    assert returned is sim
    assert len(sim._coaxial_ports) == 1

    port = sim._coaxial_ports[0]
    assert isinstance(port, CoaxialPort)
    assert port.position == (0.010, 0.010, 0.015)
    assert port.face == "top"
    assert port.pin_length == pytest.approx(5e-3)
    assert port.pin_radius == pytest.approx(SMA_PIN_RADIUS)
    assert port.outer_radius == pytest.approx(SMA_OUTER_RADIUS)
    assert port.impedance == pytest.approx(50.0)
    assert isinstance(port.excitation, GaussianPulse)
    assert port.excitation.f0 == pytest.approx(4e9)
    assert port.excitation.bandwidth == pytest.approx(0.8)


def test_add_coaxial_port_preserves_explicit_parameters_and_waveform():
    waveform = ConstantWaveform(1.25)
    sim = Simulation(freq_max=6e9, domain=(0.020, 0.020, 0.020), boundary="pec")

    sim.add_coaxial_port(
        (0.005, 0.010, 0.010),
        face="left",
        pin_length=3.0e-3,
        pin_radius=0.4e-3,
        outer_radius=1.4e-3,
        impedance=75.0,
        waveform=waveform,
    )

    port = sim._coaxial_ports[0]
    assert port.face == "left"
    assert port.pin_length == pytest.approx(3.0e-3)
    assert port.pin_radius == pytest.approx(0.4e-3)
    assert port.outer_radius == pytest.approx(1.4e-3)
    assert port.impedance == pytest.approx(75.0)
    assert port.excitation is waveform


def test_coaxial_tem_analytic_helpers_match_closed_form_identities():
    """Standard PTFE-filled SMA dimensions are close to a 50-ohm line."""
    z0 = coaxial_tem_characteristic_impedance(
        SMA_PIN_RADIUS,
        SMA_OUTER_RADIUS,
        PTFE_EPS_R,
    )
    c_per_m = coaxial_tem_capacitance_per_m(
        SMA_PIN_RADIUS,
        SMA_OUTER_RADIUS,
        PTFE_EPS_R,
    )
    l_per_m = coaxial_tem_inductance_per_m(SMA_PIN_RADIUS, SMA_OUTER_RADIUS)

    assert z0 == pytest.approx((l_per_m / c_per_m) ** 0.5)
    assert z0 == pytest.approx(48.6, rel=0.03)


def test_coaxial_tem_phase_and_load_reflection_oracles():
    import numpy as np
    from rfx.grid import C0

    freqs = np.array([1.0e9, 2.0e9, 3.0e9])
    beta = np.asarray(coaxial_tem_phase_constant(freqs, eps_r=PTFE_EPS_R))
    expected_beta = 2.0 * np.pi * freqs * np.sqrt(PTFE_EPS_R) / C0
    np.testing.assert_allclose(beta, expected_beta, rtol=2e-7, atol=0.0)

    z0 = coaxial_tem_characteristic_impedance(
        SMA_PIN_RADIUS,
        SMA_OUTER_RADIUS,
        PTFE_EPS_R,
    )
    gamma_matched = complex(coaxial_load_reflection(z0, z0))
    gamma_short = complex(coaxial_load_reflection(0.0, z0))
    gamma_open = complex(coaxial_load_reflection(np.inf, z0))
    gamma_25 = complex(coaxial_load_reflection(25.0, z0))

    assert gamma_matched == pytest.approx(0.0 + 0.0j, abs=1e-7)
    assert gamma_short == pytest.approx(-1.0 + 0.0j, abs=1e-7)
    assert gamma_open == pytest.approx(1.0 + 0.0j, abs=1e-7)
    assert gamma_25.real < 0.0


def test_coaxial_tem_reference_plane_vi_recovers_synthetic_tem_fields():
    import numpy as np

    inner = SMA_PIN_RADIUS
    outer = SMA_OUTER_RADIUS
    eps_r = PTFE_EPS_R
    z0 = coaxial_tem_characteristic_impedance(inner, outer, eps_r)
    radial_positions = np.linspace(inner, outer, 4097)
    h_radius = 0.5 * (inner + outer)
    phi = np.linspace(0.0, 2.0 * np.pi, 65, endpoint=False)
    gamma = np.asarray([0.0 + 0.0j, -0.35 + 0.2j, 0.25 - 0.1j])
    incident_voltage = np.asarray([1.0 + 0.0j, 0.8 - 0.1j, 0.7 + 0.2j])
    voltage = incident_voltage * (1.0 + gamma)
    current = incident_voltage * (1.0 - gamma) / z0
    e_radial = voltage[:, None] / (
        radial_positions[None, :] * np.log(outer / inner)
    )
    h_phi = np.broadcast_to(
        (current / (2.0 * np.pi * h_radius))[:, None],
        (current.size, phi.size),
    )

    extracted = coaxial_tem_reference_plane_vi(
        radial_positions,
        e_radial,
        h_phi,
        h_sample_radius_m=h_radius,
        inner_radius=inner,
        outer_radius=outer,
        eps_r=eps_r,
    )
    s11 = coaxial_tem_reference_plane_s11(extracted.voltage, extracted.current, z0)

    np.testing.assert_allclose(extracted.voltage, voltage, rtol=2e-7, atol=2e-7)
    np.testing.assert_allclose(extracted.current, current, rtol=2e-15, atol=2e-15)
    np.testing.assert_allclose(s11, gamma, rtol=3e-7, atol=3e-7)


def test_coaxial_tem_reference_plane_cartesian_adapter_recovers_tem_fields():
    import numpy as np

    inner = SMA_PIN_RADIUS
    outer = SMA_OUTER_RADIUS
    eps_r = PTFE_EPS_R
    z0 = coaxial_tem_characteristic_impedance(inner, outer, eps_r)
    center_u = 0.0
    center_v = 0.0
    span = 2.35e-3
    u = np.linspace(-span, span, 601)
    v = np.linspace(-span, span, 601)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    rr = np.hypot(uu - center_u, vv - center_v)
    cos_phi = np.divide(uu - center_u, rr, out=np.zeros_like(rr), where=rr > 0.0)
    sin_phi = np.divide(vv - center_v, rr, out=np.zeros_like(rr), where=rr > 0.0)
    nonzero_r = rr > 0.0

    gamma = np.asarray([0.0 + 0.0j, -0.2 + 0.35j])
    incident_voltage = np.asarray([1.0 + 0.0j, 0.7 - 0.15j])
    voltage = incident_voltage * (1.0 + gamma)
    current = incident_voltage * (1.0 - gamma) / z0
    e_radial = np.zeros((gamma.size,) + rr.shape, dtype=np.complex128)
    h_phi = np.zeros_like(e_radial)
    e_radial[:, nonzero_r] = voltage[:, None] / (
        rr[nonzero_r][None, :] * np.log(outer / inner)
    )
    h_phi[:, nonzero_r] = current[:, None] / (2.0 * np.pi * rr[nonzero_r][None, :])
    e_u = e_radial * cos_phi
    e_v = e_radial * sin_phi
    h_u = -h_phi * sin_phi
    h_v = h_phi * cos_phi

    extracted = coaxial_tem_reference_plane_vi_from_cartesian_plane(
        u,
        v,
        e_u,
        e_v,
        h_u,
        h_v,
        center_u_m=center_u,
        center_v_m=center_v,
        inner_radius=inner,
        outer_radius=outer,
        eps_r=eps_r,
        radial_positions_m=np.linspace(inner, outer, 257),
        h_sample_radius_m=0.5 * (inner + outer),
        azimuthal_angles_rad=np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False),
    )
    s11 = coaxial_tem_reference_plane_s11(
        extracted.vi.voltage,
        extracted.vi.current,
        z0,
    )

    np.testing.assert_allclose(extracted.vi.voltage, voltage, rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(extracted.vi.current, current, rtol=5e-4, atol=5e-4)
    np.testing.assert_allclose(s11, gamma, rtol=2e-3, atol=2e-3)


def _tem_plane(x, y, inner, outer):
    """E (V/m) and H of a 1 V wave in an air line, zero inside the two conductors."""
    import numpy as np

    r2 = x[:, None] ** 2 + y[None, :] ** 2
    inside = (r2 > inner**2 * (1 - 1e-9)) & (r2 < outer**2 * (1 + 1e-9))
    e = np.where(inside, 1.0 / np.maximum(r2, 1e-30) / np.log(outer / inner), 0.0)
    return e * x[:, None], e * y[None, :]


@pytest.mark.parametrize("cells", [2, 4])
def test_cartesian_plane_vi_keeps_the_samples_on_the_conductors_at_every_place(cells):
    import numpy as np

    eta, inner, outer, d = 376.730313668, 1e-3, 4e-3, 1e-3 / cells
    half = 5 * cells
    voltages, matches = [], []
    for shift in range(20):
        middle = half + 1 + shift
        axis = np.arange(middle + half + 1) * d
        y = np.arange(-half, half + 1) * d
        eu, ev = _tem_plane((np.arange(axis.size) - middle) * d, y, inner, outer)
        got = coaxial_tem_reference_plane_vi_from_cartesian_plane(
            axis, y, eu, ev, -ev / eta, eu / eta, center_u_m=axis[middle], center_v_m=0.0,
            inner_radius=inner, outer_radius=outer, eps_r=1.0)
        assert got.radial_positions_m.size == 3 * cells + 1
        voltages.append(abs(got.vi.voltage))
        matches.append(abs(coaxial_tem_reference_plane_s11(
            got.vi.voltage, got.vi.current, eta * np.log(outer / inner) / (2 * np.pi))))
    assert np.ptp(voltages) < 1e-9
    assert max(matches) < {2: 1e-2, 4: 2e-3}[cells]


def test_cartesian_plane_vi_covers_the_gap_when_no_node_lies_on_a_conductor():
    import numpy as np

    eta, inner, outer, d = 376.730313668, 1.1e-3, 4.15e-3, 0.25e-3
    axis = np.arange(-20, 21) * d
    eu, ev = _tem_plane(axis, axis, inner, outer)
    got = coaxial_tem_reference_plane_vi_from_cartesian_plane(
        axis, axis, eu, ev, -ev / eta, eu / eta, center_u_m=0.0, center_v_m=0.0,
        inner_radius=inner, outer_radius=outer, eps_r=1.0)
    assert abs(got.vi.voltage) == pytest.approx(1.0, abs=5e-3)


def test_one_sample_in_the_gap_gives_the_whole_voltage_and_none_is_refused():
    import numpy as np

    axis = np.arange(-8, 9) * .5e-3
    eu, ev = _tem_plane(axis, axis, 1.2e-3, 1.8e-3)

    def read(inner, outer):
        return coaxial_tem_reference_plane_vi_from_cartesian_plane(
            axis, axis, eu, ev, -ev, eu, center_u_m=0.0, center_v_m=0.0,
            inner_radius=inner, outer_radius=outer, eps_r=1.0)

    assert abs(read(1.2e-3, 1.8e-3).vi.voltage) == pytest.approx(1.0, rel=1e-12)
    with pytest.raises(ValueError, match="no sample of the plane lies in the coax gap"):
        read(1.6e-3, 1.9e-3)


@pytest.mark.parametrize("widths,node", [
    (None, 16),
    ([.5, .4, .3, .4] + [.5] * 24 + [.4, .3, .4, .5], 16),
], ids=["uniform", "graded"])
def test_a_matched_wave_on_the_built_line_reads_no_reflection(widths, node):
    """The mode of the line as the cells fill it: 1 V, the current of its own impedance, on 0.5 mm cells."""
    import numpy as np

    from rfx.grid import Grid
    from rfx.model.coax_mesh import feed_mesh
    from rfx.model.coax_stamp import _coaxial_tem_edge_profile, coaxial_built_line_impedance
    from rfx.sources.coaxial_port import extract_coaxial_plane_vi_from_dft

    d, eta, inner, outer = .5e-3, 376.730313668, .8e-3, 3.2e-3
    if widths is None:
        grid = Grid(freq_max=1e9, domain=(16e-3, 16e-3, 2e-3), dx=d, cpml_layers=0)
        centre = node * d
    else:
        cells = np.array(widths) * 1e-3
        sim = Simulation(freq_max=1e9, domain=(cells.sum(), cells.sum(), 2e-3), dx=d, boundary="pec",
                         dx_profile=cells, dy_profile=cells)
        grid, centre = sim._build_nonuniform_grid(), float(cells[:node].sum())
    port = CoaxialPort(position=(centre, centre, 0.0), face="bottom", pin_length=d,
                       pin_radius=inner, outer_radius=outer, impedance=50., excitation=None)
    mesh = feed_mesh(grid, port)
    ex, ey = _coaxial_tem_edge_profile(mesh, port, 0, outer)
    planes = dict(ex_dft=ex, ey_dft=ey, hx_dft=-ey / eta, hy_dft=ex / eta)
    got = extract_coaxial_plane_vi_from_dft(grid=grid, port=port, plane_axial_index=1, eps_r=1.0, **planes)
    assert got.vi.voltage == pytest.approx(1.0, rel=1e-6)
    assert abs(coaxial_tem_reference_plane_s11(
        got.vi.voltage, got.vi.current, coaxial_built_line_impedance(mesh, ex, ey, 1.0))) < 5e-3
    with pytest.raises(ValueError, match="identical shapes"):
        extract_coaxial_plane_vi_from_dft(
            grid=grid, port=port, plane_axial_index=1, eps_r=1.0, **dict(planes, ex_dft=np.stack([ex, ex])))


def test_graded_coax_gap_voltage_uses_each_ex_edge_length():
    import numpy as np

    from rfx.model.coax_mesh import feed_mesh
    from rfx.model.coax_stamp import coax_conductor_cells
    from rfx.sources.coaxial_port import coaxial_line_plane_voltage_jnp, extract_coaxial_plane_vi_from_dft

    widths = np.full(32, .5e-3)
    widths[19:21] = .7e-3
    sim = Simulation(freq_max=1e9, domain=(widths.sum(), 16e-3, 2e-3),
                     dx=.5e-3, dx_profile=widths, boundary="pec")
    grid = sim._build_nonuniform_grid()
    port = CoaxialPort(position=(8e-3, 8e-3, 0.), face="bottom", pin_length=.5e-3,
                       pin_radius=.8e-3, outer_radius=3.2e-3, impedance=50., excitation=None)
    ex = np.zeros((2, *grid.shape[:2]))
    ex[0, 19, 16] = ex[1, 18, 16] = 1000.
    zeros = np.zeros_like(ex)
    read = extract_coaxial_plane_vi_from_dft(
        grid=grid, port=port, plane_axial_index=1, ex_dft=ex, ey_dft=zeros, hx_dft=zeros, hy_dft=zeros)
    np.testing.assert_allclose(read.vi.voltage, [.7, .5])

    mesh = feed_mesh(grid, port)
    metal = coax_conductor_cells(mesh, port, port.outer_radius)
    voltage = coaxial_line_plane_voltage_jnp(
        mesh, ex, center_xy=port.position[:2], pin_radius=port.pin_radius, outer_radius=port.outer_radius,
        pec_cell_mask=np.broadcast_to(metal[:, :, None], grid.shape), plane_index=1)
    np.testing.assert_allclose(voltage, [.7, .5])


def test_coaxial_tem_reference_plane_vi_validates_sampling_geometry():
    import numpy as np

    radial_positions = np.asarray([SMA_PIN_RADIUS, SMA_OUTER_RADIUS])
    e_radial = np.ones((1, 2))
    h_phi = np.ones((1, 4))

    with pytest.raises(ValueError, match="strictly increasing"):
        coaxial_tem_reference_plane_vi(
            radial_positions[::-1],
            e_radial,
            h_phi,
            h_sample_radius_m=1.0e-3,
            inner_radius=SMA_PIN_RADIUS,
            outer_radius=SMA_OUTER_RADIUS,
        )


@pytest.mark.parametrize("face,axis,sign,component", [
    ("left", "x", 1, "ex"), ("right", "x", -1, "ex"),
    ("back", "y", 1, "ey"), ("front", "y", -1, "ey"),
    ("bottom", "z", 1, "ez"), ("top", "z", -1, "ez"),
])
def test_face_pin_geometry_points_inward(face, axis, sign, component):
    from rfx.model.coax_stamp import _coaxial_port_geometry

    sim = Simulation(freq_max=8e9, domain=(.02, .02, .02), dx=.001, boundary="pec")
    sim.add_coaxial_port((.01, .01, .01), face=face, pin_length=.003)
    result = _coaxial_port_geometry(sim._build_grid(), sim._coaxial_ports[0])
    assert result[:3] == (axis, sign, component)
    expected = [.01, .01, .01]
    expected["xyz".index(axis)] += sign * .003
    assert result[4] == pytest.approx(expected)
