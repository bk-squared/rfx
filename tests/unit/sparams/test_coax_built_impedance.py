"""The impedance of a coaxial line: that of the mesh's stairs, that of the fields, and the S-parameters' reference."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import label

from rfx.api import Simulation
from rfx.boundaries.pec import realized_pec_edge_masks
from rfx.sources.coax_impedance import coaxial_built_line_impedance
from rfx.sources.coaxial_port import (
    _coaxial_tem_edge_profile, stamp_coaxial_line,
)
from tests.unit.autodiff.test_coax_two_port_ad import _build_small_two_port_sim


def _section(h, *, small=False):
    """The main fixture has the declared SMA grid and stamped mask."""
    scale = 0.25 if small else 1.0
    sim = Simulation(freq_max=10e9, domain=(0.008 * scale, 0.008 * scale,
                                          8 * h if small else 0.060), dx=h)
    sim.add_coaxial_port((0.004 * scale, 0.004 * scale, 4 * h),
                        pin_radius=0.000635 * scale, outer_radius=0.002055 * scale)
    grid = sim._build_grid()
    port = sim._coaxial_ports[0]
    materials, _, _ = sim._build_materials(grid)
    k = grid.pad_z_lo + 3
    _, shell, cells = stamp_coaxial_line(
        grid, materials, center_xy=port.position[:2], z_lo_index=k - 1,
        z_hi_index=k + 1, pin_radius=port.pin_radius,
        outer_radius=port.outer_radius, shell_thickness_m=0.001 * scale)
    ex, ey = _coaxial_tem_edge_profile(grid, port, k, shell, cells)
    return grid, port, k, cells, ex, ey


def _jacobi_energy_impedance(grid, port, k, cells):
    """Stored electrostatic energy is per metre (h cancels for square edge areas)."""
    mx, my, _ = [np.asarray(m)[:, :, k] for m in realized_pec_edge_masks(cells)]
    metal = mx | my
    metal[1:] |= mx[:-1]
    metal[:, 1:] |= my[:, :-1]
    components, _ = label(metal)
    centre = grid.position_to_index(port.position)[:2]
    pin = components == components[centre]
    assert components[centre] != 0
    phi = pin.astype(float)
    free = ~metal
    for _ in range(20000):
        neighbours = np.zeros_like(phi)
        degree = np.zeros_like(phi)
        neighbours[1:] += phi[:-1]
        neighbours[:-1] += phi[1:]
        neighbours[:, 1:] += phi[:, :-1]
        neighbours[:, :-1] += phi[:, 1:]
        degree[1:] += 1
        degree[:-1] += 1
        degree[:, 1:] += 1
        degree[:, :-1] += 1
        updated = phi.copy()
        updated[free] = (neighbours / degree)[free]
        delta = np.max(np.abs(updated - phi))
        phi = updated
        if delta < 1e-12:
            break
    else:
        pytest.fail("independent Jacobi potential did not converge")
    energy = 0.5 * 8.8541878128e-12 * 2.1 * (
        np.square(np.diff(phi, axis=0)).sum()
        + np.square(np.diff(phi, axis=1)).sum())
    return np.sqrt(2.1) / (299792458.0 * 2 * energy)


def _capture_independent_source_impedances(monkeypatch):
    import rfx.sources.coaxial_port as source

    build = source.build_coaxial_tem_plane_source_specs
    references = []

    def capture(**kwargs):
        port = kwargs["port"]
        built = _jacobi_energy_impedance(
            kwargs["grid"], port, kwargs["plane_axial_index"],
            kwargs["pec_cell_mask"])
        closed = (np.log(port.outer_radius / port.pin_radius)
                  * np.sqrt(4e-7 * np.pi / 8.8541878128e-12)
                  / (2 * np.pi * np.sqrt(2.1)))
        references.append((built, closed, kwargs["impedance_scale"]))
        return build(**kwargs)

    monkeypatch.setattr(source, "build_coaxial_tem_plane_source_specs", capture)
    return references


def test_sma_built_impedance_against_independent_laplace():
    grid, port, k, cells, ex, ey = _section(0.0004)
    expected = _jacobi_energy_impedance(grid, port, k, cells)
    actual = coaxial_built_line_impedance(grid, ex, ey, 2.1)
    print(f"SMA built Z={actual:.12f}, independent Jacobi Z={expected:.12f}")
    assert actual == pytest.approx(expected, rel=1e-4)
    assert actual == pytest.approx(31.995, abs=1e-3)


def test_small_coax_refinement_approaches_closed_form():
    values = []
    for h in (0.0001, 0.00005, 0.000025):
        grid, _, _, _, ex, ey = _section(h, small=True)
        values.append(coaxial_built_line_impedance(grid, ex, ey, 2.1))
    closed = np.sqrt(4e-7 * np.pi / (8.8541878128e-12 * 2.1)) * np.log(2.055 / 0.635) / (2 * np.pi)
    errors = np.abs(np.asarray(values) - closed)
    print(f"small coax Z={values}; closed={closed:.12f}; errors={errors.tolist()}")
    assert errors[2] < errors[1] < errors[0]


def test_fields_on_a_coarse_line_have_the_drawn_impedance():
    """V^2 - (Z I)^2 is the same at every plane of a lossless line, whatever reflects at its ends.

    One radial electric field and the magnetic field around it, at six planes, give their ratio without any
    reading of the port (the magnetic field is recorded half a step before the electric one); the electrostatics of the staircase gives the line's impedance at the fill's own ratio.
    At 0.4 mm the stairs alone make a line of 32 ohm.
    """
    h, zr, n = 0.0004, 0.004, 22
    sim = Simulation(freq_max=16e9, domain=(n * h, n * h, 112 * h), dx=h, cpml_layers=6, boundary="cpml")
    c, r = n / 2 * h, 3 * h
    sim.add_coaxial_port((c, c, zr), face="top", pin_length=0.0, impedance=50.0)
    planes = [zr + round(d / h) * h for d in (0.004, 0.006, 0.008, 0.010, 0.012, 0.014)]
    for z in planes:
        for component, at in (("ex", z), ("hy", z - h / 2), ("hy", z + h / 2)):
            sim.add_probe((c + r + h / 2, c, at), component)
    dt = float(sim._build_grid().dt)
    series = np.asarray(sim.run(n_steps=int(2.6e-9 / dt), skip_preflight=True).time_series, float)
    series = series.reshape(-1, len(planes), 3)
    freqs = np.linspace(3e9, 14e9, 12)
    kernel = np.exp(-2j * np.pi * freqs[:, None] * np.arange(len(series)) * dt)
    beta = 2 * np.pi * freqs * np.sqrt(2.1) / 299792458.0
    e = kernel @ series[:, :, 0]
    half = np.exp(1j * np.pi * freqs * dt) / np.cos(beta * h / 2)
    m = (kernel @ (series[:, :, 1] + series[:, :, 2])) / 2 * half[:, None]
    e2, m2 = (q**2 - (q**2).mean(1, keepdims=True) for q in (e, m))
    ratio = np.sqrt((e2 * m2.conj()).sum(1) / (np.abs(m2)**2).sum(1))
    grid, port, k, cells, _, _ = _section(h)
    built = _jacobi_energy_impedance(grid, port, k, cells)
    line = ratio * built * np.sqrt(2.1) / 376.730313668
    drawn = 376.730313668 / np.sqrt(2.1) * np.log(2.055 / 0.635) / (2 * np.pi)
    print(f"stairs {built:.3f} ohm, fields {np.round(line, 3)}, drawn {drawn:.3f}")
    assert built < 0.7 * drawn
    np.testing.assert_allclose(line, drawn, rtol=3e-3)


def test_two_port_reads_against_the_drawn_line_impedance(monkeypatch):
    import rfx.simulation as runner
    import rfx.sources.coaxial_port as source
    import rfx.sparams.coax as lane

    native = np.zeros((2, 2, 3), dtype=complex)
    t = np.exp(-1j * np.array([0.4, 0.8, 1.2]))
    native[0, 1] = native[1, 0] = t

    def run(grid, materials, n_steps, **kw):
        return SimpleNamespace(
            dft_planes=[SimpleNamespace(accumulator=np.zeros(3, complex))
                        for _ in kw["dft_planes"]],
            time_series=np.full((n_steps, len(kw["probes"])), 1e-6), dt=grid.dt)

    def assemble(**kw):
        return native.copy(), np.ones(3), np.zeros((2, 2, 3)), np.zeros((2, 2, 3)), np.zeros((2, 2, 3), complex)

    monkeypatch.setattr(runner, "run", run)
    monkeypatch.setattr(source, "coaxial_line_plane_voltage", lambda *a, **kw: np.zeros(3, complex))
    monkeypatch.setattr(lane, "_assemble_coaxial_two_port_from_voltages", assemble)
    references = _capture_independent_source_impedances(monkeypatch)
    result = _build_small_two_port_sim().compute_coaxial_two_port(
        n_steps=10, freqs=np.array([6e9, 8e9, 10e9]), probe_count=12)
    assert np.all(result.reference_impedances == 50)
    np.testing.assert_allclose(result.line_impedances[0], result.line_impedances[1])
    assert len(references) == 2
    built, closed, scale = np.asarray(references).T
    np.testing.assert_allclose(result.line_impedances, closed, rtol=1e-6, atol=0)
    np.testing.assert_allclose(scale * built, closed, rtol=1e-4, atol=0)
    assert np.all(np.abs(built - closed) / closed > 0.01)
    rho = (50 - result.line_impedances[0]) / (50 + result.line_impedances[0])
    expected = rho * (t * t - 1) / (1 - rho * rho * t * t)
    np.testing.assert_allclose(result.s_params[0, 0], expected, rtol=1e-12, atol=1e-12)


def test_each_port_keeps_its_own_built_impedance():
    from rfx.sparams._port_reference import coax_two_port_line_waves
    native = np.ones((2, 2, 1), complex)
    actual, z = coax_two_port_line_waves(
        native, None, None, (40.0, 45.0), center_xy=None,
        pin_radius=None, outer_radius=None, ladders=((), ()))
    np.testing.assert_array_equal(z, [40, 45])
    assert actual[1, 0, 0] == pytest.approx(np.sqrt(40 / 45))
    assert actual[0, 1, 0] == pytest.approx(np.sqrt(45 / 40))
