"""A wire port declared without ``radius`` is reported once per preflight.

``add_port(..., extent=l)`` with ``radius=None`` is a filament of the
lattice's own radius, about 0.20 d (d the transverse cell). Its series
inductance against a wire of fixed radius a is (mu0 l / 2 pi) ln(0.20 d / a),
so each halving of d adds omega (mu0 l / 2 pi) ln 2 of reactance: about
5.05 ohm at 5.8 GHz for a 1 mm port, and S never converges with the mesh.

Expected values here are written from the formula with literals; the
check's own helpers are not called to produce them.
"""

from __future__ import annotations

import math
import re
import warnings

import numpy as np
import pytest

from rfx import GaussianPulse, Simulation

MM = 1e-3
CODE = "wire_port_no_radius"


def _dX_literal(f_c: float, length: float) -> float:
    VACUUM_PERMEABILITY_H_PER_M = 1.25663706212e-6
    return 2 * math.pi * f_c * (VACUUM_PERMEABILITY_H_PER_M * length / (2 * math.pi)) * math.log(2)


def _uniform():
    sim = Simulation(freq_max=11.6e9, domain=(6 * MM, 6 * MM, 6 * MM),
                     dx=0.25 * MM, boundary="cpml", cpml_layers=8)
    return sim


def _findings(sim):
    return [i for i in sim.preflight() if i.code == CODE]


def _port_line(text: str, index: int) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip().startswith(f"port {index} (")]
    assert len(lines) == 1, text
    return lines[0]


def _dX_of(line: str) -> str:
    m = re.search(r"dX per mesh halving = ([0-9.eE+-]+) ohm", line)
    assert m, line
    return m.group(1)


def test_one_mm_wire_port_without_radius_reports_dX_per_halving():
    sim = _uniform()
    sim.add_port((3 * MM, 2.5 * MM, 3 * MM), "ey", extent=1 * MM,
                 waveform=GaussianPulse(f0=5.8e9, bandwidth=0.8))
    found = _findings(sim)
    assert len(found) == 1
    issue = found[0]
    assert issue.severity == "warning"
    line = _port_line(str(issue), 0)
    expected = _dX_literal(5.8e9, 1e-3)
    assert abs(expected - 5.0519) < 1e-3
    assert _dX_of(line) == f"{expected:.3g}"
    assert "l = 1mm" in line
    assert "d = 250µm (x) x 250µm (z)" in line
    assert "f_c = 5.8GHz (the f0 of the port's pulse)" in line
    assert "does not converge" in str(issue)


def test_wire_port_warning_distinguishes_lower_bound_from_observed_value():
    sim = _uniform()
    sim.add_port((3 * MM, 2.5 * MM, 3 * MM), "ey", extent=1 * MM,
                 waveform=GaussianPulse(f0=5.8e9, bandwidth=0.8))
    found = _findings(sim)
    assert len(found) == 1
    text = str(found[0])
    assert "a lower bound" in text
    assert "not a bound" in text


def test_the_remedy_names_the_arm_as_well_as_the_pin():
    from rfx import PolylineWire

    sim = _uniform()
    sim.add(PolylineWire(((3 * MM, 1 * MM, 3 * MM), (3 * MM, 2.5 * MM, 3 * MM)), radius=0.), material="pec")
    sim.add_port((3 * MM, 2.5 * MM, 3 * MM), "ey", extent=1 * MM,
                 waveform=GaussianPulse(f0=5.8e9, bandwidth=0.8))
    found, = _findings(sim)
    assert "PolylineWire arm joined to it its physical radius as well" in str(found)


def test_wire_port_with_radius_reports_nothing():
    sim = _uniform()
    sim.add_port((3 * MM, 2.5 * MM, 3 * MM), "ey", extent=1 * MM,
                 radius=0.02 * MM, waveform=GaussianPulse(f0=5.8e9, bandwidth=0.8))
    assert _findings(sim) == []


def test_single_cell_lumped_port_reports_nothing():
    sim = _uniform()
    sim.add_port((3 * MM, 3 * MM, 3 * MM), "ey")
    assert _findings(sim) == []


def test_two_radius_less_ports_give_one_finding_naming_both():
    """The passive port has no pulse, so freq_max/2 = 5.8 GHz supplies its centre frequency."""
    sim = _uniform()
    sim.add_port((2 * MM, 2.5 * MM, 3 * MM), "ey", extent=1 * MM,
                 waveform=GaussianPulse(f0=5e9, bandwidth=0.8))
    sim.add_port((4 * MM, 2.5 * MM, 3 * MM), "ey", extent=1 * MM, excite=False)
    found = _findings(sim)
    assert len(found) == 1
    text = str(found[0])
    assert _dX_of(_port_line(text, 0)) == f"{_dX_literal(5e9, 1e-3):.3g}"
    line1 = _port_line(text, 1)
    assert "passive" in line1
    assert "f_c = 5.8GHz (freq_max/2" in line1
    assert _dX_of(line1) == f"{_dX_literal(5.8e9, 1e-3):.3g}"


def test_non_uniform_transverse_mesh_reads_d_at_the_port():
    """Transverse d is x and z at the port rather than the axial 0.25 mm or z's coarsest 0.5 mm."""
    dy_profile = np.full(24, 0.25 * MM)
    dz_profile = np.array([0.5] * 4 + [0.4] * 5 + [0.5] * 4) * MM
    sim = Simulation(freq_max=11.6e9, domain=(6 * MM, 6 * MM, 6 * MM),
                     dx=0.5 * MM, dy_profile=dy_profile, dz_profile=dz_profile,
                     boundary="pec", cpml_layers=0)
    sim.add_port((3 * MM, 2.5 * MM, 3 * MM), "ey", extent=1 * MM,
                 waveform=GaussianPulse(f0=5.8e9, bandwidth=0.8))
    found = _findings(sim)
    assert len(found) == 1
    line = _port_line(str(found[0]), 0)
    assert "d = 500µm (x) x 400µm (z)" in line, line
    assert "l = 1mm" in line, line
    assert _dX_of(line) == f"{_dX_literal(5.8e9, 1e-3):.3g}"


def test_run_reports_it():
    sim = _uniform()
    sim.add_port((3 * MM, 2.5 * MM, 3 * MM), "ey", extent=1 * MM,
                 waveform=GaussianPulse(f0=5.8e9, bandwidth=0.8))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim.run(n_steps=4)
    text = "\n".join(str(w.message) for w in caught)
    assert "Wire port without radius" in text


def test_dX_uses_the_realized_length_not_the_declared_extent():
    """An extent of 1.1 mm from y = 2.5 mm on 0.25 mm cells realizes four edges, l = 1 mm."""
    sim = _uniform()
    sim.add_port((3 * MM, 2.5 * MM, 3 * MM), "ey", extent=1.1 * MM,
                 waveform=GaussianPulse(f0=5.8e9, bandwidth=0.8))
    line = _port_line(str(_findings(sim)[0]), 0)
    assert "l = 1mm (declared extent 1.1mm)" in line
    assert _dX_of(line) == f"{_dX_literal(5.8e9, 1e-3):.3g}"


def test_an_extent_realized_as_one_edge_is_not_reported():
    """At l = d the term shrinks with the mesh like a single-cell port."""
    sim = _uniform()
    sim.add_port((3 * MM, 2.5 * MM, 3 * MM), "ey", extent=0.05 * MM,
                 waveform=GaussianPulse(f0=5.8e9, bandwidth=0.8))
    assert _findings(sim) == []


def test_an_extent_of_exactly_one_cell_is_reported():
    """The fixed physical length of 0.25 mm has a term that grows on refinement even though this mesh realizes it as one edge."""
    sim = _uniform()
    sim.add_port((3 * MM, 2.5 * MM, 3 * MM), "ey", extent=0.25 * MM,
                 waveform=GaussianPulse(f0=5.8e9, bandwidth=0.8))
    line = _port_line(str(_findings(sim)[0]), 0)
    assert _dX_of(line) == f"{_dX_literal(5.8e9, 0.25e-3):.3g}"


def test_remedy_finest_mesh_radius_is_admitted_on_the_whole_ladder():
    from rfx.sources.sources import setup_wire_port, wire_port_from_entry

    def scene(d, radius=None):
        sim = Simulation(freq_max=11.6e9, domain=(6 * MM,) * 3, dx=d,
                         boundary="pec", cpml_layers=0)
        sim.add_port((3 * MM, 2.5 * MM, 3 * MM), "ey", extent=1 * MM,
                     radius=radius, waveform=GaussianPulse(f0=5.8e9, bandwidth=0.8))
        return sim

    def build_port(d, radius):
        sim = scene(d, radius)
        grid = sim._build_realized_grid()
        materials = sim._assemble_materials(grid)[0]
        return setup_wire_port(grid, wire_port_from_entry(sim._ports[0]), materials)

    meshes = (0.5 * MM, 0.25 * MM)
    bounds = []
    for d, printed, expected in zip(meshes, ("100µm", "50µm"), (0.1 * MM, 0.05 * MM)):
        findings = _findings(scene(d))
        assert len(findings) == 1
        text = str(findings[0])
        assert ("at the finest transverse cell you will run "
                "(one fixed a then serves every coarser mesh; "
                "on this mesh 0.20*d = ") in text, text
        match = re.search(r"on this mesh 0\.20\*d = ([0-9.]+)µm\)", text)
        assert match, text
        assert match.group(0) == f"on this mesh 0.20*d = {printed})"
        bound = float(match.group(1)) * 1e-6
        assert bound == pytest.approx(expected)
        bounds.append(bound)

    for d in meshes:
        assert build_port(d, bounds[1]).mu_r_wire is not None
    for old_radius in (bounds[0], 0.09925 * MM):
        assert build_port(meshes[0], old_radius).mu_r_wire is not None
        with pytest.raises(ValueError, match="exceeds the supported bound"):
            build_port(meshes[1], old_radius)


def test_a_prepared_graded_run_names_the_port_pulse_centre():
    from rfx.resumable import prepare

    sim = Simulation(freq_max=15e9, domain=(6 * MM,) * 3, dx=MM, boundary="pec",
                     dz_profile=np.array([.9, 1.1, 1., 1., 1., 1.]) * MM)
    sim.add_port((3 * MM, 3 * MM, 2 * MM), "ez", extent=2 * MM, waveform=GaussianPulse(f0=3e9, bandwidth=0.8))
    sim.add_probe((4 * MM,) * 3, "ez")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prepare(sim, total_steps=20)
    texts = [str(w.message) for w in caught if "dX per mesh halving" in str(w.message)]
    assert texts
    assert all("f_c = 3GHz (the f0 of the port's pulse)" in text for text in texts)
