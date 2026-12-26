"""The drive and conserved-energy stop must use the same 2-D polarization."""

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.core.yee import init_materials
from rfx.simulation import MagneticSourceSpec, SourceSpec, run


def _line(mode):
    return Simulation(freq_max=7e9, domain=(.1, .012, .001), dx=.001, cpml_layers=10,
                      mode=mode, boundary=dict(x="cpml", y="periodic",
                                               z="pmc" if mode == "2d_tez" else "pec"))


def _solve(sim, route, steps=4):
    if route == "run":
        return sim.run(n_steps=steps, compute_s_params=False, skip_preflight=True)
    return sim.forward(n_steps=steps, checkpoint=False, skip_preflight=True)


@pytest.mark.parametrize("mode,kwargs,remedy", [
    ("2d_tez", {}, "polarization='ey'"),
    ("2d_tez", {"polarization": "ez"}, "polarization='ey'"),
    ("2d_tmz", {"polarization": "ey"}, "polarization='ez'"),
    ("2d_tez", {"polarization": "ey", "angle_deg": 20.}, "variation along z"),
])
def test_conflicting_plane_wave(mode, kwargs, remedy):
    sim = _line(mode)
    sim.add_tfsf_source(f0=4e9, bandwidth=.4, **kwargs)
    sim.add_vector_probe((.05, .006, 0.))
    assert any(issue.severity == "error" and issue.code == "source_mode_conflict"
               and remedy in str(issue) for issue in sim.preflight())
    for route in ("run", "forward"):
        with pytest.raises(ValueError, match=remedy):
            _solve(sim, route)


@pytest.mark.parametrize("mode,kwargs,live,absent", [
    ("2d_tez", {"polarization": "ey"}, [1, 5], [2, 3, 4]),
    ("2d_tmz", {}, [2, 4], [0, 1, 5]),
])
def test_normal_plane_drives_only_its_mode(mode, kwargs, live, absent):
    sim = _line(mode)
    sim.add_tfsf_source(f0=4e9, bandwidth=.9, **kwargs)
    sim.add_vector_probe((.05, .006, 0.))
    assert not any(i.severity == "error" for i in sim.preflight())
    record = np.asarray(_solve(sim, "run", 1100).time_series)
    np.testing.assert_array_equal(record, _solve(sim, "forward", 1100).time_series)
    assert np.all(np.isfinite(record))
    assert np.all(np.max(np.abs(record[:, live]), axis=0) > 0)
    assert not np.any(record[:, absent])


@pytest.mark.parametrize("mode,component", [("2d_tmz", "ex"), ("2d_tmz", "ey"), ("2d_tez", "ez")])
@pytest.mark.parametrize("kind", ["source", "port"])
def test_orthogonal_current_refused(mode, component, kind):
    sim = _line(mode)
    position = (.05, .006, 0.)
    if kind == "source":
        sim.add_source(position, component, amplitude_kind="current")
    else:
        sim.add_port(position, component, impedance=50.)
    assert any(i.code == "source_mode_conflict" for i in sim.preflight())
    for route in ("run", "forward"):
        with pytest.raises(ValueError, match=f"drives {component}.*{mode}"):
            _solve(sim, route)


def test_energy_stop_cannot_ignore_a_second_polarization():
    sim = _line("2d_tez")
    sim.add_source((.02, .006, 0.), "ey", amplitude_kind="field")
    sim.add_source((.05, .006, 0.), "ez", amplitude_kind="field")
    with pytest.raises(ValueError, match="drives ez.*2d_tez"):
        sim.run(until_decay=1e-4, decay_max_steps=700, skip_preflight=True)


def test_passive_port_is_checked_when_selected_as_a_drive():
    from rfx.probes.sparam_driver import compute_lumped_wire_s_matrix_via_scan

    sim = _line("2d_tez")
    sim.add_port((.05, .006, 0.), "ez", impedance=50., excite=False)
    sim.add_probe((.04, .006, 0.), "ez")
    assert not any(i.code == "source_mode_conflict" for i in sim.preflight())
    assert not np.any(_solve(sim, "run").time_series)
    with pytest.raises(ValueError, match="drives ez.*2d_tez"):
        compute_lumped_wire_s_matrix_via_scan(sim, np.array([4e9]), n_steps=100,
                                              skip_preflight=True)


@pytest.mark.parametrize("magnetic", [False, True])
def test_direct_uniform_drive(magnetic):
    grid = _line("2d_tez")._build_grid()
    cell = grid.position_to_index((.05, .006, 0.))
    kwargs = ({"mag_sources": [MagneticSourceSpec(*cell, "hx", jnp.ones(2))]} if magnetic else
              {"sources": [SourceSpec(*cell, "ez", jnp.ones(2))]})
    with pytest.raises(ValueError, match="2d_tez"):
        run(grid, init_materials(grid.shape), 2, **kwargs)


@pytest.mark.parametrize("wire", [False, True])
def test_eager_drive_column_respects_mode(wire):
    from rfx.grid import Grid
    from rfx.probes.probes import extract_s_matrix, extract_s_matrix_wire
    from rfx.sources.sources import GaussianPulse, LumpedPort, WirePort

    grid = Grid(freq_max=12e9, domain=(.016, .016, .001), dx=.001,
                cpml_layers=0, mode="2d_tmz")
    start = (.008, .006, 0.)
    pulse = GaussianPulse(f0=5e9, bandwidth=.8)
    port = (WirePort(start, (.008, .009, 0.), "ey", 50., pulse) if wire else
            LumpedPort(start, "ey", 50., pulse))
    extract = extract_s_matrix_wire if wire else extract_s_matrix
    with pytest.raises(ValueError, match="drives ey.*2d_tmz"):
        extract(grid, init_materials(grid.shape), [port], jnp.array([5e9]), 2)


def test_floquet_checks_the_launched_component():
    sim = Simulation(freq_max=10e9, domain=(.04, .012, .001), dx=.001,
                     mode="2d_tmz", boundary="cpml")
    sim.add_floquet_port(.012, axis="x", f0=5e9, polarization="te")
    with pytest.raises(ValueError, match="Floquet port drives ey.*2d_tmz"):
        _solve(sim, "run")


@pytest.mark.parametrize("mode,amplitude", [("2d_tez", 1.), ("2d_tez", 0.), ("2d_tmz", 1.)])
def test_guide_checks_the_driven_profile(mode, amplitude):
    from rfx.grid import Grid
    from rfx.sources.waveguide_port import WaveguidePort, init_waveguide_port

    grid = Grid(freq_max=12e9, domain=(.12, .04, .002), dx=.002,
                cpml_layers=10, cpml_axes="x", mode=mode)
    port = WaveguidePort(x_index=15, y_slice=(0, grid.ny - 1), z_slice=(0, 1),
                         a=(grid.ny - 1) * grid.dx, b=grid.dx, mode=(1, 0))
    cfg = init_waveguide_port(port, grid.dx, jnp.array([6e9]), f0=6e9,
                              amplitude=amplitude, grid=grid, dft_total_steps=16)

    def launch():
        return run(grid, init_materials(grid.shape), 2, boundary="cpml",
                   cpml_axes="x", pec_axes="y", waveguide_ports=[cfg])

    if mode == "2d_tez" and amplitude:
        with pytest.raises(ValueError, match="Waveguide port drives ez.*2d_tez"):
            launch()
    else:
        result = launch()
        assert np.all(np.isfinite(result.state.ez))
        assert bool(np.any(result.state.ez)) == bool(amplitude)
