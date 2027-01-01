"""The mixed calculator's record check reads one voltage per ladder plane and one current per microstrip port."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec


HEIGHT = 254e-6
FREQS = np.linspace(1e9, 4e9, 4)


def board(*, feed="wire", foil_cells=0, line_ports=1, cells=3, width_y=3e-3):
    dx = HEIGHT / cells
    lx, y = 8e-3, width_y / 2
    trace = 7 * HEIGHT / 3
    sim = Simulation(freq_max=5e9, domain=(lx, width_y, 754e-6), dx=dx, cpml_layers=8, snap="declared",
                     boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary(lo="pec", hi="cpml")))
    sim.add_material("sub", eps_r=3.66)
    sim.add(Box((0, 0, 0), (lx, width_y, HEIGHT)), material="sub")
    sim.add(Box((0, y - trace / 2, HEIGHT), (lx, y + trace / 2, HEIGHT + foil_cells * dx)), material="pec")
    line = dict(width=trace, height=HEIGHT, impedance=50., n_probe_offset=10,
                waveform=GaussianPulse(f0=2.5e9, bandwidth=.5))
    sim.add_port(position=(2e-3 if line_ports == 1 else 4e-3, y, 0), component="ez", impedance=50.,
                 extent=HEIGHT if feed == "wire" else None, terminates=sim._geometry[-1].shape)
    if line_ports == 1:
        sim.add_msl_port(position=(5.5e-3, y, 0), direction="-x", n_probe_spacing=4, **line)
    else:
        sim.add_msl_port(position=(1.2e-3, y, 0), direction="+x", n_probe_spacing=2, **line)
        sim.add_msl_port(position=(6.8e-3, y, 0), direction="-x", n_probe_spacing=2, **line)
    return sim


def solve(monkeypatch, sim, n_steps, *, keep_planes=False):
    """The drives' raw results, the channels the record check scored, and the spans of the stored-plane sums."""
    import rfx.sources.waveguide_port as scorer
    from rfx.sparams import _mixed_stages as stages

    drives, scored, spans = [], [], {}
    forward, score = Simulation._forward_from_materials, scorer.settling_db_from_named_records
    owners = stages._mixed_line_owners

    def run(self, *args, **kwargs):
        if keep_planes:
            self._time_recorded_dft_planes = {entry.name for entry in self._dft_planes}
        drives.append(forward(self, *args, **kwargs))
        return drives[-1]

    def witness(channels, **kwargs):
        channels = list(channels)
        scored.append(dict(channels))
        return score(channels, **kwargs)

    def line_owners(entries, freqs, grid, stencils, metas, probe_xs, trace):
        spans.update(entries=entries, grid=grid, stencils=stencils, metas=metas, probe_xs=probe_xs, trace=trace)
        return owners(entries, freqs, grid, stencils, metas, probe_xs, trace)

    with monkeypatch.context() as patch:
        patch.setattr(Simulation, "_forward_from_materials", run)
        patch.setattr(scorer, "settling_db_from_named_records", witness)
        patch.setattr(stages, "_mixed_line_owners", line_owners)
        sim.compute_mixed_s_matrix(freqs=FREQS, n_steps=n_steps, skip_preflight=True,
                                   magnitude_channel="wave", enforce_passivity=False)
    return drives, scored, spans


def stored_plane_channels(drive, number, spans):
    """Voltage and current summed after the run from whole planes kept at every step."""
    from rfx.measurement.sparam_assembly import _msl_cell_profile
    from rfx.sparams._tail_witness import msl_time_channels
    grid = spans["grid"]
    names = [f"_mixed_run{number}_p{p}" for p in range(len(spans["entries"]))]
    return dict(msl_time_channels(
        drive["dft_time_records"],
        [[f"{name}_ez{q}" for q in range(len(xs))] for name, xs in zip(names, spans["probe_xs"])],
        [[(f"{name}_{h}_left", f"{name}_{h}") for h in ("hy", "hz")] for name in names],
        spans["stencils"],
        [{**meta, "dy_arr": _msl_cell_profile(grid, "y", grid.ny)} for meta in spans["metas"]],
        spans["trace"], _msl_cell_profile(grid, "z", grid.nz), [entry.direction for entry in spans["entries"]]))


@pytest.mark.parametrize("scene,n_steps", [
    (dict(), 200), (dict(feed="lumped"), 300), (dict(foil_cells=2, line_ports=2), 200)])
def test_step_samples_equal_the_sums_over_stored_planes(monkeypatch, scene, n_steps):
    drives, scored, spans = solve(monkeypatch, board(**scene), n_steps, keep_planes=True)
    assert len(drives) == len(scored) == 1 + scene.get("line_ports", 1)
    for number, (drive, channels) in enumerate(zip(drives, scored)):
        expected = stored_plane_channels(drive, number, spans)
        assert {name for name in channels if name.startswith("msl")} == set(expected)
        for name, stored in expected.items():
            sampled = channels[name]
            assert sampled.shape == stored.shape == (n_steps, len(spans["probe_xs"][0]) + 1)
            peak = np.abs(stored).max(axis=0)
            assert np.all(peak > 0)
            worst = np.abs(sampled - stored).max(axis=0)
            assert np.all(worst <= 9 * np.spacing(peak.astype(np.float32))), (name, worst / peak)


def test_stored_values_per_step_do_not_grow_with_the_plane(monkeypatch):
    for scene in (dict(), dict(width_y=5e-3, cells=4)):
        drives, _, spans = solve(monkeypatch, board(**scene), 12)
        for drive in drives:
            assert drive["dft_time_records"] == {}
            record, = (r for r in drive["sparam_time_records"] if r.kind == "msl")
            assert record.samples.shape == (12, len(spans["probe_xs"][0]) + 1)


def test_line_records_leave_the_gradient_of_a_frequency_plane_unchanged():
    from rfx.core.yee import init_materials
    from rfx.grid import Grid
    from rfx.measurement.calculator_plan import calculator_plan
    from rfx.measurement.ports import msl_voltage_owner
    from rfx.probes.probes import init_dft_plane_probe
    from rfx.simulation import make_source, run

    n_steps = 60
    grid = Grid(freq_max=10e9, domain=(.012, .012, .012), dx=1e-3, cpml_layers=0)
    source = make_source(grid, (.004, .006, .006), "ez", GaussianPulse(f0=5e9, bandwidth=.8), n_steps)
    plane = init_dft_plane_probe(axis=0, index=8, component="ez", freqs=jnp.array([4e9, 6e9]),
                                 grid_shape=grid.shape, dft_total_steps=n_steps)
    line = msl_voltage_owner(port_id=0, voltage_indices=[7, 8], centre=6, ground=4, trace=8,
                             cells_z=np.asarray(grid.cells(2)), frequencies=plane.freqs)

    def power(scale, owners):
        materials = init_materials(grid.shape)
        materials = materials._replace(eps_r=materials.eps_r * scale)
        plan = calculator_plan(grid, n_steps, probes=(), planes=(plane,), extra_owners=owners)
        result = run(grid, materials, n_steps, boundary="pec", sources=[source], dft_planes=[plane],
                     measurement=plan, checkpoint=True)
        return jnp.sum(jnp.abs(result.dft_planes[0].accumulator) ** 2), result.sparam_time_records

    (value, records), slope = jax.value_and_grad(power, has_aux=True)(jnp.float32(1.5), (line,))
    (plain, none), plain_slope = jax.value_and_grad(power, has_aux=True)(jnp.float32(1.5), ())
    assert records[0].samples.shape == (n_steps, 2) and np.abs(records[0].samples).max() > 0
    assert none == ()
    assert slope != 0 and value == plain and slope == plain_slope
