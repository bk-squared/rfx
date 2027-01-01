"""A strip centred on a PMC face is the half model of the whole strip.

Both models hold the same cells on one side of the centre line, so S and the
fields agree to float32 rounding at every step. No settled record is needed.
"""
import warnings

import numpy as np
import pytest

import rfx
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.errors import RfxRefusal, RfxUnsupported
from rfx.measurement.ports import build_msl_owners
from rfx.preflight.msl import msl_probe_clearance_for_port
from rfx.sources.msl_port import (
    msl_ampere_pair, msl_cross_section_span, msl_loop_current, msl_port_from_entry,
)

MM = 1e-3
FREQS = np.array([4e9, 8e9])
GRADED = [0.5, 0.4, 0.4, 0.3, 0.3, 0.4] + [0.5] * 8
PROBES = dict(n_probe_offset=4, n_probe_spacing=2)
FACE = {"lo": Boundary(lo="pmc", hi="cpml"), "hi": Boundary(lo="cpml", hi="pmc")}


def _line(wall, along="x", graded=False, port=None, wire=False, mode="laplace", probes=PROBES, length=16, height=1.0):
    half_width = sum(GRADED) if graded else 6.0
    centre = {"lo": 0.0, "hi": half_width, None: half_width}[wall]
    lo, hi = (0.0 if wall == "lo" else -np.inf), (0.0 if wall == "hi" else np.inf)

    def at(p, u, z):
        w = centre + u
        return tuple(v * MM for v in ((p, w, z) if along == "x" else (w, p, z)))

    def sheet(p0, p1, half):
        a, b = max(-half, lo), min(half, hi)
        return rfx.Box(at(p0, a, height), at(p1, b, height))

    size = half_width if wall else 2 * half_width
    faces = {along: "cpml", "y" if along == "x" else "x": FACE.get(wall, "cpml"),
             "z": Boundary(lo="pec", hi="cpml")}
    cells = {}
    if graded:
        outward = np.array(GRADED) * MM
        profile = {"lo": outward, "hi": outward[::-1], None: np.r_[outward[::-1], outward]}[wall]
        cells = {"dy_profile" if along == "x" else "dx_profile": profile}
    span = (length, size) if along == "x" else (size, length)
    sim = rfx.Simulation(
        domain=(span[0] * MM, span[1] * MM, 5 * MM), dx=0.5 * MM, freq_max=10e9, cpml_layers=6,
        snap="declared", boundary=BoundarySpec(**faces), **cells)
    sim.add_material("board", eps_r=4.4)
    sim.add(rfx.Box((0, 0, 0), (span[0] * MM, span[1] * MM, height * MM)), material="board")
    strip, stub = (1.3, 1.9) if graded else (1.0, 2.0)
    sim.add(sheet(2, length - 2, strip), material="pec")
    sim.add(sheet(length / 2 - 1, length / 2 + 1, stub), material="pec")
    offset, width = port or (0.0, 2 * strip)
    pulse = rfx.GaussianPulse(f0=6e9, bandwidth=0.9)
    ends = ((2, "+"),) if wire else ((2, "+"), (length - 2, "-"))
    for p, sign in ends:
        sim.add_msl_port(at(p, offset, 0.0), width=width * MM, height=height * MM, direction=sign + along,
                         impedance=50, waveform=pulse, mode=mode,
                         n_probes=3, **probes)
    if wire:
        sim.add_port(at(14, 0.0, 0.0), "ez", impedance=50, extent=1 * MM, waveform=pulse)
    sim.add_probe(at(8, 0.0, 0.5), "ez")
    return sim


def _quiet(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("along", ["x", "y"])
@pytest.mark.parametrize("wall", ["lo", "hi"])
def test_the_half_model_returns_the_s_matrix_of_the_whole_line(wall, along, graded):
    half, whole = (_quiet(lambda: _line(side, along, graded).compute_msl_s_matrix(n_steps=500, freqs=FREQS))
                   for side in (wall, None))
    assert np.abs(np.asarray(whole.S)).min() > 0.05
    assert half.wave_reader == whole.wave_reader == "mode_overlap", (half.wave_reader_reason, whole.wave_reader_reason)
    np.testing.assert_allclose(np.asarray(half.S), np.asarray(whole.S), rtol=0, atol=2e-5)
    np.testing.assert_allclose(np.asarray(half.Z0), np.asarray(whole.Z0), rtol=1e-4)
    np.testing.assert_allclose(half.modal_line_impedances, whole.modal_line_impedances, rtol=1e-6)


@pytest.mark.parametrize("wall,along", [("lo", "x"), ("hi", "y")])
def test_the_half_model_returns_the_derivative_of_the_whole_line(wall, along):
    """The board's permittivity enters the fields and the line's mode."""
    import jax
    import jax.numpy as jnp

    def slope(side):
        sim = _quiet(lambda: _line(side, along))
        grid = _quiet(sim._build_realized_grid)
        board = _quiet(lambda: sim._assemble_materials(grid, sheet_specs=[], pec_sheets=[], pec_wires=[]))[0].eps_r

        def power(scale):
            eps = jnp.where(board > 1, scale * board, board)
            s = sim.compute_msl_s_matrix(n_steps=300, freqs=FREQS, eps_override=eps, checkpoint_every=30).S
            return jnp.sum(jnp.abs(s[0, 0]) ** 2 + jnp.angle(s[1, 0]))

        return float(_quiet(lambda: jax.grad(power)(1.)))

    half, whole = slope(wall), slope(None)
    assert abs(whole) > 1e-2
    np.testing.assert_allclose(half, whole, rtol=1e-3)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("along", ["x", "y"])
@pytest.mark.parametrize("wall", ["lo", "hi"])
def test_automatic_probes_stand_where_the_whole_line_has_them(wall, along, graded):
    """The half trace is the port's own line, and the stub is the reflector to keep clear of."""
    cells, gaps = [], []
    for side in (wall, None):
        sim = _line(side, along, graded, probes={}, length=30, height=0.5)
        grid = _quiet(sim._build_realized_grid)
        entries = _quiet(lambda: sim._resolve_msl_probe_entries(grid))
        clear = [msl_probe_clearance_for_port(sim, entry, grid) for entry in entries]
        assert [c.status for c in clear] == ["satisfied"] * 2
        cells.append([(e.n_probe_offset, e.n_probe_spacing) for e in entries])
        gaps.append([c.deepest_gap_m for c in clear])
    assert cells[0] == cells[1]
    np.testing.assert_allclose(*gaps, rtol=1e-6)


@pytest.mark.parametrize("wall,graded", [("lo", False), ("hi", True)], ids=["uniform", "graded"])
def test_automatic_probes_return_the_s_matrix_of_the_whole_line(wall, graded):
    half, whole = (_quiet(lambda: _line(side, graded=graded, probes={}, height=0.5).compute_msl_s_matrix(
        n_steps=500, freqs=FREQS)) for side in (wall, None))
    assert np.abs(np.asarray(whole.S)).min() > 0.05
    np.testing.assert_allclose(np.asarray(half.S), np.asarray(whole.S), rtol=0, atol=2e-5)


@pytest.mark.parametrize("mode", ["laplace", "uniform"])
@pytest.mark.parametrize("wall", ["lo", "hi"])
def test_the_port_loads_and_drives_the_half_like_the_whole(wall, mode):
    half, whole = (np.asarray(_quiet(lambda: _line(side, mode=mode).run(n_steps=300)).time_series)[:, -1]
                   for side in (wall, None))
    np.testing.assert_allclose(half, whole, rtol=0, atol=1e-5 * np.abs(whole).max())


@pytest.mark.parametrize("wall", ["lo", "hi"])
def test_the_mixed_matrix_of_a_strip_and_a_wire_port_on_the_wall(wall):
    half, whole = (_quiet(lambda: _line(side, wire=True).compute_mixed_s_matrix(
        n_steps=500, freqs=FREQS, magnitude_channel="wave")) for side in (wall, None))
    np.testing.assert_allclose(np.asarray(half.S), np.asarray(whole.S), rtol=0, atol=2e-5)
    with pytest.raises(RfxRefusal, match="centred on a magnetic face"):
        _quiet(lambda: _line(wall, wire=True).compute_mixed_s_matrix(
            n_steps=20, freqs=FREQS, magnitude_channel="flux"))


@pytest.mark.parametrize("along", ["x", "y"])
@pytest.mark.parametrize("wall", ["lo", "hi"])
def test_the_measurement_plan_reads_the_same_current_as_the_calculator(wall, along):
    sim = _line(wall, along, graded=True)
    grid = _quiet(sim._build_realized_grid)
    owner = _quiet(lambda: build_msl_owners(sim, grid, frequencies=FREQS))[0]
    rng = np.random.default_rng(0)
    field = {c: rng.normal(size=grid.shape) for c in ("hx", "hy", "hz")}
    channel = [c for c in owner.channels if c.name == "I"][0]
    planned = sum(n.weight * field[n.component][n.i, n.j, n.k] for n in channel.nodes)
    port = msl_port_from_entry(sim._resolve_msl_probe_entries(grid)[0])
    span = msl_cross_section_span(grid, port)
    a, b = msl_ampere_pair(port.direction)
    prop = "xyz".index(along)
    size = {"x": grid.dx_arr, "y": grid.dy_arr, "z": grid.dz}
    index = [(n.i, n.j, n.k)[prop] for n in channel.nodes]
    read = 0.0
    for plane in sorted(set(index)):
        ha, hb = (np.take(field[f"h{c}"], plane, axis=prop)[None] for c in (a, b))
        if along == "y":
            ha, hb = ha.transpose(0, 2, 1), hb.transpose(0, 2, 1)
        across, up = (span["w_lo"], span["w_hi"]), (span["n_hi"], span["n_hi"])
        (j0, j1), (k0, k1) = (across, up) if along == "x" else (up, across)
        read = read + 0.5 * msl_loop_current(
            ha, hb, j_lo=j0, j_hi=j1, k_trace_lo=k0, k_trace_hi=k1, dy_arr=np.asarray(size[a]),
            dz_arr=np.asarray(size[b]), direction=port.direction, half=span["half"])
    assert planned == pytest.approx(float(np.asarray(read)[0]), rel=1e-6)


@pytest.mark.parametrize("wall,offset", [("lo", 0.5), ("hi", -0.5)])
def test_half_a_strip_declared_beside_the_wall_is_refused_by_name(wall, offset):
    with pytest.raises(RfxUnsupported, match=f"reaches the PMC face y_{wall} without being centred on it"):
        _quiet(lambda: _line(wall, port=(offset, 1.0)).compute_msl_s_matrix(n_steps=20, freqs=FREQS))


def test_preflight_asks_for_no_distance_from_the_wall_that_halves_the_strip():
    assert not [i for i in _quiet(_line("lo").preflight) if "lateral clearance" in str(i)]
