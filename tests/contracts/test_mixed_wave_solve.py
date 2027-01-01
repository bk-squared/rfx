"""Mixed ports: a microstrip line that is not driven sends an echo, which is no part of the device (#3736)."""
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.errors import RfxRefusal
from rfx.measurement.probes import FluxMonitor
from rfx.measurement.sparam_assembly import _assemble_mixed_power_wave_s, _combined_flux, _single_line_drives

LINES, RESISTOR = np.array([50., 100.]), 75.
S = np.array([[.1, .4j], [.4j, -.2], [.3 + .1j, .2 - .5j]])
PLAN = [("lw", 0), ("msl", 0), ("msl", 1)]
DRIVES = {"one line at a time": np.eye(2),
          "an echo on the other line": np.array([[1, .3j], [.2 - .1j, .8]]),
          "both lines equally": np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)}
DEPENDENT = np.array([[1, 1j], [-1j, 1]])


def record(incident, order=(0, 1)):
    """What the ports read when the drives send the waves ``incident[line, drive, bin]``: V and I of both lines, V of the resistor."""
    order = list(order)
    outgoing = np.einsum("pj,jdf->pdf", S, incident)
    root = np.sqrt(LINES)[:, None, None]
    voltage = np.zeros((3, 2, incident.shape[-1]), complex)
    current, resistor = np.zeros_like(voltage), np.zeros((3, 1, incident.shape[-1]), complex)
    voltage[1:] = ((incident + outgoing[:2]) * root)[order][:, order].swapaxes(0, 1)
    current[1:] = ((incident - outgoing[:2]) / root)[order][:, order].swapaxes(0, 1)
    resistor[1:, 0] = outgoing[2, order] * np.sqrt(RESISTOR)
    return resistor, voltage, current, np.array([RESISTOR]), LINES[order], PLAN


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
@pytest.mark.parametrize("drives", DRIVES)
def test_s_does_not_depend_on_what_the_other_line_sends(drives, order):
    s, _ = _assemble_mixed_power_wave_s(*record(DRIVES[drives][..., None].astype(complex), order))
    expected = S[[2, *order]][:, list(order)]
    np.testing.assert_allclose(np.asarray(s)[:, 1:, 0], expected, atol=2e-6)


def test_drives_that_are_not_independent_give_no_number():
    bins = np.stack([DRIVES["an echo on the other line"], DEPENDENT], axis=-1)
    record_ = record(bins)
    s = np.asarray(_assemble_mixed_power_wave_s(*record_)[0])[:, 1:]
    np.testing.assert_allclose(s[..., 0], S[[2, 0, 1]], atol=2e-6)
    assert np.isnan(s[..., 1]).all()
    weights, condition = _single_line_drives(record_[1], record_[2], LINES, PLAN)
    assert condition[0] < 10 and condition[1] >= 1e300
    assert np.isfinite(weights[..., 0]).all() and np.isnan(weights[..., 1]).all()


@pytest.mark.parametrize("drives", DRIVES)
def test_a_power_belongs_to_one_incident_wave(drives):
    """Fields of the drives are summed before the power is formed: the receiver gets |S|^2, the driven line keeps 1 - |S|^2."""
    incident = DRIVES[drives][..., None].astype(complex)
    outgoing = np.einsum("pj,jdf->pdf", S, incident)
    weights, _ = _single_line_drives(*record(incident)[1:3], LINES, PLAN)

    def surface(into, out):
        one = np.ones((1, 1, 1))
        zero = 0 * one
        return FluxMonitor((into + out) * one, zero, zero, (into - out) * one, np.ones(1), 0, 0, np.ones((1, 1)), 1, "rect", 0.)

    def power(port, line):
        sent = incident[port, :, 0] if port < 2 else np.zeros(2)
        return _combined_flux([surface(a, b) for a, b in zip(sent, outgoing[port, :, 0])], weights[:, line])[0]

    for line in range(2):
        launched = power(line, line) / (1 - abs(S[line, line]) ** 2)
        for port in {0, 1, 2} - {line}:
            assert -power(port, line) / launched == pytest.approx(abs(S[port, line]) ** 2, abs=2e-6)


def test_nearly_dependent_drives_are_named():
    from rfx.sparams._mixed_checks import _warn_dependent_msl_drives

    bins = np.stack([DRIVES["an echo on the other line"], DEPENDENT + 1e-4 * np.eye(2)], axis=-1)
    record_ = record(bins)
    s = np.asarray(_assemble_mixed_power_wave_s(*record_)[0])[1:, 1:]
    weights, condition = _single_line_drives(record_[1], record_[2], LINES, PLAN)
    assert np.isfinite(s).all() and np.isfinite(weights).all()
    with pytest.warns(UserWarning, match="condition number up to .* at 5 GHz"):
        _warn_dependent_msl_drives(s, np.array([4e9, 5e9]), condition)


def two_lines(apart, first=.005):
    """Two separate through lines, a strip 2 mm wide on 1 mm of eps 4 each, and a resistor port off both of them."""
    dx, length, width = .5e-3, .034, .007 + first + apart
    ends = Boundary(lo="cpml", hi="cpml")
    sim = Simulation(freq_max=10e9, domain=(length, width, .005), dx=dx, cpml_layers=8, snap="declared",
                     boundary=BoundarySpec(x=ends, y=ends, z=Boundary(lo="pec", hi="cpml")))
    sim.add_material("board", eps_r=4.)
    sim.add(Box((0, 0, 0), (length, width, 1e-3)), material="board")
    sim.add_port((length / 2, .003, 0.), "ez", impedance=50., extent=1e-3, excite=False)
    for y, name in ((first, "a"), (first + apart, "b")):
        sim.add(Box((.004, y - 1e-3, 1e-3), (length - .004, y + 1e-3, 1e-3)), material="pec")
        for x, way in ((.004, "+x"), (length - .004, "-x")):
            sim.add_msl_port((x, y, 0.), width=2e-3, height=1e-3, direction=way, eps_r_sub=4., name=name + way,
                             n_probe_offset=10, n_probe_spacing=2, waveform=GaussianPulse(f0=5e9, bandwidth=.8))
    return sim


def test_each_line_receives_its_own_power():
    """A wave on one line leaves at its far end; the other line's far port stands in the same plane."""
    result = two_lines(.010).compute_mixed_s_matrix(freqs=np.array([4e9, 6e9]), n_steps=1600)
    s = np.abs(np.asarray(result.S))[1:, 1:]
    for driven, far, beside in ((0, 1, 3), (3, 2, 0)):
        np.testing.assert_allclose(s[far, driven], 1., atol=.03)
        assert np.max(s[beside, driven]) < .1


def test_strips_too_close_for_a_power_of_their_own_are_refused_by_name():
    with pytest.raises(RfxRefusal, match="'a\\+x' and 'b\\+x' are 1 mm apart"):
        two_lines(.003).compute_mixed_s_matrix(freqs=np.array([4e9, 6e9]), n_steps=8)


@pytest.mark.parametrize("first", [.005, .006])
def test_strips_exactly_four_board_heights_apart_are_solved_wherever_they_stand(first):
    assert two_lines(.006, first).compute_mixed_s_matrix(freqs=np.array([4e9, 6e9]), n_steps=8).S.shape == (5, 5, 2)


def _partition(second, bend=0):
    from rfx.sparams._line_surfaces import power_windows

    sim = Simulation(freq_max=10e9, domain=(.046, .041, .006), dx=.001, boundary="pec")
    grid = sim._build_grid()
    x, y, z = edges = [np.zeros(grid.shape, bool) for _ in range(3)]
    x[:, 21, :] = z[:, 21, :] = True
    spans = []
    for i, j, direction in ((4, 10, "+x"), (42, second, "-x")):
        sim.add_msl_port((i * .001, j * .001, 0.), width=.002, height=.001, direction=direction,
                         name=direction, n_probe_offset=6, n_probe_spacing=2)
        spans.append(dict(i_feed=i, j_centre=j))
        for a, b, centre in ((4, 19, j), (16, 30, j + (bend if i == 4 else 0)), (27, 42, j)):
            x[a:b, centre - 1:centre + 2, 1] = y[a:b + 1, centre - 1:centre + 1, 1] = True
    return power_windows(sim, sim._msl_ports, spans, [(1, 1)] * 2, edges, grid)


def test_the_wall_fixes_the_flux_boundary():
    for second in (24, 38):
        first, = _partition(second)[0]
        np.testing.assert_allclose(first["size"], (.021, .006))
        np.testing.assert_allclose(first["center"], (.0105, .003))


def test_a_bend_between_the_probes_keeps_both_chambers_separate():
    for bend in (-2, 2):
        other, = _partition(31, bend)[1]
        np.testing.assert_allclose(other["size"], (.020, .006))
        np.testing.assert_allclose(other["center"], (.031, .003))


def test_current_encloses_only_the_first_connected_trace():
    from rfx.probes.msl_wave_decomp import realized_trace_planes_on_column

    x, y, z = edges = [np.zeros((9, 9, 10), bool) for _ in range(3)]
    x[:, 3:6, [1, 2, 7]] = y[:, 3:5, [1, 2, 7]] = True
    x[:, :, 6] = y[:, :, 6] = True
    z[:, 3:6, 1] = True
    assert realized_trace_planes_on_column(edges, 2, (4, 4), 1) == (1, 2)


@pytest.mark.parametrize("inside", ["empty", "rib", "metal"])
@pytest.mark.parametrize("normal,line", [(2, 0), (2, 1), (0, 1)])
def test_current_encloses_a_metal_tube_whatever_it_holds(inside, normal, line):
    """A closed strip three cells high; a cover on walls stands above it, or a plate on posts of the strip."""
    from rfx.boundaries.pec import realized_wall_planes
    from rfx.probes.msl_wave_decomp import realized_trace_planes_on_column

    def edges(cover):
        x, y, z = masks = [np.zeros((12, 11, 12), bool) for _ in range(3)]
        for k in {"empty": (1, 4), "rib": (1, 4), "metal": range(1, 5)}[inside]:
            x[1:9, 3:7, k] = y[1:10, 3:6, k] = True
        for j in {"empty": (3, 6), "rib": (3, 5, 6), "metal": range(3, 7)}[inside]:
            x[1:9, j, 1:5] = z[1:10, j, 1:4] = True
        x[1:9, 1:9, 7] = y[1:10, 1:8, 7] = True
        if cover == "walls":
            z[:, [1, 8], :7] = True
        elif cover.startswith("posts of the strip"):
            z[8, 5, 4:7] = True
            z[2, 4, 0] = cover.endswith("grounded")
            z[7, 3:7, :4] = cover.endswith("all across")
        moved = [None] * 3
        order = (line, 3 - line - normal, normal)
        for c, mask in zip(order, masks):
            moved[c] = np.transpose(mask, np.argsort(order))
        return moved

    at = {line: 5, 3 - line - normal: 5}
    ij = tuple(at[a] for a in range(3) if a != normal)
    for cover, top in (("walls", 4), ("none", 4), ("posts of the strip", 7), ("posts of the strip, grounded", 7),
                       ("posts of the strip, grounded all across", 7)):
        metal = edges(cover)
        assert 7 in realized_wall_planes(metal, normal, ij=ij)
        assert realized_trace_planes_on_column(metal, normal, ij, 1, line=line) == (1, top)


def test_a_fin_on_the_edge_does_not_lead_the_current_contour_into_the_next_chamber():
    """A partition stands beside the fin of the strip, so a contour as high as the fin would cross it."""
    from rfx.probes.msl_wave_decomp import realized_trace_planes_on_column
    x, y, z = metal = [np.zeros((10, 12, 10), bool) for _ in range(3)]
    x[1:9, 2:9, 2] = y[1:10, 2:8, 2] = x[1:9, 2, 2:7] = z[1:10, 2, 2:6] = True
    x[:, 7:, 5] = y[:, 7:, 5] = z[:, 7, 5:] = x[:, 7, 5:] = True
    assert realized_trace_planes_on_column(metal, 2, (5, 5), 1) == (2, 2)


@pytest.mark.parametrize("end", ["lo", "hi"])
def test_a_magnetic_wall_through_the_strip_keeps_the_plate_joined_to_it(end):
    """The half of two plates that a post joins elsewhere along the line; an electric wall makes the upper one a cover."""
    from rfx.probes.msl_wave_decomp import realized_trace_planes_on_column
    x, y, z = metal = [np.zeros((10, 9, 9), bool) for _ in range(3)]
    for k in (2, 4):
        x[1:9, :4, k] = y[1:10, :3, k] = True
    z[8, 2, 2:4] = True
    column = (5, 0)
    if end == "hi":
        x[:], z[:], column = x[:, ::-1].copy(), z[:, ::-1].copy(), (5, 8)
        y[:] = np.roll(y[:, ::-1], -1, axis=1).copy()
    assert realized_trace_planes_on_column(metal, 2, column, 1, magnetic={f"y_{end}"}) == (2, 4)
    assert realized_trace_planes_on_column(metal, 2, column, 1) == (2, 2)
