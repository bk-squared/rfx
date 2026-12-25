"""Surface current maps against the in-loop monitor, a plane wave and a port current."""

import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.measurement.current_moments import end_of_record_moments, moments_to_PQT, to_post_processing_convention

ETA0 = 376.730313668
DIPOLE_FREQS = np.array([6e9, 8e9, 10e9])


def _dipole(graded=False, **kwargs):
    """Two PEC arms in one plane around a one-cell gap, the scene of the monitor's own far-field test."""
    lx, ly, lz = 30e-3, 20e-3, 20e-3
    xc, yc, zc = lx / 2, ly / 2, lz / 2
    if graded:
        dz = np.array([1.] * 6 + [.95, .9, .8, .7, .65] + [.5, .6, .7, .8, .9] + [1.] * 7) * 1e-3
        zc, lz = float(dz[:11].sum()), float(dz.sum())
        kwargs["dz_profile"] = dz
    sim = Simulation(freq_max=12e9, domain=(lx, ly, lz), dx=1e-3, boundary="cpml", cpml_layers=8, **kwargs)
    for lo, hi in ((-7.35, -.65), (.65, 7.35)):
        sim.add(Box((xc + lo * 1e-3, yc - .35e-3, zc), (xc + hi * 1e-3, yc + 1.35e-3, zc)), material="pec")
    sim.add_source((xc, yc, zc), "ex")
    return sim, (xc, yc, zc)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "unequal-cells"])
def test_edge_currents_match_the_in_loop_monitor(graded):
    sim, (xc, yc, zc) = _dipole(graded)
    sim.add_current_moment_monitor((xc - 9e-3, yc - 1e-3, zc - 2e-3), (xc + 9e-3, yc + 3e-3, zc + 2e-3),
                                   block_size=2e-3, freqs=DIPOLE_FREQS)
    arms = [rfx.sheet_current(sim, f"geometry[{i}]", DIPOLE_FREQS) for i in range(2)]
    steps = 1200
    result = sim.run(n_steps=steps, skip_preflight=True)
    monitor, dt = result.current_moment_monitor, float(result.grid.dt)
    moments = to_post_processing_convention(
        result.current_moment_data[0], end_of_record_moments(monitor, result.state, steps, dt), dt, DIPOLE_FREQS,
        plane_stamp_steps=.5)
    inside = np.asarray(moments_to_PQT(moments, monitor)[0])[..., :2]

    outside = np.zeros_like(inside)
    keys = {tuple(int(v) for v in key): n for n, key in enumerate(np.asarray(monitor.block_key))}
    first = [float(result.grid.node_of(a, lo)) for a, lo in zip("xy", (monitor.i_lo, monitor.j_lo))]
    for arm in arms:
        current = arm(result)
        assert current.axes == ("x", "y")
        for c in range(2):
            moment = np.asarray(current.current[c], np.complex128) * 1e-3
            shift = [.5e-3 if a == c else 0. for a in range(2)]
            block = [np.rint((np.asarray(current.coordinates[c][a]) - shift[a] - first[a]) / 1e-3).astype(int)
                     // monitor.block_cells for a in range(2)]
            for u, v in zip(*np.nonzero(current.metal[c])):
                outside[:, keys[block[0][u], block[1][v]], c] += moment[:, u, v]
    feed = np.argmin([np.hypot(*(np.asarray(p)[:2] - (xc + .5e-3, yc))) for p in monitor.centres])
    others = np.arange(inside.shape[1]) != feed
    gap = np.max(np.abs(outside - inside)[:, others], axis=(1, 2)) / np.max(np.abs(inside[:, others]), axis=(1, 2))
    print("[SHEET-CURRENT] monitor", graded, gap.tolist())
    assert np.count_nonzero(np.abs(outside[0]).max(axis=-1)) >= 6
    assert np.all(gap < 1e-5)


def _wave(dx, sheet):
    sim = Simulation(freq_max=15e9, domain=(60e-3, 10e-3, dx), dx=dx, boundary="cpml",
                     cpml_layers=int(round(10e-3 / dx)), mode="2d_tmz")
    if sheet:
        sim.add_thin_conductor(Box((30e-3, -1, -1), (30e-3, 1, 1)), sigma_bulk=5.8e7)
    sim.add_tfsf_source(f0=10e9, bandwidth=.5, polarization="ez", direction="+x")
    return sim


def test_plane_wave_drives_twice_the_incident_field():
    freqs = np.linspace(8e9, 12e9, 9)
    worst = []
    for dx in (1e-3, .5e-3, .25e-3):
        empty, steps = _wave(dx, False), int(round(8e-9 / (dx / 2.998e8 / np.sqrt(2))))
        empty.add_dft_plane_probe(axis="x", coordinate=30e-3, component="ez", freqs=jnp.asarray(freqs), name="e")
        incident = np.asarray(empty.run(n_steps=steps, skip_preflight=True).dft_planes["e"].accumulator)
        sim = _wave(dx, True)
        reader = rfx.sheet_current(sim, 0, freqs)
        current = reader(sim.run(n_steps=steps, skip_preflight=True))
        assert current.axes == ("y", "z") and current.metal[1].any()
        middle = incident[:, incident.shape[1] // 2, :1]
        ratio = np.asarray(current.density[1])[:, current.metal[1]] / (2 * middle / ETA0)
        worst.append((np.max(np.abs(20 * np.log10(np.abs(ratio)))), np.max(np.abs(np.angle(ratio, deg=True)))))
        print("[SHEET-CURRENT] wave", dx, worst[-1])
    decibel, degree = np.array(worst).T
    assert np.all(decibel < 2) and np.all(degree < 5)
    assert np.all(np.diff(decibel) < 0)


def _microstrip(dx):
    """A 6 mm strip on 1.5 mm of eps_r 1.45 over a PEC face, 50 ohm at both ends.

    The strip is drawn 0.35 cell past its last nodes, the size rfx solves for a free sheet edge.
    """
    size, h, half, edge = (36e-3, 24e-3, 12e-3), 1.5e-3, 3e-3, .35 * dx
    spec = BoundarySpec(x=Boundary("cpml", "cpml"), y=Boundary("cpml", "cpml"), z=Boundary("pec", "cpml"))
    sim = Simulation(freq_max=8e9, domain=size, dx=dx, boundary=spec, cpml_layers=int(round(4.5e-3 / dx)))
    sim.add_material("board", eps_r=1.45)
    sim.add(Box((-1, -1, 0), (1, 1, h)), material="board")
    sim.add(Box((9e-3 - edge, 12e-3 - half - edge, h), (27e-3 + edge, 12e-3 + half + edge, h)), material="pec")
    pulse = rfx.GaussianPulse(f0=4e9, bandwidth=.9)
    sim.add_port((9e-3, 12e-3, 0.), "ez", impedance=50., extent=h, waveform=pulse)
    sim.add_port((27e-3, 12e-3, 0.), "ez", impedance=50., extent=h, excite=False)
    return sim


def _port_current(sim, result, freqs, columns, accepted):
    """Current of the driven port from its source and electric fields alone, mean over its cells.

    Every cell carries an equal share of the source and the resistance. The
    accepted power fixes the sign between the drive and the cell voltages.
    """
    port, dt = sim._ports[0], float(result.dt)
    series = np.asarray(result.time_series, np.float64)[:, columns] * float(sim._dx)
    k, n = np.arange(len(series)), series.shape[1]
    drive = np.asarray(port.waveform(jnp.asarray(k, dtype=jnp.float32) * dt), np.float64)
    source = dt * np.exp(-2j * np.pi * np.outer(freqs, (k + .5) * dt)) @ drive
    voltage = dt * np.exp(-2j * np.pi * np.outer(freqs, (k + 1.) * dt)) @ series
    average = np.cos(np.pi * freqs * dt)[:, None]
    signed = [(s * source[:, None] - n * average * voltage) / port.impedance for s in (1, -1)]
    error = [np.max(np.abs(.5 * np.real(np.sum(voltage * i.conj(), axis=1)) / accepted - 1)) for i in signed]
    assert min(error) < 1e-3
    return np.abs(signed[int(np.argmin(error))].mean(axis=1))


@pytest.mark.parametrize("dx", [.75e-3, .5e-3, .375e-3])
def test_strip_and_ground_carry_the_port_current(dx):
    freqs = np.linspace(2e9, 6e9, 9)
    sim = _microstrip(dx)
    strip, ground = (rfx.sheet_current(sim, s, freqs) for s in ("geometry[1]", "z_lo"))
    meter = rfx.port_power(sim)
    first = len(sim._probes) - int(round(1.5e-3 / dx))
    steps = int(np.ceil(3e-9 / float(sim._build_realized_grid().dt)))
    result = sim.run(n_steps=steps, compute_s_params=False, skip_preflight=True)
    port = _port_current(sim, result, freqs, slice(first, None), meter(result, freqs).accepted)
    sums = []
    for current in (strip(result), ground(result)):
        x = current.coordinates[0][0]
        sums.append(np.asarray(current.current[0])[:, np.argmin(np.abs(x - 12e-3))].sum(axis=-1))
    decibel = [20 * np.log10(np.abs(s) / port) for s in sums]
    balance = np.abs(sums[0] + sums[1]) / np.abs(sums[0])
    print("[SHEET-CURRENT] strip", dx, decibel[0].tolist())
    print("[SHEET-CURRENT] ground", dx, decibel[1].tolist(), "imbalance", balance.tolist())
    assert np.all(np.abs(decibel) < 2)


def test_forward_reads_the_same_map():
    maps = []
    for entry in ("run", "forward"):
        sim, _ = _dipole()
        reader = rfx.sheet_current(sim, "geometry[1]", DIPOLE_FREQS)
        maps.append(np.asarray(reader(getattr(sim, entry)(n_steps=600, skip_preflight=True)).density[0]))
    assert np.max(np.abs(maps[0])) > 0
    np.testing.assert_allclose(maps[1], maps[0], rtol=0, atol=1e-4 * np.max(np.abs(maps[0])))


def _patch_in_a_cell(shift):
    """An array of patches under a plane wave, x graded; ``shift`` moves the patch across the periodic seam."""
    cells, period = np.r_[np.full(8, 1.2e-3), np.full(20, 1e-3), np.full(8, 1.2e-3)], 8e-3
    sim = Simulation(freq_max=15e9, domain=(float(cells.sum()), period, period), dx=1.2e-3, dx_profile=cells,
                     dy_profile=np.full(8, 1e-3), dz_profile=np.full(8, 1e-3), cpml_layers=6, snap="declared",
                     boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"))
    sim.add_tfsf_source(f0=9e9, bandwidth=.8, polarization="ey", direction="-x", margin=3)
    sim.add(Box((.0186, 2e-3 + shift, 3e-3 + shift), (.0186, 6e-3 + shift, 5e-3 + shift)), material="pec")
    current = rfx.sheet_current(sim, "geometry[0]", DIPOLE_FREQS)(sim.run(n_steps=600, skip_preflight=True))
    maps = []
    for c in range(2):
        rows = [np.rint((np.asarray(x) - (.5e-3 if a == c else 0.)) / 1e-3).astype(int) % 8
                for a, x in enumerate(current.coordinates[c])]
        cell = np.zeros((len(DIPOLE_FREQS), 8, 8), complex)
        for u, v in zip(*np.nonzero(current.metal[c])):
            cell[:, rows[0][u], rows[1][v]] += np.asarray(current.density[c])[:, u, v]
        maps.append(cell)
    return maps


def test_a_patch_across_the_periodic_seam_carries_the_same_current():
    inside, across = _patch_in_a_cell(0.), _patch_in_a_cell(4e-3)
    peak = np.max(np.abs(inside[0]))
    for a, b in zip(inside, across):
        assert np.count_nonzero(np.abs(a[0])) >= 4
        np.testing.assert_allclose(b, np.roll(a, (4, 4), (1, 2)), rtol=0, atol=1e-4 * peak)


def test_the_upper_face_gives_the_mirror_image_of_the_lower_face():
    cells, maps = 1e-3 * np.r_[np.ones(6), .9, .8, .7, np.full(3, .6), .7, .8, .9, np.ones(3)], []
    for face in ("z_lo", "z_hi"):
        up = face == "z_lo"
        sides, dy = ("pec", "cpml") if up else ("cpml", "pec"), cells if up else cells[::-1]
        ly, node = float(cells.sum()), float(cells[:9].sum())
        sim = Simulation(freq_max=12e9, domain=(16e-3, ly, 12e-3), dx=1e-3, dy_profile=dy, cpml_layers=4,
                         boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary(*sides)))
        sim.add_source((8e-3, node if up else ly - node, 4e-3 if up else 8e-3), "ex")
        current = rfx.sheet_current(sim, face, DIPOLE_FREQS)(sim.run(n_steps=500, skip_preflight=True))
        rows = current.metal[0].any(axis=0)
        maps.append([np.asarray(current.current[0])[:, :, rows], np.asarray(current.coordinates[0][1])[rows]])
    (low, y_low), (high, y_high) = maps
    np.testing.assert_allclose(ly - y_high[::-1], y_low, rtol=0, atol=1e-9)
    assert np.max(np.abs(low)) > 0
    np.testing.assert_allclose(high[:, :, ::-1], low, rtol=0, atol=1e-4 * np.max(np.abs(low)))


def _split_patch(cuts, boundary="cpml", **kwargs):
    """A plate under a point source, drawn in one piece or cut across x."""
    sim = Simulation(freq_max=12e9, domain=(20e-3, 16e-3, 14e-3), dx=1e-3, boundary=boundary, cpml_layers=4,
                     snap="declared", **kwargs)
    for lo, hi in zip(cuts, cuts[1:]):
        sim.add(Box((lo, 5e-3, 6e-3), (hi, 11e-3, 6e-3)), material="pec")
    sim.add_source((8e-3, 8e-3, 9e-3), "ex")
    return sim


def test_the_edge_between_two_abutting_sheets_belongs_to_one_of_them():
    whole = _split_patch((5e-3, 15e-3))
    expected = rfx.sheet_current(whole, "geometry[0]", DIPOLE_FREQS)(whole.run(n_steps=200, skip_preflight=True))
    cut = _split_patch((5e-3, 9.5e-3, 15e-3))
    readers = [rfx.sheet_current(cut, f"geometry[{i}]", DIPOLE_FREQS) for i in range(2)]
    result = cut.run(n_steps=200, skip_preflight=True)

    def edges(current, c):
        x, y = (np.rint(np.asarray(v) / .5e-3).astype(int) for v in current.coordinates[c])
        return {(x[u], y[v]): np.asarray(current.current[c])[:, u, v] for u, v in zip(*np.nonzero(current.metal[c]))}

    for c in range(2):
        joined, (first, second) = edges(expected, c), [edges(reader(result), c) for reader in readers]
        assert not first.keys() & second.keys() and first.keys() | second.keys() == joined.keys()
        peak = max(np.max(np.abs(v)) for v in joined.values())
        for edge, value in {**first, **second}.items():
            np.testing.assert_allclose(value, joined[edge], rtol=0, atol=1e-5 * peak)
        assert c or any(x == 19 for x, _ in first)


def test_the_map_names_the_frequencies_and_the_mesh_it_was_recorded_on():
    freqs = np.array([6e9])
    sim = _split_patch((5e-3, 15e-3))
    reader = rfx.sheet_current(sim, "geometry[0]", freqs)
    result = sim.run(n_steps=20, skip_preflight=True)
    freqs[0] = 10e9
    assert reader(result).freqs == [6e9]
    other = _split_patch((5e-3, 15e-3))
    rfx.sheet_current(other, "geometry[0]", freqs)
    with pytest.raises(ValueError, match="other frequencies"):
        reader(other.run(n_steps=20, skip_preflight=True))
    wider = _split_patch((5e-3, 15e-3), dy_profile=np.r_[np.full(6, 1e-3), .9e-3, 1.1e-3, np.full(8, 1e-3)])
    rfx.sheet_current(wider, "geometry[0]", np.array([6e9]))
    with pytest.raises(ValueError, match="other cells along y"):
        reader(wider.run(n_steps=20, skip_preflight=True))


def test_a_plate_is_read_beside_a_magnetic_wall_it_does_not_touch():
    def scene(lo, hi):
        sim = Simulation(freq_max=12e9, domain=(20e-3, 8e-3, 14e-3), dx=1e-3, cpml_layers=4, snap="declared",
                         boundary=BoundarySpec(x="cpml", y=Boundary("pec", "pmc"), z="cpml"))
        sim.add(Box((5e-3, lo, 6e-3), (15e-3, hi, 6e-3)), material="pec")
        sim.add_source((8e-3, 4e-3, 9e-3), "ex")
        return sim, rfx.sheet_current(sim, "geometry[0]", DIPOLE_FREQS)

    sim, reader = scene(0., 3e-3)
    assert np.max(np.abs(reader(sim.run(n_steps=100, skip_preflight=True)).current[0])) > 0
    with pytest.raises(ValueError, match="PMC face"):
        scene(5e-3, 8e-3)


def test_a_pinned_sheet_switched_by_forward_is_refused():
    sim = Simulation(freq_max=15e9, domain=(20e-3, 20e-3, 16e-3), dx=1e-3, dz_profile=np.full(16, 1e-3),
                     boundary="cpml", cpml_layers=6)
    sim.add_pinned_sheet(plane_index=6, i_range=(6, 14), j_range=(6, 14), name="patch")
    sim.add_source((10e-3, 10e-3, 10e-3), "ex")
    reader = rfx.sheet_current(sim, "pinned_sheet[0]", DIPOLE_FREQS)
    assert np.max(np.abs(reader(sim.forward(n_steps=60, skip_preflight=True)).density[0])) > 0
    off = ((jnp.zeros((8, 9)), jnp.zeros((9, 8))),)
    with pytest.raises(ValueError, match=r"cannot read pinned_sheet\[0\].*switched its metal"):
        reader(sim.forward(n_steps=60, skip_preflight=True, pinned_sheet_layout=off))


def test_a_face_with_a_wall_loss_is_refused():
    sim = Simulation(freq_max=12e9, domain=(20e-3, 20e-3, 12e-3), dx=1e-3, cpml_layers=4,
                     boundary=BoundarySpec(x="pec", y="pec", z=Boundary("pec", "cpml")))
    sim.add_source((10e-3, 10e-3, 6e-3), "ex")
    reader = rfx.sheet_current(sim, "z_lo", DIPOLE_FREQS)
    sim.add_wall_loss(sigma_bulk=5.8e7, f0=8e9, faces="z_lo")
    with pytest.raises(ValueError, match="z_lo has a wall loss"):
        rfx.sheet_current(sim, "z_lo", DIPOLE_FREQS)
    with pytest.raises(ValueError, match="structure changed"):
        reader(sim.forward(n_steps=2, skip_preflight=True))


@pytest.mark.parametrize("source_first", [True, False])
def test_a_plane_wave_at_an_angle_is_refused(source_first):
    sim = Simulation(freq_max=15e9, domain=(30e-3, 8e-3, 8e-3), dx=1e-3, cpml_layers=6,
                     boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"))
    sim.add(Box((15e-3, 0, 0), (15e-3, 8e-3, 8e-3)), material="pec")
    wave = dict(f0=9e9, bandwidth=.5, polarization="ez", direction="+x", angle_deg=20., margin=3)
    if source_first:
        sim.add_tfsf_source(**wave)
        with pytest.raises(ValueError, match="angle_deg"):
            rfx.sheet_current(sim, "geometry[0]", DIPOLE_FREQS)
        return
    reader = rfx.sheet_current(sim, "geometry[0]", DIPOLE_FREQS)
    sim.add_tfsf_source(**wave)
    with pytest.raises(ValueError, match="angle_deg"):
        reader(None)


def test_conductors_the_reader_cannot_measure_are_refused():
    sim, (xc, yc, zc) = _dipole()
    sim.add(Box((3e-3, 3e-3, 3e-3), (6e-3, 6e-3, 6e-3)), material="pec")
    sim.add_thin_conductor(Box((3e-3, 12e-3, 4e-3), (9e-3, 16e-3, 4e-3)), sigma_bulk=1e4, thickness=35e-6)
    planes = len(sim._dft_planes)
    for sheet, words in (("geometry[2]", "zero-thickness PEC"), (0, "zero-thickness PEC"), ("patch", "found 0"),
                         ("z_lo", "not one")):
        with pytest.raises(ValueError, match=words):
            rfx.sheet_current(sim, sheet, DIPOLE_FREQS)
    for freqs in ([], [0.], [np.nan], [[1e9]]):
        with pytest.raises(ValueError, match="positive and finite"):
            rfx.sheet_current(sim, "geometry[0]", freqs)
    assert len(sim._dft_planes) == planes
    reader = rfx.sheet_current(sim, "geometry[0]", DIPOLE_FREQS)
    other = _dipole()[0].run(n_steps=2, skip_preflight=True)
    with pytest.raises(ValueError, match="found no plane"):
        reader(other)
    sim.add(Box((xc, yc, zc + 4e-3), (xc + 1e-3, yc + 1e-3, zc + 4e-3)), material="pec")
    with pytest.raises(ValueError, match="structure changed"):
        reader(other)
