"""Tests for multi-cell (wire) lumped port."""

from rfx.geometry.rasterize_grid import unpadded_high_walls

import numpy as np

from rfx.grid import C0, Grid
from rfx.core.yee import cell_totals, init_state, init_materials
from rfx.stepping.yee import update_e, update_h
from rfx.sources.sources import (
    GaussianPulse, WirePort, setup_wire_port, apply_wire_port,
)


def test_wire_port_distributed_impedance():
    """sigma should be modified at all cells along the wire."""
    grid = Grid(freq_max=5e9, domain=(0.01, 0.01, 0.01), dx=0.001, cpml_layers=0)
    materials = init_materials(grid.shape)

    port = WirePort(
        start=(0.005, 0.005, 0.002),
        end=(0.005, 0.005, 0.008),
        component="ez",
        impedance=50.0,
        excitation=GaussianPulse(f0=3e9),
    )

    updated = setup_wire_port(grid, port, materials)
    sigma = np.array(cell_totals(updated, "sigma"))

    modified = np.argwhere(sigma > 0)
    print("\nWire port distributed impedance:")
    print(f"  Modified cells: {len(modified)}")
    print(f"  Max sigma: {sigma.max():.2e}")

    assert len(modified) >= 3, f"Wire should span multiple cells, got {len(modified)}"
    assert np.all(
        modified[:, :2] == np.asarray(grid.position_to_index(port.start))[:2]
    ), "A zero-conductivity background confines impedance to the wire's transverse position"
    assert np.all(modified[:, 0] == modified[0, 0]), "All cells same x"
    assert np.all(modified[:, 1] == modified[0, 1]), "All cells same y"


def test_wire_port_excites_vertical_field():
    """Ez should be non-zero across multiple z-cells after excitation."""
    grid = Grid(freq_max=5e9, domain=(0.02, 0.02, 0.01), dx=0.001, cpml_layers=0)
    materials = init_materials(grid.shape)

    port = WirePort(
        start=(0.01, 0.01, 0.002),
        end=(0.01, 0.01, 0.008),
        component="ez",
        impedance=50.0,
        excitation=GaussianPulse(f0=3e9),
    )
    materials = setup_wire_port(grid, port, materials)

    state = init_state(grid.shape)
    for n in range(20):
        t = n * grid.dt
        state = update_h(state, materials, grid.dt, grid.dx, high_wall=unpadded_high_walls(grid))
        state = update_e(state, materials, grid.dt, grid.dx, high_wall=unpadded_high_walls(grid))
        state = apply_wire_port(state, grid, port, t, materials)

    ix = grid.position_to_index((0.01, 0.01, 0.005))[0]
    iy = grid.position_to_index((0.01, 0.01, 0.005))[1]
    ez_along_z = np.array(state.ez[ix, iy, :])
    n_excited = int(np.sum(np.abs(ez_along_z) > 1e-10))

    print("\nVertical excitation:")
    print(f"  Ez non-zero z-cells: {n_excited}")
    print(f"  Max |Ez|: {np.max(np.abs(ez_along_z)):.4e}")

    assert n_excited >= 3, f"Wire should excite multiple z-cells, got {n_excited}"


def test_wire_port_cavity_resonance():
    """Identify TM110 in the post-pulse field to one unpadded FFT bin.

    This checks mode identity only, without judging resonance accuracy.

    Six pulse widths after the center the drive is below float32 precision.
    Zero padding refines the peak location without improving resolution.
    """
    grid = Grid(freq_max=8e9, domain=(0.03, 0.03, 0.01), dx=0.001, cpml_layers=0)
    materials = init_materials(grid.shape)

    port = WirePort(
        start=(0.01, 0.015, 0.002),
        end=(0.01, 0.015, 0.008),
        component="ez",
        impedance=50.0,
        excitation=GaussianPulse(f0=5e9, bandwidth=0.8),
    )
    materials = setup_wire_port(grid, port, materials)

    state = init_state(grid.shape)
    from rfx.boundaries.pec import apply_pec

    n_steps = 2000
    feed_idx = grid.position_to_index((0.01, 0.015, 0.005))
    ez_trace = np.zeros(n_steps)

    for n in range(n_steps):
        t = n * grid.dt
        state = update_h(state, materials, grid.dt, grid.dx, high_wall=unpadded_high_walls(grid))
        state = update_e(state, materials, grid.dt, grid.dx, high_wall=unpadded_high_walls(grid))
        state = apply_pec(state)
        state = apply_wire_port(state, grid, port, t, materials)
        ez_trace[n] = float(state.ez[feed_idx])

    pulse = port.excitation
    start = int(np.ceil((pulse.t0 + 6 * pulse.tau) / grid.dt))
    tail = ez_trace[start:]
    assert np.all(np.isfinite(ez_trace))
    assert np.max(np.abs(tail)) > 1e-6, "Expected a post-pulse field"
    spec = np.abs(np.fft.rfft(tail, n=len(tail) * 4))
    freqs = np.fft.rfftfreq(len(tail) * 4, d=grid.dt)
    band = (freqs > 2e9) & (freqs < 8e9)
    peak_f = freqs[band][np.argmax(spec[band])]

    print("\nWire port cavity resonance:")
    print(f"  Peak freq: {peak_f/1e9:.2f} GHz")
    print(f"  Max |Ez|:  {np.max(np.abs(ez_trace)):.4e}")

    a, b = (grid.nx - 1) * grid.dx, (grid.ny - 1) * grid.dx
    np.testing.assert_allclose([a, b], [0.03, 0.03])
    tm110 = 0.5 * C0 * np.hypot(1 / a, 1 / b)
    resolution = 1 / (len(tail) * grid.dt)
    assert abs(peak_f - tm110) < resolution, (peak_f, tm110, resolution)


def test_wire_port_api_extent():
    """High-level API: add_port with extent creates a WirePort under the hood."""
    from rfx.api import Simulation
    from rfx.sources.sources import GaussianPulse

    sim = Simulation(freq_max=5e9, domain=(0.02, 0.02, 0.01), dx=0.001)
    sim.add_port(
        position=(0.01, 0.01, 0.002),
        component="ez",
        impedance=50.0,
        waveform=GaussianPulse(f0=3e9),
        extent=0.006,
    )
    sim.add_probe((0.01, 0.01, 0.005), "ez")
    result = sim.run(n_steps=200)

    ts = np.array(result.time_series[:, 0])
    assert np.max(np.abs(ts)) > 1e-10, "Wire port via API should excite fields"
    assert not np.any(np.isnan(ts)), "No NaN in time series"
    print("\nAPI wire port test:")
    print(f"  Max |Ez| at probe: {np.max(np.abs(ts)):.4e}")


def test_wire_port_live_cell_split_and_all_dead_guard():
    """Issue #318: setup_wire_port distributes sigma over LIVE cells only.

    - ``pec_edge_masks=None`` (or all-live) is bit-identical to the
      historical all-cells fold (the structural byte-identity predicate).
    - A dead extent cell gets NO port sigma and the live cells carry
      sigma scaled by n_live (per-cell R = Z0/n_live, series sum over
      live cells = Z0 exactly).
    - All extent cells dead -> ValueError (no live cell to terminate).

    #931 §1.9: "dead" is now read off the port component's OWN realized
    E edge, not off a primal-cell mask — that is what makes a
    sheet-declared conductor (which owns no cell) visible here. The
    fixture still describes deadness with a cell mask and realizes it
    through the single owner, so the geometry under test is unchanged.
    """
    import jax.numpy as jnp
    import pytest

    grid = Grid(freq_max=5e9, domain=(0.01, 0.01, 0.01), dx=0.001,
                cpml_layers=0)
    materials = init_materials(grid.shape)
    port = WirePort(
        start=(0.005, 0.005, 0.002),
        end=(0.005, 0.005, 0.004),
        component="ez",
        impedance=50.0,
        excitation=GaussianPulse(f0=3e9),
    )
    from rfx.sources.sources import _wire_port_cells
    cells = _wire_port_cells(grid, port)
    assert tuple(c[2] for c in cells) == (2, 3), "A half-open two-cell extent drives Ez edges k=2 and k=3"
    assert len(cells) == 2, cells

    from rfx.boundaries.pec import realized_pec_edge_masks

    legacy = np.asarray(cell_totals(setup_wire_port(grid, port, materials), "sigma"))
    all_live = np.asarray(cell_totals(setup_wire_port(
        grid, port, materials,
        pec_edge_masks=realized_pec_edge_masks(
            jnp.zeros(grid.shape, dtype=jnp.bool_))), "sigma"))
    assert np.array_equal(legacy, all_live), (
        "all-live edge masks must be bit-identical to None")

    mask = jnp.zeros(grid.shape, dtype=jnp.bool_)
    top = cells[-1]
    mask = mask.at[top[0], top[1], top[2]].set(True)
    folded = np.asarray(cell_totals(setup_wire_port(
        grid, port, materials,
        pec_edge_masks=realized_pec_edge_masks(mask)), "sigma"))
    assert folded[top[0], top[1], top[2]] == 0.0, (
        "dead extent cell must carry no port sigma")
    r_series = 0.0
    for c in cells[:-1]:
        s = float(folded[c[0], c[1], c[2]])
        assert s > 0.0
        r_series += 1.0 / (s * grid.dx)
    assert abs(r_series - 50.0) < 1e-9, (
        f"series termination over live cells must equal Z0=50, got {r_series}")

    mask_all = jnp.zeros(grid.shape, dtype=jnp.bool_)
    for c in cells:
        mask_all = mask_all.at[c[0], c[1], c[2]].set(True)
    with pytest.raises(ValueError, match="no live cell"):
        setup_wire_port(grid, port, materials,
                        pec_edge_masks=realized_pec_edge_masks(mask_all))
