"""Voltage planes of the coax calculators near a quarter and half a wavelength of the mesh."""
import jax
import numpy as np
import pytest

import rfx
from rfx.errors import RfxRefusal
from rfx.sources import coaxial_line_reflection_from_plane_voltages
from rfx.sparams._coax_calculator_layout import reflection_layout

STEP, CELLS = 2.5e-4, 20


def mesh_frequency(part, dt):
    """Where CELLS cells are this part of a wavelength on the Yee mesh of a PTFE line."""
    v = 299792458 / np.sqrt(2.1)
    return np.arcsin(v * dt / STEP * np.sin(np.pi * part / CELLS)) / (np.pi * dt)


def layout(freq_max, spacing):
    sim = rfx.Simulation(domain=(.006, .006, .120), freq_max=freq_max, dx=STEP, boundary="cpml", cpml_layers=8)
    sim.add_coaxial_port((.003, .003, .020), face="top", pin_radius=.5e-3, outer_radius=1.67e-3, freq_min=8e9)
    grid = sim._build_grid()
    _, end = reflection_layout(grid, sim._coaxial_ports[0], freq_max, dut_offset_cells=4, layout_tolerance=None,
                               probe_count=None, probe_start_cells=None, probe_spacing_cells=spacing, eps_scale=None)
    return grid.dt, np.diff(end.planes)


def test_planes_half_a_wavelength_of_the_mesh_apart_are_refused():
    """The mesh wave is shorter than the real one: 5 mm is half of it at 20.670 GHz and of the real one at 20.688."""
    dt, _ = layout(20.6e9, CELLS)
    half = mesh_frequency(.5, dt)
    assert half < 299792458 / np.sqrt(2.1) / (2 * CELLS * STEP)
    assert set(layout(.9995 * half, CELLS)[1]) == {CELLS}
    with pytest.raises(RfxRefusal, match="at most 19 .*half a wavelength of the mesh"):
        layout(1.0002 * half, CELLS)
    assert set(layout(1.0002 * half, CELLS - 1)[1]) == {CELLS - 1}


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("load", [0., .3 + .4j])
def test_the_residual_at_a_quarter_wavelength_shows_only_a_foreign_field(load, traced):
    """Noise stays far below the 0.1 bar of the status; a decaying mode shows as much as an eighth of a wavelength apart."""
    k = np.arange(12)
    rng = np.random.default_rng(3)
    noise = 1e-3 * (rng.normal(size=12) + 1j * rng.normal(size=12))

    def fit(part, foreign):
        z = .005 * (1 + k)
        beta = 2 * np.pi * part / .005
        volts = np.exp(1j * beta * z) + load * np.exp(-1j * beta * z) + foreign
        read = lambda v: coaxial_line_reflection_from_plane_voltages(z, v, reference_plane_m=0.)
        return jax.jit(read)(volts.astype(np.complex64)) if traced else read(volts)

    decaying = .5 * np.exp(-k / 2.)
    eighth = float(fit(.125, decaying).recurrence_residual)
    for part in (.2499, .25, .2501):
        clean = fit(part, noise)
        assert float(clean.recurrence_residual) < .01
        assert abs(complex(clean.reflection) - load) < .01
        assert float(fit(part, decaying).recurrence_residual) > eighth
    assert eighth > .02
