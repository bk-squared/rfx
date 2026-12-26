"""What each of the six ``boundary="upml"`` faces returns, at normal incidence and at 45 degrees.

Two metal walls stand 30 mm apart and the third axis is periodic, so no side face absorbs.
The sheet source has the exact transverse shape of three waves that do not mix:

- the uniform wave, which meets both faces at normal incidence;
- the first mode with E along the walls, sin(pi w / 30 mm);
- the first mode with E across the walls, cos(pi w / 30 mm), which carries a field component
  along the face normal.

Both modes travel at 45 degrees at sqrt(2) times their cutoff. On the mesh each wave is still an
exact plane wave along the face normal, with the wave number of the discrete dispersion relation,
so two receivers separate the wave that meets a face from the wave it returns.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec

C0 = 299792458.0
WALLS, LENGTH, LAYERS = 0.030, 0.044, 12
FREQ = np.sqrt(2.0) * C0 / (2 * WALLS)
RECEIVERS = {"low": (0.004, 0.014), "high": (0.040, 0.030)}


def _pulse(t):
    return jnp.exp(-(((t - 1.0e-9) / 0.3e-9) ** 2)) * jnp.cos(2 * jnp.pi * 7.6e9 * (t - 1.0e-9))


def _face_reflections(ends, normal, dx):
    """``{(wave, face): |returned / incident|}`` on the axis ``normal``."""
    wall, along = (normal + 1) % 3, (normal + 2) % 3
    cells = round(WALLS / dx)
    faces, size = [None] * 3, [0.0] * 3
    faces[normal], faces[wall], faces[along] = ends, "pec", "periodic"
    size[normal], size[wall], size[along] = LENGTH, WALLS, dx
    sim = Simulation(freq_max=15e9, domain=tuple(size), dx=dx, cpml_layers=LAYERS,
                     boundary=BoundarySpec(*faces))

    def at(distance, row):
        point = [0.0] * 3
        point[normal], point[wall] = distance, row * dx
        return tuple(point)

    e_along, e_across = "e" + "xyz"[along], "e" + "xyz"[wall]
    sheet = [(e_along, row, np.sin(np.pi * row / cells)) for row in range(1, cells)]
    sheet += [(e_across, row, 1 + np.cos(np.pi * (row + 0.5) / cells)) for row in range(cells)]
    for component, row, weight in sheet:
        sim.add_source(at(LENGTH / 2, row), component, amplitude_kind="field",
                       waveform=lambda t, w=float(weight): w * _pulse(t))
    for pair in RECEIVERS.values():
        for distance in pair:
            sim.add_probe(at(distance, cells // 2), e_along)
            sim.add_probe(at(distance, 0), e_across)
            sim.add_probe(at(distance, cells - 1), e_across)

    grid = sim._build_grid()
    assert [getattr(grid, f"pad_{'xyz'[normal]}_{side}") for side in ("lo", "hi")] == [
        LAYERS if token != "pec" else 0 for token in (sim._boundary_spec.x, sim._boundary_spec.y,
                                                      sim._boundary_spec.z)[normal].to_dict().values()]
    dt = float(grid.dt)
    steps = round(3e-9 / dt)
    record = np.asarray(sim.run(n_steps=steps, skip_preflight=True).time_series, dtype=float)
    phasors = np.exp(-2j * np.pi * FREQ * np.arange(steps) * dt) @ record
    found = {}
    for face, (near, far) in zip(RECEIVERS, phasors.reshape(2, 2, 3)):
        spacing = abs(RECEIVERS[face][1] - RECEIVERS[face][0])
        for wave, combine, transverse in (
                ("45 degrees, E along the walls", (1, 0, 0), np.pi / WALLS),
                ("45 degrees, E across the walls", (0, 1, -1), np.pi / WALLS),
                ("normal incidence", (0, 1, 1), 0.0)):
            u = ((np.sin(np.pi * FREQ * dt) / (C0 * dt)) ** 2
                 - (np.sin(transverse * dx / 2) / dx) ** 2)
            step = np.exp(2j * np.arcsin(dx * np.sqrt(u)) / dx * spacing)
            a, b = np.dot(combine, near), np.dot(combine, far)
            found[wave, face] = abs((b - a * step) / (b - a / step))
    return found


@pytest.mark.parametrize("dx", [1e-3, 0.5e-3, 0.25e-3])
@pytest.mark.parametrize("normal", range(3), ids=("x", "y", "z"))
def test_each_face_returns_less_than_a_thousandth(normal, dx):
    found = _face_reflections("upml", normal, dx)
    print("xyz"[normal], dx, {key: f"{value:.1e}" for key, value in found.items()})
    assert max(found.values()) < 1e-3, found


def test_the_two_receivers_read_a_metal_face_as_one():
    found = _face_reflections(Boundary(lo="pec", hi="upml"), 2, 1e-3)
    for (_, face), value in found.items():
        assert abs(value - 1.0) < 1e-2 if face == "low" else value < 1e-3, found
