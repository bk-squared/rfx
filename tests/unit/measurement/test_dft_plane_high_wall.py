"""A DFT plane at a high wall reads the field inside the box, as the point probe at that coordinate does."""
import numpy as np
import pytest

from rfx import GaussianPulse, Simulation
from rfx.boundaries.spec import BoundarySpec

MM = 1e-3
FREQS = np.array([3.0, 5.0, 7.0]) * 1e9
STEPS = 160
UNIFORM = (np.full(16, 1.5), np.full(12, 1.5), np.full(9, 1.5))
GRADED = (np.repeat([1.5, 1.0, 1.5], [4, 8, 4]), np.repeat([1.5, 1.0, 1.5], [3, 6, 3]), np.repeat([1.5, 1.0, 1.5], [3, 3, 3]))
GRIDS = {"uniform": UNIFORM, "graded": GRADED, "graded across x": (UNIFORM[0], *GRADED[1:])}
CELLS = {"x": 16, "y": 12, "z": 9}


def _record(kind, entry, planes, points=(), boundary="pec"):
    nodes = [np.concatenate(([0.0], np.cumsum(cells))) * MM for cells in GRIDS[kind]]
    profiles = {} if kind == "uniform" else {f"d{a}_profile": cells * MM for a, cells in zip("xyz", GRIDS[kind])}
    sim = Simulation(domain=tuple(n[-1] for n in nodes), dx=1.5 * MM, freq_max=10e9, boundary=boundary, **profiles)
    sim.add_source((nodes[0][8], nodes[1][6], nodes[2][4]), "ez", amplitude_kind="current",
                   waveform=GaussianPulse(f0=5e9, bandwidth=0.8))
    for name, (axis, fraction, component, region) in planes.items():
        sim.add_dft_plane_probe(axis=axis, coordinate=fraction * nodes["xyz".index(axis)][-1], component=component,
                                freqs=FREQS, name=name, region=region)
    for axis, fraction, component in points:
        at = [nodes[0][5], nodes[1][4], nodes[2][3]]
        at["xyz".index(axis)] = fraction * nodes["xyz".index(axis)][-1]
        sim.add_probe(tuple(at), component)
    result = getattr(sim, entry)(n_steps=STEPS, **({"compute_s_params": False} if entry == "run" else {}))
    return result, {name: np.asarray(result.dft_planes[name].accumulator) for name in planes}


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("kind", ["uniform", "graded"])
def test_opposite_walls_of_a_symmetric_box_mirror_each_other(kind, entry):
    """A centred z current: tangential H changes sign between opposite side walls, normal E keeps it between the end walls."""
    walls = [("x", "hy", -1), ("y", "hx", -1), ("z", "ez", 1)]
    planes = {f"{axis}{side}": (axis, side, component, None) for axis, component, _ in walls for side in (0, 1)}
    planes["crop"] = ("x", 1, "hy", (5, 7, 2, 6))
    _, field = _record(kind, entry, planes)
    for axis, _, sign in walls:
        low, high = field[f"{axis}0"], field[f"{axis}1"]
        assert np.abs(low).max(axis=(1, 2)).min() > 0
        assert np.abs(high - sign * low).max() < 1e-4 * np.abs(low).max(), axis
    np.testing.assert_array_equal(field["crop"], field["x1"][:, 5:7, 2:6])


@pytest.mark.parametrize("kind, boundary", [("uniform", "pec"), ("graded", "pec"),
                                            ("uniform", "periodic along x"), ("graded across x", "periodic along x")])
def test_a_plane_holds_the_point_probe_at_its_coordinate(kind, boundary):
    """At both walls and inside, for the six components on each axis."""
    if boundary != "pec":
        boundary = BoundarySpec(x="periodic", y="pec", z="pec")
    points = [(axis, fraction, component) for axis in "xyz" for fraction in (0, 0.5, 1)
              for component in ("ex", "ey", "ez", "hx", "hy", "hz")]
    result, field = _record(kind, "run", {str(p): (*p, None) for p in points}, points, boundary)
    for i, (axis, fraction, component) in enumerate(points):
        half = 0.5 if component[0] == "h" else 1.0
        phase = np.exp(-2j * np.pi * FREQS[:, None] * (np.arange(STEPS) + half) * result.dt)
        point = phase @ np.asarray(result.time_series, np.float64)[:, i] * result.dt
        across = [k for a, k in zip("xyz", (5, 4, 3)) if a != axis]
        plane = field[str((axis, fraction, component))]
        assert np.abs(plane[:, across[0], across[1]] - point).max() <= 1e-4 * np.abs(plane).max(), (axis, fraction, component)
