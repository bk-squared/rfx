"""Random microstrip lines: the reader and S are the same alone, compiled, batched and differentiated, and continuous.

Each case draws a line (metal box or absorber, substrate, a second material,
a feature) and one number of it. That number is read at 0 or at its drawn
value and a little beside it. No bar here came from a result: 1e-4 of the
largest S between forms of one call, 1e-3 for the small step of the number.
"""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, DebyePole, LorentzPole, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.model import NominalProfile

MM = 1e-3
LENGTH, WIDTH, HEIGHT, CELL = 12 * MM, 6 * MM, 3 * MM, .25 * MM
STEP = dict(eps=1e-6, sigma=1e-7, film=1e-6, debye=1e-7, lorentz=1e8, chi3=1e-14, block=1e-6, width=1e-6, height=1e-6,
            cover=1e-6)
EAGER = "sigma", "film"
START = dict(eps=None, cover=None, sigma=0., film=0., debye=0., lorentz=0., chi3=0., block=0., width=0., height=0.)


def _line(seed):
    """The parts of a line that its number does not touch."""
    draw = np.random.default_rng(seed)
    return dict(open_walls=bool(seed % 2), eps=float(draw.uniform(2., 10.)),
                strip=float(draw.choice([1.5, 2.])) * MM, along=float(draw.choice([0., 5., 7.])) * MM,
                beside=bool(draw.integers(2)), block_eps=float(draw.uniform(1.5, 6.)),
                freqs=np.sort(draw.uniform(3e9, 11e9, 2)),
                cover=float(draw.uniform(2., 12.)), cover_cells=1 + seed // 2 % 2)


def _start(line, number):
    return line[number] if START[number] is None else START[number]


def _moved_cells(axis, value):
    count, first = {"y": (24, 19), "z": (12, 7)}[axis]
    cells = np.full(count, CELL)
    move = np.zeros(count)
    move[first:first + 4] = np.array([1., 1., -1., -1.]) * .1 * CELL
    mesh = {f"d{axis}_profile": cells + value * move, "dt": .32e-12, "dt_min_cell": .8 * CELL}
    if isinstance(value, jax.core.Tracer):
        mesh["nominal_profiles"] = {axis: NominalProfile(cells=cells, traced_cells=(first, first + 4))}
    return mesh


def _scene(line, number, value, mixed=False, impedance=50.):
    walls = "cpml" if line["open_walls"] else "pec"
    mesh = {"width": lambda: _moved_cells("y", value), "height": lambda: _moved_cells("z", value)}.get(number, dict)()
    sim = Simulation(freq_max=12e9, domain=(LENGTH, WIDTH, HEIGHT), dx=CELL, precision="float64", snap="declared",
                     cpml_layers=6 if walls == "cpml" else 0, boundary=BoundarySpec(
                         x="pec", y=walls, z=Boundary(lo="pec", hi=walls)), **mesh)
    top, middle, half = 1 * MM, WIDTH / 2, line["strip"] / 2
    sim.add_material("substrate", eps_r=value if number == "eps" else line["eps"])
    sim.add(Box((0, 0, 0), (LENGTH, WIDTH, top)), material="substrate")
    low = 4.5 * MM if line["beside"] else 0.
    part = Box((line["along"], low, 0), (LENGTH, WIDTH, top))
    held = {"sigma": lambda: dict(sigma=value), "chi3": lambda: dict(chi3=value),
            "debye": lambda: dict(debye_poles=[DebyePole(delta_eps=value, tau=1e-11)]),
            "lorentz": lambda: dict(lorentz_poles=[LorentzPole(omega_0=2 * np.pi * 20e9, delta=1e9, kappa=value)]),
            "block": lambda: dict(eps_r=line["eps"] + value)}.get(number)
    if number == "cover":
        sim.add_material("over", eps_r=value)
        sim.add(Box((0, 0, top), (LENGTH, WIDTH, top + line["cover_cells"] * CELL)), material="over")
    elif held:
        sim.add_material("part", **{"eps_r": line["eps"], **held()})
        sim.add(part, material="part")
    else:
        sim.add_material("cover", eps_r=line["block_eps"])
        sim.add(Box((line["along"], 4.75 * MM, top), (LENGTH, 5.5 * MM, 1.5 * MM)), material="cover")
    thick = CELL if number == "height" else 0.
    sim.add(Box((2 * MM, middle - half, top), (LENGTH, middle + half, top + thick)), material="pec")
    if number == "film":
        sim.add_thin_conductor(Box((line["along"], 4.5 * MM, top), (LENGTH, 5.25 * MM, top)), sigma_bulk=value * 1e3,
                               thickness=1e-6)
    if mixed:
        sim.add_port((10 * MM, middle, 0.), "ez", impedance=50., extent=top)
    sim.add_msl_port((2 * MM, middle, 0.), width=line["strip"], height=top, direction="+x", impedance=impedance,
                     mode="uniform", eps_r_sub=line["eps"], n_probe_offset=8, n_probe_spacing=2, n_probes=3)
    return sim


def _read(line, number, value, readers, steps=60, impedance=50.):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _scene(line, number, value, impedance=impedance).compute_msl_s_matrix(freqs=line["freqs"], n_steps=steps)
    readers.append(result.wave_reader)
    return result.S.ravel()


def _read_mixed(line, number, value, readers, impedance=50., channel="wave"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _scene(line, number, value, mixed=True, impedance=impedance).compute_mixed_s_matrix(
            freqs=line["freqs"], n_steps=60, magnitude_channel=channel, enforce_passivity=False, skip_preflight=True)
    readers.append(result.wave_reader)
    return np.asarray(result.S)[:, 1].ravel()


def _near(actual, expected, bar, scale=None):
    scale = np.max(np.abs(expected)) if scale is None else scale
    assert np.max(np.abs(np.asarray(actual) - np.asarray(expected))) <= bar * scale


def _judge(number, seed):
    line, readers = _line(seed), []
    start = _start(line, number)
    values = np.array([start, start + STEP[number]])

    def read(value):
        return _read(line, number, value, readers)

    alone = np.stack([np.asarray(read(float(value))) for value in values])
    assert np.isfinite(alone).all()
    _near(alone[1], alone[0], 1e-3)
    if number not in EAGER:
        _near(jax.vmap(read)(jnp.asarray(values)), alone, 1e-4)
        _near(jax.jit(read)(values[0]), alone[0], 1e-4)
    primal, slope = jax.jvp(read, (jnp.asarray(values[0]),), (jnp.asarray(STEP[number]),))
    _near(primal, alone[0], 1e-4)
    assert np.isfinite(np.asarray(slope)).all()
    _near(slope, alone[1] - alone[0], 1e-6, np.max(np.abs(alone)))
    assert len(set(readers)) == 1


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("number", list(STEP))
def test_a_number_of_the_line_moves_s_continuously_in_every_form(number, seed):
    with jax.enable_x64():
        _judge(number, seed)


@pytest.mark.parametrize("seed", [3, 4])
@pytest.mark.parametrize("number", ["eps", "sigma", "film", "debye", "lorentz", "block", "cover"])
def test_a_number_of_the_line_moves_mixed_s_continuously(number, seed):
    with jax.enable_x64():
        line, readers = _line(seed), []
        start = _start(line, number)
        first, second = (_read_mixed(line, number, value, readers) for value in (start, start + STEP[number]))
        assert np.isfinite(first).all()
        _near(second, first, 1e-3)
        assert len(set(readers)) == 1


def test_a_given_chi3_of_zero_behind_the_plane_changes_nothing_in_mixed_s():
    with jax.enable_x64():
        line, readers = {**_line(3), "along": 5 * MM}, []
        without, given = (_read_mixed(line, "chi3", value, readers) for value in (None, 0.))
        _near(given, without, 1e-12)
        assert len(set(readers)) == 1


@pytest.mark.parametrize("seed", [5, 6])
def test_one_frequency_does_not_change_another(seed):
    with jax.enable_x64():
        line = _line(seed)
        own = np.sort(np.random.default_rng(seed).uniform(3e9, 11e9, 5))
        alone = _read({**line, "freqs": own}, "eps", line["eps"], [])
        for extra in (0., 1e3, 2.67e6):
            together = _read({**line, "freqs": np.r_[extra, own]}, "eps", line["eps"], [])
            _near(together[1:], alone, 1e-4)


@pytest.mark.parametrize("calculator", ["microstrip", "wave", "flux"])
def test_each_frequency_alone_is_the_frequency_in_a_list(calculator):
    """Read by voltage and current below the switch and by the mode above it, at a port impedance that is not the line's."""
    with jax.enable_x64():
        line = _line(4)

        def read(freqs):
            asked = {**line, "freqs": np.asarray(freqs)}
            if calculator == "microstrip":
                return np.asarray(_read(asked, "eps", line["eps"], [], impedance=75.)).reshape(-1, len(freqs))
            return _read_mixed(asked, "eps", line["eps"], [], impedance=75., channel=calculator).reshape(-1, len(freqs))

        freqs = [5e6, 2e7, 9e7, 4e9, 9e9]
        together = read(freqs)
        for k, freq in enumerate(freqs):
            _near(together[:, k], read([freq])[:, 0], 1e-4)


@pytest.mark.parametrize("number", ["width", "height"])
def test_a_moved_mesh_reads_low_frequencies_alike_in_every_form(number):
    with jax.enable_x64():
        line = {**_line(2), "freqs": np.array([2e7, 9e7, 4e9])}

        def read(value):
            return _read(line, number, value, [])

        alone = np.asarray(read(1.))
        _near(jax.jit(read)(1.), alone, 1e-4)
        _near(jax.vmap(read)(jnp.array([1., .5]))[0], alone, 1e-4)
        _near(jax.jvp(read, (jnp.asarray(1.),), (jnp.asarray(1.),))[0], alone, 1e-4)
