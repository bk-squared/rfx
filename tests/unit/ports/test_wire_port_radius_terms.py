"""A declared radius changes the permeability beside the pin and no electric material."""

import jax
import numpy as np

from rfx import Box, GaussianPulse, Simulation
from rfx._internal import _realized
from rfx.sources.wire_radius import LATTICE_RADIUS


D = 1e-3
PORT_CELL = (4, 4, 4)
COMPONENT = "ey"


def _scene(radius):
    sim = Simulation(freq_max=15e9, domain=(8 * D,) * 3, dx=D,
                     boundary="pec", cpml_layers=0)
    sim.add_material("background", eps_r=4.0, mu_r=2.0)
    sim.add(Box((0.,) * 3, (8 * D,) * 3), material="background")
    sim.add_port(tuple(i * D for i in PORT_CELL), COMPONENT, extent=D,
                 radius=radius, waveform=GaussianPulse(f0=5e9))
    return sim


def _realize(sim):
    with _realized.capture() as captured:
        sim.run(n_steps=4, compute_s_params=False, skip_preflight=True)
    electric = [r for r in captured.records if "eps_e" in r and "materials" in r]
    magnetic = [r for r in captured.records if "mu_h" in r and "materials" in r]
    assert electric and magnetic
    return electric[0], magnetic[0]


def _parts(record, shape):
    return tuple(np.zeros(shape) if part is None else np.asarray(part)
                 for part in ((None,) * 3 if record is None else record))


def _assert_same_tree(actual, expected):
    have, have_tree = jax.tree.flatten(actual)
    want, want_tree = jax.tree.flatten(expected)
    assert have_tree == want_tree
    for a, b in zip(have, want, strict=True):
        np.testing.assert_array_equal(a, b)


def test_lattice_radius_gives_the_port_without_a_radius():
    """The lattice filament's own radius needs no correction, so both declarations are one model."""
    bare_e, bare_h = _realize(_scene(None))
    declared_e, declared_h = _realize(_scene(LATTICE_RADIUS * D))
    before, after = bare_e["materials"], declared_e["materials"]
    for part in _parts(after.mu_r_wire, after.eps_r.shape):
        np.testing.assert_array_equal(part, np.zeros(after.eps_r.shape))
    _assert_same_tree(declared_h["mu_h"], bare_h["mu_h"])
    for name in ("eps_e", "sigma_e"):
        _assert_same_tree(declared_e[name], bare_e[name])
    for field in before._fields:
        if field != "mu_r_wire":
            _assert_same_tree(getattr(after, field), getattr(before, field))


def test_a_thin_pin_changes_the_eight_permeabilities_beside_it_only():
    bare_e, bare_h = _realize(_scene(None))
    thin_e, thin_h = _realize(_scene(.05 * D))
    for name in ("eps_e", "sigma_e"):
        _assert_same_tree(thin_e[name], bare_e[name])
    changed = [np.argwhere(np.asarray(a) != np.asarray(b)).tolist()
               for a, b in zip(thin_h["mu_h"], bare_h["mu_h"], strict=True)]
    assert changed == [[[4, 4, 3], [4, 4, 4]], [], [[3, 4, 4], [4, 4, 4]]]
