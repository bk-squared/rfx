"""target_impedance reads the load, whatever impedance the port was declared with."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation, target_impedance
from rfx._internal._uniform_specs import LumpedPortSParamSpec
from rfx.measurement.port_waves import port_metadata

FREQS = np.array([4e9, 6e9, 8e9])
TARGET = 100.0


def _record(z):
    spec = LumpedPortSParamSpec(0, 0, 0, "ez", jnp.asarray(FREQS), z, True)
    return ((spec, ()),)


def _load(r, z, record=True):
    s = jnp.full((1, 1, 3), (r - z) / (r + z), dtype=jnp.complex64)
    return SimpleNamespace(s_params=s, freqs=FREQS,
                           lumped_port_sparams=_record(z) if record else None)


@pytest.mark.parametrize("port", [50.0, 75.0, 100.0, 200.0])
@pytest.mark.parametrize("load", [50.0, 100.0, 200.0, 400.0])
def test_loss_and_slope_are_those_of_the_load(port, load):
    for kwargs, record in (({}, True), ({"z0": port}, False)):
        def loss(r):
            return target_impedance(6e9, TARGET, **kwargs)(_load(r, port, record))

        for run in (jax.value_and_grad(loss), jax.jit(jax.value_and_grad(loss))):
            value, slope = run(load)
            assert abs(value - (load - TARGET) ** 2) <= 1e-4 * (load + TARGET) ** 2
            assert abs(slope - 2 * (load - TARGET)) <= 1e-4 * 2 * (load + TARGET)


def _box(ports, graded=False):
    kw = {"dx_profile": np.r_[np.full(6, 1e-3), np.full(4, 0.6e-3), np.full(6, 1e-3)]} if graded else {}
    sim = Simulation(freq_max=12e9, domain=(0 if graded else 16e-3, 12e-3, 10e-3),
                     dx=1e-3, boundary="cpml", cpml_layers=6, **kw)
    for x, (z, wire, excite) in zip((5e-3, 11e-3), ports):
        sim.add_port(position=(x, 6e-3, 4e-3), component="ez", impedance=z,
                     extent=2e-3 if wire else None, excite=excite)
    return sim


@pytest.mark.parametrize("graded,ports,wire", [
    (False, [(100.0, False, True)], False),
    (False, [(100.0, True, True)], True),
    (False, [(100.0, False, True), (50.0, False, False)], False),
    (True, [(100.0, False, True)], False),
    (True, [(50.0, False, False), (100.0, True, True)], True),
])
def test_forward_loss_is_formed_from_the_terminal_voltage_and_the_drive(graded, ports, wire):
    """The load's current is that of the port's resistor: the drive less the terminal voltage, over the resistance."""
    result = _box(ports, graded).forward(n_steps=400, skip_preflight=True, port_s11_freqs=FREQS)
    meta, accs = (result.wire_port_sparams if wire else result.lumped_port_sparams)[0]
    resistance, _, source = port_metadata(meta)
    dt = float(result.dt)
    n = np.arange(len(source))
    drive = -dt * np.exp(-2j * np.pi * FREQS[:, None] * (n + .5) * dt) @ np.asarray(source, dtype=np.float64)
    voltage = np.cos(np.pi * FREQS * dt) * np.asarray(accs[3 if wire else 0])
    z_in = voltage * resistance / (drive - voltage)
    for f, z in zip(FREQS, z_in):
        loss = float(target_impedance(f, TARGET)(result))
        assert abs(loss - abs(z - TARGET) ** 2) <= 1e-4 * (abs(z) + TARGET) ** 2


def test_run_with_two_ports_uses_the_first_ports_impedance():
    result = _box([(75.0, False, True), (150.0, False, True)]).run(
        n_steps=400, skip_preflight=True, compute_s_params=True, s_param_freqs=FREQS)
    s = result.s_params[0, 0]
    z_in = 75.0 * (1 + s) / (1 - s)
    for f, z in zip(FREQS, z_in):
        loss = float(target_impedance(f, TARGET)(result))
        assert abs(loss - abs(z - TARGET) ** 2) <= 1e-4 * (abs(z) + TARGET) ** 2


def test_traced_reference_requires_a_positive_finite_real_scalar():
    def loss(z):
        return target_impedance(6e9, 50., z0=z)(_load(50., 50., record=False))

    np.testing.assert_allclose(jax.jit(jax.value_and_grad(loss))(75.), [625., 50.])
    compiled = jax.jit(loss)
    for z in (-50., 0., np.inf, np.nan, 50. + 0j, jnp.array([50.])):
        for run in (loss, compiled):
            with pytest.raises((ValueError, RuntimeError), match="positive and finite"):
                run(z).block_until_ready()


def test_an_unknown_or_repeated_reference_is_refused():
    with pytest.raises(ValueError, match="holds no record of that port.*z0="):
        target_impedance(6e9, TARGET)(_load(100.0, 100.0, record=False))
    with pytest.raises(ValueError, match="Omit z0"):
        target_impedance(6e9, TARGET, z0=50.0)(_load(100.0, 100.0))
    for z0 in (0.0, -50.0, np.inf, np.nan, 50 + 1j):
        with pytest.raises(ValueError, match="positive and finite"):
            target_impedance(6e9, TARGET, z0=z0)
