"""Record truncation checks for complex S derivatives on one uniform mesh."""

import sys
from contextlib import redirect_stdout

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.ringdown import gradient_witness
from tests._interior_tem_line import assert_solved_ports, build
from tests.unit.runners._msl_forward_bars import parameter_blocks
from tests.unit.runners._msl_multidevice_scene import build_scene


def _check_lengths(response, parameter, freqs, steps, record_property):
    """Use an independent relative test for every complex bin of a scalar JVP."""
    gradients = []
    for length in (steps, 3 * steps // 2, 2 * steps):
        value, tangent, axis = jax.jvp(
            lambda p: response(p, length), (parameter,), (jnp.ones_like(parameter),),
            has_aux=True,
        )
        np.testing.assert_array_equal(axis, freqs)
        assert value.shape == tangent.shape == freqs.shape
        assert np.iscomplexobj(value) and np.isfinite(value).all()
        assert np.iscomplexobj(tangent) and np.isfinite(tangent).all()
        assert np.all(np.abs(tangent) > 0), (length, tangent)
        gradients.append(np.asarray(tangent))
        record_property(f"gradient_{length}", str(gradients[-1].tolist()))

    short, *extensions = gradients
    for longer in extensions:
        witness = gradient_witness(
            short, longer, against="longer_record", bin_axis=0, bar=1e-2,
        )
        assert witness.judged and witness.ok, (freqs, gradients, witness)


@pytest.mark.slow
def test_lumped_s11_shunt_resistance_record_length(record_property):
    """Vary the shunt resistance at fixed port impedance."""
    sim, line = build(
        "lumped", ratio=2.0, dx=0.25e-3, cells=9,
        axial_positions=(0.25e-3, 1.5e-3), declared_separation=1.25e-3,
    )
    freqs = np.array([1e9, 2.5e9, 5e9, 7.5e9, 10e9], dtype=np.float32)

    def reflection(resistance, length):
        result = sim.forward(
            n_steps=length, port_s11_freqs=freqs,
            rlc_values_override={0: {"R": resistance}},
        )
        assert_solved_ports(result, line)
        spec, _ = result.lumped_port_sparams[0]
        assert spec.excite and spec.impedance == line.zc
        assert result.sparam_time_records[0].samples.shape[0] == length
        assert result.s_params.shape == (1, 1, len(freqs))
        return result.s_params[0, 0], result.freqs

    _check_lengths(reflection, jnp.float32(2 * line.zc), freqs, 8400, record_property)


@pytest.mark.slow
def test_microstrip_s21_permittivity_record_length(record_property):
    """Vary relative permittivity under the middle of the uniform through line."""
    sim = build_scene("T1", excite_all=True).sim
    with redirect_stdout(sys.stderr):
        base, blocks = parameter_blocks(sim, "T1")
    freqs = np.linspace(6e9, 14e9, 5)

    def transmission(delta_eps, length):
        result = sim.compute_msl_s_matrix(
            n_steps=length, freqs=freqs, eps_override=base + delta_eps * blocks[1],
        )
        assert tuple(result.port_names) == ("p1", "p2")
        np.testing.assert_array_equal(result.reference_impedances, [50.0, 50.0])
        assert result.reliable is not None and np.all(result.reliable)
        return result.S[1, 0], result.freqs

    _check_lengths(transmission, jnp.float32(0), freqs, 2100, record_property)
