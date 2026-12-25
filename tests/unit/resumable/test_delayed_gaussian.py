"""X64 TMz restart against the original zero-padded drive."""

import subprocess
import sys

import jax
import jax.numpy as jnp
import pytest
from rfx import CustomWaveform, GaussianPulse, Simulation
from rfx.boundaries.spec import BoundarySpec

import rfx.resumable as rs


def cavity(*, original=False, pad_steps=9, f0=6e9):
    sim = Simulation(freq_max=12e9, domain=(.020, .010, .0005), dx=.0005,
                     boundary=BoundarySpec(x="pec", y="pec", z="periodic"),
                     precision="float64", snap="declared")
    delay = float(sim.realized_geometry().dt) * pad_steps
    pulse = GaussianPulse(f0=f0, bandwidth=0.8)
    if original:
        drive = CustomWaveform(lambda t: jnp.where(
            t >= delay, pulse(jnp.maximum(t - delay, 0.0)), jnp.asarray(0.0, dtype=jnp.float64)))
    else:
        drive = CustomWaveform(rs.DelayedGaussianPulse(pulse, delay))
    sim.add_source((.010, .005, 0.), component="ez", waveform=drive, amplitude_kind="current")
    sim.add_probe((.012, .005, 0.), component="ez")
    return sim


def prepared(**kwargs):
    return rs.prepare(cavity(**kwargs), entry="run", total_steps=37,
                      compute_s_params=False, checkpoint=False)


@pytest.mark.slow
def test_padded_restart_binding(tmp_path):
    with jax.enable_x64():
        subprocess.run([sys.executable, "-m", "tests.unit.resumable.test_delayed_gaussian",
                        str(tmp_path)], check=True)
        for changed in (dict(pad_steps=10), dict(f0=7e9)):
            with pytest.raises(rs.BindingMismatchError):
                rs.load_segment(tmp_path, prepared(**changed))
        p = prepared()
        c = rs.load_segment(tmp_path, p).continuation
        assert c.step == 7


if __name__ == "__main__":
    with jax.enable_x64():
        p = prepared()
        c, chunk = rs.advance(p, None, rs.initialize(p), 7)
        rs.save_segment(sys.argv[1], p, c, chunk)
