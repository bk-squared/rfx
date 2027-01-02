"""How many programs a user waits for before the first result, and that NumPy set-up keeps the values of JAX set-up."""
import json
import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.core.jax_utils import eager_setup, setup_module
from rfx.core.yee import edge_mean_components, face_permeability

COUNT = """
import json
import jax
import jax.numpy as jnp
import jax.monitoring
from rfx import Box, Simulation

programs = []
jax.monitoring.register_event_duration_secs_listener(
    lambda event, seconds, **kw: programs.append(event) if event.endswith('backend_compile_duration') else None)

def model():
    sim = Simulation(freq_max=10e9, domain=(.03, .03, .03), dx=1e-3, boundary='cpml', cpml_layers=8)
    sim.add_material('d', eps_r=4., sigma=.01)
    sim.add(Box((.01, .01, .01), (.02, .02, .02)), material='d')
    sim.add_source((.008, .015, .015), 'ez')
    sim.add_probe((.022, .015, .015), 'ez')
    return sim

model().run(n_steps=20, compute_s_params=False)
run = len(programs)
jax.clear_caches()
programs.clear()
sim = model()
base = jnp.full(sim._build_grid().shape, 2., jnp.float32)
programs.clear()
jax.jit(jax.value_and_grad(lambda eps: jnp.sum(sim.forward(
    eps_override=base.at[20:26, 20:26, 20:26].set(eps), n_steps=20, skip_preflight=True).time_series**2)))(3.)
print(json.dumps([run, len(programs)]))
"""


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="set-up is computed in NumPy on a CPU only")
def test_first_run_and_first_gradient_compile_few_programs():
    """Each program is a wait of about 10 ms. v2.0.0 compiled 98 for this run and 83 for this gradient, now 47 and 33."""
    environment = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(Path(__file__).resolve().parents[3])}
    done = subprocess.run([sys.executable, "-c", COUNT], capture_output=True, text=True, env=environment, check=True)
    run, gradient = json.loads(done.stdout.splitlines()[-1])
    assert 0 < run <= 60 and 0 < gradient <= 45, (run, gradient)


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="set-up is computed in NumPy on a CPU only")
def test_set_up_is_host_work_only_where_nothing_records_it():
    cells = jnp.arange(24., dtype=jnp.float32).reshape(2, 3, 4)
    seen = []

    def record(x):
        seen.append((setup_module(cells), setup_module(x)))
        return x

    assert setup_module(cells) is np
    jax.jit(record)(cells)
    jax.vmap(record)(cells)
    assert seen == [(jnp, jnp), (np, jnp)]
    assert setup_module(jax.device_put(cells, jax.devices()[0])) is jnp
    assert eager_setup(lambda xp, x: x, cells) is cells


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="set-up is computed in NumPy on a CPU only")
@pytest.mark.parametrize("graded", [False, True])
def test_host_set_up_has_the_bits_of_jax_set_up(graded):
    rng = np.random.default_rng(3)
    cells = jnp.asarray(rng.uniform(1., 12., (7, 6, 5)), jnp.float32)
    widths = tuple(jnp.asarray(rng.uniform(1e-4, 1e-3, n), jnp.float32) for n in cells.shape) if graded else None

    def rules(arr):
        faces = None if widths is None else (widths[0][:-1, None, None], widths[0][1:, None, None])
        return (edge_mean_components(arr, (False, True, False), high_wall=(True, False, False), cell_sizes=widths),
                face_permeability(arr[:-1], arr[1:], faces))

    committed = jax.device_put(cells, jax.devices()[0])
    assert setup_module(cells) is np and setup_module(committed) is jnp
    for host, eager in zip(jax.tree.leaves(rules(cells)), jax.tree.leaves(rules(committed))):
        assert host.dtype == eager.dtype
        np.testing.assert_array_equal(np.asarray(host), np.asarray(eager))


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="set-up is computed in NumPy on a CPU only")
def test_a_float64_or_untyped_array_is_read_as_jax_reads_it():
    cells = np.random.default_rng(3).uniform(1.5, 6., (7, 6, 5))
    for wide, single in zip(*(edge_mean_components(a, high_wall=(False,) * 3) for a in (cells, cells.astype(np.float32)))):
        np.testing.assert_array_equal(np.asarray(wide), np.asarray(single))
    with jax.enable_x64():
        untyped = jnp.full(cells.shape, 1.3)
        assert untyped.weak_type and setup_module(untyped) is jnp
        assert all((mean * jnp.ones((), jnp.float32)).dtype == jnp.float32
                   for mean in edge_mean_components(untyped, high_wall=(False,) * 3))


def test_the_live_edges_of_a_port_share_one_set_of_pulse_samples():
    def evaluations(edges):
        calls = []

        def pulse(t):
            calls.append(t)
            return jnp.sin(1e10 * t)

        sim = Simulation(freq_max=10e9, domain=(.01, .01, .01), dx=1e-3, boundary="pec")
        sim.add_port((.005, .005, .003), "ez", impedance=50., extent=edges * 1e-3, waveform=pulse)
        sim.add_probe((.007, .005, .005), "ez")
        assert np.any(np.asarray(sim.run(n_steps=30, compute_s_params=False).time_series))
        return len(calls)

    assert evaluations(4) == evaluations(1) > 0


def test_every_monitor_judges_its_record_with_one_sampling_of_the_drive():
    def evaluations(planes):
        calls = []

        def pulse(t):
            calls.append(t)
            return jnp.sin(1e10 * t)

        sim = Simulation(freq_max=10e9, domain=(.01, .01, .01), dx=1e-3, boundary="pec")
        sim.add_source((.005, .005, .005), "ez", waveform=pulse)
        sim.add_probe((.007, .005, .005), "ez")
        for k in range(planes):
            sim.add_dft_plane_probe(axis="z", coordinate=(3 + k) * 1e-3, component="ez", freqs=jnp.asarray([5e9]))
        assert np.any(np.asarray(sim.run(n_steps=30, compute_s_params=False, skip_preflight=True).time_series))
        return len(calls)

    assert evaluations(3) == evaluations(1) > 0


def test_import_leaves_scipy_and_h5py_to_the_functions_that_use_them():
    """They are two fifths of the modules an import loads, and a plain run needs neither."""
    environment = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(Path(__file__).resolve().parents[3])}
    code = "import sys, rfx; print(sorted({'scipy', 'h5py'} & set(sys.modules)))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=environment, check=True)
    assert done.stdout.splitlines()[-1] == "[]"
