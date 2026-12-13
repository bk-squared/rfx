"""compute_waveguide_s_matrix() under JAX x64 with precision='float32' or 'mixed': the pole carry stays float32.

The Debye/Lorentz polarization carry the S-matrix solve steps is float32 next
to float32 (or float16) fields, as run() keeps it, not the ambient x64 default. A float64
carry moved the S-matrix of a two-port guide with one pole block by 2.4e-7
(Debye) and 4.6e-7 (Lorentz) of its peak, rfx#3282.
"""
import inspect
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.materials.debye import DebyePole
from rfx.materials.lorentz import LorentzPole

OMEGA = 2 * np.pi * 5e9
POLES = {
    'debye': dict(debye_poles=[DebyePole(delta_eps=1., tau=1e-11)]),
    'lorentz': dict(lorentz_poles=[LorentzPole(omega_0=OMEGA, delta=.15 * OMEGA, kappa=.4 * OMEGA**2)]),
}


def guide(poles, precision):
    freqs = jnp.linspace(4e9, 6e9, 3)
    sim = Simulation(freq_max=6e9, domain=(0.12, 0.04, 0.02),
                     boundary={'x': 'cpml', 'y': 'pec', 'z': 'pec'}, cpml_layers=8, dx=2e-3,
                     precision=precision)
    sim.freeze_mesh()
    sim.add_material('pole', eps_r=2., **poles)
    sim.add(Box((0.050, 0, 0), (0.070, 0.04, 0.02)), material='pole')
    for plane, direction, name in ((0.010, '+x', 'left'), (0.110, '-x', 'right')):
        sim.add_waveguide_port(plane, direction=direction, mode=(1, 0), mode_type='TE', freqs=freqs,
                               f0=5e9, bandwidth=.4, ref_offset=3, probe_offset=10,
                               waveform='modulated_gaussian', name=name)
    return sim


@pytest.mark.parametrize('precision', ('float32', 'mixed'))
@pytest.mark.parametrize('kind', sorted(POLES))
def test_waveguide_s_matrix_pole_carry_follows_fields_under_x64(kind, precision):
    from rfx.sparams import waveguide
    sim = guide(POLES[kind], precision)
    init = Simulation._init_dispersion
    carries = []

    def spy(*args, **kwargs):
        materials, debye, lorentz = init(*args, **kwargs)
        if inspect.stack()[1].filename == waveguide.__file__:
            carries.extend(pole[1] for pole in (debye, lorentz) if pole is not None)
        return materials, debye, lorentz

    with jax.enable_x64(True), patch.object(Simulation, '_init_dispersion', staticmethod(spy)):
        sim.compute_waveguide_s_matrix(num_periods=1)
    assert carries
    dtypes = {leaf.dtype for carry in carries for leaf in jax.tree.leaves(carry)}
    assert dtypes == {jnp.dtype(jnp.float32)}, dtypes
