"""A PEC aperture mode cannot stand in for a magnetic half guide."""
import numpy as np
import pytest

from rfx import Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec


def model(graded=False, two_ports=False):
    sim = Simulation(freq_max=12e9, domain=(.040, .020, .004), dx=.001,
                     boundary=BoundarySpec(x='cpml', y=Boundary('pec', 'pmc'), z='pec'),
                     cpml_layers=4, **({'dy_profile': np.ones(20)*.001} if graded else {}))
    sim.add_waveguide_port(.010, direction='+x', mode=(1, 0), freqs=np.array([10e9]),
                           reference_plane=.014)
    if two_ports:
        sim.add_waveguide_port(.030, direction='-x', mode=(1, 0), freqs=np.array([10e9]),
                               reference_plane=.026)
    return sim


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('skip', [False, True])
@pytest.mark.parametrize('entry', ['run', 'forward', 'compute_waveguide_s_matrix'])
def test_pmc_waveguide_mode_solver_refuses(graded, skip, entry, monkeypatch):
    sim = model(graded, two_ports=entry == "compute_waveguide_s_matrix")
    kw = dict(n_steps=2, skip_preflight=skip)
    if entry == 'compute_waveguide_s_matrix':
        kw = dict(num_periods=1)
        if skip:
            monkeypatch.setattr(sim, '_preflight_waveguide_setup', lambda **kwargs: None)
    with pytest.raises(NotImplementedError, match='y_hi.*waveguide-port.*waveguide_port.init_waveguide_port'):
        getattr(sim, entry)(**kw)
