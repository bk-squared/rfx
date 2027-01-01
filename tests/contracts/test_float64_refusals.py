"""Precision combination contracts: rfx#2613 (PR A)."""
import pytest

from rfx import Simulation
from tests._x64_compat import enable_x64


def oblique_scene(precision):
    sim = Simulation(freq_max=5e9, domain=(.12, .12, .008), dx=.004,
                     cpml_layers=8, boundary='cpml', precision=precision)
    sim.add_tfsf_source(f0=5e9, bandwidth=.2, amplitude=1., margin=3,
                        polarization='ez', angle_deg=30.)
    sim.add_probe((.04, .06, .003), 'ez')
    return sim


@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_float64_oblique_plane_wave_refused(entry):
    """rfx#2613: both public entries refuse before stepping, without tracker text."""
    with enable_x64():
        sim = oblique_scene('float64')
        with pytest.raises(NotImplementedError, match='complex64 fields') as error:
            getattr(sim, entry)(n_steps=1)
        assert "precision='float32'" in str(error.value)
        assert '#' not in str(error.value)


def test_an_oblique_plane_wave_runs_in_float32_only():
    """rfx#2613: the complex fields of a Bloch cell are complex64, which is neither float64 nor half precision."""
    from rfx.runners._admission import admit
    with enable_x64():
        for lane in ('run_uniform', 'fwd_uniform'):
            admit(oblique_scene('float32'), lane)
            with pytest.raises(NotImplementedError, match="precision='mixed' with oblique Bloch"):
                admit(oblique_scene('mixed'), lane)


def test_supported_boundary_field_storage_dtype(monkeypatch):
    import numpy as np
    import rfx.runners._admission as admission
    from tests.unit.boundaries.test_tfsf_side_faces import source

    monkeypatch.setattr(admission, 'admit', lambda *args, **kwargs: None)
    with enable_x64():
        sim = Simulation(freq_max=12e9, domain=(.024, .016, .016), dx=.001,
                         cpml_layers=6, boundary='cpml', precision='float64')
        source(sim, method_b=True)
        result = sim.run(n_steps=2, skip_preflight=True, compute_s_params=False)
    assert all(np.asarray(getattr(result.state, c)).dtype == np.dtype('float64')
               for c in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz'))
