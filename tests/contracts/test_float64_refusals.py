"""Precision combination contracts: rfx#2613 (PR A)."""
import pytest

from rfx import GaussianPulse, Simulation
from tests._x64_compat import enable_x64


def precision_scene(kind, precision):
    if kind == 'upml':
        sim = Simulation(freq_max=6e9, domain=(.04, .03, .026), dx=.0005,
                         cpml_layers=8, boundary='upml', precision=precision)
        sim.add_source((.00985, .01235, .01085), 'ez', waveform=GaussianPulse(f0=3e9))
        sim.add_probe((.03035, .01785, .01435), 'ez')
    else:
        domain = (.12, .12, .008)
        sim = Simulation(freq_max=5e9, domain=domain, dx=.004,
                         cpml_layers=8, boundary='cpml', precision=precision)
        sim.add_tfsf_source(f0=5e9, bandwidth=.2, amplitude=1., margin=3,
                            polarization='ez', angle_deg=30.)
        sim.add_probe((.04, .06, .003), 'ez')
    return sim


@pytest.mark.parametrize('entry', ['run', 'forward'])
@pytest.mark.parametrize('kind,words', [('upml', 'float32 UPML update'),
                                      ('oblique', 'complex64 fields')])
def test_float64_combination_refused(entry, kind, words):
    """rfx#2613: both public entries refuse before stepping, without tracker text."""
    with enable_x64():
        sim = precision_scene(kind, 'float64')
        with pytest.raises(NotImplementedError, match=words) as error:
            getattr(sim, entry)(n_steps=1)
        assert "precision='float32'" in str(error.value)
        assert '#' not in str(error.value)


@pytest.mark.parametrize('kind', ['upml', 'oblique'])
@pytest.mark.parametrize('precision', ['float32', 'mixed'])
def test_lower_precision_still_admitted(kind, precision):
    """rfx#2613: the new combination rule applies only to float64 declarations."""
    from rfx.runners._admission import admit
    with enable_x64():
        sim = precision_scene(kind, precision)
        admit(sim, 'run_uniform')
        admit(sim, 'fwd_uniform')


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


@pytest.mark.parametrize("entry", ["Rg", "Fg"])
def test_graded_float64_upml_refused(entry, before_step):
    """Graded meshes refuse UPML before checking the update's precision."""
    import numpy as np
    from tests.admission import solve

    with enable_x64():
        sim = Simulation(10e9, (.010,)*3, dx=.001, boundary="upml", cpml_layers=2,
                         precision="float64", dz_profile=np.full(10, .001))
        with pytest.raises(ValueError, match="boundary='upml' does not support.*non-uniform"):
            solve(sim, entry)
