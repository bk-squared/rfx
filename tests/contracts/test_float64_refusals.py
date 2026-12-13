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
@pytest.mark.parametrize('kind', ['upml', 'oblique'])
def test_float64_combination_admitted(entry, kind):
    """C11 Design line 112 admits float64 UPML and oblique fields."""
    import jax
    import jax.numpy as jnp
    with enable_x64():
        sim = precision_scene(kind, 'float64')
        result = getattr(sim, entry)(n_steps=1)
        jax.block_until_ready(result)
        if entry == 'run':
            assert result.state.ex.dtype == jnp.float64
        assert result.time_series.dtype == jnp.float64


@pytest.mark.parametrize('kind', ['upml', 'oblique'])
@pytest.mark.parametrize('precision', ['float32', 'mixed'])
def test_lower_precision_still_admitted(kind, precision):
    """C11 Design line 70 refuses mixed oblique before stepping."""
    from rfx.errors import RfxUnsupported
    from rfx.runners._admission import admit
    with enable_x64():
        sim = precision_scene(kind, precision)
        for lane in ('run_uniform', 'fwd_uniform'):
            if (kind, precision) == ('oblique', 'mixed'):
                with pytest.raises(RfxUnsupported, match='half-precision complex field dtype'):
                    admit(sim, lane)
            else:
                admit(sim, lane)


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
