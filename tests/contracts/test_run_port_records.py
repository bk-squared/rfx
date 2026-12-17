"""The main run record exposes the same port observations as forward."""
import jax
import numpy as np
import pytest

from tests._one_device_parity import assert_multi_device
from tests.contracts.path_equivalence.comparison import compare
from tests.contracts.run_forward_census import BUILDERS, SOURCE, base_scene, invoke


@pytest.mark.parametrize('kind,path', [
    ('lumped', 'uniform'), ('wire', 'uniform'),
    ('wire', 'graded'), ('lumped', 'graded'),
])
def test_main_port_records_match_forward(kind, path):
    def declaration():
        sim = base_scene(path, source=False)
        options = {'extent': .003} if kind == 'wire' else {}
        return sim.add_port(SOURCE, 'ez', impedance=50., **options)

    bins = np.linspace(2e9, 20e9, 50, dtype=np.float32)
    actual = declaration().run(n_steps=150, skip_preflight=True, s_param_freqs=bins)
    expected = declaration().forward(n_steps=150, skip_preflight=True, checkpoint=False,
                                     port_s11_freqs=bins)
    field = f'{kind}_port_sparams'
    got, want = getattr(actual, field), getattr(expected, field)
    assert got is not None, field
    assert want is not None
    assert len(got) == len(want) == 1
    for (meta, accs), (ref_meta, ref_accs) in zip(got, want, strict=True):
        assert jax.tree.structure(meta) == jax.tree.structure(ref_meta)
        for a, b in zip(jax.tree.leaves(meta), jax.tree.leaves(ref_meta), strict=True):
            np.testing.assert_array_equal(a, b)
        assert len(accs) == len(ref_accs)
        for a, b in zip(accs, ref_accs, strict=True):
            np.testing.assert_array_equal(a, b)
    assert len(actual.sparam_time_records) == len(expected.sparam_time_records) == 1
    for got_record, want_record in zip(actual.sparam_time_records, expected.sparam_time_records, strict=True):
        assert (got_record.id, got_record.kind, got_record.channels) == (
            want_record.id, want_record.kind, want_record.channels)
        np.testing.assert_array_equal(got_record.samples, want_record.samples)


@pytest.mark.parametrize('kind', ['lumped', 'wire'])
def test_run_settling_bins_follow_float64_request(kind):
    """The port records hold the requested bins in float32."""
    sim = base_scene('uniform', source=False)
    sim.add_port(SOURCE, 'ez', impedance=50., **({'extent': .003} if kind == 'wire' else {}))
    bins = np.linspace(2.1e9, 19.7e9, 37)
    result = sim.run(n_steps=150, skip_preflight=True, s_param_freqs=bins)
    assert len(result.freqs) == 37
    for key in ('share_per_bin', 'error_per_bin'):
        assert len(result.settling_witness[key]) == len(result.freqs), key


def test_graded_run_returns_lumped_main_record():
    sim = base_scene('graded', source=False)
    sim.add_port(SOURCE, 'ez', impedance=50.)
    result = sim.run(n_steps=150, skip_preflight=True)
    assert result.lumped_port_sparams is not None


def test_two_device_uniform_run_returns_lumped_main_record():
    devices = jax.devices('cpu')
    if len(devices) < 2:
        pytest.skip('Need >=2 JAX devices. Set XLA_FLAGS=--xla_force_host_platform_device_count=2 before importing jax.')
    sim = base_scene('uniform', source=False)
    sim.add_port(SOURCE, 'ez', impedance=50.)
    bins = np.linspace(2e9, 20e9, 50, dtype=np.float32)
    result = sim.run(n_steps=150, skip_preflight=True, s_param_freqs=bins, devices=devices[:2])
    assert result.lumped_port_sparams is not None


def test_one_device_graded_lumped_refuses_off_record_s():
    from rfx.errors import RfxUnsupported

    sim = base_scene('graded', source=False).add_port(SOURCE, 'ez', impedance=50.)
    with pytest.raises(RfxUnsupported, match='s_param_n_steps'):
        sim.run(n_steps=70, skip_preflight=True, s_param_freqs=[5e9], s_param_n_steps=140)


def _check_port_witness(reference, actual, bins):
    assert reference['scored_port_record_ids'] == actual['scored_port_record_ids'] == ['port:0:mode:0']
    assert reference['skipped_port_records'] == actual['skipped_port_records'] == []
    for witness in (reference, actual):
        assert sorted(row['route'] for row in witness['runs']) == ['probe_records', 's_channels']
    rows = {row['route']: row for row in reference['runs']}
    for left, right in [(reference, actual)] + [(rows[r['route']], r) for r in actual['runs']]:
        assert left['status'] == right['status'] == 'pass'
        assert left['reason'] == right['reason']
        np.testing.assert_array_equal(left['worst_freq_hz'], right['worst_freq_hz'])
        for name in ('share_per_bin', 'error_per_bin'):
            assert np.shape(left[name]) == bins.shape and np.any(left[name])
            compare(left[name], right[name], record=name, kind='accumulated', measurements=[])


def _check_graded_port(reference, actual, kind, bins):
    for result in (reference, actual):
        np.testing.assert_array_equal(result.freqs, bins)
        assert result.time_series.shape == (900, 1) and np.any(np.asarray(result.time_series))
        assert result.s_params.shape == (1, 1, bins.size) and np.any(np.asarray(result.s_params))
    compare(reference.time_series, actual.time_series, record='time_series', kind='step', measurements=[])
    compare(reference.s_params, actual.s_params, record='s_params', kind='accumulated', measurements=[])
    field = f'{kind}_port_sparams'
    (expected,), (observed,) = getattr(reference, field), getattr(actual, field)
    assert len(expected[1]) == len(observed[1]) == (3 if kind == 'lumped' else 5)
    for index, (a, b) in enumerate(zip(expected[1], observed[1], strict=True)):
        assert np.shape(a) == bins.shape
        compare(a, b, record=f'{field}[{index}]', kind='accumulated', measurements=[])
    _check_port_witness(reference.settling_witness, actual.settling_witness, bins)


@pytest.mark.distributed
@pytest.mark.parametrize('declaration,kind', [('P-lumped', 'lumped'), ('P-wire-driven', 'wire')])
def test_graded_port_observations_across_entries_and_devices(declaration, kind):
    """The longer record exercises both the S and the probe tail estimates."""
    bins = np.array([2e9, 5e9, 8e9])
    results = {}
    for path in ('graded', 'multi-device-graded'):
        for entry in ('run', 'forward'):
            options = (dict(compute_s_params=True, s_param_freqs=bins) if entry == 'run'
                       else dict(port_s11_freqs=bins))
            sim = BUILDERS[declaration](path)
            result = invoke(sim, entry, path, 900, options)
            if path == 'multi-device-graded':
                assert_multi_device(sim, result)
            results[path, entry] = result
    for entry in ('run', 'forward'):
        _check_graded_port(results['graded', entry], results['multi-device-graded', entry], kind, bins)
    _check_graded_port(results['multi-device-graded', 'run'],
                       results['multi-device-graded', 'forward'], kind, bins)
