"""Fixed-record admission distinguishes the run drive scan from forward."""
from dataclasses import replace

import pytest

from rfx.errors import RfxRefusal, RfxUnsupported
from rfx.ringdown import refuse_run_request, refuse_forward_request
from rfx.ringdown._distributed import UNIFORM_PORTS, LEGACY_PORTS, MULTIPROCESS, UNTIL_IDENTIFIED
from tests._multi_device_scene import host_devices
from tests._multidevice_ringdown import scene, evaluate

pytestmark = pytest.mark.distributed


@pytest.mark.parametrize('path', ['graded', 'uniform', 'legacy'])
def test_supported_request_checks(path):
    devices = host_devices(2)
    sim, _, spec, _, _ = scene(path)
    refuse_run_request(sim, spec, devices=devices, until_decay=None, compute_s_params=path != 'legacy')
    refuse_forward_request(sim, spec, distributed=True, devices=devices, emit_time_series=True)


@pytest.mark.parametrize('path', ['graded', 'legacy'])
def test_distributed_completion_needs_recorded_channels(path, before_step):
    devices = host_devices(2)
    sim, _, spec, _, _ = scene(path)
    with pytest.raises(RfxRefusal, match='emit_time_series=False'):
        evaluate(sim, path, 'forward', 16, devices, spec=spec, emit_time_series=False)


@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_distributed_probe_completion_refuses_mixed_port(entry, before_step):
    from tests._multidevice_ringdown import BINS
    devices = host_devices(2)
    sim, _, spec, _, _ = scene('graded')
    spec = replace(spec, probe_freqs=BINS)
    with pytest.raises(RfxUnsupported, match='run them as two calls'):
        evaluate(sim, 'graded', entry, 16, devices, spec=spec)


@pytest.mark.parametrize('case', ['uniform_ports', 'legacy_ports', 'legacy_ntff', 'multiprocess'])
def test_same_named_refusal_before_stepping(case, monkeypatch):
    devices = host_devices(2)
    from rfx.stepping import prepared
    def step(*args, **kwargs):
        pytest.fail('refusal reached stepping')
    monkeypatch.setattr(prepared, 'advance', step)
    path = 'uniform' if case == 'uniform_ports' else 'graded'
    sim, _, spec, _, _ = scene(path)
    if case == 'uniform_ports':
        sim._ports.append(replace(sim._ports[0], excite=False))
        message = UNIFORM_PORTS
    elif case.startswith('legacy'):
        from rfx.boundaries.spec import BoundarySpec
        sim._boundary_spec = BoundarySpec(x='pec', y='pmc', z='pec')
        if case == 'legacy_ntff':
            sim, _, spec, _, _ = scene('legacy', ntff=True)
            sim._boundary_spec = BoundarySpec(x='pec', y='pmc', z='pec')
            path = 'legacy'
            message = 'Graded multi-device NTFF require the wrapped step; PMC is not supported'
        else:
            message = LEGACY_PORTS
    else:
        from rfx.runners import distributed_v2
        monkeypatch.setattr(distributed_v2, '_spans_other_processes', lambda devices: True)
        message = MULTIPROCESS
    errors = []
    for entry in ('run', 'forward'):
        with pytest.raises(NotImplementedError) as error:
            evaluate(sim, path, entry, 16, devices, spec=spec)
        errors.append(str(error.value))
    assert errors == [message, message]


def test_until_identified_refused_before_stepping(monkeypatch):
    devices = host_devices(2)
    from rfx.stepping import prepared
    monkeypatch.setattr(prepared, 'advance', lambda *a, **k: pytest.fail('stepping'))
    sim, _, spec, _, _ = scene('graded')
    with pytest.raises(NotImplementedError) as error:
        evaluate(sim, 'graded', 'run', 16, devices, spec=spec, until_identified=True)
    assert str(error.value) == UNTIL_IDENTIFIED


@pytest.mark.parametrize('option', ['checkpoint', 'checkpoint_every', 'checkpoint_segments'])
def test_uniform_forward_keeps_existing_option_refusal(option, monkeypatch):
    from tests._multidevice_ringdown import record_length, BINS
    from rfx.stepping import prepared
    devices = host_devices(2)
    sim, _, spec, _, _ = scene('uniform')
    n = record_length('uniform')
    def step(*args, **kwargs):
        pytest.fail('unsupported option reached stepping')
    monkeypatch.setattr(prepared, 'advance', step)
    values = {'checkpoint': True, 'checkpoint_every': 7, 'checkpoint_segments': 2}
    messages = []
    for completion in (None, spec):
        options = dict(checkpoint=False)
        options[option] = values[option]
        with pytest.raises(NotImplementedError) as error:
            sim.forward(distributed=True, devices=devices, n_steps=n, skip_preflight=True,
                port_s11_freqs=BINS, ringdown=completion, **options)
        messages.append(str(error.value))
    assert messages[0] == messages[1]
    assert option in messages[0]


def test_uniform_forward_keeps_traced_port_s_refusal(monkeypatch):
    import jax
    from tests._multidevice_ringdown import record_length, BINS
    from rfx.stepping import prepared
    devices = host_devices(2)
    sim, _, spec, _, _ = scene('uniform')
    n = record_length('uniform')
    def step(*args, **kwargs):
        pytest.fail('traced port S reached stepping')
    monkeypatch.setattr(prepared, 'advance', step)
    messages = []
    for completion in (None, spec):
        def forward():
            return sim.forward(distributed=True, devices=devices, n_steps=n,
                checkpoint=False, skip_preflight=True, port_s11_freqs=BINS,
                ringdown=completion).s_params
        with pytest.raises(NotImplementedError) as error:
            jax.jit(forward)()
        messages.append(str(error.value))
    assert messages[0] == messages[1]
    assert 'cannot compute port S-parameters inside jax.jit' in messages[0]


def test_graded_two_wire_run_admitted_forward_still_refused():
    devices = host_devices(2)
    sim, _, spec, _, _ = scene('graded', two_wire=True)
    refuse_run_request(sim, spec, devices=devices, until_decay=None, compute_s_params=True)
    with pytest.raises(NotImplementedError, match='graded multi-wire-port forward'):
        refuse_forward_request(sim, spec, distributed=True, devices=devices, emit_time_series=True)


@pytest.mark.parametrize('completion', [False, True])
def test_graded_two_wire_off_record_refused_before_stepping(completion, monkeypatch):
    from tests.admission import forbid_steps
    from tests._multidevice_ringdown import record_length
    devices = host_devices(2)
    n = record_length('graded', two_wire=True)
    forbid_steps(monkeypatch)
    for selected in (None, devices):
        sim, _, spec, _, _ = scene('graded', two_wire=True)
        with pytest.raises(NotImplementedError, match='s_param_n_steps'):
            evaluate(sim, 'graded', 'run', n, selected,
                     spec=spec if completion else None, s_param_n_steps=n + 1)


def test_graded_single_passive_wire_still_needs_a_drive(before_step):
    devices = host_devices(2)
    sim, _, _, _, _ = scene('graded')
    sim._ports[0] = replace(sim._ports[0], excite=False)
    with pytest.raises(NotImplementedError, match="passive port's S column needs a drive"):
        evaluate(sim, 'graded', 'run', 16, devices)


def test_graded_ringdown_cannot_attribute_simultaneous_drives(before_step):
    sim, _, spec, _, _ = scene('graded', two_wire=True)
    sim._ports = [replace(p, excite=True) for p in sim._ports]
    with pytest.raises(NotImplementedError, match='one isolated drive'):
        evaluate(sim, 'graded', 'run', 16, host_devices(2), spec=spec)
