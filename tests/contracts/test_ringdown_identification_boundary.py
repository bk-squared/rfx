"""The identification record of a real run holds what the ring-down fit was given."""
import jax
import numpy as np
import pytest

from rfx import ringdown as rd
from tests.contracts.test_ringdown_identification_record import capture_identify, check_calls
from tests.unit.sparams.test_ringdown_early_stop import _stop_run
from tests.unit.sparams.test_ringdown_forward import _kw
from tests.unit.sparams.test_ringdown_probe_channels import PROBES, SHORTEST, box, spec
from tests.unit.sparams.test_ringdown_run import FREQS, N_LONG, N_SHORT, _box


@pytest.fixture(autouse=True)
def drop_compiled_programs():
    """Each case compiles its own programs; kept together they hold several GiB."""
    yield
    jax.clear_caches()


@pytest.mark.parametrize("x64", (False, True))
@pytest.mark.parametrize("lane", ("uniform", "graded"))
@pytest.mark.parametrize("mode", ("ports", "probes"))
@pytest.mark.parametrize("entry", ("run", "forward"))
def test_real_identification_boundary(monkeypatch, lane, mode, entry, x64):
    captures = capture_identify(monkeypatch)
    with jax.enable_x64(x64):
        if mode == "probes":
            result = getattr(box(lane), entry)(n_steps=SHORTEST[lane],
                                               skip_preflight=True, ringdown=spec())
        else:
            bins = (_kw(lane) if entry == "forward" else
                    dict(compute_s_params=True, s_param_freqs=FREQS))
            result = getattr(_box(lane), entry)(n_steps=N_SHORT[lane], skip_preflight=True,
                                               ringdown=rd.RingdownSpec(identification_probes=PROBES), **bins)
        record = rd.identification_record(result)
    assert (record.entry, record.lane, record.mode) == (entry, lane, mode)
    dtype = np.float32 if entry == "forward" and mode == "probes" and not x64 else np.float64
    check_calls(record, captures, callback_dtype=dtype)


@pytest.mark.parametrize("x64", (False, True))
@pytest.mark.parametrize("lane", ("uniform", "graded"))
def test_early_stop_retains_only_final_run(monkeypatch, lane, x64):
    captures = capture_identify(monkeypatch)
    original = rd._finish_host
    final_captures = []

    def finish(*args):
        start = len(captures)
        outcome = original(*args)
        final_captures.extend(captures[start:])
        return outcome

    monkeypatch.setattr(rd, "_finish_host", finish)
    with jax.enable_x64(x64):
        result = _stop_run(_box(lane), N_LONG[lane])
        record = rd.identification_record(result)
    assert record.n_record == result.ringdown.stop.n_stop < N_LONG[lane]
    check_calls(record, final_captures)


def test_probe_early_stop_keeps_existing_refusal():
    with pytest.raises(ValueError, match="early stop.*port S witness"):
        box().run(n_steps=600, ringdown=spec(), until_identified=True, skip_preflight=True)
