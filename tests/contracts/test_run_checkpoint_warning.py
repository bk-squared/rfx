"""Check Simulation.run at the last handoff before field stepping."""

import sys
import warnings
from unittest.mock import patch

import pytest

import rfx
from rfx.errors import ConfigurationWarning
from rfx.ringdown import RingdownSpec
from rfx.stepping import prepared
from tests.contracts.test_decay_stop_one_rule import _cube
from tests.unit.sparams.test_ringdown_run import FREQS, N_LONG, _box


class Handoff(Exception):
    pass


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("mesh", ["uniform", "graded"])
@pytest.mark.parametrize("route", ["fixed", "until_identified", "until_decay", "zero_decay"])
def test_run_checkpoint_warning(mesh, route, checkpoint):
    graded = mesh == "graded"
    callback = route == "until_identified"
    decay = route in ("until_decay", "zero_decay")
    if decay:
        sim = _cube(mesh)
        options = dict(until_decay=0.0 if route == "zero_decay" else 1e-3,
                       decay_max_steps=300)
    else:
        sim = _box(mesh)
        options = dict(n_steps=N_LONG[mesh], compute_s_params=True, s_param_freqs=FREQS,
                       ringdown=RingdownSpec(), until_identified=callback)

    with warnings.catch_warnings(record=True) as caught, patch.object(
        prepared, "advance", side_effect=Handoff
    ) as advance:
        warnings.simplefilter("always")
        with pytest.raises(Handoff):
            line = sys._getframe().f_lineno + 1
            sim.run(checkpoint=checkpoint, **options)

    advance.assert_called_once()
    stepper = advance.call_args.args[1]
    kwargs = advance.call_args.kwargs
    assert callable(kwargs.get("stop_fn")) is callback
    if graded:
        assert stepper is (rfx.nonuniform.run_nonuniform_until_decay
                           if decay or callback else rfx.run_nonuniform)
    else:
        assert stepper is (rfx.simulation.run_until_decay if decay else rfx.run)

    notices = [w for w in caught if "checkpoint" in str(w.message).lower()]
    unused = decay or (graded and callback)
    if not unused:
        assert kwargs["checkpoint"] is checkpoint
    if checkpoint and unused:
        notice, = notices
        assert notice.category is ConfigurationWarning
        assert (notice.filename, notice.lineno) == (__file__, line)
        message = str(notice.message)
        assert "checkpoint=True" in message and mesh in message
        assert ("until_decay" if decay else "until_identified") in message
    else:
        assert not notices
