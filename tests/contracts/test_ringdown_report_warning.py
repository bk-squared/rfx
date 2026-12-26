"""A finite completion can still fail a check when its host report is read."""

import sys
import warnings

import numpy as np
import pytest

from rfx.errors import AccuracyWarning
from rfx.ringdown import RingdownSpec
from tests.unit.sparams import test_ringdown_probe_channels as probes
from tests.unit.sparams.test_ringdown_run import FREQS, _box, _digest


@pytest.mark.parametrize("field", ["s_params", "probe_spectra"])
def test_failed_forward_witness_warns_once_on_first_report_read(field):
    """The short PEC cavity record cannot meet the requested error tolerance."""
    if field == "s_params":
        sim, spec = _box("uniform"), RingdownSpec(witness_tol=1e-12)
        request = {"port_s11_freqs": FREQS}
    else:
        sim, spec = probes.box(), probes.spec(witness_tol=1e-12)
        request = {}
    result = sim.forward(n_steps=600, skip_preflight=True, ringdown=spec, **request).ringdown
    spectrum = getattr(result, field)
    assert np.all(np.isfinite(spectrum))
    digest = {}
    _digest(spectrum, field, digest)
    print(digest, file=sys.stderr)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", AccuracyWarning)
        report = result.report
        assert report.completed and not report.ok
        assert result.report is report
    messages = [str(w.message) for w in caught if issubclass(w.category, AccuracyWarning)]
    assert len(messages) == 1, messages
    assert f"ForwardResult.ringdown.{field}" in messages[0]
    for witness in report.witnesses:
        if witness.judged and not witness.ok:
            assert witness.name in messages[0]
