"""A slow line beyond the identification band can still reach read bins."""

from dataclasses import replace

import numpy as np
import pytest

from rfx.sparams import _tail_witness as witness


@pytest.mark.parametrize("sign", [-1, 1])
def test_folded_slow_line_cannot_pass(sign):
    dt = 5.719724608593016e-13
    n = 17484
    bins = np.array([6., 7.15, 10.]) * 1e9
    pole = -np.pi * 32.5e9 / 1300 + sign * 2j * np.pi * 32.5e9
    t = np.arange(n) * dt
    y = np.exp(pole * t)
    step = (pole - 2j * np.pi * bins) * dt
    omitted = dt * np.exp(step * n) / -np.expm1(step)
    recorded = dt * (np.exp(-2j * np.pi * np.outer(bins, t)) @ y)
    exact = abs(omitted / recorded)
    assert np.all(exact > .01)
    result = witness.tail_share_witness([("probe", y)], dt, 0, bins, freq_max=11e9)
    assert result.status == "fail"
    np.testing.assert_allclose(result.share_per_bin, exact, rtol=1e-6)


def test_refused_wider_fit_withholds_reader_pass(monkeypatch):
    dt = 5.719724608593016e-13
    t = np.arange(17484) * dt
    y = np.exp((-np.pi * 32.5e9 / 1300 + 2j * np.pi * 32.5e9) * t)
    base = witness._IDENTIFICATION

    def limited(*args, freq_max, **kwargs):
        if freq_max > 11e9:
            raise ValueError("wider fit over memory budget")
        return base.identify(*args, freq_max=freq_max, **kwargs)

    monkeypatch.setattr(witness, "_IDENTIFICATION", replace(base, identify=limited))
    result = witness.tail_share_witness(
        [("v", y), ("ref", 1000 * y)], dt, 0, [7.15e9], freq_max=11e9,
        scale_groups={"v": "V", "ref": "V"},
        reader={"sampling": {}, "entries": {"ratio": ({"v": 1.}, {"ref": 1.})}})
    assert result.status_per_entry == {"ratio": "undetermined"}
    assert np.isnan(result.db)
    assert "wider fit over memory budget" in result.reason
