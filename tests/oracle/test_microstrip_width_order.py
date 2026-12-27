"""A higher target impedance gives a narrower strip, also where the two synthesis forms meet."""

import math
import warnings

import numpy as np
import pytest

from rfx import microstrip_width

HEIGHT = 0.508e-3
ETA = 376.730313668


def _two_forms(z0, eps_r):
    b = ETA * math.pi / (2 * z0 * math.sqrt(eps_r))
    wide = 2 / math.pi * (b - 1 - math.log(2 * b - 1) + (eps_r - 1) / (2 * eps_r)
                          * (math.log(b - 1) + .39 - .61 / eps_r)) if b > 1 else -math.inf
    a = z0 / 60 * math.sqrt((eps_r + 1) / 2) + (eps_r - 1) / (eps_r + 1) * (.23 + .11 / eps_r)
    return wide, 8 * math.exp(a) / (math.exp(2 * a) - 2)


@pytest.mark.parametrize("eps_r,switch", [
    (1., 88.97), (1.06, 87.09), (1.7, 72.81), (2.2, 65.62), (2.94, 58.09), (3.5, 53.85),
    (4.5, 48.16), (6.15, 41.75), (10.2, 32.91)])
def test_width_falls_with_impedance_and_stays_with_the_two_forms(eps_r, switch):
    targets = np.unique(np.round(np.r_[np.linspace(.6 * switch, 1.6 * switch, 4001),
                                       np.linspace(.995 * switch, 1.015 * switch, 4001)], 9))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ratio = np.array([microstrip_width(z, HEIGHT, eps_r) / HEIGHT for z in targets])
    assert np.all(np.diff(ratio) < 0)
    assert ratio[0] > 2.5 and ratio[-1] < 1.5
    for z, u in zip(targets, ratio):
        wide, narrow = _two_forms(z, eps_r)
        former = wide if wide >= 2 else narrow
        if 1.5 < former < 2.5:
            assert abs(u / former - 1) < .013
        else:
            assert u == pytest.approx(former, rel=1e-13)


@pytest.mark.parametrize("eps_r,target", [(1., 20.79441541679836), (2.2, 11.458842)])
def test_a_wide_strip_does_not_depend_on_the_pole_of_the_narrow_form(eps_r, target):
    for z in (np.nextafter(target, 0), target, np.nextafter(target, np.inf)):
        assert microstrip_width(float(z), HEIGHT, eps_r) / HEIGHT == pytest.approx(
            _two_forms(1.001 * target, eps_r)[0], rel=5e-3)
