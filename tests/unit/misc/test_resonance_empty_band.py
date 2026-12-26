"""A band without a resonance gives an empty list, whatever rings above it."""
import numpy as np
import pytest

from rfx.harminv import matrix_pencil

GHZ = 1e9
BOX = np.sort([149.896229 * np.hypot(m / 40, n / 25) for m in (1, 2, 3) for n in (1, 2)]) * GHZ
STEPS = [1.9066e-12 * cell for cell in (0.5, 0.6, 0.75, 0.9, 1.0, 1.25)]


def ringing(step, modes, duration=22e-9):
    t = np.arange(int(duration / step)) * step
    return sum(size * np.exp(-np.pi * f * t / q) * np.cos(2 * np.pi * f * t + 0.3 * k)
               for k, (f, q, size) in enumerate(modes))


@pytest.mark.parametrize("quality", [10.0, 100.0, 3000.0])
@pytest.mark.parametrize("step", STEPS)
def test_no_mode_is_listed_below_the_lowest(step, quality):
    record = ringing(step, [(f, quality, 1.0) for f in BOX])
    for low in np.arange(0.5, 5.6, 0.5):
        for high in np.arange(low + 0.5, min(low + 2.0, 6.0) + 0.1, 0.5):
            assert matrix_pencil(record, step, low * GHZ, high * GHZ) == [], (low, high)


@pytest.mark.parametrize("level", [20, 40, 50])
@pytest.mark.parametrize("step", STEPS)
def test_a_weak_mode_is_listed_alone(step, level):
    for f in (1.3, 1.7, 2.2, 2.7, 3.4, 4.3):
        record = ringing(step, [(g, 100.0, 1.0) for g in BOX] + [(f * GHZ, 60.0, 10 ** (-level / 20))])
        (mode,) = matrix_pencil(record, step, (f - 0.6) * GHZ, (f + 0.6) * GHZ)
        assert mode.freq == pytest.approx(f * GHZ, rel=2e-3)
        assert mode.Q == pytest.approx(60.0, rel=0.1)


def test_content_far_below_the_leak_level_is_not_a_mode():
    record = ringing(STEPS[0], [(f, 100.0, 1.0) for f in BOX] + [(2.2 * GHZ, 60.0, 1e-8)])
    assert matrix_pencil(record, STEPS[0], 1.6 * GHZ, 2.8 * GHZ) == []
