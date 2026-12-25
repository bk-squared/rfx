"""The real-field Bloch helper applies a real phase and refuses any other (#3391)."""

import jax
import numpy as np
import pytest

from rfx.core.yee import init_state
from rfx.stepping.floquet import apply_bloch_periodic_x


def _state():
    state = init_state((4, 3, 3))
    return state._replace(ez=state.ez.at[-1].set(1.0))


@pytest.mark.parametrize("degrees", [60., 90., 179.])
def test_a_phase_with_an_imaginary_part_is_refused(degrees):
    with pytest.raises(NotImplementedError, match="phase_x=.*imaginary part"):
        apply_bloch_periodic_x(_state(), np.exp(1j * np.deg2rad(degrees)))


def test_a_traced_complex_phase_is_refused():
    wrap = jax.jit(lambda phase: apply_bloch_periodic_x(_state(), phase).ez)
    for phase in (1., -1.):
        with pytest.raises(NotImplementedError, match="traced complex value.*real.*dtype"):
            wrap(np.complex64(phase))
        np.testing.assert_array_equal(wrap(np.float32(phase))[0], phase)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("degrees,wrapped", [(0., 1.), (180., -1.), (360., 1.)])
def test_a_real_phase_wraps_the_field(degrees, wrapped, dtype):
    phase = np.exp(1j * np.deg2rad(degrees)).astype(dtype)
    np.testing.assert_array_equal(np.asarray(apply_bloch_periodic_x(_state(), phase).ez[0]), wrapped)


def test_a_real_scalar_wraps_the_field():
    np.testing.assert_array_equal(np.asarray(apply_bloch_periodic_x(_state(), 1.).ez[0]), 1.)
