"""The shared period-to-step conversion."""

from copy import copy

import numpy as np


def uniform_step_dt(grid, stencil_order):
    """Resolve the executed Yee step from the nominal Courant step."""
    from rfx._internal._uniform_specs import _ORDER4_CFL_FACTOR

    return grid.dt * _ORDER4_CFL_FACTOR if stencil_order == 4 else grid.dt


def uniform_drive_grid(grid, stencil_order):
    """Give grid-based drive builders the field clock without mutating the mesh.

    The stepper and result metadata receive the original grid so the
    stencil factor is applied exactly once.
    """
    if stencil_order == 2:
        return grid
    drive_grid = copy(grid)
    drive_grid.dt = uniform_step_dt(grid, stencil_order)
    return drive_grid


def uniform_steps_for_periods(grid, stencil_order, num_periods):
    """Cover the requested duration with whole executed steps."""
    return uniform_drive_grid(grid, stencil_order).num_timesteps(num_periods=num_periods)


def steps_for_periods(dt: float, freq_max: float, num_periods: float) -> int:
    """Return the steps covering num_periods periods of freq_max at dt.

    This is the only place this rule may be written, enforced by
    test_no_inline_step_count_outside_the_rule.
    """
    from jax.errors import ConcretizationTypeError
    try:
        dt = float(dt)
    except ConcretizationTypeError:
        from rfx._traced_inputs import TracedStaticInput
        raise TracedStaticInput(
            "The number of time steps follows the time step, and the time step is traced here "
            "(a traced cell width moves it). Pass n_steps=.") from None
    return int(np.ceil(float(num_periods) * (1.0 / float(freq_max)) / dt))
