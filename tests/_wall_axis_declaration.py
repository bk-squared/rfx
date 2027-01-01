"""Explicit warning witnesses for fixtures whose off-node drawing is intentional."""
import math
import warnings


def assert_declared_wall_warning(sim, axes=None):
    """Check an intentional off-node fixture's warning with independent arithmetic.

    Callers may name their closed axes; otherwise use the explicit boundary. Profiled axes keep their declared profile;
    the expected warning uses ordinary half-up arithmetic, not a grid helper.
    On a uniform mesh a conformal pair of walls stands where it is drawn and warns of nothing; a graded mesh cuts no wall.
    An early build of a periodic axis that is not yet whole cells would meet the periodic-divisor refusal instead of the wall warning.
    """
    assert sim._snap == 'declared'
    if sim._dx is not None and any(
            getattr(sim._boundary_spec, a).lo == 'periodic'
            and abs(sim._domain['xyz'.index(a)] / sim._dx - round(sim._domain['xyz'.index(a)] / sim._dx)) > 1e-6
            for a in 'xyz'):
        return sim
    if axes is None:
        axes = [a for a in 'xyz' if all(getattr(getattr(sim._boundary_spec, a), side)
                in ('pec', 'pmc') for side in ('lo', 'hi'))]
    dx = sim._dx
    assert dx is not None, 'automatic spacing must be fitted, not accepted by snap'
    cut = [a for a in axes if not sim._uses_nonuniform_mesh and {f'{a}_lo', f'{a}_hi'} <= set(sim._boundary_spec.conformal_faces())]
    expected = any(
        abs(max(1, math.floor(sim._domain['xyz'.index(a)] / dx + .5)) * dx
            / sim._domain['xyz'.index(a)] - 1) > .01
        for a in axes if a not in cut and getattr(sim, f'_d{a}_profile') is None
        and not (a == 'z' and sim._mode.startswith('2d')))
    if not expected and not cut:
        return sim
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        sim._build_realized_grid()
    wall = [w for w in caught if 'wall axis ' in str(w.message)]
    assert bool(wall) == expected, [str(w.message) for w in caught]
    if wall:
        assert all(issubclass(w.category, UserWarning) for w in wall)
        assert all('nearest dx=' in str(w.message) for w in wall)
    return sim
