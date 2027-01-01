"""Dispersion-pole mask keying helpers.

Lives in its own module (imported by ``rfx/api/_compile.py`` at ``import
rfx`` time). It was split out to dodge the ``rfx.geometry.rasterize``
submodule/function name collision that once clobbered the public
``rasterize`` FUNCTION (broke the rcs_scattering tutorial). That landmine
is now fixed at the source — the offending submodule was renamed to
``rfx/geometry/rasterize_grid.py``, so no ``rasterize``
submodule exists to shadow the function. This module stays separate for
organisation; the split is no longer load-bearing.
"""

from __future__ import annotations
from rfx._warning_origin import user_stacklevel

from rfx.errors import AccuracyWarning
import warnings

from rfx.core.jax_utils import is_tracer
from rfx.materials.relative_strength import RelativeStrength


def _pole_key(pole):
    """Mask-dict key for a dispersion pole.

    Key by VALUE whenever value equality is decidable: equal-valued
    poles from different ``add_material`` calls merge into one
    ``(pole, mask)`` entry, so overlapping geometry cannot apply the
    same pole twice (``init_debye`` / ``init_lorentz`` sum
    contributions over entries — a duplicate entry would silently
    double delta_eps on overlap cells). Plain id-keying for all poles
    doubles the overlap-cell beta ratio: measured 2.000 vs 1.000.

    Key resolution order:

    1. Hashable pole (plain Python-float fields) — the pole itself.
       Byte-identical to the historical dict-key behaviour.
    2. Unhashable but EAGER fields (e.g. ``jnp.float32(1.5)``, an
       unhashable scalar ``jax.Array``) — a plain tuple of
       ``float()``-coerced fields. Value equality IS decidable here;
       a NamedTuple hashes/compares equal to the plain tuple of the
       same values, so eager-array and Python-float spellings of the
       same pole also merge with each other. CAVEAT: that cross-
       spelling merge holds only for values exactly representable in
       the array dtype — ``jnp.float32(0.1)`` ``float()``-coerces to
       0.10000000149011612, which differs from Python ``0.1``, so the
       two spellings key as TWO entries and overlapping geometry
       applies the pole twice (double delta_eps on the overlap
       cells). Spell a shared pole consistently, or use exactly
       representable values (0.5, 1.5, ...).
    3. Fields carrying JAX TRACERS — ``id(pole)``. Value equality is
       undecidable at trace time; identity is the only stable key
       (the documented differentiable-dispersion path).
    4. Eager but not ``float()``-coercible — fields that are
       non-scalar arrays OR scalars ``float()`` rejects (e.g. a
       complex 0-d array) — ``id(pole)`` plus a loud ``UserWarning``:
       such poles will not dedupe against value-equal duplicates
       (fail-loud beats silent double-counting).
    """
    from rfx.materials.pole_map import is_map
    if is_map(pole):
        return id(pole)
    try:
        hash(pole)
        return pole
    except TypeError:
        pass
    if any(is_tracer(f) for f in pole):
        return id(pole)
    try:
        return tuple(f if isinstance(f, RelativeStrength) else float(f) for f in pole)
    except (TypeError, ValueError):
        warnings.warn(
            f"Dispersion pole {pole!r} has unhashable fields that "
            f"cannot be coerced to float (non-scalar arrays or "
            f"non-float-coercible scalars, e.g. a complex 0-d array); "
            f"keying its geometry mask by object identity. "
            f"Value-equal duplicates of this pole will NOT dedupe and "
            f"can double-apply delta_eps on overlapping geometry"
            f".",
            AccuracyWarning,
            stacklevel=user_stacklevel(),
        )
        return id(pole)


def accumulate_poles(masks_by_pole: dict, poles, mask) -> None:
    """Merge the cells of one body into the entries of its material's poles (see ``_pole_key``).

    Values are ``(pole, mask)`` pairs, and the first pole object seen is kept. A pole listed again in the material
    has an entry of its own for every repetition, which the same repetition in another body shares: the cell then
    holds the pole as often as its material lists it, and two bodies on one cell hold it no more often.
    """
    listed: dict = {}
    for pole in poles or ():
        key = _pole_key(pole)
        listed[key] = nth = listed.get(key, 0) + 1
        if nth > 1:
            key = "repeated", key, nth
        first, cells = masks_by_pole.get(key, (pole, None))
        masks_by_pole[key] = first, mask if cells is None else cells | mask


def _clear_pole_masks(masks_by_pole: dict, mask) -> None:
    """Remove ``mask``'s cells from every pole collected so far.

    A later geometry entry replaces the cells it covers ("last declaration
    wins" for eps_r, sigma and mu_r); the poles of what was there before go
    with them. Without this a block drawn inside a dispersive body kept the
    body's poles under the block's own permittivity.
    """
    for key, (pole, previous) in list(masks_by_pole.items()):
        masks_by_pole[key] = (pole, previous & ~mask)


def _spec_from_pole_masks(masks_by_pole: dict):
    """Build a ``(poles, masks)`` spec tuple, or None when empty."""
    if not masks_by_pole:
        return None
    entries = list(masks_by_pole.values())
    return ([p for p, _ in entries], [m for _, m in entries])


def spec_without_cells(spec, window):
    """The ``(poles, masks)`` spec without the poles of the cells in ``window``."""
    if spec is None:
        return None
    entries = {k: (pole, mask.at[window].set(False)) for k, (pole, mask) in enumerate(zip(*spec))}
    return _spec_from_pole_masks({k: entry for k, entry in entries.items() if bool(entry[1].any())})
