"""Polarization corrections on independent Debye and Lorentz support boxes."""
from functools import partial

import jax
import jax.numpy as jnp

from rfx.materials.debye import per_component
from rfx.model.pole_support import on_box as local_factor, on_grid


def region(box):
    return () if box is None else box.slices


def scan_factors(dc, lc, carry, dt):
    """Slice outside scan so transposition accumulates only local cotangents.

    The loss and Cb still drive the full field. For mixed media the common
    denominator needs both full grids before either coupling is cropped.
    """
    from rfx.model.dispersive_poles import CombinedDebyeCoeffs, mixed_e_component_coeffs

    def crop(coeffs, key, names):
        box = carry[key].box
        return coeffs._replace(**{
            name: jax.tree.map(lambda a: local_factor(a, box), getattr(coeffs, name))
            for name in names})

    if dc is not None and lc is not None:
        loss, cb, cd, cl = zip(*(mixed_e_component_coeffs(dc, lc, c, dt) for c in range(3)))
        dc = CombinedDebyeCoeffs(loss, cb, cd, dc.relax, dc.beta, dc.box)
        lc = lc._replace(cc=cl)
    if dc is not None:
        dc = crop(dc, 'debye', ('relax', 'beta', 'cc'))
    if lc is not None:
        lc = crop(lc, 'lorentz', ('damping', 'restoring', 'c', 'cc'))
    return dict(debye_coeffs=dc, lorentz_coeffs=lc)


def prepare_uniform_poles(invariants, carry):
    """Take the pole and absorber windows in the final padded field frame."""
    from dataclasses import replace
    from rfx.stepping.absorber import scan_absorber

    ctx = invariants["ctx"]
    factors = scan_factors(ctx.debye_coeffs, ctx.lorentz_coeffs, carry, ctx.dt)
    plan = ctx.pad_plan
    faces = scan_absorber(ctx, invariants, carry, ctx.grid,
                          frame=None if plan is None else plan.frame)
    invariants["ctx"] = replace(ctx, **factors)
    if faces:
        invariants["cpml_face_curl"] = faces["cpml_face_curl"]
        invariants["cpml_inv_eps_r"] = faces["cpml_inv_eps_r"]
        invariants["e_loss"] = faces["e_loss"]


def expand(value, box, shape):
    """Additive zero off support, including vector alignment rows."""
    return on_grid(value, box, shape)


def correction(cc, p, box, shape):
    """Keep a single pole's multiply next to the E addition for fused rounding.

    With several poles the reduction precedes the addition, so reduce on
    the support before extending the result to the field. The backward pass
    keeps the support and extends it again, not the extended arrays.
    """
    return jax.checkpoint(partial(_correction, box=box, shape=tuple(shape)))(cc, p)


def _correction(cc, p, *, box, shape):
    weight = local_factor(cc, box)
    if p.shape[0] == 1:
        return expand(weight[0], box, shape) * expand(p[0], box, shape)
    return expand(jnp.sum(weight * p, axis=0), box, shape)


def mixed_box_component(dc, lc, comp, dt, old, curl, pd, dv, db, lb, fdtype, pdtype):
    """Keep the full-grid addition order even where the two boxes overlap."""
    from rfx.materials.lorentz import mixed_e_component_coeffs
    loss, cb, cc_d, cc_l = mixed_e_component_coeffs(dc, lc, comp, dt)
    e = (old + (cb * curl + correction(cc_d, pd, db, old.shape)
                - expand(local_factor(cc_l, lb) * dv, lb, old.shape) - loss * old)).astype(fdtype)
    s = region(db)
    beta = per_component(dc.beta, 'beta')[comp]
    from rfx.model.dispersive_poles import relaxation
    decay = local_factor(relaxation(dc.relax, comp), db)
    p = pd + (local_factor(beta, db) * (e[s][None] + old[s][None]) - decay * pd)
    return e, p.astype(pdtype)


def update_e_box_fields(state, curls, dt, debye=None, lorentz=None, *, e_old=None, graded=False):
    """One ADE component step on uniform, graded and slab grids.

    Without a Debye pole the three polarizations advance before the three
    fields; with one, each component finishes before the next begins.
    """
    from rfx.materials.debye import debye_e_component
    from rfx.materials.lorentz import lorentz_p_component, lorentz_e_component
    if debye is None and lorentz is None:
        raise ValueError("A dispersive step requires a Debye or Lorentz state")
    old = (state.ex, state.ey, state.ez) if e_old is None else e_old
    ds = None if debye is None else debye[1]
    ls = None if lorentz is None else lorentz[1]
    d_next, l_next = {}, {}

    def advance(c, axis):
        p = getattr(ls, 'p' + axis)
        p_new, v = lorentz_p_component(lorentz[0], c, old[c], p, getattr(ls, 'v' + axis),
                                       jnp.promote_types(p.dtype, old[c].dtype), lorentz[1].box)
        l_next['p' + axis], l_next['v' + axis] = p_new, v
        return v

    if ds is None:
        velocities = [advance(c, axis) for c, axis in enumerate('xyz')]
        steps = [jnp.sum(v, axis=0) for v in velocities]
        fields = [lorentz_e_component(lorentz[0], c, old[c], curls[c], steps[c], old[c].dtype, lorentz[1].box,
                                      graded=graded) for c in range(3)]
    else:
        fields = []
        for c, axis in enumerate('xyz'):
            name = 'p' + axis
            fdtype = old[c].dtype
            if ls is not None:
                dv = jnp.sum(advance(c, axis), axis=0)
            pd = getattr(ds, name)
            dtype = jnp.promote_types(pd.dtype, fdtype)
            if ls is None:
                e, d_next[name] = debye_e_component(debye[0], c, old[c], curls[c],
                                                     pd, fdtype, dtype, ds.box)
            else:
                e, d_next[name] = mixed_box_component(debye[0], lorentz[0], c, dt, old[c],
                    curls[c], pd, dv, ds.box, ls.box, fdtype, dtype)
            fields.append(e)
    return (state._replace(ex=fields[0], ey=fields[1], ez=fields[2], step=state.step + 1),
            None if ds is None else ds._replace(**d_next),
            None if ls is None else ls._replace(**l_next))
