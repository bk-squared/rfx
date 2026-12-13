"""Polarization corrections on independent Debye and Lorentz support boxes."""
import jax.numpy as jnp

from rfx.materials.debye import per_component


def region(box):
    return () if box is None else box.slices


def expand(value, box, shape):
    """Additive zero off support, including vector alignment rows."""
    if box is None or box.shape == shape:
        return value
    return jnp.pad(value, tuple((lo, n - hi) for n, (lo, hi) in zip(shape, box.bounds)))


def correction(cc, p, box, shape):
    return expand(jnp.sum(cc[(Ellipsis,) + region(box)] * p, axis=0), box, shape)


def mixed_box_component(dc, lc, comp, dt, old, curl, pd, dv, db, lb, fdtype, pdtype):
    """Keep the full-grid addition order even where the two boxes overlap."""
    from rfx.materials.lorentz import mixed_e_component_coeffs
    ca, cb, cc_d, cc_l = mixed_e_component_coeffs(dc, lc, comp, dt)
    e = (ca * old + cb * curl + correction(cc_d, pd, db, old.shape)
         - expand(cc_l[region(lb)] * dv, lb, old.shape)).astype(fdtype)
    s = region(db)
    ps = (Ellipsis,) + s
    beta = per_component(dc.beta, 'beta')[comp]
    p = dc.alpha[ps] * pd + beta[ps] * (e[s][None] + old[s][None])
    return e, p.astype(pdtype)


def update_e_box_fields(state, curls, dt, debye=None, lorentz=None, *, e_old=None):
    """One ADE component step on uniform, graded and slab grids."""
    from rfx.materials.debye import debye_e_component
    from rfx.materials.lorentz import lorentz_p_component, lorentz_e_component
    old = (state.ex, state.ey, state.ez) if e_old is None else e_old
    ds = None if debye is None else debye[1]
    ls = None if lorentz is None else lorentz[1]
    fields, d_next, l_next = [], {}, {}
    for c, axis in enumerate('xyz'):
        name = 'p' + axis
        fdtype = old[c].dtype
        if ls is not None:
            p = getattr(ls, name)
            p_new, v = lorentz_p_component(lorentz[0], c, old[c], p, getattr(ls, 'v' + axis),
                                           jnp.promote_types(p.dtype, fdtype), ls.box)
            l_next[name], l_next['v' + axis] = p_new, v
            dv = jnp.sum(v, axis=0)
        if ds is None:
            e = lorentz_e_component(lorentz[0], c, old[c], curls[c], dv, fdtype, ls.box)
        else:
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
