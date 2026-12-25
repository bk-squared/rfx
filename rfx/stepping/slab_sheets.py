"""Place the one-device sheet operands on the existing slab rows."""
from dataclasses import replace

import jax
import jax.numpy as jnp

from rfx.stepping.conductors import sheet_step_masks
from rfx.stepping.slab import cut


def cut_sheets(context, coefficients, layout, mesh, *, uniform=False):
    """Cut sheet operands; alignment rows and the final high ghost carry no edge."""
    if context is None:
        return None, None
    values = {}
    merged = jnp.arange(layout.n_devices * layout.nx_local)
    row = merged % layout.nx_local
    real = (row >= layout.ghost_width) & (row < layout.nx_local - layout.ghost_width)
    global_row = (merged // layout.nx_local) * layout.nx_per_rank + row - layout.ghost_width
    inside = global_row < layout.nx
    keep = (real & inside) if uniform else inside
    for name in ('mask_ex', 'mask_ey', 'mask_ez'):
        value = cut(getattr(context, name), layout, 'pec_edge', mesh=mesh)
        values[name] = value & keep[:, None, None]
    coefficients = jax.tree.map(lambda a: cut(a, layout, 'eps_r', mesh=mesh), coefficients)
    return replace(sheet_step_masks(context), **values), coefficients
