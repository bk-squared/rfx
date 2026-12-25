"""Place the one-device sheet operands on the existing slab rows."""
from dataclasses import replace

import jax.numpy as jnp

from rfx.stepping.slab import cut


def cut_sheets(context, layout, mesh, *, uniform=False):
    """Cut sheet operands; alignment rows and the final high ghost carry no edge."""
    if context is None:
        return None
    from rfx.materials.thin_conductor import sheet_has_edges
    values: dict[str, object] = {}
    merged = jnp.arange(layout.n_devices * layout.nx_local)
    row = merged % layout.nx_local
    real = (row >= layout.ghost_width) & (row < layout.nx_local - layout.ghost_width)
    global_row = (merged // layout.nx_local) * layout.nx_per_rank + row - layout.ghost_width
    inside = global_row < layout.nx
    keep = ((real & inside) if uniform else inside)[:, None, None]
    sigma = context.sigma_sheet
    parts = list(sigma) if isinstance(sigma, tuple) else [sigma] * 3
    for c, name in enumerate(('mask_ex', 'mask_ey', 'mask_ez')):
        mask = getattr(context, name)
        if parts[c] is None or not sheet_has_edges(mask):
            values[name] = parts[c] = None
            continue
        values[name] = cut(mask, layout, 'pec_edge', mesh=mesh) & keep
        if isinstance(sigma, tuple):
            parts[c] = cut(parts[c], layout, 'sigma', mesh=mesh)
    values['sigma_sheet'] = (tuple(parts) if isinstance(sigma, tuple)
                             else cut(sigma, layout, 'sigma', mesh=mesh))
    return replace(context, footprint=None, **values)
