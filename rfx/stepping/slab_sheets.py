"""Place the one-device sheet operands on the existing slab rows."""
from dataclasses import fields, replace

import jax
import jax.numpy as jnp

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
    for field in fields(context):
        edge = field.name != 'sigma_sheet'
        value = cut(getattr(context, field.name), layout,
                    'pec_edge' if edge else 'sigma', mesh=mesh)
        if edge and value is not None:
            keep = (real & inside) if uniform else inside
            value = value & keep[:, None, None]
        values[field.name] = value
    coefficients = jax.tree.map(lambda a: cut(a, layout, 'eps_r', mesh=mesh), coefficients)
    return replace(context, **values), coefficients


def prepare_sheets(context, materials, dt, layout, mesh, *, uniform=False):
    """Form coefficients from the step's cut material carrier on its devices.

    Interior ghosts read their real global row. Alignment and physical rows
    of all four coefficient arrays keep the old eps_r cut's unit fill.
    Edge/end masks retain cut_sheets' existing owned/ghost suppression.
    Wrapped input carriers lose their extra low row through product_rows;
    every material field retains the step's declared neutral fill.
    """
    if context is None:
        return None, None
    from rfx.materials.thin_conductor import sheet_update_coeffs
    from rfx.stepping.slab import material_kind
    from rfx.stepping.slab_view import device_rows, product_rows
    from jax.sharding import NamedSharding, PartitionSpec as P
    context, _ = cut_sheets(context, None, layout, mesh, uniform=uniform)
    if materials.eps_r.ndim == 4:
        materials = jax.tree_util.tree_map_with_path(
            lambda path, a: product_rows(a, layout, mesh, material_kind(path))
            if a.ndim else a, materials)
    materials = jax.tree.map(
        lambda a: device_rows(a, mesh, unpack=True) if a.ndim else a, materials)
    axes = jax.tree.map(lambda a: 0 if a.ndim else None, materials)
    sheet = device_rows(context.sigma_sheet, mesh, unpack=True)
    coefficients = jax.vmap(lambda cells, film: sheet_update_coeffs(
        film, cells, dt), in_axes=(axes, 0))(materials, sheet)
    coefficients = device_rows(coefficients, mesh, unpack=False)
    rows = (jnp.arange(layout.n_devices)[:, None] * layout.nx_per_rank
            + jnp.arange(layout.nx_local)[None, :] - layout.ghost_width)
    real = jax.device_put(((rows >= 0) & (rows < layout.nx)).reshape(-1, 1, 1),
                          NamedSharding(mesh, P('x')))
    coefficients = jax.tree.map(lambda a: jnp.where(real, a, 1), coefficients)
    return context, coefficients
