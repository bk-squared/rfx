"""Individual contributions to the realized E-edge conductivity."""
import jax
import jax.numpy as jnp
import numpy as np

from rfx._traced_check import traced_check
from rfx.core.yee import edge_mean_components, lumped_components, lumped_total
from rfx.errors import RfxUnsupported
from rfx.geometry.rasterize_grid import extend_cpml_pad_materials, unpadded_high_walls
from rfx.model.materials import electric_cell_sizes
from rfx.model.thin_conductors import _fold_dc_plane, dc_film_plane


def _volume_sigma(sim, product, label):
    """Replay volume ownership including the high-pad vacuum fallback.

    Each owned cell is judged by the volume conductivity the update
    averages, the realized cell value less the edge-owned lumped loads, as
    ``with_components`` subtracts them. Within rounding of the label's value
    it keeps the declared value, so the residual of that subtraction never
    enters, and a passive label never reads negative. At zero within rounding
    (a coaxial port's cleared dielectric) it carries no loss. Any other value
    is reported, so the observer refuses rather than attribute it to the
    label. The rounding allowance covers about sixty sequential stamps on one
    cell, each adding at most one unit in the last place of the running sum.
    The continuation decision tests only whether both relative properties
    are one and conductivity is zero. The vacuum flag preserves that test
    for cells owned by other materials when their conductivity is omitted.
    """
    grid = product.grid
    pads = tuple(getattr(grid, f"pad_{a}_{side}") for a in "xyz" for side in ("lo", "hi"))
    cells = jnp.zeros_like(product.materials.sigma)
    vacuum = jnp.ones(grid.shape, dtype=bool) if any(pads) else None
    for entry in sim._geometry:
        mask = product.geometry_masks.get(id(entry))
        if mask is None:
            continue
        material = sim._resolve_material(entry.material_name)
        value = material.sigma if entry.material_name == label else 0
        cells = jnp.where(mask, value, cells)
        if vacuum is not None:
            empty = (material.eps_r == 1) & (material.mu_r == 1) & (material.sigma == 0)
            vacuum = jnp.where(mask, empty, vacuum)
    owned = cells != 0
    volume = product.materials.sigma
    loads = lumped_total(lumped_components(product.materials.sigma_lumped))
    if loads is not None:
        volume = volume - loads
    slack = 64 * jnp.finfo(volume.dtype).eps * (jnp.abs(cells) + (0 if loads is None else jnp.abs(loads)))
    kept = owned & (jnp.abs(volume - cells) <= slack)
    cleared = owned & ~kept & (jnp.abs(volume) <= slack)
    rewritten = jnp.any(owned & ~kept & ~cleared)
    cells = jnp.where(kept, cells, 0)
    if vacuum is not None:
        cells = extend_cpml_pad_materials(vacuum, cells, vacuum, *pads)[1]
    return edge_mean_components(cells, product.periodic, high_wall=unpadded_high_walls(grid),
                                cell_sizes=electric_cell_sizes(grid)), rewritten


def _support_box(sigma, region):
    """Transfer only axis projections to bound the nonzero edges of concrete geometry."""
    if isinstance(sigma, jax.core.Tracer):
        return region
    box = []
    for axis in range(3):
        axes = tuple(i for i in range(3) if i != axis)
        indices = np.flatnonzero(jnp.any(sigma != 0, axis=axes))
        if not len(indices):
            return None
        box.append(slice(int(indices[0]), int(indices[-1]) + 1))
    return tuple(box)


def loss_support(sim, product, label, film_index, region):
    """Average a single paint or fold a single film before cropping its support."""
    grid = product.grid
    rewritten = False
    if film_index is None:
        contributions, rewritten = _volume_sigma(sim, product, label)
    else:
        film = sim._thin_conductors[film_index]
        normal, plane = dc_film_plane(film.shape, grid)
        folded, _ = _fold_dc_plane(grid, film, product.materials._replace(sigma_film=None),
                                   product.geometry_masks[id(film)], normal)
        contributions = folded.sigma_film

    def check(empty, padded, rewritten):
        if rewritten:
            raise RfxUnsupported(f"energy_windows loss {label!r} has conductivity rewritten by a port stamp")
        if padded:
            raise RfxUnsupported(f"energy_windows loss {label!r} reaches an absorber pad")
        if empty:
            raise ValueError(f"energy_windows empty realized loss label {label!r}")

    support = []
    empty, padded = True, False
    for axis, sigma in enumerate(contributions):
        if sigma is None:
            continue
        box = _support_box(sigma, region)
        if box is None:
            continue
        if isinstance(sigma, jax.core.Tracer):
            empty &= ~jnp.any(sigma != 0)
            for a, span in enumerate(region):
                if span.start or span.stop < sigma.shape[a]:
                    padded |= jnp.any(jnp.moveaxis(sigma, a, 0)[:span.start] != 0)
                    padded |= jnp.any(jnp.moveaxis(sigma, a, 0)[span.stop:] != 0)
            if film_index is not None:
                line = jnp.reshape(jnp.asarray(plane), (1,))
                box = tuple(line if i == normal else s for i, s in enumerate(region))
        else:
            empty = False
            padded |= any(b.start < r.start or b.stop > r.stop for b, r in zip(box, region))
        support.append((axis, box, sigma[box]))
    traced_check("energy_windows", label, check, empty, padded, rewritten)
    return tuple(support)
