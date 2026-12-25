"""Individual contributions to the realized E-edge conductivity."""
import jax
import jax.numpy as jnp
import numpy as np

from rfx._traced_check import traced_check
from rfx.core.yee import EPS_0, edge_mean_components, lumped_components, lumped_total
from rfx.errors import RfxUnsupported
from rfx.geometry.rasterize_grid import extend_cpml_pad_materials, unpadded_high_walls
from rfx.materials.thin_conductor import sheet_contributions, sheet_update_coeffs
from rfx.model.materials import electric_cell_sizes
from rfx.model.thin_conductors import _fold_dc_plane, dc_film_plane


def _volume_sigma(sim, product, label):
    """Replay volume ownership including the high-pad vacuum fallback.

    Owned cells take the label's declared value. Lumped loads are added to
    a cell's total and kept apart by ``with_components``, so a loaded cell
    keeps the label's value. On a cell without loads the realized value must
    equal the declared one at float32 resolution (assembly may round a value
    to float32 before a later float64 entry promotes the array); any other
    value is reported, so the observer refuses rather than attribute it to
    the label. Coaxial ports, whose stamps clear and trim conductivity, are
    refused with loss labels at admission.
    The continuation decision tests only whether both relative properties
    are one and conductivity is zero. The vacuum flag preserves that test
    for cells owned by other materials when their conductivity is omitted.
    An impedance-sheet edge is stepped with its node's cell conductivity
    instead of the edge mean, so the label's share there is its cell value.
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
    checked = cells != 0
    loads = lumped_total(lumped_components(product.materials.sigma_lumped))
    if loads is not None:
        checked &= loads == 0
    resolution = np.finfo(np.float32).eps * jnp.abs(cells)
    rewritten = jnp.any(checked & (jnp.abs(product.materials.sigma - cells) > resolution))
    if vacuum is not None:
        cells = extend_cpml_pad_materials(vacuum, cells, vacuum, *pads)[1]
    means = edge_mean_components(cells, product.periodic, high_wall=unpadded_high_walls(grid),
                                 cell_sizes=electric_cell_sizes(grid))
    return tuple(mean if mask is None else jnp.where(mask, cells, mean)
                 for mean, mask in zip(means, _sheet_masks(product))), rewritten


def _sheet_masks(product):
    """The edges the impedance-sheet law steps, after PEC exclusions."""
    ctx = getattr(product, "sheet_operator", None)
    return (None,) * 3 if ctx is None else (ctx.mask_ex, ctx.mask_ey, ctx.mask_ez)


def _sheet_sigma(sim, product, film_index):
    """One impedance sheet's share of the conductivity its edges are stepped with."""
    owners = [i for i, film in enumerate(sim._thin_conductors) if film.surface_impedance_f0 is not None]
    specs = tuple(product.sheet_impedance)
    if len(owners) != len(specs):
        raise RfxUnsupported(f"energy_windows cannot tell thin_conductor[{film_index}] from another impedance sheet")
    if product.sheet_operator is None:
        raise RfxUnsupported("energy_windows needs the realized impedance-sheet operator")
    if len(specs) == 1:
        return product.sheet_operator.sigma_sheet
    parts = sheet_contributions(specs, _sheet_masks(product), product.periodic)
    return next(part for owner, part in zip(owners, parts) if owner == film_index)


def sheet_storage(product, region):
    """Relative permittivity stored on impedance-sheet edges, with each component's bounding box.

    A sheet edge steps as E' = A E + B curl H. With the mean of E and E' in
    the loss, that is a lossy edge of conductivity (1 - A) / B, the declared
    one, and permittivity dt (1 + A) / 2B.
    """
    ctx = getattr(product, "sheet_operator", None)
    if ctx is None:
        return ()
    materials, dt, storage = product.materials, product.grid.dt, []
    for axis, mask in enumerate(_sheet_masks(product)):
        sigma = ctx.sigma_sheet[axis]
        if sigma is None:
            continue
        box = None if mask is None else _support_box(mask, region)
        if box is None:
            continue
        box = tuple(slice(max(b.start, r.start), min(b.stop, r.stop)) for b, r in zip(box, region))
        if any(b.start >= b.stop for b in box):
            continue
        local = materials._replace(eps_r=materials.eps_r[box], sigma=materials.sigma[box])
        a, b = sheet_update_coeffs(sigma[box], local, dt)
        storage.append((axis, box, mask[box], dt * (1 + a) / (2 * b) / EPS_0))
    return tuple(storage)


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
    rewritten, normal, plane = False, None, None
    if film_index is None:
        contributions, rewritten = _volume_sigma(sim, product, label)
    elif sim._thin_conductors[film_index].surface_impedance_f0 is not None:
        contributions = _sheet_sigma(sim, product, film_index)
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
            if normal is not None:
                line = jnp.reshape(jnp.asarray(plane), (1,))
                box = tuple(line if i == normal else s for i, s in enumerate(region))
        else:
            empty = False
            padded |= any(b.start < r.start or b.stop > r.stop for b, r in zip(box, region))
        support.append((axis, box, sigma[box]))
    traced_check("energy_windows", label, check, empty, padded, rewritten)
    return tuple(support)
