"""Individual contributions to the realized E-edge conductivity."""
import jax
import jax.numpy as jnp
import numpy as np

from rfx._traced_check import traced_check
from rfx.core.yee import EPS_0, component_e_materials, edge_mean_components
from rfx.errors import RfxUnsupported
from rfx.geometry.rasterize_grid import extend_cpml_pad_materials, unpadded_high_walls
from rfx.materials.thin_conductor import sheet_contributions, sheet_update_coeffs
from rfx.model.materials import electric_cell_sizes
from rfx.model.film_geometry import diagnostic_film_footprints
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
    """
    grid = product.grid
    pads = tuple(getattr(grid, f"pad_{a}_{side}") for a in "xyz" for side in ("lo", "hi"))
    cells = jnp.zeros_like(product.materials.sigma)
    vacuum = jnp.ones(grid.shape, dtype=bool) if any(pads) else None
    for entry in sim._geometry:
        mask = product.geometry_masks.get(id(entry))
        if mask is None:
            continue
        mask = jnp.asarray(mask)
        material = sim._resolve_material(entry.material_name)
        value = material.sigma if entry.material_name == label else 0
        cells = jnp.where(mask, value, cells)
        if vacuum is not None:
            empty = (material.eps_r == 1) & (material.mu_r == 1) & (material.sigma == 0)
            vacuum = jnp.where(mask, empty, vacuum)
    checked = cells != 0
    resolution = np.finfo(np.float32).eps * jnp.abs(cells)
    rewritten = jnp.any(checked & (jnp.abs(product.materials.sigma - cells) > resolution))
    if vacuum is not None:
        cells = extend_cpml_pad_materials(vacuum, cells, vacuum, *pads)[1]
    return edge_mean_components(cells, product.periodic, high_wall=unpadded_high_walls(grid),
                                cell_sizes=electric_cell_sizes(grid)), rewritten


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
    one, and permittivity dt (1 + A) / 2B. ``A`` and ``B`` are formed from the
    edge's own permittivity and conductivity, as the update forms them.
    """
    ctx = getattr(product, "sheet_operator", None)
    if ctx is None:
        return ()
    dt, storage = product.grid.dt, []
    eps_r, conductivity = component_e_materials(
        product.materials, product.periodic, high_wall=unpadded_high_walls(product.grid),
        cell_sizes=electric_cell_sizes(product.grid))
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
        a, b = sheet_update_coeffs(sigma[box], eps_r[axis][box], conductivity[axis][box], dt)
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
    """Volume and DC film share the wire divisor. Impedance sheets add to that corrected background."""
    grid = product.grid
    rewritten, normal, plane = False, None, None
    factors = product.materials.wire_factors
    if film_index is None:
        contributions, rewritten = _volume_sigma(sim, product, label)
    elif sim._thin_conductors[film_index].surface_impedance_f0 is not None:
        contributions = _sheet_sigma(sim, product, film_index)
        factors = None
    else:
        film = sim._thin_conductors[film_index]
        normal, plane = dc_film_plane(film.shape, grid)
        _, films = diagnostic_film_footprints(sim, grid)
        held = films.get(film_index)
        folded, _ = _fold_dc_plane(grid, film, product.materials._replace(sigma_film=None),
                                   product.geometry_masks[id(film)], normal,
                                   None if held is None else held.share)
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
        value = sigma[box]
        if factors is not None and factors.electric[axis] is not None:
            value = value / factors.electric[axis][box]
        support.append((axis, box, value))
    traced_check("energy_windows", label, check, empty, padded, rewritten)
    return tuple(support)
