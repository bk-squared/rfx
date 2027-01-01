"""One-dimensional electric material metrics for distributed slabs."""
import numpy as np
import jax.numpy as jnp

from rfx._internal import _realized
from rfx._traced_refusal import TracedStructureRefusal
from rfx.core.jax_utils import is_tracer
from rfx.core.yee import (
    MaterialArrays, cell_owned_component_materials, component_e_materials, edge_mean_components, map_lumped,
)
from rfx.model.graded_admission import (
    TRACED_DISTRIBUTED_MESH_REFUSAL, concrete_distributed_x_cells, distributed_metrics_traced,
)


def slab_cell_sizes(grid, rank):
    """Select primal widths of a slab and its existing halo, never a 3-D array.

    Physical boundary ghosts replicate the first/last primal width, matching
    the material selection. Constancy is decided on the whole axis, so a
    constant sub-slab of a graded axis uses the same arithmetic as single-device.
    """
    if grid is None:
        return None
    axes = getattr(grid, "e_cell_sizes", None)
    exact = axes is not None
    if axes is None:
        axes = (grid.dx_padded, grid.dy_cells, grid.dz_cells)
    out = []
    for axis, widths in enumerate(axes):
        if widths is None and exact:
            out.append(None)
            continue
        if widths is None:
            raise ValueError("graded electric materials require primal cell widths")
        if not exact and not is_tracer(widths) and np.all(np.asarray(widths) == np.asarray(widths)[0]):
            out.append(None)
        elif axis == 0:
            indices = rank * grid.nx_per_rank - 1 + jnp.arange(grid.nx_local)
            out.append(jnp.asarray(widths)[jnp.clip(indices, 0, grid.nx - 1)])
        else:
            out.append(jnp.asarray(widths))
    return tuple(out)


def stage_forward_dispersion_x_slab(materials, dt, spec, sharded_grid, mesh, kind, *, debye_spec=None):
    """Stage canonical ADE operands from local material and pole-mask rows."""
    from rfx.stepping.slab import Slab
    if spec is None:
        return None
    from rfx.stepping.slab_setup import stage_dispersion
    return stage_dispersion(materials, dt, spec, sharded_grid.global_grid,
                            Slab.from_grid(sharded_grid), mesh, kind, debye_spec=debye_spec)


def stage_forward_materials(materials, layout, mesh):
    """Release each whole-grid field after its forward slab staging."""
    import jax
    from rfx.stepping.slab_view import uniform_slab_rows, stack_and_place
    rows = uniform_slab_rows(layout)
    return jax.tree.map(lambda a: stack_and_place(a, rows, mesh)
        if a is not None and getattr(a, 'ndim', 0) else a,
        materials._replace(components=None, edge_keep=None))


def slab_wall_view(arr, nx_per, nx, rank, *, high_wall, ghost=1):
    """Read the inside cell at the global wall, including alignment ghosts."""
    if arr is None or jnp.ndim(arr) == 0:
        return arr
    local = jnp.arange(arr.shape[0])
    global_rows = rank * nx_per - ghost + local
    owns_wall = (rank * nx_per <= nx - 1) & ((rank + 1) * nx_per > nx - 1)
    inside = jnp.clip(nx - 2 - rank * nx_per + ghost, 0, arr.shape[0] - 1)
    indices = jnp.where(high_wall[0] & owns_wall & (global_rows >= nx - 1), inside, local)
    indices = jnp.where((rank == 0) & (local < ghost), ghost, indices)
    return jnp.take(arr, indices, axis=0)


def _slab_model_rows(nx_local, nx_per, nx, rank):
    local = jnp.arange(nx_local)
    rows = rank * nx_per - 1 + local
    return ((local >= 1) & (local < nx_local - 1) & (rows < nx))[:, None, None]


def slab_e_component_materials(materials, nx_per, nx, rank=None, *, high_wall: tuple[bool, bool, bool], cell_sizes=None):
    """Per-E-component ``(eps_r, sigma)`` of one x slab, by the single-device
    rule.

    A Yee E component lies on an edge shared by four cells, and every lane
    gives it the mean of their eps and sigma: THE rule is
    :func:`rfx.core.yee.component_e_materials` (lumped stamps on their
    own edge), and this function only hands it the right cells. The
    mean along x reads the row BEFORE the edge (Ey: i-1 and k-1, Ez: i-1 and
    j-1; Ex never reads x), so a slab needs one row below its first real row:

    * at a seam, the neighbour's last real cell. The staged material halo
      already holds it in the left ghost row; nothing is exchanged per step.
    * at the domain's x-lo face (rank 0), the boundary cell itself: outside
      the lattice the single-device rule edge-replicates. The staged ghost
      row there is vacuum padding, so the mean reads the first real row in
      its place. Only the mean does; the staged ghost keeps its value for
      every other reader (the drive reads it the same way).

    Rows that are not cells of the model -- the ghost rows at both slab ends
    and the high-x alignment pad -- keep the value of the cell they hold
    (:func:`rfx.core.yee.cell_owned_component_materials`), as they had before
    this lane was converted: their fields are replaced by the ghost exchange
    or stand in for the outside of the domain, and what the domain faces do
    is left as it was.

    ``materials`` : the slab's :class:`MaterialArrays`, ``(nx_local, ny, nz)``
        with one ghost row at each x end (lumped records optional).
    ``nx_per`` : real rows per slab (``nx_padded // n_devices``).
    ``nx`` : the unpadded global x cell count.
    ``rank`` : the slab's mesh position, supplied as data by the shard-map adapter.

    Returns ``((eps_x, eps_y, eps_z), (sig_x, sig_y, sig_z))``, slab-shaped.
    y and z are whole on every slab and non-periodic on these lanes (periodic
    axes are refused), so they take the helper's own edge replication.
    """
    if rank is None:
        raise ValueError("slab rank must be supplied as data")
    nx_local = materials.eps_r.shape[0]

    from rfx.model.electric_metrics import slab_wall_view
    from rfx.core.yee import lumped_components, add_lumped_eps, add_film
    def read(arr):
        return slab_wall_view(arr, nx_per, nx, rank, high_wall=high_wall)
    view = MaterialArrays(eps_r=read(materials.eps_r),
                          sigma=read(materials.sigma), mu_r=materials.mu_r, sigma_film=None)
    if cell_sizes is not None:
        cell_sizes = (read(cell_sizes[0]), *cell_sizes[1:])
    eps_edge, sig_edge = component_e_materials(view, (False,) * 3,
        high_wall=(False, *high_wall[1:]), cell_sizes=cell_sizes)
    eps_edge = add_lumped_eps(eps_edge, materials.eps_r_lumped)
    sig_edge = tuple(s if p is None else s + p for s, p in
                     zip(sig_edge, lumped_components(materials.sigma_lumped)))
    sig_edge = add_film(sig_edge, materials)
    eps_cell, sig_cell = cell_owned_component_materials(materials)
    model_cell = _slab_model_rows(nx_local, nx_per, nx, rank)

    def per_row(edge, cell):
        return tuple(jnp.where(model_cell, e, c) for e, c in zip(edge, cell))

    eps, sigma = per_row(eps_edge, eps_cell), per_row(sig_edge, sig_cell)
    if _realized.ACTIVE is not None:
        site = ("distributed_nu.E" if _realized.ACTIVE.lane == "fwd_distributed_nu"
                else "distributed.E")
        def cells(arr):
            return slab_wall_view(arr, nx_per, nx, rank, high_wall=(False,) * 3)
        recorded = MaterialArrays(
            eps_r=cells(materials.eps_r), sigma=cells(materials.sigma), mu_r=materials.mu_r,
            sigma_film=map_lumped(materials.sigma_film, cells),
            sigma_lumped=map_lumped(materials.sigma_lumped, cells),
            eps_r_lumped=map_lumped(materials.eps_r_lumped, cells))
        eps, sigma = _realized.electric(
            recorded, eps, sigma, site, owned_start=rank * nx_per,
            owned_count=jnp.minimum(nx_per, nx - rank * nx_per))
    return eps, sigma


def _build_sharded_inv_dx_arrays(grid, n_devices, pad_x=0):
    """Build per-device x-axis inverse-spacing slabs for the shard_map runner.

    The caller has already decided to pad the global x-extent by
    ``pad_x`` cells (to align ``nx`` on ``n_devices``).  This does NOT re-derive ``inv_dx``/``inv_dx_h``
    from a padded cell-size profile — it reads ``grid.inv_dx`` /
    ``grid.inv_dx_h`` directly (the single-device reference arrays,
    which already carry the correct trailing H zero at the REAL
    boundary node ``nx - 1``, see ``nonuniform.py:219``) and appends
    ``pad_x`` zero coefficients.  The pad region is therefore
    STRUCTURALLY INERT: with every E and H coefficient zero there, no
    field evolves in the pad cells regardless of what the PEC-mask
    padding does, and the wall stays exactly where the single-device
    grid put it (re-deriving would move the trailing H zero from real node ``nx-1`` to padded index ``nx_padded-1``,
    leaving the real boundary cell's H term live).

    Parameters
    ----------
    grid : NonUniformGrid
    n_devices : int
    pad_x : int
        Number of inert cells appended to the high-x end of the domain
        so that ``(nx + pad_x) % n_devices == 0``.

    Returns
    -------
    inv_dx_e_global : (nx_padded,) array
        E-update inverse spacing — mean ``2/(d[k-1]+d[k])`` (leading
        ``1/d[0]``), zero in the pad region.
    inv_dx_h_global : (nx_padded,) array
        H-update inverse spacing — local ``1/d[k]`` (zero at real
        boundary node ``nx-1`` AND throughout the pad region).
    dx_padded : (nx_padded,) array
        The cell-size profile (float32), pad region filled with the
        boundary cell size for diagnostics (e.g. CPML dx_boundary) —
        this is geometry bookkeeping only; it does NOT feed the E/H
        inverse-spacing arrays above.
    """
    if is_tracer(getattr(grid, 'dt', None)):
        raise TracedStructureRefusal(TRACED_DISTRIBUTED_MESH_REFUSAL)
    traced = distributed_metrics_traced(grid)
    xp = jnp if traced else np
    dx_arr = jnp.asarray(grid.dx_arr, dtype=jnp.float32) if traced else concrete_distributed_x_cells(grid)
    inv_dx_e = xp.asarray(grid.inv_dx, dtype=dx_arr.dtype)
    inv_dx_h = xp.asarray(grid.inv_dx_h, dtype=dx_arr.dtype)
    if pad_x > 0:
        dx_arr = xp.pad(dx_arr, (0, pad_x), mode='edge')
        inv_dx_e = xp.pad(inv_dx_e, (0, pad_x))
        inv_dx_h = xp.pad(inv_dx_h, (0, pad_x))
    nx = inv_dx_e.shape[0]
    if nx % n_devices != 0:
        raise ValueError(
            f"After padding nx={nx} is not divisible by n_devices={n_devices}"
        )

    return (
        inv_dx_e.astype(np.float32),
        inv_dx_h.astype(np.float32),
        dx_arr.astype(np.float32),
    )


def slab_pole_fractions(mask, nx_per, nx, rank=None, *, high_wall: tuple[bool, bool, bool], cell_sizes=None, box=None):
    """Pole-mask means with slab_e_component_materials' halo/face convention."""
    if mask is None:
        return None
    if rank is None:
        raise ValueError("slab rank must be supplied as data")
    cell = jnp.asarray(mask, dtype=bool).astype(jnp.float32)
    def read(a):
        return slab_wall_view(a, nx_per, nx, rank, high_wall=high_wall)
    if cell_sizes is not None:
        cell_sizes = (read(cell_sizes[0]), *cell_sizes[1:])
    real = _slab_model_rows(cell.shape[0], nx_per, nx, rank)
    if box is None:
        edge = edge_mean_components(read(cell), high_wall=(False, *high_wall[1:]), cell_sizes=cell_sizes)
    else:
        from rfx.model.pole_support import BoxWindow, on_box
        window = BoxWindow(box, (False,) * 3, (False, *high_wall[1:]))
        edge = window.edges(edge_mean_components(window.cells(read(cell)), high_wall=(False,) * 3,
                                                 cell_sizes=window.widths(cell_sizes)))
        cell, real = on_box(cell, box), real[box.slices[0]]
    return tuple(jnp.where(real, e, cell) for e in edge)
