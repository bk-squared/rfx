"""Whole-domain x arrays to owned slabs and neighbour ghosts.

This module owns placement and source ownership, not field updates,
CPML state or gathering. Owned-node reads use the same layout. A mesh result merges rank and local x;
without a mesh the leading axes are (rank, local x), for legacy callers.
"""
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from rfx.stepping.rank import mesh_ranks, rank_shard_map


class Fill(NamedTuple):
    alignment: object
    physical: object


FILL = {
    'cpml_psi': Fill(0., 0.),
    'cpml_zero': Fill(0., 0.),
    'cpml_one': Fill(1., 1.),
    'debye_loss': Fill(0., 0.),
    'debye_cb': Fill('dt/eps0', 'dt/eps0'),
    'debye_cc': Fill('1/eps0', '1/eps0'),
    'debye_relax': Fill(1., 1.),
    'debye_beta': Fill(0., 0.),
    'debye_state': Fill(0., 0.),
    'lorentz_loss': Fill(0., 0.),
    'lorentz_cb': Fill('dt/eps0', 'dt/eps0'),
    'lorentz_cc': Fill('1/eps0', '1/eps0'),
    'lorentz_damping': Fill(1., 1.),
    'lorentz_restoring': Fill(1., 1.),
    'lorentz_c': Fill(0., 0.),
    'lorentz_state': Fill(0., 0.),
    'pole_mask': Fill(False, False),
    'eps_r': Fill(1., 1.),
    'mu_r': Fill(1., 1.),
    'sigma': Fill(0., 0.),
    'lumped': Fill(0., 0.),
    'edge_keep': Fill(1., 1.),
    'state': Fill(0., 0.),
    'pec_edge': Fill(True, False),
    'pec_cell': Fill(True, False),
    'pec_occupancy': Fill(0., 0.),
    'inv_dx': Fill(0., 1.),
    'pmc_h_factor': Fill(0., 0.),
    'inv_dx_h': Fill(0., 0.),
    'width': Fill('edge', 'edge'),
}


def material_kind(path, *, prefix="materials"):
    """Publish a material leaf with its operand-table neutral value."""
    from rfx.model.operands import material_rule
    names = [str(getattr(p, 'name', getattr(p, 'key', getattr(p, 'idx', p))))
             for p in path]
    neutral, _, _ = material_rule('.'.join((prefix, *names)))
    if neutral == 1:
        return 'eps_r'
    if neutral == 0:
        return 'lumped'
    raise ValueError(f"Material leaf has no scalar neutral fill: {prefix}.{'.'.join(names)}")


@dataclass(frozen=True)
class Slab:
    """Static x ownership, constructed before tracing a time-step scan."""
    nx: int
    n_devices: int
    ghost_width: int = 1

    def __post_init__(self):
        if self.nx < 1 or self.n_devices < 1 or self.ghost_width < 0:
            raise ValueError('slab requires positive nx/device count and nonnegative ghosts')

    @property
    def nx_per_rank(self):
        return (self.nx + self.n_devices - 1) // self.n_devices

    @property
    def nx_padded(self):
        return self.n_devices * self.nx_per_rank

    @property
    def pad_x(self):
        return self.nx_padded - self.nx

    @property
    def nx_local(self):
        return self.nx_per_rank + 2 * self.ghost_width

    @property
    def owned(self):
        return tuple((min(r * self.nx_per_rank, self.nx),
                      min((r + 1) * self.nx_per_rank, self.nx))
                     for r in range(self.n_devices))

    def owner(self, i) -> int:
        """Slab owning a real global x row (host metadata only)."""
        if not 0 <= i < self.nx:
            raise ValueError(f'x row {i} outside [0, {self.nx})')
        return int(i // self.nx_per_rank)

    def local_index(self, i) -> int:
        """Local row of a real global x row, including the low ghost."""
        return int(i - self.owned[self.owner(i)][0] + self.ghost_width)

    @property
    def faces(self):
        return tuple((r == 0, r == self.n_devices - 1) for r in range(self.n_devices))

    @classmethod
    def from_grid(cls, grid):
        layout = getattr(grid, 'layout', None)
        return layout if layout is not None else cls(grid.nx, grid.n_devices, grid.ghost_width)


def owned_values(arrays, mesh, nodes, *, ranks):
    """Slab-local float32 values at static (owner, i, j, k, component) nodes.

    Arrays are x-sharded slabs in (ex, ey, ez) order; the result is
    (mesh.size, len(nodes)) sharded on x. Row r holds a node's value where
    slab r owns it and zero off the owner; nothing is reduced across slabs.
    A magnetic node reads 1 on its owner, so columns stay aligned with nodes.
    """
    if not nodes:
        return jnp.zeros((mesh.size, 0), dtype=jnp.float32)

    @partial(rank_shard_map, mesh=mesh, in_specs=(P('x'),),
             out_specs=P('x'), check_rep=False)
    def read(local_arrays, *, rank):
        values = [jnp.where(rank == owner,
                            local_arrays[('ex', 'ey', 'ez').index(component)][i, j, k]
                            if component in ('ex', 'ey', 'ez') else jnp.float32(1),
                            jnp.float32(0))
                  for owner, i, j, k, component in nodes]
        return jnp.asarray(values, dtype=jnp.float32)[None, :]

    return read(ranks, arrays)


def forward_sharding(arr):
    """Read primal placement through AD/batching, including JAX 0.4 tracers."""
    if isinstance(arr, jax.core.Tracer):
        if hasattr(arr, 'primal'):
            return forward_sharding(arr.primal)
        if hasattr(arr, 'val') and hasattr(arr, 'batch_dim'):
            sharding = forward_sharding(arr.val)
            if sharding is not None and arr.batch_dim is not None:
                spec = list(sharding.spec) + [None] * (arr.val.ndim - len(sharding.spec))
                del spec[arr.batch_dim]
                return NamedSharding(sharding.mesh, P(*spec))
            return sharding
    sharding = getattr(arr, 'sharding', None)
    return sharding if isinstance(sharding, NamedSharding) else None


def place(array, sharding):
    """Place a logical array, allowing batching to insert unpartitioned axes.

    Eager reverse mode adds the drive and field derivatives at the source
    array. Give device_put that placement for the return trip. An array that
    is on the mesh already returns on the mesh: there device_put would hold
    the returning axes to the source's placement, also behind a batch axis.

    A differentiated or batched array of which every device holds a copy is
    split by the rank array: a compiled copy-to-split transfer would ask each
    device for its own number, and so would the eager transposes of the
    operations before it, which then run on a split cotangent.
    """
    if _copied_on_every_device(array, sharding):
        return _split_map(sharding)(mesh_ranks(sharding.mesh), array)
    pending, seen = [array], set()
    while pending:
        value = pending.pop()
        if not isinstance(value, jax.core.Tracer) or id(value) in seen:
            continue
        seen.add(id(value))
        if getattr(value, 'batch_dim', None) is not None:
            return _placement_map(sharding)(array)
        pending.extend(getattr(value, attr, None) for attr in ('primal', 'tangent'))
    primal = array
    while isinstance(primal, jax.core.Tracer) and hasattr(primal, 'primal'):
        primal = primal.primal
    source = getattr(primal, 'sharding', None) if primal is not array else None
    if isinstance(source, NamedSharding) and source.mesh == sharding.mesh:
        return _placement_map(sharding)(array)
    return jax.device_put(array, sharding, src=source)


def _copied_on_every_device(array, sharding):
    """Whether a traced array's value is on this mesh in full and is to be split along x."""
    if not isinstance(array, jax.core.Tracer) or not isinstance(sharding, NamedSharding):
        return False
    if tuple(sharding.spec).count('x') != 1:
        return False
    value = array
    while isinstance(value, jax.core.Tracer):
        inner = getattr(value, 'primal', None)
        value = inner if inner is not None else getattr(value, 'val', None)
    source = getattr(value, 'sharding', None)
    return (isinstance(source, NamedSharding) and source.mesh == sharding.mesh
            and source.is_fully_replicated and sharding.mesh.size > 1)


@lru_cache(maxsize=128)
def _split_map(sharding):
    mesh, axis = sharding.mesh, tuple(sharding.spec).index('x')

    def split(whole, *, rank):
        size = whole.shape[axis] // mesh.size
        return lax.dynamic_slice_in_dim(whole, rank * size, size, axis)

    return jax.jit(rank_shard_map(split, mesh=mesh, in_specs=P(), out_specs=sharding.spec,
                                  check_rep=False))


@lru_cache(maxsize=128)
def _placement_map(sharding):
    return jax.jit(lambda a: a, out_shardings=sharding)


def is_sharded(arr, layout, mesh):
    """Validate x placement without fetching any design values."""
    sharding = forward_sharding(arr)
    if sharding is None:
        return False
    spec = tuple(sharding.spec) + (None,) * (arr.ndim - len(sharding.spec))
    if spec != ('x',) + (None,) * (arr.ndim - 1):
        return False
    expected = (layout.nx_padded, *arr.shape[1:])
    if (arr.shape != expected or sharding.mesh.devices.shape != mesh.devices.shape
            or not np.array_equal(sharding.mesh.devices, mesh.devices)):
        raise ValueError(f"sharded forward override must have shape {expected}, P('x'), "
                         'and the same ordered devices as forward(devices=...).')
    return True


def is_forward_sharded_override(arr, sharded_grid, mesh):
    """Validate an override's global layout without fetching any device data.

    Any other placement (replicated, or split along y/z or another mesh axis)
    is a local whole-domain array.
    """
    sharding = forward_sharding(arr)
    if sharding is None:
        return False
    spec = tuple(sharding.spec) + (None,) * (3 - len(sharding.spec))
    if spec != ("x", None, None):
        return False
    expected = (sharded_grid.nx_padded, sharded_grid.ny, sharded_grid.nz)
    if (arr.shape != expected
            or sharding.mesh.devices.shape != mesh.devices.shape
            or not np.array_equal(sharding.mesh.devices, mesh.devices)):
        raise ValueError(
            f"sharded forward override must have shape {expected}, P('x'), "
            "and the same ordered devices as forward(devices=...).")
    return True


def _halo(arr, layout, mesh, fill):
    """Keep the existing ppermute transpose: ghosts return cotangents to owners."""
    if layout.ghost_width != 1:
        raise NotImplementedError('sharded forward overrides require exchange_interval=1')
    return _halo_map(layout, mesh, fill)(mesh_ranks(mesh), arr)


@lru_cache(maxsize=128)
def _halo_map(layout, mesh, fill):
    right = [(i, i + 1) for i in range(layout.n_devices - 1)]
    left = [(i + 1, i) for i in range(layout.n_devices - 1)]

    def halo(local, *, rank):
        lo = lax.ppermute(local[-1:], 'x', right)
        hi = lax.ppermute(local[:1], 'x', left)
        slab = jnp.concatenate((lo, local, hi), axis=0)
        indices = rank * layout.nx_per_rank + jnp.arange(layout.nx_local) - 1
        real = (indices >= 0) & (indices < layout.nx)
        shape = (-1,) + (1,) * (local.ndim - 1)
        if fill.alignment == fill.physical and fill.physical != 'edge':
            return jnp.where(real.reshape(shape), slab, jnp.asarray(fill.physical, local.dtype))
        padded = (indices >= layout.nx) & (indices < layout.nx_padded)
        if fill.physical == 'edge':
            low = lax.all_gather(local[0], 'x')[0]
            owner = (layout.nx - 1) // layout.nx_per_rank
            high = lax.all_gather(local[(layout.nx - 1) % layout.nx_per_rank], 'x')[owner]
            outside = jnp.where((indices < 0).reshape(shape), low, high)
        else:
            outside = jnp.where(padded.reshape(shape),
                                jnp.asarray(fill.alignment, local.dtype),
                                jnp.asarray(fill.physical, local.dtype))
        return jnp.where(real.reshape(shape), slab, outside)

    return jax.jit(rank_shard_map(halo, mesh=mesh, in_specs=P('x'),
        out_specs=P('x'), check_rep=False))


def _pad(data, lo, hi, value, xp):
    if not lo and not hi:
        return data
    widths = [(lo, hi)] + [(0, 0)] * (data.ndim - 1)
    return xp.pad(data, widths, mode='edge') if value == 'edge' else xp.pad(
        data, widths, mode='constant', constant_values=value)


def _slice(arr, layout, rank, fill, xp):
    """One global-index convention for host, device and traced local arrays."""
    want_lo = rank * layout.nx_per_rank - layout.ghost_width
    want_hi = (rank + 1) * layout.nx_per_rank + layout.ghost_width
    lo, hi = max(0, min(layout.nx, want_lo)), min(layout.nx, want_hi)
    data = arr[lo:hi]
    alignment = max(0, min(want_hi, layout.nx_padded) - max(want_lo, layout.nx))
    if alignment and fill.alignment == 'edge' and not data.shape[0]:
        data = xp.repeat(arr[layout.nx - 1:layout.nx], alignment, axis=0)
    else:
        data = _pad(data, 0, alignment, fill.alignment, xp)
    return _pad(data, max(0, -want_lo), max(0, want_hi - layout.nx_padded), fill.physical, xp)


def cut(array, layout, kind, *, mesh=None, dt=None, host=False, uniform=False):
    """Place array leaves with the declared alignment and ghost policy.

    ``kind`` is a FILL key; pole curl coupling also requires ``dt``.
    ``Fill`` remains accepted by compatibility adapters. ``host=True`` keeps
    concrete no-mesh output in NumPy, preserving the input dtype.
    Tuples (including optional per-component records) map over their leaves.
    A field-to-kind mapping cuts a named record; omitted fields must be absent.
    An all-None component tuple also denotes an absent record.
    Concrete placement constructs only addressable shards. Local tracers keep
    slice/pad/stack on the tape; x-sharded designs exchange their owned halos.
    """
    if uniform:
        from rfx.stepping.slab_view import uniform_slab_rows, stack_and_place
        if mesh is None or host:
            raise ValueError('uniform producer inputs require a device mesh')
        outside = 'replicate' if kind in ('eps_r', 'sigma', 'mu_r', 'width') else 0
        return jax.tree.map(lambda a: stack_and_place(a, uniform_slab_rows(layout), mesh,
                                                    outside=outside), array)
    fill = pole_fill(kind, dt) if isinstance(kind, str) else kind
    if array is None:
        return None
    if isinstance(kind, dict):
        for name in array._fields:
            value = getattr(array, name)
            absent = value is None or (isinstance(value, (tuple, list))
                                       and all(v is None for v in value))
            if name not in kind and not absent:
                raise ValueError(f"field {name} of the record is not cut: name its kind")
        return type(array)(**{name: cut(getattr(array, name), layout, tag, mesh=mesh, dt=dt, host=host)
                              for name, tag in kind.items()})
    if isinstance(array, (tuple, list, dict)):
        return jax.tree.map(lambda a: cut(a, layout, kind, mesh=mesh, dt=dt, host=host), array)
    if array.shape[0] not in (layout.nx, layout.nx_padded):
        raise ValueError(f'cut needs {layout.nx} real or {layout.nx_padded} padded x rows; got {array.shape}')
    if host:
        if mesh is not None or isinstance(array, jax.core.Tracer):
            raise ValueError('host slab output requires a concrete array without a mesh')
        return np.stack([_slice(np.asarray(array), layout, r, fill, np)
                         for r in range(layout.n_devices)])
    sharding = mesh if isinstance(mesh, NamedSharding) else None
    mesh = sharding.mesh if sharding is not None else mesh
    if mesh is not None and layout.ghost_width and is_sharded(array, layout, mesh):
        return _halo(array, layout, mesh, fill)
    array = array.copy() if mesh is not None and isinstance(array, jax.Array) and not isinstance(array, jax.core.Tracer) else array
    if mesh is not None and not isinstance(array, jax.core.Tracer):
        shape = (layout.n_devices * layout.nx_local, *array.shape[1:])
        def slab(index):
            return _slice(array, layout, (index[0].start or 0) // layout.nx_local, fill, np)
        return jax.make_array_from_callback(shape, sharding or NamedSharding(mesh, P('x')),
                                           slab)
    arr = array[:layout.nx] if array.shape[0] != layout.nx else array
    arr = _pad(arr, 0, layout.pad_x, fill.alignment, jnp)
    aligned = Slab(layout.nx_padded, layout.n_devices, layout.ghost_width)
    slabs = jnp.stack([_slice(arr, aligned, r, fill, jnp) for r in range(layout.n_devices)])
    if mesh is None:
        return slabs
    merged = slabs.reshape((layout.n_devices * layout.nx_local, *array.shape[1:]))
    return place(merged, NamedSharding(mesh, P('x')))


@lru_cache(maxsize=None)
def _vacuum_dispersion_values(kind, n_poles, dt):
    """Per field, the coefficient ``init_debye`` / ``init_lorentz`` give ONE
    vacuum cell (eps_r 1, sigma 0, no pole reaching it) at this ``dt``: Debye ``loss = 0, cb = dt/eps_0, cc = 1/eps_0,
    relax = 1, beta = 0``;
    Lorentz ``loss = 0, cb = dt/eps_0, cc = 1/eps_0, damping = restoring = 1, c = 0``.

    No pole reaches the cell (all-False masks), so the pole parameters do not
    enter; placeholder poles only fix the pole count. Returned as Python
    floats (one per field, equal across components and poles, checked).
    """
    from rfx.core.yee import MaterialArrays
    from rfx.materials.debye import DebyePole, init_debye
    from rfx.materials.lorentz import LorentzPole, init_lorentz
    if not isinstance(dt, float):
        raise TypeError(
            "the vacuum pole coefficients of a multi-device slab need a concrete "
            f"Python float time step, got {type(dt).__name__}")
    with jax.core.eval_context():
        one = jnp.ones((1, 1, 1))
        vacuum = MaterialArrays(eps_r=one, sigma=jnp.zeros((1, 1, 1)), mu_r=one)
        masks = [jnp.zeros((1, 1, 1), dtype=bool)] * n_poles
        if kind == "debye":
            coeffs, _ = init_debye([DebyePole(1.0, 1e-11)] * n_poles, vacuum, dt,
                                   mask=masks, high_wall=(False, False, False))
        else:
            coeffs, _ = init_lorentz([LorentzPole(1.0, 1.0, 1.0)] * n_poles, vacuum,
                                     dt, mask=masks, high_wall=(False, False, False))
    values = {}
    for name, field in zip(coeffs._fields, coeffs):
        if name == 'box':
            continue
        leaves = [float(v) for leaf in jax.tree.leaves(field)
                  for v in np.asarray(leaf).ravel()]
        if len(set(leaves)) != 1:
            raise AssertionError(f"vacuum {kind} {name} is not one value: {leaves}")
        values[name] = leaves[0]
    return values


def _pole_count(coeffs):
    """Each component of a spatially varying damping map has the same pole axis."""
    terms = coeffs.relax if hasattr(coeffs, "relax") else coeffs.damping
    return jax.tree.leaves(terms)[0].shape[0]


def vacuum_dispersion_values(coeffs, dt):
    """:func:`_vacuum_dispersion_values` for a coefficient bundle's type and
    pole count (a per-pole field's leading axis)."""
    kind = "debye" if hasattr(coeffs, "relax") else "lorentz"
    return _vacuum_dispersion_values(kind, _pole_count(coeffs), float(dt))


def shard_stacked(arr, shd):
    """Merge the device axis into x, then shard.

    ``(n_devices, nx_local, ny, nz) -> (n_devices*nx_local, ny, nz)``.

    """
    n_dev = arr.shape[0]
    rest = arr.shape[1:]
    return place(arr.reshape(n_dev * rest[0], *rest[1:]), shd)


def shard_stacked_poles(arr, shd):
    """Merge the device axis into the pole axis, then shard.

    ``(n_devices, n_poles, nx_local, ny, nz) ->``
    ``(n_devices*n_poles, nx_local, ny, nz)``, so ``P("x")`` hands each
    device ``(n_poles, nx_local, ny, nz)``.

    """
    n_dev, n_poles, nx_loc, ny_a, nz_a = arr.shape
    merged = arr.reshape(n_dev * n_poles, nx_loc, ny_a, nz_a)
    return place(merged, shd)


def pole_fill(kind, dt=None, n_poles=1):
    """Resolve time-dependent vacuum values with the existing initializer order."""
    fill = FILL[kind]
    if fill.physical in ('dt/eps0', '1/eps0'):
        family, field = kind.split('_', 1)
        if dt is None and field == 'cb':
            raise ValueError(f'{kind} requires dt for its vacuum fill')
        value = _vacuum_dispersion_values(family, n_poles, (0. if dt is None else float(dt)))[field]
        return Fill(value, value)
    return fill


def split_pole_state(state, n_devices, ghost=1, *, kind):
    """Partition by domain length even when only a few rows store polarization."""
    nx = state.px.shape[1] if state.box is None else state.box.domain_shape[0]
    return cut_poles(state, Slab(nx, n_devices, ghost), kind)


def cut_poles(array, layout, kind, *, mesh=None, dt=None):
    """Pack (pole, x, ...) as (rank * pole, local x, ...) on a mesh.

    Without a mesh retain the explicit (rank, pole, local x, ...) axes.
    Component tuples and state records map over their leaves.
    """
    if array is None:
        return None
    if getattr(array, 'box', None) is not None:
        box = slab_box(array.box, layout)
        return jax.tree.map(lambda a: pack_box(a, array.box, layout, 0, mesh), array)._replace(box=box)
    if isinstance(array, (tuple, list, dict)):
        return jax.tree.map(lambda a: cut_poles(a, layout, kind, mesh=mesh, dt=dt), array)
    fill = pole_fill(kind, dt, array.shape[0])
    slabs = jnp.stack([cut(a, layout, fill) for a in array], axis=1)
    if mesh is None:
        return slabs
    sharding = mesh if isinstance(mesh, NamedSharding) else NamedSharding(mesh, P('x'))
    return shard_stacked_poles(slabs, sharding)


def pack_box(a, whole, layout, fill, mesh):
    """Cut a (pole, box) array at the ranks' rows; ``fill`` on rows the box does not hold."""
    box = slab_box(whole, layout)
    lo, hi = whole.bounds[0]
    x0, x1 = box.bounds[0]
    pieces = []
    for start, _ in layout.owned:
        offset = start - layout.ghost_width + x0
        left = max(lo, offset)
        right = min(hi, offset + x1 - x0)
        if right <= left:
            pieces.append(jnp.full((a.shape[0],) + box.shape, fill, dtype=a.dtype))
        else:
            pieces.append(jnp.pad(a[:, left-lo:right-lo],
                ((0, 0), (left-offset, offset+x1-x0-right), (0, 0), (0, 0)), constant_values=fill))
    stacked = jnp.stack(pieces)
    if mesh is None:
        return stacked
    sharding = mesh if isinstance(mesh, NamedSharding) else NamedSharding(mesh, P('x'))
    return shard_stacked_poles(stacked, sharding)


def cut_pole_coeffs(coeffs, layout, family, *, dt, mesh=None):
    """Apply the field's named policy and its spatial or pole-axis layout."""
    if coeffs is None:
        return None
    spatial = ('loss', 'cb') if family == 'debye' else ('loss', 'cb', 'cc')
    n_poles = _pole_count(coeffs)
    def field(name, value):
        if name == 'box':
            return None if value is None else slab_box(value, layout)
        kind = family + '_' + name
        if name in spatial:
            return cut(value, layout, pole_fill(kind, dt, n_poles), mesh=mesh)
        if coeffs.box is not None:
            fill = pole_fill(kind, dt, n_poles).physical
            return jax.tree.map(lambda a: pack_box(a, coeffs.box, layout, fill, mesh), value)
        return cut_poles(value, layout, kind, dt=dt, mesh=mesh)
    return type(coeffs)(*(field(name, value) for name, value in zip(coeffs._fields, coeffs)))


def fill_pole_rows(coeffs, dt, nx_per, nx, *, rank):
    """Reset physical and alignment rows of coefficients formed on a slab."""
    if rank is None:
        raise ValueError('slab rank must be supplied as data')
    family = 'debye' if hasattr(coeffs, 'relax') else 'lorentz'
    n_poles = _pole_count(coeffs)
    rows = rank * nx_per + jnp.arange(nx_per + 2) - 1
    real = ((rows >= 0) & (rows < nx))[:, None, None]
    held = real if coeffs.box is None else real[coeffs.box.slices[0]]
    whole = ('loss', 'cb') if family == 'debye' else ('loss', 'cb', 'cc')
    return type(coeffs)(*(
        field if name == 'box' else
        jax.tree.map(lambda a: jnp.where(real if name in whole else held, a,
                                         pole_fill(family + '_' + name, dt, n_poles).physical), field)
        for name, field in zip(coeffs._fields, coeffs)))


def slab_box(box, layout):
    """Smallest common local x interval containing every rank's support, ghosts included."""
    from rfx.model.pole_support import PoleBox
    lo, hi = box.bounds[0]
    n = layout.nx_local
    starts = [start - layout.ghost_width for start, _ in layout.owned]
    active = [start for start in starts if max(start, lo) < min(start + n, hi)]
    rows = (max(0, lo - max(active)), min(n, hi - min(active))) if active else (0, 0)
    return PoleBox((rows,) + box.bounds[1:], (n,) + box.domain_shape[1:])


def zero_pole_state(state_type, n_poles, layout, shape, *, mesh, dtype, kind, box=None):
    """Allocate the packed polarization carry directly on its owning devices."""
    fill = FILL[kind]
    assert fill == Fill(0., 0.)
    spatial = (layout.nx_local,) + tuple(shape) if box is None else box.shape
    zeros = jnp.zeros((layout.n_devices * n_poles,) + spatial,
                      dtype=dtype, device=NamedSharding(mesh, P('x')))
    return state_type(**{name: zeros for name in state_type._fields if name != 'box'}, box=box)


def stage_poles(build_coeffs, masks, layout, shape, *, mesh, n_poles, state_type, dtype, kind, box):
    """Place locally built pole factors and their zero state in rank/pole order.

    The callback owns pole arithmetic on local masks; this module owns its
    partition spec, rank data and the matching packed state layout. The box
    is computed from host masks before their slab cut.
    """
    box = slab_box(box, layout) if box is not None else None
    from rfx.model.pole_support import coefficient_box
    local = rank_shard_map(partial(build_coeffs, box=coefficient_box(box)), mesh=mesh, in_specs=P('x'),
                           out_specs=P('x'), check_rep=False)
    coeffs = jax.jit(local)(mesh_ranks(mesh), masks)
    state = zero_pole_state(state_type, n_poles, layout, shape, mesh=mesh,
                            dtype=dtype, kind=kind + '_state', box=box)
    return coeffs, state
