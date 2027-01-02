"""Material realization and slab inputs for the canonical graded step."""
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace
from typing import Any
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from rfx.errors import RfxRefusal
from rfx.core.drives import stored_samples
from rfx.core.yee import FDTDState
from rfx.model.materials import (ComponentCells, realize_components, kernel_materials)
from rfx.model.terminal_readback import active_terminal_preparation
from rfx.stepping.slab import cut, zero_pole_state, place, material_kind
from rfx.stepping.slab_view import (UniformSlabView, uniform_slab_rows, uniform_apply,
                                   uniform_from_cut, stack_and_place, product_rows, slab_views, device_rows)


def replicate_live_metrics(grid, mesh):
    """Give every mesh computation one copy of a traced metric.

    A transfer returns its cotangent to the source device, while a metric read
    directly by a mesh computation returns one on the mesh. The two cannot be
    added, so all readers take the replicated copy.
    """
    live = {name: place(value, NamedSharding(mesh, P()))
            for name, value in zip(grid._fields, grid) if isinstance(value, jax.core.Tracer)}
    return grid._replace(**live) if live else grid


def stage_x_widths(grid, rows, mesh):
    if hasattr(grid, 'dx_arr'):
        widths = grid.dx_arr if isinstance(grid.dx_arr, jax.core.Tracer) else np.asarray(grid.dx_arr)
    else:
        widths = np.full(grid.shape[0], grid.dx, dtype=np.float32)
    if widths.shape[0] == grid.shape[0] - 1:
        xp = jnp if isinstance(widths, jax.core.Tracer) else np
        widths = xp.concatenate((widths, widths[-1:]))
    return stack_and_place(widths, rows, mesh)


def single_precision(*inputs):
    """Whether every real array is float32, the precision the staged width fractions have."""
    return all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(inputs)
               if hasattr(leaf, 'dtype') and jnp.issubdtype(leaf.dtype, jnp.floating))


def stage_x_fractions(grid, rows, mesh, *, wall):
    """Give each slab its rows of the x width fractions divided on the host, or None for traced widths."""
    from rfx.core.yee import host_width_fractions
    if not hasattr(grid, 'dx_arr') or isinstance(grid.dx_arr, jax.core.Tracer):
        return None
    widths = np.asarray(grid.dx_arr)
    if widths.shape[0] == grid.shape[0] - 1:
        widths = np.concatenate((widths, widths[-1:]))
    return stack_and_place(host_width_fractions(widths, wall=wall), rows, mesh)


@lru_cache(maxsize=128)
def _drive_inputs_map(mesh, cells):
    """Copy only local edge scalars; retain the device axis, without gathering.

    A component whose array is None gives zeros.
    """
    from rfx.stepping.rank import rank_shard_map
    def read(eps, sigma, keep, cb, *, rank):
        def take(arrays):
            if arrays is None:
                return None
            zero = next((jnp.zeros((), a.dtype) for a in arrays if a is not None), jnp.zeros(()))
            return jnp.stack([zero if arrays[axis] is None else arrays[axis][cell] for axis, cell in cells])[None]
        return tuple(take(arrays) for arrays in (eps, sigma, keep, cb))
    return jax.jit(rank_shard_map(read, mesh=mesh, in_specs=(P('x'),) * 4,
                                out_specs=P('x'), check_rep=False))


def slab_drive_columns(materials, debye, lorentz, sources, volumes, dt, layout, mesh, n_steps, sheet=None):
    """Read the local inputs, then run the model's eager source products."""
    from rfx.model.source_coefficients import drive_columns
    from rfx.stepping.rank import mesh_ranks
    from rfx._internal import _realized
    if not sources:
        return place(jnp.zeros((n_steps, 0), jnp.float32), NamedSharding(mesh, P(None, 'x')))
    cells = tuple((('ex', 'ey', 'ez').index(s.component),
                   (layout.local_index(s.i), s.j, s.k)) for s in sources)
    owners = jnp.asarray([layout.owner(s.i) for s in sources])
    ranks = mesh_ranks(mesh)
    cb = None
    if debye is not None and lorentz is not None:
        from rfx.materials.lorentz import mixed_e_component_coeffs
        def coefficients(d, lorentz_coeffs):
            d, lorentz_coeffs = jax.tree.map(lambda a: a.reshape((mesh.size, -1) + a.shape[1:]), (d, lorentz_coeffs))
            values = tuple(jax.vmap(lambda d, lc: mixed_e_component_coeffs(d, lc, axis, dt)[1])(d, lorentz_coeffs)
                           for axis in range(3))
            return device_rows(values, mesh, unpack=False)
        cb = jax.checkpoint(coefficients)(debye[0], lorentz[0])
    elif debye is not None or lorentz is not None:
        cb = (debye if debye is not None else lorentz)[0].cb
    eps, sigma, keep, cb = _drive_inputs_map(mesh, cells)(ranks,
        materials.components.eps_update, materials.components.sigma_update, materials.edge_keep, cb)
    on, b = (None, None) if sheet is None else _drive_inputs_map(mesh, cells)(ranks, *sheet, None, None)[:2]
    scalar_cells = tuple((0, (n, 0, 0)) for n in range(len(sources)))
    samples = jnp.stack([jnp.asarray(stored_samples(s.waveform)) for s in sources], axis=-1)
    samples = place(samples, NamedSharding(mesh, P()))
    volumes = jax.tree.map(lambda a: place(a, NamedSharding(mesh, P()))
                           if isinstance(a, (jax.Array, jax.core.Tracer, np.ndarray)) else a,
                           volumes)
    def local(e, s, k, c, on, b, rank, samples=samples, volumes=volumes):
        def arrays(a):
            return None if a is None else (a[:, None, None],)
        return drive_columns(arrays(e), arrays(s), arrays(k), scalar_cells,
                             owners == rank, samples, volumes, dt, cb=c,
                             sheet=None if on is None else (on, b), dtype=jnp.float32)
    if _realized.ACTIVE is None:
        table = jax.vmap(local)(eps, sigma, keep, cb, on, b, ranks)
    else:
        columns = tuple(n for n, v in enumerate(volumes) if v is not None)
        unit_volumes = tuple(None if v is None else (1., v[1]) if isinstance(v, tuple) else 1. for v in volumes)
        def scales(e, s, c, on, b, rank):
            return local(e, s, None, c, on, b, rank, samples=jnp.ones((1, len(sources)), samples.dtype), volumes=unit_volumes)[0]
        per_rank = jax.vmap(scales)(eps, sigma, cb, on, b, ranks)
        observed = _realized.runtime_drive(jnp.sum(per_rank[:, jnp.asarray(columns, dtype=jnp.int32)], axis=0), columns,
                                           volumes=tuple(volumes[n] for n in columns))
        factors = jnp.ones((len(sources),), samples.dtype).at[jnp.asarray(columns, dtype=jnp.int32)].set(observed)
        table = jax.vmap(lambda e, s, k, rank: local(e, s, k, factors, None, None, rank, volumes=volumes))(
            eps, sigma, keep, ranks)
    table = jnp.transpose(table, (1, 0, 2)).reshape(n_steps, layout.n_devices * len(sources))
    return place(table, NamedSharding(mesh, P(None, 'x')))


@lru_cache(maxsize=128)
def _owner_records_map(mesh, owner):
    from rfx.stepping.rank import rank_shard_map
    def read(values, *, rank):
        return jax.tree.map(lambda a: jax.lax.all_gather(a[0], 'x')[owner], values)
    return jax.jit(rank_shard_map(read, mesh=mesh, in_specs=P('x'), out_specs=P(), check_rep=False))


@lru_cache(maxsize=128)
def _drive_means_map(mesh, drives):
    from rfx.stepping.rank import rank_shard_map
    def read(eps, sigma, *, rank):
        return tuple(jnp.stack([a[('ex', 'ey', 'ez').index(component)][cell]
                               for _, _, cell, component, _, _ in drives])[None]
                     for a in (eps, sigma))
    return jax.jit(rank_shard_map(read, mesh=mesh, in_specs=(P('x'),) * 2,
                                out_specs=P('x'), check_rep=False))


@lru_cache(maxsize=128)
def _gather_drive_map(mesh, owners):
    def read(a):
        values = jax.lax.all_gather(a[0], 'x')
        return values[np.asarray(owners), np.arange(len(owners))]
    return jax.jit(jax.shard_map(read, mesh=mesh, in_specs=P('x'), out_specs=P(), check_vma=False))


def eager_drive_scales(eps, sigma, mesh, drives, dt, ranks, reduce_devices):
    """Scalar reads stay mapped; source arithmetic is eager over device rows."""
    from rfx.model.materials import drive_coefficient
    means = _drive_means_map(mesh, drives)(ranks, eps, sigma)
    def local(eps, sigma, rank):
        values = []
        for i, (owner, _, _, _, volume, pole) in enumerate(drives):
            cb = drive_coefficient(jnp.where(rank == owner, eps[i], 1.),
                jnp.where(rank == owner, sigma[i] + pole, 0.), dt, host=True)
            values.append(jnp.where(rank == owner, cb, 0.))
        return jnp.stack(values)
    values = jax.vmap(local)(*means, ranks)
    return _gather_drive_map(mesh, tuple(d[0] for d in drives))(values) if reduce_devices else values


def input_materials(materials, layout, mesh):
    return jax.tree.map(lambda a: uniform_from_cut(a, layout, mesh),
                        materials._replace(components=None, edge_keep=None))


_warned_no_cpu = False


@jax.custom_jvp
def _custom_rule_probe(x):
    return x


_custom_rule_probe.defjvp(lambda primals, tangents: (primals[0], tangents[0]))


def _custom_rules_evaluate_concretely():
    """Inside jax.vmap a custom_jvp call returns a batch tracer even under
    ensure_compile_time_eval (the H-material harmonic mean is one), so the
    host producer could not read its products back."""
    with jax.ensure_compile_time_eval():
        return not isinstance(_custom_rule_probe(np.float32(0)), jax.core.Tracer)


def _material_host_device(*inputs, mesh=None):
    """One concreteness/backend decision for both material producers."""
    global _warned_no_cpu
    from rfx.model.host_assembly import material_host_device
    devices = () if mesh is None else tuple(mesh.devices.flat)
    device, reason = material_host_device(devices, *inputs)
    if reason == 'no CPU backend' and not _warned_no_cpu:
        stacklevel = 2
        frame = sys._getframe(1)
        while frame is not None and frame.f_globals.get('__name__', '').startswith('rfx.'):
            stacklevel += 1
            frame = frame.f_back
        del frame
        warnings.warn(
            'no CPU backend in this JAX process (JAX_PLATFORMS does not list cpu), '
            'so the graded multi-device lane forms its material coefficients per slab; '
            'on a GPU they can differ from a one-device run in the last float32 bit '
            'at dielectric corner edges (within every accuracy bar)', RuntimeWarning, stacklevel=stacklevel)
        _warned_no_cpu = True
    return device, reason


def _whole_material_rows(value, layout):
    """Read each real row from its owner, excluding input halos and padding."""
    def whole(a):
        if not hasattr(a, 'ndim'):
            return a
        if isinstance(a, jax.Array):
            a = a.copy()
        a = np.asarray(a)
        if a.ndim != 4:
            return a
        i = np.arange(layout.nx)
        rank = i // layout.nx_per_rank
        return a[rank, i - rank * layout.nx_per_rank + layout.ghost_width + 1]
    return jax.tree.map(whole, value)


def _host_products(producer, device, *inputs):
    """Release every whole-grid JAX product before placing any mesh shards."""
    with jax.default_device(device):
        products = producer(*inputs)
        host = jax.tree.map(lambda a: np.asarray(a) if isinstance(a, jax.Array) else a, products)
        del products
    return host


def _host_arrays(value):
    """Concrete metric and pole leaves must not retain GPU placement."""
    return jax.tree.map(lambda a: np.asarray(a) if isinstance(a, jax.Array) else a, value)


@lru_cache(maxsize=128)
def _pole_first_map(mesh):
    """Reorder each cut shard from x/pole to the step's pole/x layout."""
    return jax.jit(jax.shard_map(lambda a: jnp.moveaxis(a, 1, 0), mesh=mesh,
                                in_specs=P('x'), out_specs=P('x'), check_vma=False))


def refuse_slab_cells(materials, grid, layout, mesh, dt=None):
    """Judge only addressable owned cells, without halos or alignment padding.

    Shard readback caches device wrappers on its source, so a concrete array is
    read from a temporary copy and the caller's materials keep no such cache.
    """
    from rfx.model.device_checks import collect_slabs, collecting
    from rfx.model.pole_stability import (CellCourantRefusal, _concrete, _eager_batch_members, _is_abstract,
                                         courant_budget, refuse_subluminal_cells)
    budget = courant_budget(grid)
    if budget is None:
        return
    operands = jax.tree.map(_concrete, ((materials.eps_r, materials.mu_r),
                                        (grid.dt if dt is None else dt, tuple(budget.cells))))
    leaves = jax.tree.leaves(operands)
    if (mesh.size > 1 and collecting() and any(_is_abstract(v) for v in leaves)
            and _eager_batch_members(leaves) is None):
        def judge(rank, slabs, shared):
            lo, hi = layout.owned[rank]
            if lo == hi:
                return
            start = layout.ghost_width

            def own(value):
                if np.ndim(value) == 0:
                    return value
                return value[0, start + 1:start + 1 + hi - lo] if value.ndim == 4 else value[start:start + hi - lo]

            step, widths = shared
            eps, mu = jax.tree.map(own, slabs)
            refuse_subluminal_cells(SimpleNamespace(eps_r=eps, mu_r=mu), grid, step, x_range=(lo, hi),
                                    budget=SimpleNamespace(cells=widths), in_program=False)

        collect_slabs(mesh, judge, *operands)
        return
    failures = []
    for rank, (lo, hi) in enumerate(layout.owned):
        if lo == hi or mesh.devices.flat[rank].process_index != jax.process_index():
            continue

        def own(value):
            if value is None or np.ndim(value) == 0:
                return value
            value = _concrete(value)
            if value.ndim == 4:
                start, stop = rank, rank + 1
                offset = layout.ghost_width + 1
            else:
                start = rank * layout.nx_local
                stop = start + layout.nx_local
                offset = layout.ghost_width
            if isinstance(value, jax.Array) and not isinstance(value, jax.core.Tracer):
                value = value.copy()
                for shard in value.addressable_shards:
                    s = shard.index[0]
                    left, right = s.start or 0, s.stop or value.shape[0]
                    if left <= start and stop <= right:
                        value = np.asarray(shard.data)[start-left:stop-left]
                        break
                else:
                    raise RfxRefusal('cell Courant limit: owned slab is not addressable')
            else:
                value = value[start:stop]
            if value.ndim == 4:
                value = value[0]
            return value[offset:offset + hi - lo]

        cells = SimpleNamespace(eps_r=jax.tree.map(own, materials.eps_r),
                                mu_r=jax.tree.map(own, materials.mu_r))
        try:
            refuse_subluminal_cells(cells, grid, dt, x_range=(lo, hi),
                                    in_program=mesh.size < 2)
        except CellCourantRefusal as exc:
            failures.append(exc)
    if failures:
        raise failures[0].join(failures)


def _publish_materials(products, layout, mesh, device):
    """Publish each input/fill once.

    An input is released once its last group is published.

    Raw records, component increments and full update operands share the
    neutral-value declaration. Increments publish zero; full epsilon and
    permeability operands publish one. Unknown leaves are refused by
    material_rule, never guessed by name.
    """
    from rfx.stepping.slab import pole_fill
    staged, inverse, loss = products
    products.clear()
    has_loss = loss is not None
    tree = paths = leaf = None
    trees = [staged, inverse, None if loss is None else loss[0],
             None if loss is None else loss[1]]
    definitions, outputs, leaves = [], [], []
    for tree_index, tree in enumerate(trees):
        paths, definition = jax.tree_util.tree_flatten_with_path(tree)
        definitions.append(definition)
        outputs.append([None] * len(paths))
        for index, (path, leaf) in enumerate(paths):
            kind = (material_kind(path) if tree_index == 0 and
                    hasattr(leaf, 'ndim') and leaf.ndim >= (3 if device is not None else 4)
                    else None if tree_index == 0 else 'sigma' if tree_index == 3 else 'eps_r')
            leaves.append((tree_index, index, leaf, kind))
    groups: list[list] = []
    for tree_index, index, leaf, kind in leaves:
        if kind is None:
            outputs[tree_index][index] = leaf
            continue
        fill = pole_fill(kind)
        for group in groups:
            if group[0] is leaf and group[1:3] == [fill.alignment, fill.physical]:
                group[4].append((tree_index, index))
                break
        else:
            groups.append([leaf, fill.alignment, fill.physical, kind, [(tree_index, index)]])
    del staged, inverse, loss, trees, tree, paths, leaves, leaf
    for group in groups:
        value = (cut(group[0], layout, group[3], mesh=mesh) if device is not None else
                 product_rows(group[0], layout, mesh, group[3]))
        for tree_index, index in group[4]:
            outputs[tree_index][index] = value
        group[0] = None
    staged, inverse, low, high = [definition.unflatten(values)
        for definition, values in zip(definitions, outputs)]
    return staged, inverse, (low, high) if has_loss else None


def realize_materials(materials, grid, layout, mesh, occupancy=None, *, cpml=False,
                      debye=False, lorentz=False, _material_inputs=(), uniform=False):
    """Realize materials per slab; form graded dispersive or float64 materials on the host.

    Each device forms its own cells, on uniform grids always and on graded grids
    with float32 materials and no poles. There the edge mean has one bit pattern
    in every compile context and its width fractions are divided on the host, so
    the split changes no bit of it. Concrete graded inputs with poles use whole
    CPU host products, because their coefficients hold more divisions, and so do
    float64 cells, whose mean has no such bit pattern. Traced or non-addressable inputs and
    multi-process meshes stay per slab; so does a missing CPU backend, with one
    RuntimeWarning per process. On the host route whole-grid arrays live during
    formation: fresh-process macOS peak RSS rose by 2289.13 B/cell at 44,361
    cells and 661.85 B/cell at 255,915 cells, compilation and cut placement
    included, no time steps.
    """
    from rfx.model.occupancy import with_edge_keep
    from rfx.stepping.absorber import graded_cpml_operands
    if isinstance(materials, list):
        materials = materials.pop()
    refuse_slab_cells(materials, grid, layout, mesh)
    device = None
    single = single_precision(materials)
    if not uniform and (debye or lorentz or not single):
        device, _ = _material_host_device(materials, occupancy, _material_inputs, grid, mesh=mesh)
    inputs = input_materials(materials, layout, mesh)
    occ = uniform_from_cut(occupancy, layout, mesh, outside=0)
    model_grid = _host_arrays(grid) if device is not None else grid
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    high_wall = unpadded_high_walls(grid)

    def local(cells, index, occupancy, widths, fractions=None):
        view = None if index is None else UniformSlabView(index, grid, {'x_widths': widths, 'x_fractions': fractions})
        components = realize_components(cells, model_grid, periodic=(False,) * 3,
                                        high_wall=high_wall, view=view)
        cells = cells._replace(components=components)
        cells = with_edge_keep(cells, occupancy, dtype=jnp.float32, view=view)
        inverse, loss = graded_cpml_operands(cells, None, use_cpml=cpml,
                                            use_debye=debye, use_lorentz=lorentz)
        return cells, inverse, loss
    if device is not None:
        staged, inverse, loss = _host_products(local, device,
            _whole_material_rows(inputs, layout), None, _whole_material_rows(occ, layout), None)
    else:
        rows = uniform_slab_rows(layout)
        indices = place(jnp.asarray(rows.indices), NamedSharding(mesh, P('x')))
        widths = stage_x_widths(grid, rows, mesh)
        fractions = stage_x_fractions(grid, rows, mesh, wall=high_wall[0]) if single else None
        staged, inverse, loss = uniform_apply(local, inputs, indices, occ, widths, fractions,
                                              mesh=mesh, row_count=layout.nx_local + 1)
    kept = staged if active_terminal_preparation() is not None else kernel_materials(staged)
    products = [kept, inverse, loss]
    del kept, staged, inverse, loss, materials, inputs
    return _publish_materials(products, layout, mesh, device)


def _uniform_dispersion(inputs, dt, poles, masks, grid, layout, mesh, family):
    """Build pole terms and finish E operands on each rank's own x window."""
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    from rfx.runners._distributed_common import stage_slab_pole_coeffs
    from rfx.model.electric_metrics import slab_e_component_materials
    from rfx.stepping.slab_update import slab_dispersion_coeffs
    from rfx.stepping.rank import rank_shard_map, mesh_ranks

    high_wall = unpadded_high_walls(grid)
    from rfx.model.pole_support import mask_support
    box = mask_support(grid.shape, masks, high_wall=high_wall)
    masks = jax.tree.map(lambda a: cut(a, layout, 'pole_mask', mesh=mesh), masks)
    coeffs, state = stage_slab_pole_coeffs(
        poles, masks, dt, family, mesh, layout.nx_per_rank, layout.nx,
        grid.shape, high_wall=high_wall, box=box)

    def finish(coeffs, cells, *, rank):
        """Producer input windows include one extra low row beyond the step's one-ghost slab."""
        cells = jax.tree.map(lambda a: a[0, 1:] if jnp.ndim(a) else a, cells)
        means = slab_e_component_materials(cells, layout.nx_per_rank,
                                           layout.nx, rank, high_wall=high_wall)
        return slab_dispersion_coeffs(coeffs, means, dt, layout.nx_per_rank,
                                      layout.nx, rank=rank)

    specs = jax.tree.map(lambda a: P() if jnp.ndim(a) == 0 else P('x'), inputs)
    finish = jax.jit(rank_shard_map(finish, mesh=mesh,
        in_specs=(P('x'), specs), out_specs=P('x'), check_rep=False))
    return finish(mesh_ranks(mesh), coeffs, inputs), state


def _pole_slab_record(record, summary, masks, inputs, mesh, view):
    """Keep the rank summary small and read owned material tiles only on refinement.

    ``read`` runs a mesh computation, which a host check inside a compiled run
    would wait for without end. Such a check runs on each device with its own
    share of ``read.tiles``.
    """
    from rfx.model.pole_hosts import Hosts
    from rfx.model.pole_stability import _concrete, _eager_batch_members, _refuse_traced_out_of_program
    from rfx.stepping.rank import mesh_ranks

    def read(start, stop, member):
        def tile(value):
            if value is None or not np.ndim(value):
                value = jnp.full_like(inputs.eps_r, 1. if value is None else value)
            rows = view.own(value, axis=1)
            return rows.reshape((rows.shape[0], -1))[:, start:stop]

        pages = tuple(tile(a) for a in (inputs.eps_r, inputs.sigma, inputs.mu_r))
        values = _owner_records_map(mesh, view.rank)(mesh_ranks(mesh), pages)
        values = tuple(_concrete(v) for v in values)
        if any(isinstance(v, jax.core.Tracer) for v in values):
            members = _eager_batch_members(values)
            if member is None or members is None:
                _refuse_traced_out_of_program()
            return members[member]
        return values

    def own(value):
        """This slab's cells of a tile, read on the device that holds them."""
        return view.own(value, axis=1)[0] if np.ndim(value) else value

    for name, value in dict(mesh=mesh, rank=view.rank, own=own, tiles=(
            inputs.eps_r, inputs.sigma, 1. if inputs.mu_r is None else inputs.mu_r)).items():
        setattr(read, name, value)
    shape = (view.x1 - view.x0, *inputs.eps_r.shape[2:])
    selected = np.ones(shape, dtype=bool)
    for bit, mask in enumerate(masks):
        present = True if mask is None else view.own(mask)
        selected = selected & (present == bool(record.code & (1 << bit)))
    host = Hosts(selected, None, None, None, view.x0, view.nx)
    eps, low, high, count, occupied, mu = summary
    return record._replace(eps_low=eps, sigma_low=low, sigma_high=high, count=count,
                           occupied=occupied, mu_low=mu, hosts=(host,), readers=(read,))


def stage_dispersion(materials, dt, spec, grid, layout, mesh, family, *, debye_spec=None,
                     uniform=False):
    """Judge the pole values and owned cell reductions, then realize the ADE operands per slab."""
    from rfx.model.dispersive_poles import judged_relative_strengths
    if spec is None:
        return None
    with judged_relative_strengths(spec[0]):
        return _stage_judged_poles(materials, dt, spec, grid, layout, mesh, family,
                                   debye_spec=debye_spec, uniform=uniform)


def _stage_judged_poles(materials, dt, spec, grid, layout, mesh, family, *, debye_spec, uniform):
    from rfx.model.pole_stability import (pole_set_extremes, combine_pole_extremes, loaded_cells,
                                         judge_pole_sets, courant_budget)
    from rfx.materials.debye import debye_e_coeffs
    from rfx.materials.lorentz import lorentz_e_coeffs
    device, _ = _material_host_device(materials, spec, debye_spec, grid, mesh=mesh)
    poles, masks = spec
    if device is None:
        poles = jax.tree.map(lambda a: place(a, NamedSharding(mesh, P()))
                            if isinstance(a, (jax.Array, jax.core.Tracer, np.ndarray)) else a,
                            poles)
    masks = masks if isinstance(masks, (tuple, list)) else [masks] * len(poles)
    inputs = input_materials(materials, layout, mesh)
    rows = uniform_slab_rows(layout)
    indices = place(jnp.asarray(rows.indices), NamedSharding(mesh, P('x')))
    staged_masks = (None if device is not None else
                    [None if m is None else stack_and_place(m, rows, mesh) for m in masks])
    if family == 'lorentz':
        from rfx.stepping.rank import mesh_ranks
        variants: list[tuple] = [(cells, []) for cells in (inputs, *loaded_cells(inputs))]
        for view in slab_views(grid, layout.n_devices):
            owned_view = view._replace(halo_lo=2,
                halo_hi=layout.nx_local + 1 - 2 - (view.x1 - view.x0))
            def local_masks(spec_masks):
                return [None if m is None else
                    place((jnp if isinstance(m, jax.core.Tracer) else np).asarray(m)[
                        np.clip(rows.indices[view.rank], 0, layout.nx - 1)],
                        NamedSharding(mesh, P())) for m in spec_masks]
            local_debye = None
            if debye_spec is not None:
                dp, dm = debye_spec
                dm = dm if isinstance(dm, (tuple, list)) else [dm] * len(dp)
                local_debye = (dp, local_masks(dm))
            lm = local_masks(masks)
            metadata = []
            def extrema(cells):
                found = pole_set_extremes(cells, (poles, lm), view=owned_view, debye_spec=local_debye)
                if not metadata:
                    metadata.extend(r._replace(hosts=()) for r in found)
                return tuple((r.eps_low, r.sigma_low, r.sigma_high, r.count, r.occupied, r.mu_low) for r in found)
            local_masks_all = lm + ([] if local_debye is None else local_debye[1])
            for cells, records in variants:
                values = jax.checkpoint(jax.vmap(extrema))(cells)
                values = _owner_records_map(mesh, view.rank)(mesh_ranks(mesh), values)
                records.append(tuple(_pole_slab_record(r, v, local_masks_all, cells, mesh, owned_view)
                                     for r, v in zip(metadata, values)))
        for _, records in variants:
            judge_pole_sets(combine_pole_extremes(records), dt, courant_budget(grid),
                            grid_kind=type(grid).__name__, in_program=mesh.devices.size < 2)
    if uniform and materials.wire_factors is None:
        return _uniform_dispersion(inputs, dt, poles, masks, grid, layout, mesh, family)
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    from rfx.model.pole_support import PoleBox, coefficient_box, mask_support
    from rfx.stepping.slab import cut_pole_coeffs, slab_box
    box = mask_support(grid.shape, masks, high_wall=unpadded_high_walls(grid))
    held = None if coefficient_box(box) is None else coefficient_box(slab_box(box, layout))
    view_box = None if held is None else PoleBox(
        (tuple(x + 1 for x in held.bounds[0]), *held.bounds[1:]), (layout.nx_local + 1, *held.domain_shape[1:]))
    spatial = ('loss', 'cb') if family == 'debye' else ('loss', 'cb', 'cc')
    model_grid = _host_arrays(grid) if device is not None else grid
    def local(cells, index, masks, widths):
        view = (None if index is None else
                UniformSlabView(index, grid, {'pole_sets_judged': True, 'x_widths': widths}))
        specs = dict(debye_spec=None, lorentz_spec=None)
        specs[family + '_spec'] = (poles, masks)
        c = realize_components(ComponentCells(cells, **specs), model_grid,
                                periodic=(False,) * 3, view=view, pole_box=None if view is None else view_box)
        realized = getattr(c, family)
        terms = realized.coefficients
        edges = (c.eps_update, c.sigma_update)
        build = debye_e_coeffs if family == 'debye' else lorentz_e_coeffs
        coeffs = build(edges, dt, *(*terms, coefficient_box(realized.box)))
        if view is None and coeffs.box is not None:
            return coeffs
        return type(coeffs)(*(value if name in (*spatial, 'box') else
            jax.tree.map(lambda a: jnp.moveaxis(a, 1, 0), value)
            for name, value in zip(coeffs._fields, coeffs)))
    if device is not None:
        poles, dt = _host_arrays((poles, dt))
        coeffs = _host_products(local, device, _whole_material_rows(inputs, layout),
                                None, _whole_material_rows(masks, layout), None)
        if coeffs.box is not None:
            coeffs = cut_pole_coeffs(coeffs, layout, family, dt=dt, mesh=mesh)
            return coeffs, _zero_state(family, len(poles), layout, grid, mesh, box)
        def publish(a, name):
            a = cut(a, layout, family + '_' + name, dt=dt, mesh=mesh)
            if name not in spatial:
                a = _pole_first_map(mesh)(a)
            return a
        coeffs = type(coeffs)(*(value if name == 'box' else jax.tree.map(lambda a: publish(a, name), value)
            for name, value in zip(coeffs._fields, coeffs)))
    else:
        widths = stage_x_widths(grid, rows, mesh)
        coeffs = uniform_apply(local, inputs, indices, staged_masks, widths, mesh=mesh, row_count=(layout.nx_local + 1,) if held is None else (layout.nx_local + 1, held.shape[0]))
        coeffs = type(coeffs)(*(held if name == 'box' else jax.tree.map(
            lambda a: product_rows(a, layout, mesh, family + '_' + name, dt=dt,
                pole_rows=name not in spatial, box=None if name in spatial else held,
                reach=None if name in spatial or held is None else box.bounds[0]), value)
            for name, value in zip(coeffs._fields, coeffs)))
    return coeffs, _zero_state(family, len(poles), layout, grid, mesh, box)


def _zero_state(family, n_poles, layout, grid, mesh, box):
    from rfx.core.yee import ade_state_dtype
    from rfx.materials.debye import DebyeState
    from rfx.materials.lorentz import LorentzState
    from rfx.stepping.slab import slab_box
    return zero_pole_state(DebyeState if family == 'debye' else LorentzState,
        n_poles, layout, tuple(grid.shape[1:]), mesh=mesh, dtype=ade_state_dtype(jnp.float32), kind=family + '_state',
        box=slab_box(box, layout))


def finish(invariants, carry, layout, mesh, *, waveforms, dt=None):
    """Publish already staged arrays and route the small source/probe tables."""
    from rfx.stepping.slab_wrap import cut_drives, cut_probe_table
    result = dict(invariants)
    result['drives'] = cut_drives(invariants['drives'], layout, mesh, waveforms=waveforms,
                                  per_rank=True)
    result['probe_table'] = cut_probe_table(invariants['probe_table'], layout, mesh)
    if 'port_table' in invariants:
        result['port_table'] = cut_probe_table(invariants['port_table'], layout, mesh)
    result['owns_x'] = {face: place(jnp.asarray([p[side] for p in layout.faces]),
        NamedSharding(mesh, P('x'))) for side, face in enumerate(('x_lo', 'x_hi'))}
    return result, carry


def build_setup(grid, materials, layout, mesh, n_steps, sources, probes, *,
                pec_mask=None, occupancy=None, debye=None, lorentz=None,
                cpml=False, cpml_state=None, emit_time_series=True, material_drive=None, port_plan=None,
                rlc_metas=(), sheet_impedance=None, measurement=None, pmc_faces=None):
    """Build the wrapped setup without a whole-domain _build_nu_scan.

    ``pmc_faces`` None reads the grid's own. Without an absorber every other face is PEC.
    Native x-face absorber records retain the full one-device depth on every rank."""
    pmc_faces = frozenset((getattr(grid, "pmc_faces", None) if pmc_faces is None else pmc_faces) or ())
    from rfx.boundaries.setup import nonuniform_boundaries
    from rfx.boundaries.axes import resolve_cpml_axes
    from rfx.stepping.absorber import apply_cpml_h, apply_cpml_e_step
    from rfx.stepping.graded import GradedStepContext, make_graded_step
    from rfx.measurement.projector import plan_tables
    from rfx.core.drives import drive_layout
    from rfx.stepping.slab_sheets import cut_sheets
    from rfx.materials.thin_conductor import sheet_edge_coeffs, sheet_meets_absorber
    from rfx.stepping.conductors import sheet_step_masks
    sheet_absorbed = sheet_impedance is not None and cpml and sheet_meets_absorber(
        sheet_impedance, grid, resolve_cpml_axes(grid))
    sheet_impedance = cut_sheets(sheet_impedance, layout, mesh)
    pole_inputs = (None if debye is None else debye[0], None if lorentz is None else lorentz[0])
    per_slab = debye is None and lorentz is None and single_precision(materials)
    device, reason = ((None, 'float32 materials without poles') if per_slab else
                      _material_host_device(materials, occupancy, pole_inputs, grid, mesh=mesh))
    staged, inverse, loss = realize_materials(materials, grid, layout, mesh, occupancy,
        cpml=cpml and (debye is not None or lorentz is not None),
        debye=debye is not None, lorentz=lorentz is not None, _material_inputs=pole_inputs)
    sheet_coeffs = (None if sheet_impedance is None else
                    sheet_edge_coeffs(sheet_impedance, staged.components, grid.dt, added=sheet_absorbed))
    sheet_impedance = None if sheet_impedance is None else sheet_step_masks(sheet_impedance)
    bundles = [debye, lorentz]
    for i, bundle in enumerate(bundles):
        if bundle is not None and bundle[0].loss is None:
            from rfx.materials.debye import debye_e_coeffs
            from rfx.materials.lorentz import lorentz_e_coeffs
            coeffs, state = bundle
            fields = ('relax', 'beta') if i == 0 else ('damping', 'restoring', 'c')
            terms = [getattr(coeffs, name) for name in fields]
            def local(eps, sigma, *terms):
                return (debye_e_coeffs if i == 0 else lorentz_e_coeffs)((eps, sigma), grid.dt, *(*terms, coeffs.box))
            def stage(eps, sigma, *terms):
                arrays = jax.tree.map(lambda a: a.reshape((mesh.size, -1) + a.shape[1:]),
                                      (eps, sigma, *terms))
                coeffs = jax.vmap(local)(*arrays)
                return jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:]), coeffs)
            coeffs = jax.checkpoint(stage)(staged.components.eps_update,
                                           staged.components.sigma_update, *terms)
            bundles[i] = (coeffs, state)
    debye, lorentz = bundles
    material_drive = (None,) * len(sources) if material_drive is None else material_drive
    if len(material_drive) != len(sources):
        raise ValueError('material_drive must contain one entry per source')
    _terminal_preparation = active_terminal_preparation()
    if _terminal_preparation is not None:
        from rfx.boundaries.pec import resolve_wall_faces
        faces, _ = resolve_wall_faces(grid, (False,) * 3)
        _terminal_preparation.device_count = layout.n_devices
        _terminal_preparation.complete(grid, staged, pec_mask, faces, layout=layout,
            inverse=inverse, loss=loss)
    sheet_law = None if sheet_impedance is None or sheet_coeffs is None else (
        (sheet_impedance.mask_ex, sheet_impedance.mask_ey, sheet_impedance.mask_ez),
        tuple(None if c is None else c[1] for c in sheet_coeffs))
    waves = slab_drive_columns(staged, debye, lorentz, sources, material_drive,
                               grid.dt, layout, mesh, n_steps, sheet=sheet_law)
    kernel = kernel_materials(staged, electric=not (debye or lorentz))
    del staged
    faces = None if cpml else {f'{a}_{s}' for a in 'xyz' for s in ('lo', 'hi')} - pmc_faces
    (use_cpml, params, psi, cpml_grid, axes, curl_boundary, pec_faces, pmc_faces, use_pmc) = nonuniform_boundaries(
        grid, resolve_cpml_axes(grid, None if cpml else ''), faces, pmc_faces)
    zeros = jnp.zeros((layout.n_devices * layout.nx_local,) + tuple(grid.shape[1:]),
                       dtype=jnp.float32, device=NamedSharding(mesh, P('x')))
    carry = dict(fdtd=FDTDState(*(zeros for _ in range(6)), step=jnp.asarray(0, dtype=jnp.int32)))
    if measurement is None:
        raise ValueError('the wrapped graded step reads its probe and port tables '
                         'from the attached measurement plan; none was given')
    tables = plan_tables(measurement, n_probes=len(probes),
                         port_specs=() if port_plan is None else port_plan.specs, dtype=zeros.dtype)
    if debye is not None:
        carry['debye'] = debye[1]
    if lorentz is not None:
        carry['lorentz'] = lorentz[1]
    if pec_mask is not None and not isinstance(pec_mask, tuple):
        from rfx.boundaries.pec import realized_pec_edge_masks
        cells = uniform_from_cut(pec_mask, layout, mesh, outside=False)
        masks = uniform_apply(lambda a: realized_pec_edge_masks(a), cells, mesh=mesh, row_count=layout.nx_local + 1)
        pec_mask = jax.tree.map(lambda a: product_rows(a, layout, mesh, 'pec_edge'), masks)
    inv = dict(inv_dx=cut(grid.inv_dx, layout, 'inv_dx', mesh=mesh),
        inv_dx_h=cut(grid.inv_dx_h, layout, 'inv_dx_h', mesh=mesh), dx_arr=cut(grid.dx_arr, layout, 'width', mesh=mesh),
        drives=drive_layout([(s.i, s.j, s.k, s.component) for s in sources], waves.dtype),
        probe_table=tables['probe_table'],
        materials=kernel, pec_edge_masks=pec_mask,
        pec_occupancy=(product_rows(occupancy, layout, mesh, 'pec_occupancy')
                       if occupancy is not None and occupancy.ndim == 4 else occupancy), pec_static_edge_masks=None, cpml_inv_eps_r=inverse, e_loss=loss,
        debye_coeffs=None if debye is None else debye[0], lorentz_coeffs=None if lorentz is None else lorentz[0],
        aniso_eps=None, sheet_impedance=sheet_impedance, sheet_coeffs=sheet_coeffs, design_box_coeffs=None)
    from rfx.stepping.slab_lumped import _replicate_denominators, initial
    if rlc_metas:
        rlc_metas = _replicate_denominators(rlc_metas, mesh)
        carry['rlc_states'] = initial(rlc_metas, layout, mesh, zeros.dtype)
    ctx = GradedStepContext(use_lumped_rlc=bool(rlc_metas), rlc_metas=rlc_metas, use_current_moments=False,
        _slab_e_snapshot=None, current_moments=None, dt=grid.dt, inv_dy_h=grid.inv_dy_h,
        inv_dz_h=grid.inv_dz_h, grid=grid, use_tfsf=False, tfsf_cfg=None, use_waveguide_ports=False,
        waveguide_meta=(), waveguide_port_metrics=(), use_cpml=use_cpml, apply_cpml_h=apply_cpml_h,
        cpml_params=params, cpml_grid=cpml_grid, cpml_axes_eff=axes, use_pmc_faces=use_pmc,
        _pmc_faces_frozen=pmc_faces, use_sheet_impedance=sheet_impedance is not None, use_design_box=False,
        use_debye=debye is not None, use_lorentz=lorentz is not None, inv_dy=grid.inv_dy,
        inv_dz=grid.inv_dz, curl_boundary=curl_boundary, apply_cpml_e=apply_cpml_e_step,
        _pec_faces_frozen=pec_faces, use_pec_edges=pec_mask is not None, use_pec_occupancy=occupancy is not None,
        use_wire_ports=False, wp_meta=[], sp_freqs=None, use_dft_planes=False, dft_meta=(),
        use_flux_monitors=False, flux_meta=(), use_ntff=False, ntff_box=None, _accumulate_cm=None,
        emit_time_series=emit_time_series)
    from rfx.stepping.slab_ports import setup_ports
    ctx = setup_ports(ctx, carry, inv, port_plan, layout, mesh, n_steps,
                      port_table=tables['port_table'], port_owners=tables['port_owners'])
    if cpml:
        from rfx.stepping.slab_cpml import publish, import_state
        shell = SimpleNamespace(step_fn_inv=SimpleNamespace(context=ctx), invariants={}, carry_init={'cpml': psi})
        ctx, profiles, initial = publish(shell, layout, mesh)
        inv['cpml_x'] = profiles['cpml_x']
        carry['cpml'] = initial['cpml']  # type: ignore[misc, valid-type]
        if cpml_state is not None:
            carry['cpml'] = import_state(cpml_state, psi, layout, native=True)
    dynamic = {key: getattr(ctx, key) for key in ('inv_dy', 'inv_dy_h', 'inv_dz', 'inv_dz_h', 'cpml_spacings')
               if any(isinstance(v, jax.core.Tracer) for v in jax.tree.leaves(getattr(ctx, key, None)))}
    if dynamic:
        inv['mesh_metrics'] = jax.tree.map(
            lambda a: place(jnp.broadcast_to(a, (layout.n_devices,) + jnp.shape(a)),
                            NamedSharding(mesh, P('x'))), dynamic)
        ctx = replace(ctx, **dict.fromkeys(dynamic))
    step: Any = make_graded_step(ctx)
    step.port_owners = tables['port_owners']
    return SimpleNamespace(invariants=inv, carry_init=carry, src_waveforms=waves,
                            step_fn_inv=step,
                            materials_realized='whole_grid_host' if device is not None else 'per_slab',
                            materials_realized_reason=reason)


def stage_pec(cells, sheets, wires, grid, layout, mesh):
    """Concrete declaration views plus uniform, possibly traced cell masks."""
    from rfx.boundaries.pec import realized_pec_edge_masks
    from rfx.stepping.slab_view import SlabView
    if cells is None and not sheets and not wires:
        return None
    rows = uniform_slab_rows(layout)
    static = None
    if sheets or wires:
        per_rank = []
        for rank, indices in enumerate(rows.indices):
            lo, hi = max(0, int(indices[0])), min(layout.nx, int(indices[-1]) + 1)
            view = SlabView(rank, layout.n_devices, lo, hi, 0, 0, grid, {})
            masks = realized_pec_edge_masks(None, sheets, wires, view=view)
            per_rank.append(tuple(jnp.pad(a, ((lo - int(indices[0]), int(indices[-1]) + 1 - hi),
                                               (0, 0), (0, 0))) for a in masks))
        static = tuple(place(jnp.stack([rank[c] for rank in per_rank]),
                       NamedSharding(mesh, P('x'))) for c in range(3))
    if cells is None:
        masks = static
    else:
        cell_rows = stack_and_place(cells, rows, mesh, outside=False)
        indices = place(jnp.asarray(rows.indices), NamedSharding(mesh, P('x')))
        def local(cells, index, fixed):
            view = UniformSlabView(index, grid, {} if fixed is None else {'pec_static_edge_masks': fixed})
            return realized_pec_edge_masks(cells, view=view)
        masks = uniform_apply(local, cell_rows, indices, static, mesh=mesh, row_count=layout.nx_local + 1)
    return jax.tree.map(lambda a: product_rows(a, layout, mesh, 'pec_edge'), masks)
