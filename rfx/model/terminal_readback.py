"""Read one selected production preparation without advancing its physical clock."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import fields, is_dataclass, replace
from itertools import product
import hashlib
import json
import math
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from rfx.model.terminal_records import PortTerminalReadback, _Load, _Port, _Terminal


_LOAD_ROUNDING_REASON = 'own load increment rounded away during component load aggregation'


def _finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


def _conductance(sigma, primal, duals):
    return None if sigma is None else _finite(sigma * math.prod(duals) / primal)


def _resistance(conductance):
    return _finite(1.0 / conductance) if conductance is not None and conductance > 0 else None


def _load_sigma(value, label, reasons):
    finite = _finite(value)
    if value is not None and finite is None:
        reasons.append(f'nonfinite {label} load conductivity')
    return finite


class _PreparationComplete(Exception):
    """Carry only the completion of the accessor's own private request."""

    def __init__(self, request):
        self.request = request


def refuse_terminal_source_preparation(sim, operator):
    """Refuse only the getter before an excluded source can sample or step."""
    if getattr(sim, '_terminal_preparation', None) is not None:
        from rfx.errors import RfxUnsupported
        raise RfxUnsupported(
            f'port_terminal_readback does not prepare {operator}; '
            'source sampling and time advancement are excluded from this getter')


def _json(value, seen=None):
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else f'nonfinite:{float(value)!r}'
    if isinstance(value, np.floating):
        return {'dtype': str(value.dtype), 'values': _json(float(value), seen)}
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if callable(value) and not is_dataclass(value):
        return {'callable': type(value).__qualname__}
    if seen is None:
        seen = set()
    identity = id(value)
    if identity in seen:
        return '<cycle>'
    seen.add(identity)
    try:
        if is_dataclass(value):
            return {f.name: _json(getattr(value, f.name), seen) for f in fields(value)
                    if not f.name.startswith('_')}
        if isinstance(value, dict):
            return {str(k): _json(v, seen) for k, v in sorted(value.items(), key=lambda p: str(p[0]))}
        if isinstance(value, (list, tuple)):
            return [_json(v, seen) for v in value]
        if hasattr(value, 'dtype'):
            return {'dtype': str(value.dtype), 'values': _json(np.asarray(value).tolist(), seen)}
        return {'type': type(value).__module__ + '.' + type(value).__qualname__,
                'state': _json(getattr(value, '__dict__', {}), seen)}
    finally:
        seen.remove(identity)


def _fingerprint(sim, root, stamps, rows):
    declaration = {k: v for k, v in vars(sim).items()
                   if k in ('_geometry', '_thin_conductors', '_ports', '_lumped_rlc',
                            '_wall_losses', '_pinned_sheets', '_msl_ports',
                            '_materials', '_boundary_spec', '_precision', '_domain',
                            '_dx_profile', '_dy_profile', '_dz_profile', '_refinement', '_mode',
                            '_solver', '_snap', '_stencil_order', '_pec_occupancy_model',
                            '_interface_eps', '_dt_pin')}
    from rfx.realized_geometry import _node_arrays
    _, nodes = _node_arrays(sim, root.grid, root.lane == 'nonuniform')
    content = _json((declaration, nodes, root.provenance, stamps, rows))
    return hashlib.sha256(json.dumps(content, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _ports(sim):
    return [(f'port[{i}]', pe) for i, pe in enumerate(sim._ports)
            if pe.impedance > 0 and pe.extent is None and not pe.is_soft_source]


class _Preparation:
    """Opt-in, execution-local observations at the existing preparation boundaries."""

    def __init__(self, sim, execution, devices, graph):
        self.sim, self.execution, self.devices, self.graph = sim, execution, devices, graph
        self.stamps, self.rows, self.aggregate_stamps = {}, {}, {}
        self.unavailable_materials = None
        self.root = None
        self.pre_edges = None
        self.lane = None
        self.device_count = 1
        self.started = time.perf_counter()
        self.preparation_seconds = None
        self.graph_seconds = None
        self.vertex_count = self.edge_count = 0
        self.unavailable_reason = None

    def stamped(self, owner, grid, materials, cell, component, value, stage, *,
                metrics=None, aggregate_only=False):
        """Record the rounded increment in production stamp order."""
        from rfx.core.yee import lumped_components
        from rfx.model.lumped_stamp import _axis_cell_sizes, port_dual_transverse
        axis = 'xyz'.index(component[1])
        store = lumped_components(materials.sigma_lumped)[axis]
        if store is None:
            return
        own = np.asarray(value, dtype=store.dtype).item()
        if metrics is None:
            metrics = (_axis_cell_sizes(grid, cell)[axis], *port_dual_transverse(grid, cell, component))
        raw = tuple(metrics)
        stamp = dict(owner=owner, component=component,
            cell=tuple(int(i) for i in cell), sigma=float(own), dtype=str(store.dtype),
            stage=stage, metrics=[float(v) for v in raw],
            metric_dtypes=[str(np.asarray(v).dtype) for v in raw])
        self.aggregate_stamps[owner, component, stamp['cell']] = stamp
        if not aggregate_only:
            self.stamps[owner] = stamp

    def _edge_stamps(self, stamp):
        return (entry for entry in self.aggregate_stamps.values()
                if entry['cell'] == stamp['cell'] and entry['component'] == stamp['component'])

    def _aggregate_owner_ids(self, stamp):
        return sorted({entry['owner'] for entry in self._edge_stamps(stamp)})

    def _load_aggregates(self, materials, stamp):
        """Read the completed store and replay its stamps with the owner omitted."""
        from rfx.core.yee import lumped_components
        axis = 'xyz'.index(stamp['component'][1])
        store = lumped_components(materials.sigma_lumped)[axis]
        if store is None:
            return None, None
        without_own_load = store.dtype.type(0)
        for entry in self._edge_stamps(stamp):
            if entry['owner'] != stamp['owner']:
                without_own_load = np.add(without_own_load, store.dtype.type(entry['sigma']))
        return np.asarray(store[stamp['cell']])[()], without_own_load

    def initial(self, root):
        if self.pre_edges is None:
            self.pre_edges = root.pec_edges

    def global_products(self, root, lane, *, device_count=1):
        """Retain actual post-release provenance until the compact read completes."""
        self.root = replace(root)
        self.lane = lane if self.execution == "run" else lane.replace("run_", "fwd_", 1)
        self.device_count = int(device_count)

    def complete(self, grid, materials, edges, faces, *, layout=None, inverse=None, loss=None):
        """Read the final component rows/keep, selecting only each edge's owner."""
        from rfx.core.yee import lumped_components
        from rfx.model.wall_loss import WallOperator
        if self.root is None:
            raise RuntimeError('terminal preparation has no global conductor products')
        components = materials.components
        for owner, pe in _ports(self.sim):
            stamp = self.stamps.get(owner)
            if stamp is None:
                continue
            cell, component = stamp['cell'], stamp['component']
            axis = 'xyz'.index(component[1])
            local = cell
            rank = None
            if layout is not None:
                rank = min(cell[0] // layout.nx_per_rank, layout.n_devices - 1)
                local = (rank * layout.nx_local + layout.ghost_width +
                         cell[0] - rank * layout.nx_per_rank, *cell[1:])
            def operand_at(array):
                if array is None:
                    return None
                value = np.asarray(array)
                return value[()] if value.ndim == 0 else value[local]
            def at(array):
                value = operand_at(array)
                return None if value is None else float(value)
            stored_aggregate, without_own_load = self._load_aggregates(self.root.materials, stamp)
            aggregate = None if stored_aggregate is None else float(stored_aggregate)
            epsilon = at(components.eps_update[axis]) if components is not None else None
            sigma = at(components.sigma_update[axis]) if components is not None else None
            keep = 1.0 if materials.edge_keep is None else at(materials.edge_keep[axis])
            metal = False if edges is None else bool(at(edges[axis]))
            wall = any(cell[a] == (0 if face.endswith('lo') else grid.shape[a] - 1)
                       for face in faces for a in ['xyz'.index(face[0])] if a != axis)
            tensor = getattr(components, 'tensor', None)
            reasons = []
            if self.sim._boundary == "upml" and grid.cpml_layers > 0:
                reasons.append("UPML final E operator is not attributed")
            if tensor is not None and any(getattr(tensor, name, None) is not None
                                          for name in ('eps', 'inv_eps', 'conformal_weights', 'node_smoothing')):
                reasons.append('tensor/conformal E operator')
            sheet = self.root.sheet_operator
            sheet_mask = getattr(sheet, 'mask_' + component, None)
            if sheet_mask is not None and bool(np.asarray(sheet_mask)[cell]):
                operator = 'wall-loss' if isinstance(sheet, WallOperator) else 'surface_impedance_f0'
                reasons.append(f'{operator} E-row replacement')
            if keep is not None and keep not in (0.0, 1.0):
                reasons.append('nonbinary edge keep')
            if components is None or sigma is None or epsilon is None:
                reasons.append('final component material row unavailable')
            edge_reasons = list(reasons)
            own_load_rounded_away = stored_aggregate is not None and stored_aggregate == without_own_load
            if self.sim._msl_ports:
                reasons.append("aggregate load attribution for MSL port stamps unavailable")
            suppressed = metal or wall or keep == 0.0
            if not suppressed and components is not None:
                bulk_operand = operand_at(components.sigma[axis])
                load_operand = operand_at(components.sigma_lumped[axis])
                film_operand = operand_at(lumped_components(components.cells_view.sigma_film)[axis])
                operands = (bulk_operand, load_operand, sigma, aggregate)
                if any(value is None or not np.isfinite(value) for value in operands) or (
                        film_operand is not None and not np.isfinite(film_operand)):
                    reasons.append('finite final component load operands unavailable')
                else:
                    if float(load_operand) != aggregate:
                        reasons.append('owning component load operand differs from the observed global aggregate')
                    row_dtype = components.sigma_update[axis].dtype
                    with_load = np.add(bulk_operand, load_operand, dtype=row_dtype)
                    without_load = row_dtype.type(bulk_operand)
                    without_owner = np.add(bulk_operand, without_own_load, dtype=row_dtype)
                    if film_operand is not None:
                        with_load = np.add(with_load, film_operand, dtype=row_dtype)
                        without_load = np.add(without_load, film_operand, dtype=row_dtype)
                        without_owner = np.add(without_owner, film_operand, dtype=row_dtype)
                    own_load_rounded_away |= with_load == without_owner
                    if sigma != float(with_load):
                        reasons.append('final component row does not contain the stored load aggregate')
                    elif with_load == without_load:
                        reasons.append('stored load aggregate is indistinguishable at the final component row dtype')
            if own_load_rounded_away:
                reasons.append(_LOAD_ROUNDING_REASON)
            self.rows[owner] = dict(aggregate=aggregate, epsilon=epsilon, sigma=sigma,
                keep=keep, suppressed=suppressed, reasons=reasons, edge_reasons=edge_reasons,
                operator=dict(producer='component material row', component=component,
                    epsilon_r=epsilon, sigma_s_per_m=sigma, edge_keep=keep,
                    pec=metal, boundary_pec=wall, owning_slab=rank,
                    storage_dtype=(None if components is None or components.sigma_update[axis] is None
                                   else str(components.sigma_update[axis].dtype))))
        self.preparation_seconds = time.perf_counter() - self.started
        raise _PreparationComplete(self)

    def unavailable(self, root, lane, reason, *, materials):
        """Preserve observed stamps when a reached operator lacks certification."""
        self.global_products(root, lane)
        self.unavailable_reason = reason
        self.unavailable_materials = materials
        self.preparation_seconds = time.perf_counter() - self.started
        raise _PreparationComplete(self)

    def sources(self, entries):
        """Return source locations without invoking any waveform or time-table builder."""
        from functools import partial
        from inspect import signature

        import jax.numpy as jnp

        from rfx._internal._grid_metric import field_index
        from rfx._internal._uniform_specs import SourceSpec
        result = []
        for entry in entries:
            if not isinstance(entry, partial):
                result.append(entry)
                continue
            bound = signature(entry.func).bind_partial(*entry.args, **entry.keywords).arguments
            grid = bound.get('grid')
            port = bound.get('port', bound.get('mp', bound.get('wp')))
            if port is not None:
                if not hasattr(port, 'component'):
                    from rfx.errors import RfxUnsupported
                    raise RfxUnsupported(
                        f'port_terminal_readback source metadata unavailable for {type(port).__name__}; '
                        'the source factory was not evaluated')
                cells = tuple(getattr(port, '_drive_stamps', {}))
                component = port.component
            else:
                component = bound.get('component')
                cell = bound.get('cell', bound.get('position_ijk'))
                if cell is None and 'position' in bound:
                    cell = field_index(grid, bound['position'], component)
                if cell is None:
                    from rfx.errors import RfxUnsupported
                    raise RfxUnsupported(f'port_terminal_readback source metadata unavailable for {entry.func.__name__}; source factory not evaluated')
                cells = (cell,)
            for cell in cells:
                ci, cj, ck = (int(v) for v in cell)
                result.append(SourceSpec(ci, cj, ck, str(component), jnp.empty((0,), jnp.float32)))
        return result


_ACTIVE_PREPARATION: ContextVar[_Preparation | None] = ContextVar(
    '_active_terminal_preparation', default=None)


def active_terminal_preparation() -> _Preparation | None:
    return _ACTIVE_PREPARATION.get()


@contextmanager
def active_terminal_scope(observer: _Preparation) -> Iterator[None]:
    token = _ACTIVE_PREPARATION.set(observer)
    try:
        yield
    finally:
        _ACTIVE_PREPARATION.reset(token)


def _lumped_endpoints(grid, periodic, port):
    """Return the driven edge's two nodes and their physical spine validity."""
    from rfx._internal._grid_metric import field_index

    lower = tuple(map(int, field_index(grid, port.position, port.component)))
    axis = 'xyz'.index(port.component[1])
    upper = tuple(n + (a == axis) for a, n in enumerate(lower))
    limits = tuple(n + int(wrap and n > 1) for n, wrap in zip(grid.shape, periodic))
    valid = tuple(all(0 <= n < limit for n, limit in zip(node, limits))
                  for node in (lower, upper))
    return lower, upper, valid


def _lossy_volume_contacts(mask, nodes, periodic):
    """Select terminal nodes incident to any realized material cell."""
    mask = np.asarray(mask, dtype=bool)
    limits = tuple(n - int(not wrap and n > 1) for n, wrap in zip(mask.shape, periodic))
    for node in nodes:
        incident = []
        for n, size, wrap in zip(node, limits, periodic):
            incident.append(tuple(i % size if wrap else i for i in (n - 1, n)
                                  if wrap or 0 <= i < size))
        if any(mask[cell] for cell in product(*incident)):
            yield node


def _lossy_film_edges(root, conductor, cells):
    """Read tangential support on the production film plane from realized coverage."""
    import jax.numpy as jnp
    from rfx.model.materials import edge_coverage_weights
    from rfx.model.thin_conductors import dc_film_plane

    normal, plane = dc_film_plane(conductor.shape, root.grid)
    footprint = np.any(np.asarray(cells, dtype=bool), axis=normal, keepdims=True)
    field = jnp.broadcast_to(footprint, root.grid.shape).astype(root.materials.sigma.dtype)
    weights = edge_coverage_weights(root.grid, field, root.periodic)
    dims = [1, 1, 1]
    dims[normal] = root.grid.shape[normal]
    on_plane = (np.arange(root.grid.shape[normal]) == plane).reshape(dims)
    return tuple(None if axis == normal else on_plane & (np.asarray(weight) > 0)
                 for axis, weight in enumerate(weights))


def _graph(sim, root, *, global_graph):
    """Shared lattice reader of actual post-release conductor edges and wall faces."""
    from rfx.boundaries.pec import resolve_wall_faces, wall_edge_masks
    from rfx.model.conductors import SheetConductors
    from rfx.model.realization_context import context_from_conductors
    from rfx.model.wall_loss import WallOperator
    grid, periodic = root.grid, root.periodic
    shape = tuple(grid.shape)
    spec = getattr(sim, '_boundary_spec', None)
    wall_grid = grid if spec is None else SimpleNamespace(
        pec_faces=set(spec.pec_faces()), pmc_faces=set(spec.pmc_faces()), shape=shape)
    faces, _ = resolve_wall_faces(wall_grid, periodic)
    masks = tuple(np.zeros(shape, bool) for _ in range(3)) if root.pec_edges is None else tuple(
        np.asarray(m, dtype=bool) for m in root.pec_edges)
    ctx = context_from_conductors(sim, root, include_pinned_sheets=True)
    reasons = list(ctx.omitted_pec_products)
    if getattr(sim, '_wall_losses', ()) or isinstance(getattr(root, 'sheet_operator', None), WallOperator):
        reasons.append('wall-loss finite-conductivity contact operator')
    if spec is not None and spec.conformal_faces():
        reasons.append('conformal PEC operator')
    def canonical(node):
        return tuple(0 if periodic[a] and node[a] == shape[a] else node[a]
                     for a in range(3))

    targets: set[tuple[int, ...]] = set()
    for _, port in _ports(sim):
        lower, upper, valid = _lumped_endpoints(grid, periodic, port)
        targets.update(canonical(node) for node, on_spine in zip((lower, upper), valid)
                       if on_spine)
    unavailable: dict[tuple[int, ...], list[str]] = {}
    from rfx.geometry.composite import entry_labels
    for label, declaration in zip(entry_labels(sim), sim._geometry):
        mask = root.geometry_masks.get(id(declaration))
        if mask is None:
            continue
        material = sim._resolve_material(declaration.material_name)
        drude = any(pole.omega_0 == 0.0 for pole in material.lorentz_poles or ())
        if drude or material.sigma > 0:
            operator = 'Drude finite-conductivity' if drude else 'finite-conductivity'
            reason = f'{label}: {operator} contact operator'
            for node in _lossy_volume_contacts(mask, targets, periodic):
                unavailable.setdefault(node, []).append(reason)
    owners: dict[tuple[int, ...], set[str]] = {}
    parent: dict[tuple[int, ...], tuple[int, ...]] = {}
    graph_edges: set[tuple[int, tuple[int, ...], tuple[int, ...]]] = set()
    def find(n):
        parent.setdefault(n, n)
        while n != parent[n]:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    def add(axis, index, owner):
        endpoint = list(index)
        endpoint[axis] += 1
        if not periodic[axis] and endpoint[axis] >= shape[axis]:
            return
        a, b = canonical(tuple(index)), canonical(tuple(endpoint))
        if not global_graph and a not in targets and b not in targets:
            return
        graph_edges.add((axis, a, b))
        for n in (a, b):
            owners.setdefault(n, set()).add(owner)
        if global_graph:
            a_root, b_root = find(a), find(b)
            if a_root != b_root:
                parent[max(a_root, b_root)] = min(a_root, b_root)
    def selected_indices(mask, axis, *, local=False):
        if global_graph and not local:
            return (tuple(map(int, index)) for index in np.argwhere(mask))
        candidates = set()
        for node in targets:
            for offset in (0, -1):
                index = list(node)
                index[axis] += offset
                if periodic[axis]:
                    index[axis] %= shape[axis]
                if all(0 <= i < shape[a] for a, i in enumerate(index)):
                    candidates.add(tuple(index))
        return (index for index in sorted(candidates) if mask[index])
    f0_specs = {id(spec.mask): spec for spec in root.sheet_impedance}
    live_sheet = root.sheet_operator if f0_specs and targets else None
    for index, conductor in enumerate(getattr(sim, '_thin_conductors', ())):
        cells = root.geometry_masks.get(id(conductor))
        if cells is None or conductor.is_pec or not targets:
            continue
        spec = f0_specs.get(id(cells))
        film_edges: tuple[Any, ...]
        if spec is None:
            film_edges = _lossy_film_edges(root, conductor, cells)
        elif len(f0_specs) == 1 and live_sheet is not None and not isinstance(live_sheet, WallOperator):
            film_edges = (live_sheet.mask_ex, live_sheet.mask_ey, live_sheet.mask_ez)
        else:
            sheet = SheetConductors((spec,), periodic).sheet_context(masks)
            film_edges = (sheet.mask_ex, sheet.mask_ey, sheet.mask_ez)
            if live_sheet is not None:
                live_edges = (live_sheet.mask_ex, live_sheet.mask_ey, live_sheet.mask_ez)
                film_edges = tuple(
                    np.asarray(mask, dtype=bool) & np.asarray(live_mask, dtype=bool)
                    if mask is not None and live_mask is not None else None
                    for mask, live_mask in zip(film_edges, live_edges)
                )
        reason = f'thin_conductor[{index}]: finite-conductivity contact operator'
        for axis, mask in enumerate(film_edges):
            if mask is None:
                continue
            for start in selected_indices(np.asarray(mask, dtype=bool), axis, local=True):
                end = tuple(n + (a == axis) for a, n in enumerate(start))
                if not periodic[axis] and end[axis] >= shape[axis]:
                    continue
                for node in {canonical(start), canonical(end)} & targets:
                    node_reasons = unavailable.setdefault(node, [])
                    if reason not in node_reasons:
                        node_reasons.append(reason)
    for entry in ctx._entries:
        own = entry.edges(periodic, shape)
        for axis in range(3):
            for index in selected_indices(own[axis] & masks[axis], axis):
                add(axis, tuple(map(int, index)), entry.label)
    for face in sorted(faces):
        for axis, mask in enumerate(wall_edge_masks(shape, [face])):
            for index in selected_indices(mask, axis):
                add(axis, tuple(map(int, index)), f'boundary[{face}]')
    known = tuple(np.zeros(shape, bool) for _ in range(3))
    for entry in ctx._entries:
        own = entry.edges(periodic, shape)
        for axis in range(3):
            known[axis][:] |= own[axis]
    if any(any(True for _ in selected_indices(mask & ~entry_mask, axis))
           for axis, (mask, entry_mask) in enumerate(zip(masks, known))):
        reasons.append('post-release PEC edges without entry provenance')
    components: dict[tuple[int, ...], str] = {}
    component_owners: dict[str, set[str]] = {}
    if global_graph:
        roots = sorted({find(n) for n in parent})
        labels = {r: f'component[{i}]' for i, r in enumerate(roots)}
        for node in parent:
            component = labels[find(node)]
            components[node] = component
            component_owners.setdefault(component, set()).update(owners[node])
    return canonical, owners, components, component_owners, sorted(set(reasons)), len(owners), len(graph_edges), unavailable


def _report(request):
    from rfx.realized_geometry import _node_arrays
    sim, root = request.sim, request.root
    if root is None:
        raise RuntimeError('selected preparation did not return conductor products')
    if request.unavailable_reason is not None:
        return _unavailable_report(request)
    started = time.perf_counter()
    canonical, owners, components, component_owners, graph_reasons, vertices, edges, unavailable = _graph(
        sim, root, global_graph=request.graph)
    request.graph_seconds = time.perf_counter() - started
    request.vertex_count, request.edge_count = vertices, edges
    _, nodes = _node_arrays(sim, root.grid, root.lane == 'nonuniform')
    invariant = any(n == 1 for n in root.grid.shape) or sim._mode != '3d'
    if invariant:
        graph_reasons.append('2D/single-cell invariant axis')
    status = ('unavailable' if graph_reasons else 'complete') if request.graph else 'not_requested'
    ports = []
    for owner, pe in _ports(sim):
        idx, end, valid = _lumped_endpoints(root.grid, root.periodic, pe)
        axis = 'xyz'.index(pe.component[1])

        def terminal(index, role, on_spine):
            if not on_spine or invariant:
                return _Terminal(role, list(index) if on_spine else None, None, None,
                                 'unavailable', None, [],
                                 graph_reasons or ['terminal outside physical node spine'])
            key = canonical(index)
            local_owners = owners.get(key, set())
            lossy_reasons = [] if local_owners else unavailable.get(key, [])
            local_reasons = graph_reasons + lossy_reasons
            component = components.get(key) if status == 'complete' else None
            all_owners = component_owners[component] if component is not None else local_owners
            contact_state = ('unavailable' if graph_reasons else 'contact' if local_owners
                             else 'unavailable' if lossy_reasons else 'no_contact')
            return _Terminal(role, list(index), [float(nodes[a][n]) for a, n in enumerate(index)],
                list(key) if key != index else None,
                contact_state, component, sorted(all_owners), local_reasons)

        lower, upper = terminal(idx, 'V_minus', valid[0]), terminal(end, 'V_plus', valid[1])
        reasons = lower.unavailable_reasons + upper.unavailable_reasons
        relation = None
        if lower.component_id is not None and upper.component_id is not None:
            relation = 'same_component' if lower.component_id == upper.component_id else 'distinct_components'
        stamp, row = request.stamps.get(owner), request.rows.get(owner)
        load_reasons = [] if row is None else list(row['reasons'])
        if invariant:
            load_reasons.append('2D/single-cell invariant axis')
        if stamp is None:
            load_reasons.append('own stamp provenance unavailable')
        if row is None:
            load_reasons.append('final owning material row unavailable')
        sigma = primal = duals = conductance = aggregate = aggregate_g = operator = None
        dtype = stage = None
        metric_dtypes = []
        aggregate_owners = []
        if stamp is not None:
            sigma = _load_sigma(stamp['sigma'], 'own', load_reasons)
            dtype, stage = stamp['dtype'], stamp['stage']
            primal, *duals = stamp['metrics']
            metric_dtypes = stamp['metric_dtypes']
            conductance = _conductance(sigma, primal, duals)
            aggregate_owners = request._aggregate_owner_ids(stamp)
        if row is not None:
            aggregate = _load_sigma(row['aggregate'], 'aggregate', load_reasons)
            aggregate_g = None if primal is None else _conductance(aggregate, primal, duals)
            operator = {key: _finite(value) if isinstance(value, float) else value
                        for key, value in row['operator'].items()}
        state = 'unavailable' if load_reasons else 'suppressed' if row['suppressed'] else 'applied'
        load = _Load(float(pe.impedance), sigma, dtype, stage, primal, duals,
            metric_dtypes, conductance, _resistance(conductance), aggregate, aggregate_g,
            aggregate_owners, operator, state, load_reasons)
        pre = False if request.pre_edges is None else bool(np.asarray(request.pre_edges[axis])[idx])
        post = False if root.pec_edges is None else bool(np.asarray(root.pec_edges[axis])[idx])
        edge_reasons = [] if row is None else row['edge_reasons']
        edge_state = ('unavailable' if row is None or invariant or edge_reasons
                      else 'suppressed' if row['suppressed'] else 'active')
        ports.append(_Port(owner, getattr(pe, "name", None), bool(pe.excite), pe.component,
            [float(p) for p in pe.position], list(idx),
            (None if lower.position_m is None or upper.position_m is None else
             [(a + b) / 2 for a, b in zip(lower.position_m, upper.position_m)]),
            'V=-integral(E dot dl) along the positive component axis', lower, upper,
            relation, pre, post, edge_state, load, sorted(set(reasons + edge_reasons))))
    requested = None if request.devices is None else dict(
        selector_count=len(request.devices), resolved_device_count=request.device_count,
        resolved_lane=request.lane)
    flags: dict[str, object] = {'devices': 'omitted' if request.devices is None else 'provided'}
    if request.execution == 'forward':
        flags['distributed'] = request.devices is not None
    return PortTerminalReadback('rfx.port_terminal_readback', 1, request.execution, requested,
        flags, request.lane, sim._precision,
        _fingerprint(sim, root, (request.stamps, list(request.aggregate_stamps.values())), request.rows),
        status, ports, graph_reasons)


def _unavailable_report(request):
    """Keep exact reached stamp facts without substituting a coarse graph."""
    ports = []
    reasons = [request.unavailable_reason]
    for owner, pe in _ports(request.sim):
        stamp = request.stamps.get(owner)
        sigma = primal = duals = conductance = None
        dtype = stage = None
        metric_dtypes = []
        aggregate_owners = []
        load_reasons = list(reasons)
        if stamp is not None:
            sigma = _load_sigma(stamp['sigma'], 'own', load_reasons)
            dtype, stage = stamp['dtype'], stamp['stage']
            primal, *duals = stamp['metrics']
            metric_dtypes = stamp['metric_dtypes']
            conductance = _conductance(sigma, primal, duals)
            aggregate_owners = request._aggregate_owner_ids(stamp)
            aggregate, without_own_load = request._load_aggregates(request.unavailable_materials, stamp)
            if _load_sigma(aggregate, 'aggregate', load_reasons) is not None and aggregate == without_own_load:
                load_reasons.append(_LOAD_ROUNDING_REASON)
        lower = _Terminal('V_minus', None, None, None, 'unavailable', None, [], reasons)
        upper = replace(lower, role='V_plus')
        load = _Load(float(pe.impedance), sigma, dtype, stage, primal, duals,
            metric_dtypes, conductance, _resistance(conductance), None, None,
            aggregate_owners, None, 'unavailable', load_reasons)
        ports.append(_Port(owner, getattr(pe, 'name', None), bool(pe.excite), pe.component,
            [float(p) for p in pe.position], None, None,
            'V=-integral(E dot dl) along the positive component axis', lower, upper,
            None, None, None, 'unavailable', load, reasons))
    flags: dict[str, object] = {'devices': 'omitted' if request.devices is None else 'provided'}
    if request.execution == 'forward':
        flags['distributed'] = request.devices is not None
    requested = None if request.devices is None else dict(selector_count=len(request.devices),
        resolved_device_count=request.device_count, resolved_lane=request.lane)
    return PortTerminalReadback('rfx.port_terminal_readback', 1, request.execution, requested,
        flags, request.lane, request.sim._precision,
        _fingerprint(request.sim, request.root,
                     (request.stamps, list(request.aggregate_stamps.values())), request.rows),
        'unavailable' if request.graph else 'not_requested', ports, reasons)


def _waveform_memo(sim):
    """Share unsampled waveforms while copying their enclosing declarations."""
    memo = {}
    from rfx._declarations import drive_groups
    entries = (entry for _, group in drive_groups(sim, include_passive=True) for entry in group)
    for entry in entries:
        for waveform in (entry, getattr(entry, 'waveform', None),
                         getattr(entry, 'excitation', None)):
            if callable(waveform):
                memo[id(waveform)] = waveform
    return memo


def port_terminal_readback(
    self, *, execution: str = 'run', devices: Sequence[Any] | None = None, graph: bool = True,
) -> PortTerminalReadback:
    """Prepare the selected invocation and read its terminal contacts and loads."""
    if execution not in ('run', 'forward'):
        raise ValueError("execution must be 'run' or 'forward'")
    if type(graph) is not bool:
        raise TypeError('graph must be a bool')
    from rfx.model.realization_reference import declaration_traced_inputs
    from rfx._traced_refusal import TracedStructureRefusal
    traced = declaration_traced_inputs(self)
    if traced:
        raise TracedStructureRefusal("port_terminal_readback requires concrete structure: " + ", ".join(traced))
    import jax
    def traced_structure(value):
        if isinstance(value, jax.core.Tracer):
            return True
        if is_dataclass(value):
            return any(traced_structure(getattr(value, f.name)) for f in fields(value))
        if isinstance(value, (tuple, list)):
            return any(traced_structure(v) for v in value)
        if isinstance(value, dict):
            return any(traced_structure(v) for v in value.values())
        return False
    from rfx.api._dispatch import _staged_by_an_outer_trace
    if _staged_by_an_outer_trace():
        raise TracedStructureRefusal('port_terminal_readback is host-only; call outside JAX transforms')
    structural = (self._dx_profile, self._dy_profile, self._dz_profile, self._ports)
    if traced_structure(structural):
        raise TracedStructureRefusal("port_terminal_readback requires concrete mesh and ports")
    from rfx._declarations import release_inspection
    reader = copy(self)
    for key in tuple(vars(reader)):
        if any(token in key for token in ('cache', '_pf_', '_realized_geometry', '_coax_geometry', '_realization_')):
            reader.__dict__.pop(key, None)
    release_inspection(reader)
    memo = _waveform_memo(self)
    memo[id(self)] = reader
    reader.__dict__ = deepcopy(vars(reader), memo)
    request = _Preparation(reader, execution, devices, graph)
    reader._terminal_preparation = request
    kwargs: dict[str, Any] = {} if devices is None else {'devices': devices}
    if execution == 'forward':
        kwargs['distributed'] = devices is not None
    try:
        getattr(reader, execution)(n_steps=1, **kwargs)
    except _PreparationComplete as done:
        if done.request is not request:
            raise
    else:
        raise RuntimeError('selected invocation advanced instead of returning preparation')
    return _report(request)
