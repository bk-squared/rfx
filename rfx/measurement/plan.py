"""Immutable measurement snapshot of today's measurement conventions.

The shared DFT reads this physical clock. Call the builder once with
its realized grid and retain the returned snapshot. There are no buffers,
waveforms or material masks in the result. Phase inputs may be traced leaves. Sampling
weights and quadrature areas are separate: a raw DFT plane does not integrate
its field, whereas a modal channel does.

TimeBase is physical leapfrog: scan step n has E=(n+1)*dt, H=(n+.5)*dt.
Channel time offsets, in units of dt, describe TODAY's stamps relative to
that clock; active record stamps have zero offset. They do not change stepping.
slot_offset describes storage only: scan step n writes record[n+slot_offset].
It is independent of the timestamp; waveguide retains its historical
endpoint exclusion while storing the retained samples at slot n. Raw point probes have no Fourier stamp and use their physical
sample time. Current-moment stencil contributions form a current channel at the H time;
their pre-update/post-injection stages distinguish the two E states.
Calculator-only observations require their actual setup (MSL/coax calculators
choose planes independently of run()). Missing observations remain owners with
an availability explanation, never invented run() channels.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import blake2b
from operator import index as integer_index

import jax
import jax.numpy as jnp
import numpy as np

from rfx._internal._grid_metric import field_index, plane_index
from rfx.measurement.plane_records import dft_plane_shape
from rfx.model.graded_admission import host_cells


@dataclass(frozen=True)
class Node:
    component: str
    i: int
    j: int
    k: int
    weight: float
    area: float | None = None


_COMPONENTS = ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')


@dataclass(frozen=True, eq=False, repr=False)
class NodeArrays:
    """Read-only node columns; materialize a Node only at the sequence boundary.

    Keys normalize values in bounded chunks, independently of storage dtype.
    Keys contain topology only. Comparisons also check each metric when
    both columns are concrete; traced weights and areas belong to the trace.
    """
    component: np.ndarray
    i: np.ndarray
    j: np.ndarray
    k: np.ndarray
    weight: np.ndarray | jax.Array
    area: np.ndarray | jax.Array | None = None
    _keys: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def __post_init__(self):
        for name, dtype in (('component', np.int8), ('i', np.int32),
                            ('j', np.int32), ('k', np.int32),
                            ('weight', None), ('area', np.float64)):
            value = getattr(self, name)
            if value is None and name == 'area':
                continue
            if name in ('weight', 'area') and _traced(value):
                column = value
            else:
                column = np.asarray(value, dtype=dtype)
                column.setflags(write=False)
            if column.ndim != 1 or len(column) != len(self.component):
                raise ValueError('node columns must be one-dimensional and equally sized')
            object.__setattr__(self, name, column)
        self.content_key()

    def __len__(self):
        return len(self.component)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return NodeArrays(component=self.component[item], i=self.i[item],
                              j=self.j[item], k=self.k[item], weight=self.weight[item],
                              area=None if self.area is None else self.area[item])
        item = integer_index(item)
        weight = self.weight[item]
        return Node(_COMPONENTS[int(self.component[item])],
                    int(self.i[item]), int(self.j[item]), int(self.k[item]),
                    weight if _traced(weight) else float(weight),
                    None if self.area is None else self.area[item])

    def __iter__(self):
        for item in range(len(self)):
            yield self[item]

    def content_key(self, *, weights=True, area=True):
        mode = 'topology'
        if mode not in self._keys:
            digest = blake2b(digest_size=32)
            digest.update(np.asarray([len(self)], dtype='<i8').tobytes())
            for name, dtype in (('component', 'i1'), ('i', '<i8'), ('j', '<i8'), ('k', '<i8')):
                digest.update(name.encode())
                column = getattr(self, name)
                for start in range(0, len(self), 8192):
                    digest.update(np.asarray(column[start:start+8192], dtype=dtype).tobytes())
            self._keys[mode] = digest.digest()
        return self._keys[mode]

    def metrics_equal(self, other, *, area=True):
        for name in ('weight', 'area') if area else ('weight',):
            a, b = getattr(self, name), getattr(other, name)
            if a is None or b is None:
                if a is not b and len(self):
                    return False
            elif not (_traced(a) or _traced(b)) and not np.array_equal(a, b):
                return False
        return True

    def __eq__(self, other):
        if isinstance(other, tuple):
            if not all(isinstance(node, Node) for node in other):
                return NotImplemented
            other = node_arrays(other)
        if not isinstance(other, NodeArrays):
            return NotImplemented
        return self.content_key() == other.content_key() and self.metrics_equal(other)

    def __hash__(self):
        """Hash the content key; an equal Node tuple keeps Python's own tuple hash."""
        return hash(self.content_key())

    def __repr__(self):
        return f'NodeArrays(count={len(self)}, key={self.content_key().hex()[:12]})'


def node_arrays(nodes):
    """Normalize legacy tuples at checks without copying existing columns."""
    if isinstance(nodes, NodeArrays):
        return nodes
    weights = tuple(n.weight for n in nodes)
    i, j, k = (np.asarray([getattr(n, a) for n in nodes], dtype=np.int32) for a in 'ijk')
    return NodeArrays(
        component=np.asarray([_COMPONENTS.index(n.component) for n in nodes], dtype=np.int8),
        i=i, j=j, k=k,
        weight=jnp.stack(weights) if _traced(weights) else np.asarray(weights, dtype=np.float64),
        area=None if all(n.area is None for n in nodes) else (jnp.stack([n.area for n in nodes]) if _traced(tuple(n.area for n in nodes))
              else np.asarray([n.area for n in nodes], dtype=np.float64)))


def _join_node_arrays(parts):
    """Concatenate the small number of planes in a channel, column by column."""
    if len(parts) == 1:
        return parts[0]
    component, i, j, k, weight = ((jnp.concatenate if _traced(tuple(getattr(p, name) for p in parts)) else np.concatenate)([getattr(p, name) for p in parts])
                                for name in ('component', 'i', 'j', 'k', 'weight'))
    return NodeArrays(component=component, i=i, j=j, k=k, weight=weight,
                      area=None if parts[0].area is None else (jnp.concatenate if _traced(tuple(p.area for p in parts)) else np.concatenate)([p.area for p in parts]))


@dataclass(frozen=True)
class Channel:
    name: str
    kind: str
    nodes: tuple[Node, ...] | NodeArrays
    sample_stage: str = 'post-injection'
    slot_offset: int = 0
    e_time_offset: float = 0.0
    h_time_offset: float = 0.0
    box: tuple[int, int, tuple[int, int, int, int] | None] | None = None


def field_channel(component, nodes=(), **metadata):
    """Declare a field channel once, before any DFT consumer sees it."""
    kind = {'ex': 'E', 'ey': 'E', 'ez': 'E', 'hx': 'H', 'hy': 'H', 'hz': 'H'}[component]
    return Channel(component, kind, nodes, **metadata)


@dataclass(frozen=True)
class ReferencePlane:
    name: str
    axis: int
    index: int
    coordinate_m: float


@dataclass(frozen=True)
class Owner:
    id: str
    kind: str
    channels: tuple[Channel, ...]
    frequencies: object = ()
    reference_planes: tuple[ReferencePlane, ...] = ()
    mode: tuple[int, int] | None = None
    mode_profile_reference: str | None = None
    known_differences: tuple[str, ...] = ()
    availability: str = 'sampled'
    dft_window: object = 'rect'
    dft_window_alpha: object = 0.25
    periodic: tuple[bool, bool, bool] | None = None
    normal_h: tuple[bool, tuple[float, float], bool] | None = None
    source: object = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class TimeBase:
    dt: object
    record_length: int
    e_offset: float = 1.0
    h_offset: float = 0.5
    host_step_dtype: str = 'int64'
    scan_step_dtype: str = 'int32'
    host_time_dtype: str = 'float64'

    def time(self, n: int, kind: str) -> float:
        """Compute from the integer clock, never repeated addition."""
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
            raise TypeError('measurement step must be an integer')
        if kind not in ('E', 'H'):
            raise ValueError('channel kind must be E or H')
        if _traced(self.dt):
            return (n + (self.e_offset if kind == 'E' else self.h_offset)) * self.dt
        return float((np.float64(n) + (self.e_offset if kind == 'E' else self.h_offset))
                     * np.float64(self.dt))


def record_sample_times(dt, n_rows, components=None, *, n_cols=1):
    """Return float64 sampling times in seconds, one column per probe.

    Row n is sampled at (n + 1) * dt for E and (n + 0.5) * dt for H,
    using TimeBase offsets; omitted components treat every column as E.
    """
    if not (np.isfinite(dt) and dt > 0):
        raise ValueError(f"dt must be a positive finite time step, got {dt!r}")
    if n_rows < 0:
        raise ValueError(f"n_rows must be non-negative, got {n_rows!r}")
    if components is None:
        components = ('ez',) * n_cols
    else:
        components = tuple(components)
    if len(components) != n_cols:
        raise ValueError(
            f"components {components!r} must have {n_cols} entries, one per column; "
            f"accepted names: {', '.join(_COMPONENTS)}"
        )
    clock = TimeBase(dt=dt, record_length=n_rows)
    offsets = []
    for component in components:
        if component not in _COMPONENTS:
            raise ValueError(
                f"invalid component {component!r}; accepted names: {', '.join(_COMPONENTS)}"
            )
        offsets.append(clock.e_offset if component.startswith('e') else clock.h_offset)
    return (np.arange(n_rows, dtype=np.float64)[:, None]
            + np.asarray(offsets, dtype=np.float64)[None, :]) * np.float64(dt)


KERNEL_KNOWN_DIFFERENCES = (
    'rfx/measurement/floquet.py update_floquet_dft: own sum, H centred on E in space and time; no caller in rfx/',
    'subgridded runner: own lumped V/I sum stamped n dt, without the H half step',
    'rfx/stepping/adjoint_scan.py: own plane sum, physically stamped',
    'traced dt or frequencies: the phase is evaluated in the trace; its float32 error grows with the step index',
)


@dataclass(frozen=True)
class MeasurementPlan:
    path: str
    time_base: TimeBase
    owners: tuple[Owner, ...]
    schema_version: int = 1
    known_differences: tuple[str, ...] = ()


def _frequencies(sim, entry=None, freqs=None):
    from rfx.measurement import default_frequency_grid
    if freqs is None and entry is not None:
        freqs = getattr(entry, 'freqs', None)
    if freqs is None:
        freqs = default_frequency_grid(sim._freq_max, getattr(entry, 'n_freqs', 50))
    return _phase_values(freqs)


_UNSET = object()


def _traced(value):
    return any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(value))


def _phase_values(value):
    return value if _traced(value) else tuple(np.asarray(value))


def _concrete_nodes(sim, edges):
    from rfx._traced_refusal import TracedStructureRefusal

    def concrete(kind, value):
        if _traced(value):
            raise TracedStructureRefusal(
                f'measurement plan needs concrete {kind} inside jax.jit: '
                'declare them outside the traced function.')

    concrete('DFT plane regions', getattr(sim, '_dft_plane_regions', {}))
    for attr, kind, fields in (
        ('_probes', 'probe positions', ('position',)),
        ('_ports', 'port geometry', ('position', 'extent', 'reference_plane_cells')),
        ('_dft_planes', 'DFT plane positions', ('coordinate',)),
        ('_flux_monitors', 'flux monitor geometry', ('coordinate', 'size', 'center')),
        ('_waveguide_ports', 'waveguide port geometry',
         ('x_position', 'x_range', 'y_range', 'z_range',
          'reference_plane', 'probe_plane', 'probe_offset', 'ref_offset')),
        ('_msl_ports', 'microstrip port geometry', ('position', 'width', 'height')),
    ):
        concrete(kind, [getattr(entry, field, None)
                        for entry in getattr(sim, attr) for field in fields])
    if sim._ntff is not None:
        concrete('NTFF box corners', sim._ntff[:2])
    if sim._current_moments is not None:
        concrete('current-moment monitor geometry',
                 (*sim._current_moments[:3], sim._current_moments[5]))
    if _traced(edges):
        index = next(i for i, p in enumerate(sim._ports) if p.is_port and p.extent is not None)
        raise TracedStructureRefusal(
            f'port:{index}: wire port live cells depend on PEC geometry that is traced, '
            'so they cannot be counted. Make that geometry concrete or remove the port.')


def _index(grid, position):
    from rfx.model.graded_grid import NonUniformGrid, position_to_index
    indices = position_to_index(grid, position) if isinstance(grid, NonUniformGrid) else grid.position_to_index(position)
    return tuple(int(i) for i in indices)


def _plane_nodes(grid, axis, index, component, region=None, weights=None, *, metric=True):
    """The nodes of a plane; ``metric=False`` leaves out the cell areas, which need widths on the host."""
    axes = [a for a in range(3) if a != axis]
    sizes = tuple(len(host_cells(grid, a)) for a in axes)
    lo, hi, low, high = region or (0, sizes[0], 0, sizes[1])
    from rfx.model.graded_admission import refuse_window_cells
    if metric:
        for a, start, stop in zip(axes, (lo, low), (hi, high)):
            refuse_window_cells(grid, a, slice(start, stop), "waveguide ports plane owner")
        cells = [np.asarray(host_cells(grid, a)) for a in axes]
    u = np.repeat(np.arange(lo, hi, dtype=np.int32), high-low) % sizes[0]
    v = np.tile(np.arange(low, high, dtype=np.int32), hi-lo) % sizes[1]
    indices = [None] * 3
    indices[axis] = np.full(len(u), index, dtype=np.int32)
    indices[axes[0]], indices[axes[1]] = u, v
    i, j, k = indices
    return NodeArrays(component=np.full(len(u), _COMPONENTS.index(component), dtype=np.int8),
                      i=i, j=j, k=k,
                      weight=np.ones(len(u)) if weights is None else np.asarray(weights).ravel(),
                      area=cells[0][u] * cells[1][v] if metric else None)


def _pec_edges(sim, grid):
    import jax

    from rfx.boundaries.pec import realized_pec_edge_masks
    sheets, wires = [], []
    assemble = sim._assemble_materials_nu if sim._uses_nonuniform_mesh else sim._assemble_materials
    result = assemble(grid, pec_sheets=sheets, pec_wires=wires)
    if result[3] is None and not sheets and not wires:
        return None
    with jax.ensure_compile_time_eval():
        edges = realized_pec_edge_masks(result[3], sheets=tuple(sheets), wires=tuple(wires),
                                       periodic=sim._periodic_flags())
    return edges


def flux_owner(grid, i, cfg, frequencies, *, availability, periodic):
    from rfx.probes.probes import _FLUX_COMPONENTS

    from .flux_weights import flux_regions, normal_h_neighbor
    axis, index = cfg.axis, cfg.index
    areas = [a.ravel() if _traced(a) else np.asarray(a).ravel().astype(np.float64) for a in (cfg.dA, cfg.dA2)]
    regions = flux_regions(cfg)
    channels = []
    for c, component in enumerate(_FLUX_COMPONENTS[axis]):
        area = areas[(0, 1, 1, 0)[c]]
        planes = (((index, 1.0),) if c < 2 else
                  ((index, 0.0),) if cfg.normal_h_zero else
                  ((normal_h_neighbor(index, grid.shape[axis], cfg.normal_periodic), cfg.normal_h_weights[0]), (index, cfg.normal_h_weights[1])))
        nodes = _join_node_arrays([
            replace(p, weight=(jnp if _traced(weight) else np).full(len(p), weight), area=area)
            for plane, weight in planes
            for p in (_plane_nodes(grid, axis, plane, component, regions[c], metric=False),)])
        channels.append(field_channel(component, nodes, box=(axis, index, regions[c]),
                                e_time_offset=0., h_time_offset=0.))
    return Owner(f'flux_plane:{i}', 'flux', tuple(channels), frequencies,
                 known_differences=(), availability=availability,
                 dft_window=cfg.window, dft_window_alpha=cfg.window_alpha,
                 periodic=tuple(periodic),
                 normal_h=(cfg.normal_h_zero, cfg.normal_h_weights, cfg.normal_periodic))


def build_measurement_plan(sim, grid, *, n_steps, path=None, frequencies=None,
                           calculator_owners=(), conductors=None, pec_edges=_UNSET,
                           periodic=None, dft_window=_UNSET, staggered_area=False,
                           overrides=None, default_probes=(), identification=()):
    """Freeze measurement geometry using the run's realized inputs when supplied.

    Omitted inputs retain the declaration-based convenience behavior. Explicit
    ``pec_edges=None`` means no PEC edges, without material reassembly.
    Frequencies, grid.dt and ``dft_window`` retain traced phase leaves.
    """
    wire = any(p.is_port and p.extent is not None for p in sim._ports)
    edges = conductors.pec_edges if pec_edges is _UNSET and conductors is not None else pec_edges
    _concrete_nodes(sim, edges if wire and edges is not _UNSET else None)
    with jax.ensure_compile_time_eval():
        return _build_measurement_plan(
            sim, grid, n_steps=n_steps, path=path, frequencies=frequencies,
            calculator_owners=calculator_owners, conductors=conductors,
            pec_edges=edges, periodic=periodic, dft_window=dft_window,
            staggered_area=staggered_area, overrides=overrides,
            default_probes=default_probes, identification=identification)


def _build_measurement_plan(sim, grid, *, n_steps, path, frequencies,
                            calculator_owners, conductors, pec_edges, periodic,
                            dft_window, staggered_area, overrides, default_probes=(), identification=()):
    """Build a frozen snapshot from a Simulation and the run's realized grid.

    ``path`` selects run/forward availability on the selected mesh. Optional
    ``calculator_owners`` are frozen observations made by the calculator setup
    adapters; calculator planes cannot be inferred from a run declaration.
    ``frequencies`` is the run's explicit port frequency request, if any.
    ``default_probes`` are forward()'s ``(port index, position, component)``
    probes when no probe is declared.
    """
    from rfx.model.point_placement import admit_simulation_points
    admit_simulation_points(sim, grid)
    from rfx.model.graded_grid import NonUniformGrid
    if isinstance(n_steps, bool) or not isinstance(n_steps, (int, np.integer)) or n_steps < 0:
        raise ValueError('n_steps must be a nonnegative integer')
    nu = isinstance(grid, NonUniformGrid)
    path = path or ('run_nonuniform' if nu else 'run_uniform')
    allowed = (('run_nonuniform', 'fwd_nonuniform', 'run_distributed_nu', 'fwd_distributed_nu')
               if nu else ('run_uniform', 'fwd_uniform', 'run_distributed', 'fwd_distributed',
                           'run_subgridded'))
    if path == ('msl_nonuniform' if nu else 'msl_uniform'):
        from .ports import build_msl_owners
        if calculator_owners:
            raise ValueError('msl path builds its own calculator owners')
        bins = frequencies if frequencies is not None else jnp.linspace(sim._freq_max/10, sim._freq_max, 100)
        calculator_owners = build_msl_owners(sim, grid, frequencies=bins, pec_edges=pec_edges)
    elif path not in allowed:
        raise ValueError(f'unsupported measurement path {path!r} for this grid; expected {allowed}')
    owners = []
    for i, entry in enumerate(sim._probes):
        owners.append(Owner(f'probe:{i}', 'probe',
                            (field_channel(entry.component,
                                     (Node(entry.component, *field_index(grid, entry.position, entry.component), 1.0),),
                                     e_time_offset=0., h_time_offset=0.),)))
    for i, position, component in default_probes:
        ni, nj, nk = field_index(grid, position, component)
        owners.append(Owner(f'probe:port{i}', 'probe',
                            (field_channel(component,
                                     (Node(component, ni, nj, nk, 1.0),),
                                     e_time_offset=0., h_time_offset=0.),),
                            known_differences=('forward-only default probes at port positions',)))
    for i, entry in enumerate(identification):
        owners.append(Owner(f'ringdown:{i}', 'identification',
                            (field_channel(entry.component,
                                     (Node(entry.component, *field_index(grid, entry.position, entry.component), 1.0),),
                                     e_time_offset=0., h_time_offset=0.),)))
    for i, entry in enumerate(sim._dft_planes):
        axis = 'xyz'.index(entry.axis)
        index = plane_index(grid, axis, entry.coordinate, entry.component)
        region = getattr(sim, '_dft_plane_regions', {}).get(entry.name)
        dft_plane_shape(grid.shape, axis, region)
        channel = field_channel(entry.component,
                          _plane_nodes(grid, axis, index, entry.component, region), box=(axis, index, region),
                          e_time_offset=0., h_time_offset=0.)
        owners.append(Owner(f'dft_plane:{i}', 'dft_plane', (channel,),
                            _frequencies(sim, entry)))
    from rfx.boundaries.pec import resolve_wall_faces
    from rfx.boundaries.pmc import magnetic_image_faces
    from rfx.probes.flux_region import resolve_flux_region

    from .flux_weights import grid_flux_monitor, monitor_periodic_flags
    flux_periodic = (periodic if periodic is not None else
                     monitor_periodic_flags(sim, grid) if sim._flux_monitors else (False, False, False))
    for i, entry in enumerate(sim._flux_monitors):
        axis = 'xyz'.index(entry.axis)
        point = [0.0, 0.0, 0.0]
        point[axis] = entry.coordinate
        index = _index(grid, tuple(point))[axis]
        tangential = [a for a in range(3) if a != axis]
        region = resolve_flux_region(grid, entry, sim._domain)
        bounds = (0, len(host_cells(grid, tangential[0])), 0, len(host_cells(grid, tangential[1])))
        if region is not None:
            index = region['normal_index']
            bounds = tuple(v for span in region['cell_slices'] for v in span)
        cfg = grid_flux_monitor(grid, axis=axis, index=index, periodic=flux_periodic,
                                freqs=jnp.asarray(_frequencies(sim, entry)),
                                staggered_area=staggered_area, dft_total_steps=n_steps,
                                dft_window=(entry.dft_window if dft_window is _UNSET else dft_window),
                                dft_window_alpha=entry.dft_window_alpha,
                                lo1=bounds[0], hi1=bounds[1], lo2=bounds[2], hi2=bounds[3],
                                pmc_faces=(magnetic_image_faces(sim._boundary_spec.pmc_faces(), grid.shape)
                                           if nu else resolve_wall_faces(grid, flux_periodic)[1]))
        owners.append(flux_owner(
            grid, i, cfg, _frequencies(sim, entry),
            availability='result missing' if path.startswith('fwd') else 'sampled',
            periodic=flux_periodic))
    edges = (_pec_edges(sim, grid) if pec_edges is _UNSET and
             any(p.is_port and p.extent is not None for p in sim._ports) else
             None if pec_edges is _UNSET else pec_edges)
    _concrete_nodes(sim, edges if any(p.is_port and p.extent is not None for p in sim._ports) else None)
    from rfx.sources.sources import WirePort, _wire_port_live_cells

    from .ports import lumped_wire_owner
    for i, entry in enumerate(sim._ports):
        if entry.is_soft_source:
            continue
        live = (field_index(grid, entry.position, entry.component),)
        if entry.extent is not None:
            end = list(entry.position)
            end['xyz'.index(entry.component[1])] += entry.extent
            port = WirePort(entry.position, tuple(end), entry.component, entry.impedance,
                            entry.waveform, radius=entry.radius, allow_in_absorber=entry.allow_in_absorber)
            cells, flags, _ = _wire_port_live_cells(grid, port, edges)
            live = tuple(tuple(int(v) for v in p) for p, flag in zip(cells, flags) if flag)
        if not live:
            raise ValueError(f'port:{i} has no live measurement edges')
        references = ()
        if getattr(entry, 'reference_plane_cells', None) is not None:
            line_axis = 'xyz'.index(entry.direction[1])
            outboard = -1 if entry.direction[0] == '+' else 1
            target = live[len(live)//2][line_axis]
            indices = (target, target+outboard*entry.reference_plane_cells,
                       target+outboard*2*entry.reference_plane_cells)
            references = tuple(ReferencePlane(name, line_axis, int(p),
                                              float(grid.node_of(line_axis, int(p))))
                               for name, p in zip(('port', 'reference', 'impedance'), indices))
        owners.append(lumped_wire_owner(
                            grid, entry.component, live, nu=nu,
                            pmc_faces=sim._boundary_spec.pmc_faces(), periodic=sim._periodic_flags() if periodic is None else periodic,
                            port_id=i, kind='wire' if entry.extent is not None else 'lumped',
                            frequencies=_frequencies(sim, freqs=((frequencies if _traced(frequencies) else
                                                    jnp.asarray(frequencies, dtype=jnp.float32))
                                                   if frequencies is not None else None)),
                            reference_planes=references,
                            known_differences=(('NU port weights retain solver-store float32 rounding',) if nu else ()),
                            availability=(('V/I unavailable in main scan; sampled in second scan when compute_s_params is on'
                                           if not nu else 'V/I unavailable in run without wire extent')
                                          if entry.extent is None and path.startswith('run') else 'sampled')))
        if entry.extent is None and edges is not None:
            from rfx.boundaries.pec import clear_edges
            edges = clear_edges(edges, list(live), component=entry.component)
    from .ports import waveguide_owners
    from rfx.stepping.step_count import uniform_drive_grid
    drive_grid = uniform_drive_grid(grid, sim._stencil_order)
    owners.extend(waveguide_owners(sim, drive_grid, n_steps, nu))
    supplied = {owner.id: owner for owner in calculator_owners}
    if sim._coaxial_ports and path in ('run_uniform', 'fwd_uniform', 'run_nonuniform', 'fwd_nonuniform') and conductors is not None:
        from .coax_port import port_owner
        owner = port_owner(sim, grid, conductors, frequencies)
        supplied.setdefault(owner.id, owner)
    for attr, kind in (('_msl_ports', 'msl'), ('_coaxial_ports', 'coax')):
        for i, _ in enumerate(getattr(sim, attr)):
            key = f'{kind}_port:{i}:mode:0'
            owners.append(supplied.pop(key) if key in supplied else Owner(
                key, kind, (), availability='calculator setup required; run() has no V/I projector',
                known_differences=(('coax calculator refuses NU; no run() measurement' if kind == 'coax'
                                    else 'MSL calculator owns V ladder and PEC-anchored I stencil'),)))
    owners.extend(supplied.values())
    from .monitors import monitor_owners
    owners.extend(monitor_owners(sim, grid, conductors=conductors, periodic=periodic, overrides=overrides))
    if dft_window is not _UNSET:
        owners = [replace(owner, dft_window=dft_window) for owner in owners]
    if path == 'run_subgridded':
        owners = [replace(owner, channels=(), availability='not on the plan; subgridded runner owns sampling')
                  for owner in owners]
    owners = [with_clock_differences(owner) for owner in owners]
    ids = [o.id for o in owners]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate measurement owner id')
    return MeasurementPlan(path, TimeBase(drive_grid.dt, int(n_steps)), tuple(owners),
                           known_differences=KERNEL_KNOWN_DIFFERENCES)


def measurement_plan(sim, *, n_steps, path=None, frequencies=None, calculator_owners=()):
    """Frozen measurement plan on the grid this configuration builds (read-only; no path consumes it yet)."""
    return build_measurement_plan(
        sim, sim._build_realized_grid(), n_steps=n_steps, path=path,
        frequencies=frequencies, calculator_owners=calculator_owners)


def with_clock_differences(owner):
    """Enumerate every channel whose present stamp differs from the time base."""
    flags = tuple(f'{c.name}: {c.kind} stamp offset {offset:+g} dt from physical clock'
                  for c in owner.channels
                  for offset in (c.e_time_offset if c.kind == 'E' else c.h_time_offset,)
                  if offset != 0)
    return replace(owner, known_differences=tuple(dict.fromkeys((*owner.known_differences, *flags))))
