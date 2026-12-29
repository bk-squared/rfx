"""Owned records at the uniform and graded distributed sampling slots.

Ranks are data: assembly reduces owned chunks without replicating the carry.
Cell records preserve signed zeros; moment pairs are summed once. Multi-process
assembly retains the host-array placement after process_allgather.
"""

from rfx.errors import RfxUnsupported
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from rfx.runners._rank import rank_shard_map
from rfx.runners._distributed_ntff import SlabNTFF
from rfx.stepping.record_join import join_owned, packed_pieces, record_bytes
from rfx.stepping.slab import place
from rfx.stepping.slab_moments import (snapshot_bounds, moment_operands,
                                       moment_metadata, local_monitor)
from rfx.measurement import accumulators
from rfx.measurement.plane_records import time_recorded_dft_selection


def refuse_record_options(sim, options, *, run=False):
    names = [name for name in ("record_dft", "dft_time_records", "dft_planes",
                               "flux_monitors", "current_moments")
             if options.get(name) is not None and options.get(name) is not False]
    if not run and any(time_recorded_dft_selection(sim)):
        names.append("dft_time_records (record_dft from _time_recorded_dft_planes)")
    if names:
        raise RfxUnsupported(f"{', '.join(names)} is not supported on the distributed record path")


def _field_specs(state):
    return state._replace(**{name: P("x") for name in
                             ("ex", "ey", "ez", "hx", "hy", "hz")}, step=P())


class Packed:
    """Largest-owner capacity, zero tail padding, and rank-local operations."""

    def __init__(self, mesh, shapes, dtype):
        self.mesh, self.shapes, self.dtype = mesh, shapes, dtype
        self.sizes = [[int(np.prod(s)) for s in part] for part in shapes]
        self.capacity = max(map(sum, self.sizes))

    def initial(self):
        return place(np.zeros((self.mesh.size, self.capacity), self.dtype),
                              NamedSharding(self.mesh, P("x")))

    def unpack(self, buffer, rank):
        arrays, offset = [], 0
        for shape, size in zip(self.shapes[rank], self.sizes[rank]):
            arrays.append(buffer[offset:offset + size].reshape(shape))
            offset += size
        return arrays

    def pack(self, arrays):
        flat = jnp.concatenate([a.ravel() for a in arrays]) if arrays else jnp.zeros(0, self.dtype)
        return jnp.pad(flat, (0, self.capacity - flat.size))

    def mapped(self, buffer, state, step, branches, *, ranks, previous=None, operands=None):
        inputs: tuple[Any, ...] = (buffer, state, step)
        specs: tuple[Any, ...] = (P("x"), _field_specs(state), P())
        if previous is not None:
            inputs += (previous,)
            specs += (P("x"),)

        if operands is not None:
            inputs += (operands,)
            specs += (P("x"),)

        @partial(rank_shard_map, mesh=self.mesh, in_specs=specs,
                 out_specs=P("x"), check_rep=False)
        def apply(*args, rank):
            return lax.switch(rank, branches, args)[None]
        return apply(ranks, *inputs)

    def replicated(self, buffer):
        return (place(buffer, NamedSharding(self.mesh, P()))
                if isinstance(buffer, (jax.Array, jax.core.Tracer)) else buffer)


def _cut(axis, index, region, start, end, nx_per):
    """Local sampling region and destination rows of a plane component."""
    lo, hi, lo2, hi2 = region
    if axis == 0:
        if index // nx_per != start // nx_per:
            return None
        return index - (start - 1), region, slice(None)
    left, right = max(lo, start), min(hi, end)
    if right <= left:
        return None
    return index, (left - start + 1, right - start + 1, lo2, hi2), slice(left - lo, right - lo)


class PlaneRecords(Packed):
    def __init__(self, mesh, templates, shape, nx_per, *, metadata=None, flux=False, window_from_state=True):
        """Empty flux products retain zero-width regions in metadata order."""
        self.templates, self.flux = templates, flux
        self.window_from_state = window_from_state
        if metadata is None:
            metadata = (accumulators.flux_metadata(templates, window=True) if flux
                        else accumulators.plane_metadata(templates))
        self.normal_weights = {}
        if flux:
            metadata = list(metadata)
            for number, meta in enumerate(metadata):
                if any(isinstance(w, jax.core.Tracer) for w in meta[6]):
                    self.normal_weights[number] = jnp.stack(meta[6])
                    metadata[number] = (*meta[:6], None, *meta[7:])
        self.parts, shapes = [], []
        for rank in range(mesh.size):
            start, end = rank * nx_per, min((rank + 1) * nx_per, shape[0])
            part, local_shapes = [], []
            for number, (template, meta) in enumerate(zip(templates, metadata)):
                if flux:
                    axis, index, freqs, channels, regions, *rest = meta
                    arrays = template[:4]
                else:
                    channel, axis, index, freqs, region = meta
                    arrays = (template.accumulator,)
                    regions = (region or (0, arrays[0].shape[1], 0, arrays[0].shape[2]),)
                cuts = [_cut(axis, index, region, start, end, nx_per) for region in regions]
                if all(cut is None for cut in cuts):
                    continue
                local_regions, destinations = [], []
                for array, region, cut in zip(arrays, regions, cuts):
                    if cut is None:
                        cut = (index, (1, 1, region[2], region[3]), slice(0, 0))
                    local_index, local_region, destination = cut
                    local_regions.append(local_region)
                    destinations.append(destination)
                    local_shapes.append((array.shape[0], local_region[1] - local_region[0],
                                         local_region[3] - local_region[2]))
                local_meta = ((axis, local_index, freqs, channels, tuple(local_regions), *rest)
                              if flux else (channel, axis, local_index, freqs, local_regions[0]))
                part.append((number, local_meta, destinations))
            self.parts.append(part)
            shapes.append(local_shapes + local_shapes)
        dtype = templates[0][0].dtype
        super().__init__(mesh, shapes, dtype)

    def operands(self):
        """The traced normal weights, one row for each device, by monitor number."""
        return {number: place(jnp.broadcast_to(pair, (self.mesh.size, 2)), NamedSharding(self.mesh, P("x")))
                for number, pair in self.normal_weights.items()}

    def update(self, buffer, state, dt, step, *, ranks, operands=None):
        branches = []
        for rank, part in enumerate(self.parts):
            def branch(args, rank=rank, part=part):
                local, fields, n, *weights = args
                arrays = self.unpack(local[0], rank)
                k = len(arrays) // 2
                arrays = list(zip(arrays[:k], arrays[k:]))
                meta = [entry[1] for entry in part]
                if weights:
                    meta = [(*m[:6], tuple(weights[0][number][0]), *m[7:]) if number in weights[0] else m
                            for (number, *_), m in zip(part, meta)]
                if self.flux:
                    grouped = [tuple(arrays[i:i + 4]) for i in range(0, len(arrays), 4)]
                    values = accumulators.flux(fields, grouped, meta, dt, n,
                                               window_step=fields.step if self.window_from_state else None)
                    arrays = [a for group in values for a in group]
                else:
                    arrays, _ = accumulators.planes(fields, arrays, meta, dt, n)
                return self.pack([a[0] for a in arrays] + [a[1] for a in arrays])
            branches.append(branch)
        return self.mapped(buffer, state, step, branches, ranks=ranks, operands=operands)

    def assemble(self, buffer, *, multi_process=False):
        if multi_process:
            return self._assemble_host(buffer)
        arrays = [a for t in self.templates for a in (t[:4] if self.flux else (t.accumulator,))]
        record_size = record_bytes(arrays)
        owners: dict[tuple[int, int], list[list[tuple]]] = {}
        axes = {}
        for rank, part in enumerate(self.parts):
            pieces = iter(packed_pieces(self.shapes[rank], self.sizes[rank]))
            for number, meta, destinations in part:
                axes[number] = None if meta[0 if self.flux else 1] == 0 else 1
                for component, destination in enumerate(destinations):
                    offset, shape = next(pieces)
                    owners.setdefault((number, component), [[] for _ in self.parts])[rank].append(
                        (offset, shape, (0, destination.start or 0, 0), shape))
        result = []
        for number, t in enumerate(self.templates):
            values = [join_owned(buffer, owners[(number, component)], a.shape, a.dtype,
                                mesh=self.mesh, kind="flux" if self.flux else "planes",
                                record_size=record_size, x_axis=axes[number])
                      for component, a in enumerate(t[:4] if self.flux else (t.accumulator,))]
            result.append(self._on_mesh(accumulators.flux_result(t, values)) if self.flux
                          else accumulators.plane_result(t, values[0]))
        return tuple(result)

    def _on_mesh(self, monitor):
        """Traced areas beside the spectra, so that eager reverse mode returns their derivative to the traced widths."""
        areas = {name: place(getattr(monitor, name), NamedSharding(self.mesh, P())) for name in ("dA", "dA2")
                 if isinstance(getattr(monitor, name), jax.core.Tracer)}
        return monitor._replace(**areas) if areas else monitor

    def _assemble_host(self, buffer):
        buffer = self.replicated(buffer)
        result = [[jnp.zeros(a.shape, a.dtype) for a in (t[:4] if self.flux else (t.accumulator,))]
                  for t in self.templates]
        for rank, part in enumerate(self.parts):
            arrays = iter(self.unpack(buffer[rank], rank))
            for number, _, destinations in part:
                for component, destination in enumerate(destinations):
                    result[number][component] = result[number][component].at[:, destination].set(next(arrays))
        return tuple(accumulators.flux_result(t, values) if self.flux
                     else accumulators.plane_result(t, values[0])
                     for t, values in zip(self.templates, result))


class TimePlaneRecords:
    """Selected real plane frames, with histories outside the rank conditional."""

    def __init__(self, mesh, templates, shape, nx_per, n_steps, dtype, *, metadata=None):
        layout = PlaneRecords(mesh, templates, shape, nx_per, metadata=metadata)
        self.mesh, self.templates, self.parts = mesh, templates, layout.parts
        self.frames, self.dtype = n_steps, dtype
        self.shapes = []
        for number, template in enumerate(templates):
            widths = [meta[-1][1] - meta[-1][0] for part in self.parts
                      for index, meta, _ in part if index == number]
            self.shapes.append((max(widths), template.accumulator.shape[2]))

    def initial(self):
        return tuple(place(np.zeros((self.mesh.size, self.frames) + shape, self.dtype),
                           NamedSharding(self.mesh, P("x"))) for shape in self.shapes)

    def update(self, buffer, state, dt, step, *, ranks):
        branches = []
        for part in self.parts:
            def branch(fields, part=part):
                frames = [jnp.zeros(shape, self.dtype) for shape in self.shapes]
                for number, (channel, axis, index, _, region), _ in part:
                    value = accumulators.plane_sample(fields, channel.name, axis, index, region)
                    frames[number] = jnp.pad(value, tuple((0, cap - size) for cap, size in
                                            zip(self.shapes[number], value.shape))).astype(self.dtype)
                return tuple(frames)
            branches.append(branch)

        @partial(rank_shard_map, mesh=self.mesh,
                 in_specs=(P("x"), _field_specs(state), P()), out_specs=P("x"), check_rep=False)
        def apply(local, fields, n, *, rank):
            frames = lax.switch(rank, branches, fields)
            return tuple(lax.dynamic_update_slice(
                history, value[None, None], (0, n, 0, 0))
                for history, value in zip(local, frames))
        return apply(ranks, buffer, state, step)

    def assemble(self, buffer, *, multi_process=False):
        shapes = [(self.frames,) + t.accumulator.shape[1:] for t in self.templates]
        record_size = sum(int(np.prod(s)) for s in shapes) * np.dtype(self.dtype).itemsize
        result = []
        for number, (history, shape) in enumerate(zip(buffer, shapes)):
            owners = []
            for part in self.parts:
                pieces = []
                for index, meta, destinations in part:
                    if index == number:
                        region = meta[-1]
                        extent = (self.frames, region[1] - region[0], region[3] - region[2])
                        pieces.append((0, (self.frames,) + self.shapes[number],
                                       (0, destinations[0].start or 0, 0), extent))
                owners.append(pieces)
            if multi_process:
                value = np.zeros(shape, self.dtype)
                for rank, pieces in enumerate(owners):
                    for _, _, destination, extent in pieces:
                        rows = slice(destination[1], destination[1] + extent[1])
                        value[:, rows] = np.asarray(history[rank])[:, :extent[1]]
            else:
                value = join_owned(history, owners, shape, self.dtype, mesh=self.mesh,
                                   kind="time_planes", record_size=record_size,
                                   x_axis=None if self.templates[number].axis == 0 else 1)
            result.append(value)
        return tuple(result)


class SnapshotRecords:
    """Separate component histories; only one frame is written per step."""
    def __init__(self, mesh, grid, nx_per, spec, n_steps, dtype):
        from rfx.snapshots import snapshot_axes
        self.axes = snapshot_axes(grid, spec, n_steps)
        if spec.start_step > 0:
            raise NotImplementedError("SnapshotSpec.start_step > 0 is not supported on distributed snapshot paths")
        self.spec, self.frames = spec, n_steps // spec.interval
        sample = next(iter(self.axes.values()))
        self.axis = None if sample.slice_axis is None else "xyz".index(sample.slice_axis)
        self.index = sample.slice_index
        self.mesh, self.dtype = mesh, dtype
        self.parts = []
        self.full_shape = tuple(n for a, n in enumerate(grid.shape) if a != self.axis)
        for rank in range(mesh.size):
            start, end = rank * nx_per, min((rank + 1) * nx_per, grid.shape[0])
            owned = self.axis != 0 or self.index // nx_per == rank
            self.parts.append((start, end, owned))
        self.frame_shape = (self.full_shape if self.axis == 0 else
                            (min(nx_per, grid.shape[0]),) + self.full_shape[1:])

    def initial(self):
        shape = (self.mesh.size, self.frames) + self.frame_shape
        return tuple(place(np.zeros(shape, self.dtype), NamedSharding(self.mesh, P("x")))
                     for _ in self.spec.components)

    def update(self, buffer, state, dt, step, *, ranks):
        if not self.frames:
            return buffer
        branches = []
        for start, end, owned in self.parts:
            def branch(fields, start=start, end=end, owned=owned):
                if not owned:
                    return (jnp.zeros((), bool),
                            tuple(jnp.zeros(self.frame_shape, self.dtype) for _ in self.spec.components))
                frames = []
                for component in self.spec.components:
                    slices = [slice(1, 1 + max(0, end - start)), slice(None), slice(None)]
                    if self.axis is not None:
                        slices[self.axis] = self.index - (start - 1) if self.axis == 0 else self.index
                    value = getattr(fields, component)[tuple(slices)]
                    frames.append(jnp.pad(value, tuple((0, cap - size) for cap, size in
                                                       zip(self.frame_shape, value.shape))).astype(self.dtype))
                return jnp.ones((), bool), tuple(frames)
            branches.append(branch)

        @partial(rank_shard_map, mesh=self.mesh,
                 in_specs=(P("x"), _field_specs(state), P()), out_specs=P("x"), check_rep=False)
        def apply(local, fields, n, *, rank):
            owned, frames = lax.switch(rank, branches, fields)
            write = owned & ((n + 1) % self.spec.interval == 0)
            row = jnp.minimum(n // self.spec.interval, self.frames - 1)
            arrays = []
            for history, value in zip(local, frames):
                old = lax.dynamic_index_in_dim(history[0], row, 0, keepdims=False)
                value = jnp.where(write, value, old)
                arrays.append(lax.dynamic_update_slice(
                    history, value[None, None], (0, row) + (0,) * value.ndim))
            return tuple(arrays)
        return apply(ranks, buffer, state, step)

    def assemble(self, buffer, *, multi_process=False):
        if multi_process or not self.frames:
            return self._assemble_host(buffer)
        shape = (self.frames,) + self.full_shape
        source_shape = (self.frames,) + self.frame_shape
        record_size = len(self.spec.components) * int(np.prod(shape)) * np.dtype(self.dtype).itemsize
        owners = []
        for start, end, owned in self.parts:
            destination = (0,) * len(shape) if self.axis == 0 else (0, start) + (0,) * (len(shape) - 2)
            extent = shape if self.axis == 0 else (self.frames, end - start) + shape[2:]
            owners.append([(0, source_shape, destination, extent)] if owned else [])
        return {component: join_owned(history, owners, shape, self.dtype, mesh=self.mesh,
                                      kind="snapshots", record_size=record_size,
                                      x_axis=None if self.axis == 0 else 1)
                for component, history in zip(self.spec.components, buffer)}

    def _assemble_host(self, buffer):
        buffer = jax.tree.map(lambda a: (place(a, NamedSharding(self.mesh, P()))
                                        if isinstance(a, (jax.Array, jax.core.Tracer)) else a), buffer)
        result = {c: jnp.zeros((self.frames,) + self.full_shape, self.dtype) for c in self.spec.components}
        for rank, (start, end, owned) in enumerate(self.parts):
            if owned:
                for component, history in zip(self.spec.components, buffer):
                    value = history[rank]
                    result[component] = (value if self.axis == 0 else
                                         result[component].at[:, start:end].set(value[:, :end - start]))
        return result


class MomentRecords(Packed):
    def __init__(self, mesh, monitor, nx_per, field_dtype):
        from rfx.current_moments import current_moment_accum_dtype
        self.monitor, self.parts = monitor, []
        m = monitor
        for rank in range(mesh.size):
            start = rank * nx_per
            lo = min(m.i_hi, max(m.i_lo, start))
            hi = max(lo, min(m.i_hi, start + nx_per))
            rows = slice(lo - m.i_lo, hi - m.i_lo)
            self.parts.append(m._replace(
                i_lo=lo - start + 1, i_hi=hi - start + 1,
                w_ex=m.w_ex[:, rows], w_ey=m.w_ey[:, rows], w_ez=m.w_ez[:, rows],
                inv_dx_e=m.inv_dx_e[rows],
                seg=m.seg.reshape(m.i_hi - m.i_lo, m.j_hi - m.j_lo)[rows].reshape(-1)))
        shape = (len(m.freqs), m.n_blocks, 3, m.n_weights)
        super().__init__(mesh, [[shape, shape] for _ in self.parts], current_moment_accum_dtype(field_dtype))
        self.previous = Packed(mesh, [[(p.i_hi - p.i_lo, p.j_hi - p.j_lo, p.k_hi - p.k_lo + d)
                                       for d in (1, 1, 0)] for p in self.parts], field_dtype)

    def prepare(self, state, *, ranks):
        from rfx.current_moments import slab_e_snapshot
        branches = []
        for m in map(snapshot_bounds, self.parts):
            def branch(args, m=m):
                _, fields, _ = args
                return self.previous.pack(slab_e_snapshot(fields, m))
            branches.append(branch)
        start = jnp.zeros((self.mesh.size, self.previous.capacity), self.previous.dtype)
        return self.previous.mapped(start, state, 0, branches, ranks=ranks)

    def operands(self):
        return moment_operands(self.parts, self.mesh)

    def update(self, buffer, state, dt, step, *, ranks, previous, operands):
        from rfx.measurement.current_moments import accumulate_current_moments, slab_mu
        branches = []
        for rank, m in enumerate(map(moment_metadata, self.parts)):
            def branch(args, rank=rank, m=m):
                local, fields, n, old, weights = args
                return self.pack(accumulate_current_moments(
                    self.unpack(local[0], rank), fields, self.previous.unpack(old[0], rank),
                    local_monitor(m, weights), dt, n, mu=slab_mu(m, weights.get("mu"))))
            branches.append(branch)
        return self.mapped(buffer, state, step, branches, ranks=ranks, previous=previous, operands=operands)

    def assemble(self, buffer, *, multi_process=False):
        if multi_process:
            return self._assemble_host(buffer)
        record_size = sum(self.sizes[0]) * np.dtype(buffer.dtype).itemsize
        return tuple(join_owned(buffer, [[(offset, shape, (0,) * len(shape), shape)] for _ in self.parts],
                                shape, buffer.dtype, mesh=self.mesh, kind="moments",
                                record_size=record_size, x_axis=None, summed=True)
                     for offset, shape in packed_pieces(self.shapes[0], self.sizes[0]))

    def _assemble_host(self, buffer):
        buffer = self.replicated(buffer)
        summed = jnp.sum(buffer, axis=0)
        return tuple(a.astype(buffer.dtype) for a in self.unpack(summed, 0))


def _host_arrays(value):
    """Keep global result templates off devices during the scan."""
    return jax.tree.map(lambda x: np.array(x, copy=True)
                        if isinstance(x, jax.Array) and not isinstance(x, jax.core.Tracer) else x, value)


class SlabRecords:
    def __init__(self, sim, grid, nx_per, mesh, field_dtype, n_steps, snapshot=None, *, overrides=None, product=None):
        from rfx.measurement.setup import build_planes
        from rfx.measurement.flux_weights import build_flux_monitor_cfgs
        from rfx.current_moments import monitor_for_simulation
        self.layouts: dict[str, Any] = {}
        self.sim, self.grid = sim, grid
        box = None
        if sim._ntff is not None:
            from rfx.farfield import make_ntff_box, _require_face_centre_margin
            box = make_ntff_box(grid, *sim._ntff)
            _require_face_centre_margin(box, grid.shape)
        planes = build_planes(sim, grid, n_steps)
        flux = build_flux_monitor_cfgs(sim, grid, n_steps)
        monitor = monitor_for_simulation(sim, grid, sim._periodic_flags(), overrides=overrides)
        declared_flux = [m._replace(dA=None, dA2=None, normal_h_weights=None) for m in flux]
        for what, template in (("a DFT plane probe", planes), ("a flux monitor", declared_flux),
                               ("a current-moment monitor", monitor)):
            if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(template)):
                raise NotImplementedError(
                    f"{what} on the distributed multi-device path needs concrete monitor arguments "
                    "(frequencies, positions) inside jax.jit: declare them outside the traced function.")
        planes = _host_arrays(planes)
        flux = _host_arrays(flux)
        if any(m.axis == 0 and m.index == 0 for m in flux):
            raise NotImplementedError("x-normal flux at global x index 0 is not supported on the distributed path; use one device")
        plan = None
        if product is not None:
            from rfx.measurement.prepared import finish_measurement
            finish_measurement(product)
            plan = getattr(product._prepared_solve, "measurement", None)
        if plan is not None:
            declared = (box, monitor)
            box, monitor = accumulators.plan_monitor_objects(plan, grid)
            accumulators.validate_monitor_presence((box, monitor), declared)
        self.ntff_box = box
        if box is not None:
            self.layouts["ntff"] = SlabNTFF(box, grid.shape, nx_per, mesh, field_dtype)
        plane_meta, flux_meta = (
            (accumulators.plane_metadata(planes), accumulators.flux_metadata(flux, window=True)) if plan is None else
            accumulators.plan_accumulator_meta(plan, field_dtype, grid=grid, dft_planes=planes, flux_monitors=flux))
        if planes:
            self.layouts["planes"] = PlaneRecords(mesh, planes, grid.shape, nx_per, metadata=plane_meta)
        selected = [(p, m) for p, m, keep in zip(planes, plane_meta, time_recorded_dft_selection(sim)) if keep]
        if selected:
            templates, metadata = zip(*selected)
            self.layouts["time_planes"] = TimePlaneRecords(
                mesh, templates, grid.shape, nx_per, n_steps, field_dtype, metadata=metadata)
        if flux:
            self.layouts["flux"] = PlaneRecords(mesh, flux, grid.shape, nx_per, metadata=flux_meta, flux=True,
                window_from_state=not sim._uses_nonuniform_mesh)
        self.monitor = _host_arrays(monitor)
        if self.monitor is not None:
            self.layouts["moments"] = MomentRecords(mesh, self.monitor, nx_per, field_dtype)
        if snapshot is not None:
            self.layouts["snapshots"] = SnapshotRecords(mesh, grid, nx_per, snapshot, n_steps, field_dtype)

    def initial(self):
        return {kind: layout.initial() for kind, layout in self.layouts.items()}

    def prepare(self, state, *, ranks):
        return self.layouts["moments"].prepare(state, ranks=ranks) if "moments" in self.layouts else None

    def operands(self):
        operands = {"moments": self.layouts["moments"].operands()} if "moments" in self.layouts else {}
        if "flux" in self.layouts and self.layouts["flux"].normal_weights:
            operands["flux"] = self.layouts["flux"].operands()
        return operands

    def update(self, buffer, state, dt, step, *, ranks, previous, operands, materials):
        if "moments" in operands:
            from rfx.measurement.current_moments import wire_mu
            mu = wire_mu(materials)
            if mu is not None:
                operands = dict(operands, moments=dict(operands["moments"], mu=mu))
        return {kind: layout.update(buffer[kind], state, dt, step, ranks=ranks,
                                    **({"previous": previous, "operands": operands[kind]} if kind == "moments" else
                                       {"operands": operands[kind]} if kind in operands else {}))
                for kind, layout in self.layouts.items()}

    def assemble(self, buffers, *, multi_process):
        values = {}
        for kind, layout in self.layouts.items():
            buffer = buffers[kind]
            if multi_process:
                from jax.experimental import multihost_utils
                buffer = multihost_utils.process_allgather(buffer, tiled=True)
            values[kind] = (layout.assemble(buffer, multi_process=True) if multi_process
                            else layout.assemble(buffer))
        result = dict(ntff_box=self.ntff_box, ntff_data=values.get("ntff"),
                      current_moment_data=values.get("moments"), current_moment_monitor=self.monitor)
        if "planes" in values:
            result["dft_planes"] = {e.name: p for e, p in zip(self.sim._dft_planes, values["planes"])}
        if "time_planes" in values:
            from rfx.measurement.plane_records import named_plane_records
            result["dft_time_records"] = named_plane_records(self.sim, values["time_planes"])
        if "flux" in values:
            result["flux_monitors"] = {e.name: m for e, m in zip(self.sim._flux_monitors, values["flux"])}
        if "snapshots" in values:
            result.update(snapshots=values["snapshots"], snapshot_axes=self.layouts["snapshots"].axes)
        return result
