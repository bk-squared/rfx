"""Owned surface records for the uniform distributed run lane.

Each rank packs its six face parts and six compensations. A shard has room
for the largest owner's record (zero tail padding only), independent of time.
The global face record is allocated only when assembling the result.
"""
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from rfx.runners._rank import rank_shard_map
from rfx.stepping.slab import place
from rfx.stepping.record_join import join_owned, packed_pieces, record_bytes
from jax.sharding import NamedSharding, PartitionSpec as P

from rfx.measurement.farfield import (NTFFData, _ntff_record, _ntff_step, init_ntff_data,
                          ntff_accum_dtype, _require_face_centre_margin)


class SlabNTFF:
    """Static ownership/layout and shared-arithmetic scan adapter."""

    def __init__(self, box, shape, nx_per, mesh, field_dtype):
        _require_face_centre_margin(box, shape)
        self.box, self.mesh = box, mesh
        self.n_devices = mesh.size
        self.dtype = ntff_accum_dtype(field_dtype)
        self.parts = []
        nf, nj, nk = len(box.freqs), box.j_hi - box.j_lo, box.k_hi - box.k_lo
        for rank in range(self.n_devices):
            start = rank * nx_per
            lo = min(box.i_hi, max(box.i_lo, start))
            hi = max(lo, min(box.i_hi, start + nx_per))
            faces = tuple(index // nx_per == rank for index in (box.i_lo, box.i_hi))
            shapes = [(nf, nj if owned else 0, nk, 4) for owned in faces]
            shapes += [(nf, hi - lo, nk, 4)] * 2 + [(nf, hi - lo, nj, 4)] * 2
            shapes *= 2
            sizes = [int(np.prod(shape)) for shape in shapes]
            self.parts.append((lo, hi, faces, start - 1, shapes, sizes))
        self.capacity = max(sum(part[-1]) for part in self.parts)

        self.weights = None

    def prepare_witness(self, sim, grid, n_steps, field_dtype, materials, debye, lorentz):
        from rfx.errors import RfxRefusal
        from rfx.measurement.ntff_witness import prepare_for_run
        from rfx.runners.ntff_identification import identification_settings

        if materials is None or any(d.process_index != jax.process_index() for d in self.mesh.devices.flat):
            raise RfxRefusal("ntff:witness-lane: concrete materials on one process required")
        samples = [entry.waveform(jnp.zeros(())) for entry in (*sim._ports, *sim._msl_ports) if callable(entry.waveform)]
        if any(isinstance(a, jax.core.Tracer) for a in jax.tree.leaves((materials, debye, lorentz, samples))):
            raise RfxRefusal("ntff:witness-lane: concrete materials and waveforms required")
        from rfx.runners._slab_projection import FaceExchange
        self.exchange = FaceExchange(self.parts)
        box = prepare_for_run(sim, self.box, grid, n_steps, materials=materials, debye=debye,
                              lorentz=lorentz, smoothing=False, field_dtype=field_dtype,
                              slab_storage=(self.exchange.cells, self.exchange.width), **identification_settings())
        plan = box.witness
        nf, nd = len(plan.declaration.bins), len(plan.declaration.directions)
        self.weights = self.exchange.place_weights(plan.weights, self.mesh)
        self.steps = n_steps
        self.rows = (n_steps + self.n_devices - 1) // self.n_devices
        self.channel_shape = (self.rows * self.n_devices, nf, nd, 2)
        return box._replace(witness=replace(plan, weights=()))

    def initial(self):
        sharding = NamedSharding(self.mesh, P("x"))
        faces = place(jnp.zeros((self.n_devices, self.capacity), self.dtype), sharding)
        if self.weights is None:
            return faces
        return faces, jax.make_array_from_callback(self.channel_shape, sharding,
            lambda index: np.zeros((self.rows, *self.channel_shape[1:]), self.dtype))

    @staticmethod
    def unpack(buffer, shapes, sizes):
        offset = 0
        arrays = []
        for shape, size in zip(shapes, sizes):
            arrays.append(buffer[offset:offset + size].reshape(shape))
            offset += size
        return NTFFData(*arrays)

    def update(self, buffer, state, dt, step, *, ranks, operands=None):
        """Use the neighbouring Hx row at the right seam before projecting."""
        branches = []
        for owner, (lo, hi, faces, offset, shapes, sizes) in enumerate(self.parts):
            def branch(args, lo=lo, hi=hi, faces=faces, offset=offset,
                       shapes=shapes, sizes=sizes, owner=owner):
                local, fields, n = args
                data, samples = _ntff_step(self.unpack(local, shapes, sizes), fields, self.box,
                    dt, n, x_offset=offset, owned_x=(lo, hi), owned_x_faces=faces)
                updated = jnp.concatenate([a.ravel() for a in data])
                outgoing = None if operands is None else self.exchange.send(samples, owner)
                return jnp.pad(updated, (0, self.capacity - sum(sizes))), outgoing
            branches.append(branch)

        field_specs = state._replace(**{name: P("x") for name in
                                      ("ex", "ey", "ez", "hx", "hy", "hz")}, step=P())
        if self.weights is None:
            @partial(rank_shard_map, mesh=self.mesh, in_specs=(P("x"), field_specs, P()),
                     out_specs=P("x"))
            def update_local(local, fields, n, *, rank):
                return lax.switch(rank, branches, (local[0], fields, n))[0][None]
            return update_local(ranks, buffer, state, step)

        @partial(rank_shard_map, mesh=self.mesh,
                 in_specs=(P("x"), P("x"), field_specs, P(), P("x")),
                 out_specs=(P("x"), P("x")))
        def update_projected(local, channels, fields, n, packed, *, rank):
            faces, outgoing = lax.switch(rank, branches, (local[0], fields, n))
            joined = self.exchange.project(outgoing, packed[0], rank)
            index = n - rank * self.rows
            channels = channels.at[index].set(joined, mode="drop", wrap_negative_indices=False)
            return faces[None], channels
        return update_projected(ranks, *buffer, state, step, operands)

    def assemble(self, buffer, *, multi_process=False):
        """Reduce disjoint owned chunks; keep the gathered host path explicit."""
        if multi_process:
            return self._assemble_host(buffer)
        channels = None
        if self.weights is not None:
            buffer, padded = buffer
            channels = padded[:self.steps]
        template = jax.eval_shape(lambda: init_ntff_data(
            self.box, field_dtype=jnp.float64 if self.dtype == jnp.complex128 else jnp.float32))
        owners: list[list[list[tuple]]] = [[[] for _ in self.parts] for _ in template]
        arrays = list(template)
        for rank, (lo, hi, faces, _, shapes, sizes) in enumerate(self.parts):
            for index, (offset, shape) in enumerate(packed_pieces(shapes, sizes)):
                face = index % 6
                if face < 2 and not faces[face]:
                    continue
                start = 0 if face < 2 else lo - self.box.i_lo
                owners[index][rank].append((offset, shape, (0, start, 0, 0), shape))
                if face < 2:
                    arrays[index] = jax.ShapeDtypeStruct(shape, buffer.dtype)
        record_size = record_bytes(arrays)
        data = NTFFData(*(join_owned(buffer, pieces, a.shape, a.dtype, mesh=self.mesh,
                                    kind="ntff", record_size=record_size,
                                    x_axis=None if index % 6 < 2 else 1)
                          for index, (pieces, a) in enumerate(zip(owners, arrays))))

        return _ntff_record(channels, **data._asdict())

    def _assemble_host(self, buffer):
        """Place each cell once, preserving compensation; no spatial sum.
        Accept the gathered host array from the multi-process caller."""
        result = list(init_ntff_data(self.box, field_dtype=jnp.float64
                                    if self.dtype == jnp.complex128 else jnp.float32))
        if isinstance(buffer, (jax.Array, jax.core.Tracer)):
            buffer = place(buffer, NamedSharding(self.mesh, P()))
        for rank, (lo, hi, faces, _, shapes, sizes) in enumerate(self.parts):
            part = self.unpack(buffer[rank], shapes, sizes)
            for index, value in enumerate(part):
                face = index % 6
                if face < 2:
                    if faces[face]:
                        result[index] = value
                else:
                    result[index] = result[index].at[:, lo - self.box.i_lo:hi - self.box.i_lo].set(value)
        return NTFFData(*result)
