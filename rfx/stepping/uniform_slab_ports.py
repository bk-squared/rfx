"""Uniform main-record ports: owner-local samples and in-loop spectra."""
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from rfx.core.yee import FDTDState
from rfx.measurement.port_records import pack_port_records
from rfx.measurement.port_sampler import (
    pre_injection_samples, ref_dft_update, wire_dft_update, lumped_dft_update,
    stack_samples,
)
from rfx.measurement.projector import plan_tables, project
from rfx.measurement.time_records import from_owners
from rfx.stepping.rank import rank_shard_map
from rfx.stepping.slab import place
from rfx.stepping.slab_measurements import cut_probe_table, sum_partials, local_table, table_metadata


_STATE_SPEC = FDTDState(*(P('x'),) * 6, step=P())


class UniformPortPlan:
    """Canonical port tables and result metadata shared by both slab loops."""

    def __init__(self, grid, entries, specs, boundary, dtype, freqs, sources=None):
        """The attached plan's owners and table arrive by use_plan_tables.

        ``sources`` are the ports' source voltages, None for an undriven port.
        """
        from rfx._internal._uniform_specs import WirePortSParamSpec, LumpedPortSParamSpec
        self.specs = tuple(specs)
        self.dt = grid.dt
        self.owners = self.table = None
        self.metadata = []
        if freqs is not None:
            bins = jnp.asarray(freqs, dtype=jnp.float32)
            for pe, spec, source in zip(entries, specs, sources or (None,) * len(specs), strict=True):
                _, cells, kind, mid, _ = spec
                self.metadata.append(
                    WirePortSParamSpec(*mid, pe.component, bins, pe.impedance, cells, pe.excite, source)
                    if kind == 'wire' else
                    LumpedPortSParamSpec(*mid, pe.component, bins, pe.impedance, pe.excite, source))

    def use_plan_tables(self, owners, table):
        """Take the attached plan's port owners and completed-field table."""
        self.owners, self.table = tuple(owners), table

    def assemble(self, final, *, multi_process=False):
        if self.owners is None:
            raise RuntimeError('UniformPortPlan.assemble before use_plan_tables: '
                               'the port owners come from the attached measurement plan')
        if multi_process and final:
            from jax.experimental import multihost_utils
            final = multihost_utils.process_allgather(final, tiled=True)
        accs = final.get('wire_sparam_accs', ()) + final.get('lumped_sparam_accs', ())
        wire, lumped = pack_port_records(
            [s[2] for s in self.specs] if self.metadata else (), accs, self.metadata)
        return dict(wire_port_sparams=wire, lumped_port_sparams=lumped,
                    sparam_time_records=from_owners(final.get('sparam_time_records', ()), self.owners))


class UniformSlabPorts(UniformPortPlan):
    """Small P('x') payloads for the retained closed-box TFSF loop."""

    def __init__(self, grid, entries, specs, boundary, layout, mesh, n_steps,
                 dtype, freqs, *, measurement, record_vref=True):
        """Record ports only; every probe owner of the plan is skipped."""
        super().__init__(grid, entries, specs, boundary, dtype, freqs)
        n_probes = sum(o.kind in ('probe', 'identification') for o in measurement.owners)
        tables = plan_tables(measurement, n_probes=n_probes, port_specs=self.specs, dtype=dtype)
        self.use_plan_tables(tables['port_owners'], tables['port_table'])
        self.mesh, self.record_vref = mesh, record_vref
        self.payload = cut_probe_table(self.table, layout, mesh) if specs else ()
        self.table = table_metadata(self.table)
        initial = {}
        if specs:
            initial['sparam_time_records'] = tuple(jnp.zeros(
                (n_steps, 4 if s[2] == 'wire' else 3), dtype=dtype) for s in specs)
        for kind, count in (('wire', 5), ('lumped', 3)):
            metas = [m for m, s in zip(self.metadata, specs) if s[2] == kind]
            if metas:
                initial[kind + '_sparam_accs'] = tuple(tuple(jnp.zeros(
                    len(m.freqs), dtype=jnp.result_type(jnp.complex64, jnp.float64))
                    for _ in range(count)) for m in metas)
        self.initial = jax.tree.map(lambda a: place(
            jnp.broadcast_to(a, (layout.n_devices,) + a.shape), NamedSharding(mesh, P('x'))), initial)

    def local_table(self, payload):
        return local_table(self.table, payload)

    def references(self, state, payload, *, ranks):
        if not self.specs:
            return ()
        def local(st, data, *, rank):
            refs = pre_injection_samples(st, self.specs, None, table=self.local_table(data))
            return tuple(a[None] for a in refs)
        return rank_shard_map(local, mesh=self.mesh, in_specs=(_STATE_SPEC, P('x')),
                              out_specs=P('x'))(ranks, state, payload)

    def update(self, carry, state, refs, step, payload, *, ranks):
        """This interface accumulates directly; Simulation.run() and
        Simulation.forward() use compensated accumulation.
        """
        if not self.specs:
            return carry
        def local(values, st, references, index, data, *, rank):
            values, references = jax.tree.map(lambda a: a[0], (values, references))
            physical = project(st, self.local_table(data))
            recorded_refs = references if self.record_vref else tuple(jnp.zeros_like(a) for a in references)
            samples = stack_samples(physical, self.specs, recorded_refs)
            result = {'sparam_time_records': tuple(record.at[index].set(sample)
                      for record, sample in zip(values['sparam_time_records'], samples, strict=True))}
            offsets = dict(wire=0, lumped=0)
            channel = 0
            for meta, spec, ref in zip(self.metadata, self.specs, references):
                kind = spec[2]
                key = kind + '_sparam_accs'
                acc = values[key][offsets[kind]]
                reference, phase = ref_dft_update(acc[-1], ref, index, meta.freqs, self.dt)
                width = 3 if kind == 'wire' else 2
                update = wire_dft_update if kind == 'wire' else lumped_dft_update
                result.setdefault(key, []).append((*update(
                    acc, physical[channel:channel + width], index, meta.freqs, self.dt, phase), reference))
                offsets[kind] += 1
                channel += width
            result = {k: tuple(v) for k, v in result.items()}
            return jax.tree.map(lambda a: a[None], result)
        return rank_shard_map(local, mesh=self.mesh,
                              in_specs=(P('x'), _STATE_SPEC, P('x'), P(), P('x')),
                              out_specs=P('x'))(ranks, carry, state, refs, step, payload)

    def reduce(self, final, *, ranks):
        return sum_partials(final, self.mesh, ranks)
