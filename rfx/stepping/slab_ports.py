"""Global port metadata and small per-slab partial measurements."""
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from rfx.stepping.slab import place


@dataclass(frozen=True)
class PortPlan:
    specs: tuple
    acc_indices: tuple
    wp_meta: list
    sp_freqs: object
    use_wire_ports: bool
    initial: dict
    _record_s: bool


def global_plan(sim, grid, specs, lane, freqs, compute_s_params):
    """Build all metric-dependent metadata once, on the global host grid."""
    from rfx.measurement.port_registration import graded_specs, graded_acc_indices, graded_accumulators
    if not specs:
        return None
    if lane == 'run_distributed_nu':
        from rfx.measurement.port_s_contract import passive_record_diagnostic
        if compute_s_params is False and not passive_record_diagnostic(sim):
            freqs = None
        elif freqs is None:
            from rfx.measurement.monitors import default_frequency_grid
            freqs = default_frequency_grid(sim._freq_max, 50, host=True)
    initial = {}
    bins, meta, use = graded_accumulators(specs, grid, freqs, initial)
    return PortPlan(graded_specs(specs), graded_acc_indices(specs), meta, bins, use, initial,
                    all(p.get('record_s', True) for p in specs))


def setup_ports(context, carry, invariants, plan, layout, mesh, n_steps, *,
                port_table, port_owners):
    """Broadcast only zero accumulators/records; never use slab indices as global.

    ``port_table`` and ``port_owners`` are the attached plan's, compiled once
    by the caller for ``plan.specs``.
    """
    from rfx.measurement.time_records import init_graded_records
    from rfx.stepping.graded import make_graded_step
    if plan is None:
        return context
    context = replace(context, port_record_specs=plan.specs,
        _record_port_s=plan._record_s,
        port_acc_indices=plan.acc_indices, wp_meta=plan.wp_meta,
        sp_freqs=None if plan.sp_freqs is None else place(plan.sp_freqs, NamedSharding(mesh, P())),
        use_wire_ports=plan.use_wire_ports)
    invariants['port_table'] = port_table
    initial = dict(plan.initial)
    if 'wire_sparams' in initial:
        initial['_graded_sparam_comp'] = jax.tree.map(jnp.zeros_like, initial['wire_sparams'])
    initial['fdtd'] = carry['fdtd']
    step: Any = make_graded_step(context)
    step.port_owners = port_owners
    init_graded_records(initial, n_steps, SimpleNamespace(step_fn_inv=step))
    for key in ('wire_sparams', '_graded_sparam_comp', 'sparam_time_records'):
        if key in initial:
            carry[key] = jax.tree.map(lambda a: place(
                jnp.broadcast_to(a, (layout.n_devices,) + a.shape), NamedSharding(mesh, P('x'))), initial[key])
    return context


from rfx.stepping.slab_measurements import sum_partials
