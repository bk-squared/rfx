"""Placement and exchanges around the canonical graded step; no field arithmetic."""
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from rfx._host_limits import check_map_count
from rfx.core.yee import FDTDState
from rfx.stepping.graded import make_graded_step
from rfx.stepping.rank import rank_shard_map
from rfx.stepping.remat import segmented_scan
from rfx.stepping.sequence import HookPoint
from rfx.stepping.slab import cut, cut_pole_coeffs, cut_poles, place, material_kind
from rfx.stepping.slab_measurements import _nodes, cut_probe_table, local_table, table_metadata


def select_step(*, cpml=False, debye=False, lorentz=False, ports=False,
                dft=False, flux=False, ntff=False, pmc=False, periodic_x=False,
                point_sources=True, point_probes=True, pec=True):
    """Wrap graded PEC and CPML, including Debye/Lorentz pole media."""
    kind = "wrapped" if (pec and point_sources and point_probes and not any((
        dft, flux, ntff, pmc, periodic_x))) else "legacy"
    if ports and kind != 'wrapped':
        raise NotImplementedError('Graded multi-device ports require the wrapped step; PMC and periodic x are not supported.')
    return kind


def record_step_kind(grid, debye_spec, lorentz_spec, boundary_spec, *, ports=False):
    """Record the runner's choice before any slab operands are staged."""
    if grid.step_kind is not None:
        return grid
    return grid._replace(step_kind=select_step(
        cpml=bool(grid.cpml_layers), debye=debye_spec is not None,
        lorentz=lorentz_spec is not None, pmc=bool(boundary_spec.pmc_faces()), ports=ports))


def runner_step_kind(grid, *, sheet=None, **flags):
    """The step a direct runner call takes: the one the grid recorded, else the decision from flags.

    The legacy step has no sheet operator, so a surface-impedance sheet
    context is refused here, where the legacy kind is chosen, before any step.
    """
    step_kind = grid.step_kind
    if step_kind is None:
        step_kind = select_step(**flags)
    if flags.get('ports') and step_kind != 'wrapped':
        raise NotImplementedError('Graded multi-device ports require the wrapped step; PMC and periodic x are not supported.')
    if step_kind != 'wrapped':
        from rfx.materials.thin_conductor import refuse_f0_sheets
        refuse_f0_sheets((), "graded multi-device legacy step", context=sheet)
    return step_kind


def _place(value, mesh):
    return place(value, NamedSharding(mesh, P('x')))


def cut_drives(drives, layout, mesh, *, waveforms, per_rank=False):
    """Select canonical drive rows and their stored samples; never rescale them.

    ``waveforms`` is the replicated ``(n_steps, n_src)`` table, or with
    ``per_rank=True`` the slab-built ``(n_steps, n_devices * n_src)`` table on
    ``P(None, 'x')`` whose rank block is zero for sources that rank does not own.
    """
    routed = {component: _nodes(indices, layout)
              for component, indices in drives.nodes.items()}
    wave_rows = []
    for rank in range(layout.n_devices):
        ids = [np.asarray(drives.wave_id[c])[selected[rank, valid[rank]]]
               for c, (_, selected, valid) in routed.items()]
        wave_rows.append(np.unique(np.concatenate(ids)).astype(np.int32)
                         if ids else np.empty(0, np.int32))
    width = max(map(len, wave_rows), default=0)
    selected_waves = np.zeros((layout.n_devices, width), np.int32)
    wave_valid = np.zeros_like(selected_waves, dtype=bool)
    nodes, coef, wave_id, owner = {}, {}, {}, {}
    for rank, rows in enumerate(wave_rows):
        selected_waves[rank, :len(rows)] = rows
        wave_valid[rank, :len(rows)] = True
    for component, (local, ids, valid) in routed.items():
        nodes[component] = tuple(_place(local[:, axis], mesh) for axis in range(3))
        coef[component] = _place(jnp.where(valid, drives.coef[component][ids], 0), mesh)
        local_waves = np.zeros_like(ids)
        for rank, rows in enumerate(wave_rows):
            local_waves[rank, valid[rank]] = np.searchsorted(
                rows, np.asarray(drives.wave_id[component])[ids[rank, valid[rank]]])
        wave_id[component] = _place(local_waves, mesh)
        owner[component] = _place(drives.owner[component][ids], mesh)
    if per_rank:
        n_src = sum(len(a) for a in drives.wave_id.values())
        if waveforms.shape[1] != layout.n_devices * n_src:
            raise ValueError(f'per-rank drive table has {waveforms.shape[1]} columns; '
                             f'expected n_devices * n_src = {layout.n_devices} * {n_src}')
        readers = {}
        for rank, rows in enumerate(wave_rows):
            for wave in rows.tolist():
                readers.setdefault(wave, []).append(rank)
        shared = {wave: ranks for wave, ranks in readers.items() if len(ranks) > 1}
        if shared:
            raise ValueError(f'per-rank drive table: waves read on several ranks {shared}; '
                             'each rank block holds only the sources it owns')
    if per_rank and layout.n_devices > 1 and n_src > 0:
        if (not isinstance(waveforms, jax.core.Tracer)
                and getattr(waveforms, 'is_fully_addressable', True)):
            table = np.asarray(waveforms)
            samples = np.zeros((table.shape[0], layout.n_devices, width), table.dtype)
            for rank in range(layout.n_devices):
                block = table[:, rank * n_src:(rank + 1) * n_src]
                samples[:, rank, :] = np.where(
                    wave_valid[rank], block[:, selected_waves[rank]], 0)
        else:
            @partial(jax.shard_map, mesh=mesh,
                     in_specs=(P(None, 'x'), P('x'), P('x')),
                     out_specs=P(None, 'x'), check_vma=False)
            def select(local, ids, valid):
                return jnp.where(valid[None], local[:, ids], jnp.zeros((), local.dtype))
            samples = select(waveforms, _place(selected_waves, mesh), _place(wave_valid, mesh))
    else:
        samples = jnp.where(wave_valid[None, :, :], waveforms[:, selected_waves],
                            jnp.zeros((), waveforms.dtype))
    samples = place(samples, NamedSharding(mesh, P(None, 'x')))
    return drives._replace(nodes=nodes, coef=coef, wave_id=wave_id, owner=owner, waves=samples)


def split(invariants, carry, layout, mesh, *, waveforms, dt=None, staged=False):
    """Route nodes and cut spatial operands unless already staged per slab.

    Material-component increments use zero padding even for permittivity and permeability."""
    tags = dict(inv_dx='inv_dx', inv_dx_h='inv_dx_h', dx_arr='width',
                pec_edge_masks='pec_edge', pec_static_edge_masks='pec_edge',
                pec_occupancy='pec_occupancy')
    result = {}
    for key, value in invariants.items():
        if staged and key not in ('drives', 'probe_table', 'port_table'):
            result[key] = value
        elif key in tags:
            result[key] = cut(value, layout, tags[key], mesh=mesh)
        elif key == 'e_loss' and value is not None:
            eps, sigma, inverse = value
            result[key] = (cut(eps, layout, 'eps_r', mesh=mesh),
                           cut(sigma, layout, 'sigma', mesh=mesh))
            assert inverse is False, 'graded CPML loss uses relative epsilon'
        elif key == 'cpml_inv_eps_r':
            result[key] = cut(value, layout, 'eps_r', mesh=mesh)
        elif key == 'materials':
            fields = {}
            for name, field in zip(value._fields, value):
                if name == 'components':
                    def cut_component(path, a):
                        if np.ndim(a) != 3 or np.shape(a)[0] != layout.nx:
                            return a
                        kind = material_kind(path, prefix='materials.components')
                        return cut(a, layout, kind, mesh=mesh)
                    fields[name] = None if field is None else jax.tree_util.tree_map_with_path(
                        cut_component, field)
                elif name == 'edge_keep':
                    fields[name] = cut(field, layout, 'edge_keep', mesh=mesh)
                else:
                    kind = name if name in ('eps_r', 'sigma', 'mu_r') else 'lumped'
                    fields[name] = jax.tree.map(
                        lambda a, kind=kind: a if np.ndim(a) == 0 else cut(a, layout, kind, mesh=mesh),
                        field)
            result[key] = type(value)(**fields)
        elif key in ('debye_coeffs', 'lorentz_coeffs'):
            result[key] = cut_pole_coeffs(value, layout, key.removesuffix('_coeffs'),
                                          dt=dt, mesh=mesh)
        elif key == 'drives':
            result[key] = cut_drives(value, layout, mesh, waveforms=waveforms)
        elif key in ('probe_table', 'port_table'):
            result[key] = cut_probe_table(value, layout, mesh)
        elif value is None:
            result[key] = None
        else:
            raise ValueError(f'unsupported wrapped invariant: {key}')
    result['owns_x'] = {face: _place(np.asarray([pair[side] for pair in layout.faces]), mesh)
                        for side, face in enumerate(('x_lo', 'x_hi'))}
    state = carry['fdtd']
    if staged:
        return result, carry
    local = {name: cut(getattr(state, name), layout, 'state', mesh=mesh)
             for name in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')}
    local_carry = {'fdtd': FDTDState(**local, step=state.step)}
    if 'cpml' in carry:
        local_carry['cpml'] = cut(carry['cpml'], layout, 'cpml_psi', mesh=mesh)
    for family in ('debye', 'lorentz'):
        if family in carry:
            local_carry[family] = cut_poles(carry[family], layout, family + '_state', mesh=mesh)
    for key in ('wire_sparams', '_graded_sparam_comp', 'sparam_time_records'):
        if key in carry:
            local_carry[key] = jax.tree.map(lambda a: _place(
                jnp.broadcast_to(a, (layout.n_devices,) + a.shape), mesh), carry[key])
    return result, local_carry


def wrap(step, layout, mesh, *, table, port_table=None):
    """Execute the supplied graded step on each slab, attaching two copies."""
    from rfx.runners.distributed_nu import _exchange_h_ghosts_nu, _exchange_e_ghosts_nu
    table, port_table = table_metadata(table), table_metadata(port_table)
    context = replace(step.context, x_face_frame={'x': (
        layout.ghost_width, layout.ghost_width + layout.nx_per_rank - layout.pad_x)})

    def local(carry, xs, invariants, *, rank):
        local_context = replace(context, slab_rlc=(layout, rank))
        if context.use_lumped_rlc:
            carry = dict(carry, rlc_states=jax.tree.map(lambda a: a[0], carry['rlc_states']))
        def h(frame):
            frame.st = _exchange_h_ghosts_nu(frame.st, mesh, layout.n_devices, ranks=rank, local=True)

        def e(frame):
            frame.st = _exchange_e_ghosts_nu(frame.st, mesh, layout.n_devices, ranks=rank, local=True)

        xs = (xs[0], xs[1][0])
        inputs = dict(invariants)
        if 'mesh_metrics' in inputs:
            metrics = jax.tree.map(lambda a: a[0], inputs.pop('mesh_metrics'))
            local_context = replace(local_context, **metrics)
        if inputs.get('e_loss') is not None:
            inputs['e_loss'] = (*inputs['e_loss'], False)
        inputs['drives'] = jax.tree.map(lambda a: a[0], inputs['drives'])
        inputs['probe_table'] = local_table(table, inputs['probe_table'])
        if port_table is not None:
            inputs['port_table'] = local_table(port_table, inputs['port_table'])
            carry = dict(carry)
            for key in ('wire_sparams', '_graded_sparam_comp', 'sparam_time_records'):
                if key in carry:
                    carry[key] = jax.tree.map(lambda a: a[0], carry[key])
        inputs['owns_x'] = jax.tree.map(lambda a: a[0], inputs['owns_x'])
        advance = make_graded_step(local_context, hooks={HookPoint.AFTER_H: (h,), HookPoint.STEP_END: (e,)})
        from rfx._internal import _realized
        if _realized.ACTIVE is None:
            carry, record = advance(carry, xs, inputs)
        else:
            start = rank * layout.nx_per_rank
            with _realized.owned(start, jnp.minimum(layout.nx_per_rank, layout.nx - start)):
                carry, record = advance(carry, xs, inputs)
        if port_table is not None:
            for key in ('wire_sparams', '_graded_sparam_comp', 'sparam_time_records'):
                if key in carry:
                    carry[key] = jax.tree.map(lambda a: a[None], carry[key])
        if context.use_lumped_rlc:
            carry['rlc_states'] = jax.tree.map(lambda a: a[None], carry['rlc_states'])
        return carry, jax.lax.psum(record, 'x')

    def mapped(carry, xs, invariants, *, ranks):
        specs = jax.tree.map(lambda a: P() if np.ndim(a) == 0 else P('x'), invariants)
        carry_spec = jax.tree.map(lambda a: P() if np.ndim(a) == 0 else P('x'), carry)
        return rank_shard_map(local, mesh=mesh,
            in_specs=(carry_spec, (P(), P('x')), specs),
            out_specs=(carry_spec, P()), check_rep=False)(ranks, carry, xs, invariants)
    return mapped


def reduce(records, state, layout, *, gather=True):
    """Records arrive summed over devices in wrap; retain only owned field rows."""
    from rfx.stepping.slab_gather import gather_final_field
    fields = None
    if gather:
        fields = state._replace(**{name: gather_final_field(getattr(state, name),
            layout.n_devices, layout.nx_local, layout.ghost_width, layout.pad_x, layout.nx)
            for name in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')})
    return records, fields


def run_steps(carry, invariants, waves, ranks, advance, *, n_steps, n_warmup, checkpoint_every,
              compile_loop=jax.jit, scan_loop=jax.lax.scan, owned_start=False):
    """Drive canonical slab steps, including warmup and checkpoint segments.

    An untraced loop writes into the starting record arrays, which are deleted.
    ``owned_start`` extends that to the starting E, H and absorber arrays. Pass it
    only where each of them has its own buffers and no caller keeps one. The graded
    path starts all six fields from one array.
    """
    check_map_count()
    from rfx.core.jax_utils import _REGION
    owned, carry = {}, dict(carry)
    if 'records' in carry:
        owned['records'] = carry.pop('records')
    if owned_start:
        owned['fields'] = tuple(carry['fdtd'][:6])
        if 'cpml' in carry:
            owned['cpml'] = carry.pop('cpml')
        carry['fdtd'] = carry['fdtd']._replace(**dict.fromkeys(carry['fdtd']._fields[:6]))
    if owned and _REGION.get() is None and not any(
            isinstance(a, jax.core.Tracer) for a in jax.tree.leaves((carry, invariants, waves, ranks, owned))):
        compile_loop = partial(compile_loop, donate_argnums=(4,))

    @compile_loop
    def run_fn(carry, invariants, waves, ranks, owned):
        carry = {**carry, **{key: value for key, value in owned.items() if key != 'fields'}}
        if 'fields' in owned:
            state = carry['fdtd']
            carry['fdtd'] = state._replace(**dict(zip(state._fields[:6], owned['fields'])))
        step = partial(advance, invariants=invariants, ranks=ranks)
        xs = (jnp.arange(n_steps, dtype=jnp.int32), waves)
        warm = None
        if n_warmup:
            carry, warm = scan_loop(step, carry, jax.tree.map(lambda a: a[:n_warmup], xs))
            carry, warm = jax.tree.map(jax.lax.stop_gradient, (carry, warm))
        xs = jax.tree.map(lambda a: a[n_warmup:], xs)
        carry, records = segmented_scan(step, carry, xs, checkpoint_every, scan=scan_loop)
        if warm is not None:
            records = jnp.concatenate((warm, records))
        return carry, records

    from rfx.stepping.sharded import recorded_sharded_call
    return recorded_sharded_call(run_fn, carry, invariants, waves, ranks, owned)


def validate_scan_controls(n_steps, n_warmup, checkpoint_every, *, path="slab_wrap"):
    """Validate warmup and checkpoint controls before selecting a runner."""
    if isinstance(checkpoint_every, tuple):
        raise NotImplementedError(f"{path}: checkpoint_every tuples are not supported")
    if n_warmup < 0:
        raise ValueError(f"n_warmup must be >= 0; got {n_warmup}")
    if n_warmup >= n_steps:
        raise ValueError(
            f"n_warmup ({n_warmup}) must be < n_steps ({n_steps})"
        )
    if checkpoint_every is not None and int(checkpoint_every) <= 0:
        raise ValueError(
            f"checkpoint_every must be a positive int or None; "
            f"got {checkpoint_every}"
        )
