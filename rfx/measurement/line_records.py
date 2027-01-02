"""Microstrip line voltages and loop currents of the record check, one number per channel and step."""
import jax
import jax.numpy as jnp

from .projector import line_owners, project


def init_line_records(carry, plan, n_steps):
    channels = sum(len(owner.channels) for owner in line_owners(plan))
    if not channels:
        return
    from rfx.model.host_assembly import commit_to_device, target_device_scope
    with target_device_scope(carry) as target:
        carry['msl_time_records'] = commit_to_device(jnp.zeros(
            (n_steps, channels), dtype=jnp.result_type(carry['fdtd'].ex.dtype, jnp.float32)), target)


def update_line_records(carry, state, step, table):
    """Sample every channel from the completed step; a record check carries no derivative."""
    samples = jax.lax.stop_gradient(project(state, table))
    return dict(msl_time_records=carry['msl_time_records'].at[step].set(samples))


def line_records(carry, plan, n_steps=None):
    """One named record per microstrip port."""
    from .time_records import from_owners
    if 'msl_time_records' not in carry:
        return ()
    owners = line_owners(plan)
    samples, records, start = carry['msl_time_records'], [], 0
    for owner in owners:
        records.append(samples[:, start:start + len(owner.channels)])
        start += len(owner.channels)
    return from_owners(records, owners, n_steps)
