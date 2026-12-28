"""Final fields and field frames of a several-device run, returned as one copy."""
from functools import lru_cache

import jax
import numpy as np
from jax.sharding import PartitionSpec as P

from rfx.backend import host_cpu_device
from rfx.stepping.rank import mesh_ranks, rank_shard_map


def gather_final_field(sharded_arr, n_devices, nx_local, ghost, pad_x, nx):
    """Return one whole final field without a whole copy on every device.

    An x count that the device count divides stays split over the devices.
    JAX has no uneven split, so trimming a padded field on the devices leaves
    a whole copy on each. Such a field is joined in host memory and returned
    on the CPU device, uncommitted, so that it combines with results held on
    the run's devices. A traced field, a field gathered from several processes
    and a session without a CPU backend keep ``unstack_and_gather``.
    """
    from rfx.runners._distributed_common import unstack_and_gather
    def on_devices():
        return unstack_and_gather(sharded_arr, n_devices, nx_local, ghost, pad_x, nx)

    if (pad_x <= 0 or isinstance(sharded_arr, jax.core.Tracer) or not isinstance(sharded_arr, jax.Array)
            or not sharded_arr.is_fully_addressable):
        return on_devices()
    slabs = {}
    for shard in sharded_arr.addressable_shards:
        low, high, _ = shard.index[0].indices(sharded_arr.shape[0])
        slabs[low] = (high - low, shard)
    if sorted(slabs) != [rank * nx_local for rank in range(n_devices)] or any(
            size != nx_local or shard.data.shape[1:] != sharded_arr.shape[1:]
            for size, shard in slabs.values()):
        return on_devices()
    try:
        host = host_cpu_device()
    except RuntimeError:
        return on_devices()
    owned = nx_local - 2 * ghost
    whole = np.empty((nx,) + sharded_arr.shape[1:], dtype=sharded_arr.dtype)
    for rank in range(n_devices):
        start, stop = rank * owned, min((rank + 1) * owned, nx)
        if stop > start:
            whole[start:stop] = np.asarray(slabs[rank * nx_local][1].data)[ghost:ghost + stop - start]
    with jax.default_device(host):
        return jax.device_put(whole)


@lru_cache(maxsize=64)
def _split_program(mesh):
    """Relabel each device's history as its x share, in the history's own memory."""
    def own(local, *, rank):
        return local[0]
    split = rank_shard_map(own, mesh=mesh, in_specs=P("x"), out_specs=P(None, "x"), check_rep=False)
    return jax.jit(lambda ranks, history: split(ranks, history), donate_argnums=(1,))


def gather_frames(history, mesh, nx):
    """Return the frames of one component, axes (frame, x, y, z), as one copy.

    ``history`` has axes (device, frame, own x, y, z) and one shard per device.
    When the device count divides ``nx``, each device keeps its own x cells of
    the returned array, in the memory of the history. Otherwise the shares are
    joined in host memory and returned on the CPU device, uncommitted. An
    untraced ``history`` is deleted in both cases. None: an uneven history that
    is traced, spans several processes or finds no CPU backend; it is kept, and
    the caller joins it.
    """
    devices, frames, owned = history.shape[:3]
    if nx == devices * owned:
        return _split_program(mesh)(mesh_ranks(mesh), history)
    if isinstance(history, jax.core.Tracer) or not history.is_fully_addressable:
        return None
    try:
        host = host_cpu_device()
    except RuntimeError:
        return None
    whole = np.empty((frames, nx) + history.shape[3:], dtype=history.dtype)
    for shard in history.addressable_shards:
        rank = shard.index[0].indices(devices)[0]
        start, stop = rank * owned, min((rank + 1) * owned, nx)
        if stop > start:
            whole[:, start:stop] = np.asarray(shard.data)[0, :, :stop - start]
    history.delete()
    with jax.default_device(host):
        return jax.device_put(whole)
