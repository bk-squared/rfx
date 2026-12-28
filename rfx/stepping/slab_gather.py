"""The final fields of a several-device run, joined into one copy."""

import jax
import numpy as np

from rfx.backend import host_cpu_device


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
