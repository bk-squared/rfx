"""Select material volumes and transfer a latent between realized design grids."""

import jax.numpy as jnp
import numpy as np

from rfx._traced_refusal import TracedStructureRefusal
from rfx.core.jax_utils import is_tracer
from rfx.geometry.rasterize_grid import (
    centres_from_nonuniform_grid,
    centres_from_uniform_grid,
    unpadded_high_walls,
)


def material_shape(grid, starts, shape):
    """Remove an unpadded high-wall slot only when the design includes it."""
    counts = list(shape)
    for axis, wall in enumerate(unpadded_high_walls(grid)):
        n = grid.shape[axis]
        if wall and n > 1 and starts[axis] + counts[axis] == n:
            counts[axis] -= 1
            if not counts[axis]:
                raise ValueError(
                    f"Design contains no material cell along {'xyz'[axis]}. "
                    f"Move the lower corner inside the high {'xyz'[axis]} wall."
                )
    return tuple(counts)


def design_centres(grid, starts, shape):
    """Physical centres in metres, following the unwrapped design interval."""
    counts = material_shape(grid, starts, shape)
    centres = (centres_from_nonuniform_grid(grid) if hasattr(grid, "dx_arr")
               else centres_from_uniform_grid(grid))
    axes = []
    for axis, line in enumerate(centres[:3]):
        if is_tracer(line):
            raise TracedStructureRefusal(
                f"progressive_optimize needs concrete {'xyz'[axis]} cell centres "
                "between stages. Supply fixed mesh profiles for the schedule."
            )
        indices = starts[axis] + np.arange(counts[axis])
        line = np.asarray(line, dtype=np.float64)
        if "xyz"[axis] in grid.periodic_axes:
            turns, indices = np.divmod(indices, len(line))
            axes.append(line[indices] + turns * grid.domain[axis])
        else:
            axes.append(line[indices])
    return tuple(axes)


def _interpolate_axis(values, axis, source, target, method):
    """Bracket physical coordinates once per axis. Keep the volume on device."""
    if np.array_equal(source, target):
        return values
    if len(source) == 1:
        return jnp.repeat(values, len(target), axis=axis)
    x = np.clip(target, source[0], source[-1])
    i = np.clip(np.searchsorted(source, x, side="right") - 1, 0, len(source) - 2)
    j = i + 1
    width = source[j] - source[i]
    t = (x - source[i]) / width

    def take(indices):
        return jnp.take(values, indices, axis=axis, mode="clip")

    def weight(w):
        shape = [1, 1, 1]
        shape[axis] = len(target)
        return jnp.asarray(w, dtype=values.dtype).reshape(shape)

    if method == "nearest":
        return take(np.where(t < .5, i, j))
    if method in ("lanczos3", "lanczos5"):
        radius = int(method[-1])
        offsets = np.arange(1 - radius, radius + 1)[:, None]
        indices = i + offsets
        distance = t - offsets
        kernel = np.sinc(distance) * np.sinc(distance / radius)
        kernel[(indices < 0) | (indices >= len(source))] = 0.
        exact = (t == 0) | (t == 1)
        kernel[:, exact] = distance[:, exact] == 0
        kernel /= kernel.sum(axis=0)
        return sum(weight(w) * take(k) for k, w in zip(indices, kernel))
    left, right = take(i), take(j)
    if method == "linear" or len(source) == 2:
        return weight(1 - t) * left + weight(t) * right

    before = np.maximum(i - 1, 0)
    after = np.minimum(j + 1, len(source) - 1)
    h = t**2 * (3 - 2*t)
    slope_i = t * (1 - t)**2 * width / (source[j] - source[before])
    slope_j = t**2 * (1 - t) * width / (source[after] - source[i])
    return (weight(1 - h) * left + weight(h) * right
            + weight(slope_i) * (right - take(before))
            - weight(slope_j) * (take(after) - left))


def transfer_latent(latent, source, target, target_shape, method):
    """Interpolate in physical space, then restore only the target wall slots."""
    method = getattr(method, "name", method).lower()
    if method in ("bilinear", "trilinear", "triangle"):
        method = "linear"
    if method in ("bicubic", "tricubic"):
        method = "cubic"
    if method not in ("linear", "nearest", "cubic", "lanczos3", "lanczos5"):
        raise ValueError(f"Unsupported progressive interpolation method {method!r}")
    values = latent[tuple(slice(len(line)) for line in source)]
    for axis, (old, new) in enumerate(zip(source, target)):
        values = _interpolate_axis(values, axis, old, new, method)
    if values.shape != target_shape:
        pads = tuple((0, n - m) for n, m in zip(target_shape, values.shape))
        values = jnp.pad(values, pads, mode="edge")
    return values
