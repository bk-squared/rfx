"""Permittivity and conductivity of E edges that cut a lossy face, matched at one frequency.

With z = 1 / (s EPS_0) a lossy medium is eps + sigma z. At real s this is a positive
permittivity, so the lossless edge rule and its guards apply to it unchanged. Each edge is
fitted with eps(z) = e0 + b z + r z / (1 + c z) from the first-order pair (e0, b + r) and two
builds at real z. The real and imaginary parts at z = 1 / (j w EPS_0) are its permittivity
and conductivity. For two media on a face normal or parallel to the edge the law is exact.
Beside a curved face of a node tensor the fit can ask for a negative conductivity, which feeds
the field. No edge gets one.
"""

import math
from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.core.yee import EPS_0
from rfx.errors import RfxUnsupported
from rfx.geometry._smoothing_media import medium_keys

TANGENT = 8.0
NEAR = 0.25
LARGEST_SHARED = 12.8

SHARED_TRACED_SIGMA = (
    "a traced conductivity (sigma) beside another lossy material inside one mesh edge is refused "
    "with subpixel_smoothing='full_tensor': the edge law needs both values when it is built. "
    "Give both materials concrete conductivities, or separate them by a cell.")


def loss_factor_per_sigma(freq):
    """Imaginary part of the relative permittivity that 1 S/m adds at ``freq``."""
    return 1.0 / (2.0 * math.pi * freq * EPS_0)


def _fit(first, base, far, near):
    """Curvature amplitude r c and pole c of each edge, zero where it is straight in z."""
    eps = jnp.finfo(far.dtype).eps
    bend = first - (far - base)
    curved = bend > 8 * eps * far
    ratio = jnp.where(curved, (NEAR * first - (near - base)) / jnp.where(curved, bend, 1.0), NEAR**2)
    pole = (ratio - NEAR**2) / (NEAR * jnp.maximum(NEAR - ratio, eps))
    pole = jnp.clip(pole, 0.0, TANGENT)
    return jnp.where(curved, bend * (1.0 + pole), 0.0), pole


def _relaxed(base, sigma, amplitude, pole, y, z):
    """Evaluate the fitted edge at the loss y = sigma z / (largest sampled sigma z)."""
    shift = amplitude * y**2 / (1.0 + (pole * y) ** 2)
    return (base + shift).astype(base.dtype), (sigma - shift * pole * y / z).astype(sigma.dtype)


def _passive(sigma):
    """No edge returns energy to the field."""
    return tuple(jnp.where(s < 0, 0, s) for s in sigma)


def _primes(count):
    found: list = []
    n = 2
    while len(found) < count:
        if all(n % p for p in found):
            found.append(n)
        n += 1
    return found


def lossy_edges(build, shapes, sigmas, freq, dtype, *, apart=(), traced_build=False):
    """``(edges, eps, sigma)`` of the lossless build and of every edge with its loss at ``freq``.

    ``build(shapes, samples, keys)`` applies the edge rule to every sample on one reading of the
    geometry. A sample holds the permittivities and the directions, each a conductivity of every
    shape, of the first-order derivatives. An edge with one lossy medium is fitted at loss tangents of
    that medium alone, so a traced conductivity gives the operands of the same concrete one.
    An edge shared by several is fitted along their joint direction, which must be concrete
    unless ``traced_build`` says that ``build`` takes traced permittivities and conductivities.
    That fit samples loss tangents up to 12.8, whatever stronger medium the scene holds elsewhere:
    the samples of the weaker ones would vanish in rounding.
    With several lossy media ``edges.sigma`` ends with a conductivity for each medium key in ``apart``,
    of 1 S/m in that medium alone; with one it holds the conductivity along that medium.
    """
    z = loss_factor_per_sigma(freq)
    keys = medium_keys(shapes, sigmas)
    traced = any(is_tracer(s) for s in sigmas)
    media = {k: (e, s) for (_, e), s, k in zip(shapes, sigmas, keys, strict=True)
             if is_tracer(s) or s != 0}
    concrete = not traced and not any(is_tracer(e) for e, _ in media.values())

    values = tuple(e for _, e in shapes)

    def lifted(rise):
        return [(tuple(e + rise(k) * y if k in media else e for e, k in zip(values, keys, strict=True)), ())
                for y in (1.0, NEAR)]

    def direction(value):
        return tuple(value(k) if k in media else 0.0 for k in keys)

    if concrete:
        largest = max(s * z / e for e, s in media.values())
        if largest**2 < np.finfo(dtype).eps:
            edges, = build(shapes, [(values, (sigmas,))], keys)
            return edges, edges.diagonal, _passive(edges.sigma[0])
    table_eps, table_sigma = (jnp.stack([jnp.asarray(v[i], dtype=dtype) for v in media.values()])
                              for i in (0, 1))
    several = len(media) > 1
    along = [direction(lambda k: media[k][0])]
    if several:
        marks = dict(zip(media, np.sqrt(_primes(len(media)))))
        along.append(direction(lambda k: media[k][0] * marks[k]))
        along += [direction(lambda k, key=key: float(k == key)) for key in apart]
    alone = [(values, along), *lifted(lambda k: media[k][0] * TANGENT)]
    together = []
    if several:
        if not concrete:
            largest = jnp.maximum(jnp.max(table_sigma * z / table_eps), jnp.finfo(dtype).eps)
        largest = (min if concrete else jnp.minimum)(largest, LARGEST_SHARED)
        reach = z * TANGENT / largest
        together = [(values, (sigmas,)), *lifted(lambda k: media[k][1] * reach)]
    at_once = not traced or traced_build
    with jax.ensure_compile_time_eval() if traced and not traced_build else nullcontext():
        edges, far, near, *shares = build(shapes, [*alone, *(together if at_once else ())], keys)
        base, unit = edges.diagonal, edges.sigma[0]
        fits = [_fit(TANGENT * w, b, f, n)
                for w, b, f, n in zip(unit, base, far.diagonal, near.diagonal, strict=True)]
        shared = [None] * 3
        owner = [0] * 3
        if several:
            names = jnp.asarray(list(marks.values()), dtype=dtype)
            for a, (w, p, b) in enumerate(zip(unit, edges.sigma[1], base, strict=True)):
                present = jnp.abs(w) > 1e-7 * b
                distance = jnp.abs(jnp.where(present, p / jnp.where(present, w, 1.0), names[0])[..., None] - names)
                owner[a] = jnp.argmin(distance, axis=-1)
                shared[a] = jnp.min(distance, axis=-1) > 1e-5
            mixed = True if any(is_tracer(s) for s in shared) else any(bool(s.any()) for s in shared)
        else:
            mixed = False
    if mixed and traced and not traced_build and not any(is_tracer(s) for s in shared):
        raise RfxUnsupported(SHARED_TRACED_SIGMA)
    result = []
    for a in range(3):
        e, s = table_eps[owner[a]], table_sigma[owner[a]]
        result.append(_relaxed(base[a], unit[a] / e * s, *fits[a], s * z / (e * TANGENT), z))
    if mixed:
        joint, far, near = shares or build(shapes, together, keys)
        for a in range(3):
            first = joint.sigma[0][a]
            fit = _fit(first * reach, base[a], far.diagonal[a], near.diagonal[a])
            pair = _relaxed(base[a], first, *fit, z / reach, z)
            result[a] = tuple(jnp.where(shared[a], new, old) for new, old in zip(pair, result[a]))
    eps, sigma = zip(*result)
    return edges, eps, _passive(sigma)


def scale_couplings(nodes, base, eps, periodic):
    """Follow the relaxed permittivities in the couplings between components.

    Each coupling takes the square roots of its two edges' ratios. This congruence keeps
    the inverse tensor positive definite and lowers no wave's time step.
    """
    ends = []
    for a, (before, after) in enumerate(zip(base, eps, strict=True)):
        ratio = jnp.sqrt(before / after)
        previous = (jnp.roll(ratio, 1, a) if periodic[a] else
                    jnp.take(ratio, jnp.maximum(jnp.arange(ratio.shape[a]) - 1, 0), a))
        ends.append((ratio, previous))

    def couple(cross):
        return None if cross is None else tuple(
            jnp.stack([jnp.stack([c[sa, sb] * ends[a][sa] * ends[b][sb] for sb in (0, 1)])
                       for sa in (0, 1)]).astype(c.dtype)
            for c, (a, b) in zip(cross, ((0, 1), (0, 2), (1, 2)), strict=True))
    return couple(nodes.cross), couple(nodes.cross_reverse)
