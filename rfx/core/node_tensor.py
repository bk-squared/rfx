"""Off-diagonal part of the mean of eight node triplets (WBC Eq. 10)."""
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp

from rfx.core.yee import EPS_0, _shift_fwd, h_neighbor


def off_diagonal(curls, nodes, *, periodic, boundary=None):
    """Apply Eq. 10 pair coefficients at each of an edge's two endpoints."""
    if nodes.pec_keep is not None:
        curls = tuple(jnp.where(keep, curl, 0.0)
                      for curl, keep in zip(curls, nodes.pec_keep))
    if boundary is not None:
        periodic = boundary.periodic
        if boundary.pec_faces:
            from rfx.boundaries.pec import wall_edge_masks

            masks = wall_edge_masks(curls[0].shape, boundary.pec_faces)
            curls = tuple(jnp.where(mask, 0.0, curl)
                          for curl, mask in zip(curls, masks))
    incident = tuple((c, h_neighbor(c, a, periodic=periodic, boundary=boundary))
                     for a, c in enumerate(curls))
    ends = [[jnp.zeros_like(c), jnp.zeros_like(c)] for c in curls]
    reverse = nodes.cross if nodes.cross_reverse is None else nodes.cross_reverse
    for (a, b), coupling, backward in zip(((0, 1), (0, 2), (1, 2)), nodes.cross, reverse):
        for sa in (0, 1):
            for sb in (0, 1):
                ends[a][sa] = ends[a][sa] + coupling[sa, sb] * incident[b][sb]
                ends[b][sb] = ends[b][sb] + backward[sa, sb] * incident[a][sa]
    return tuple(jnp.where(nodes.active[a], plus + (
        jnp.roll(minus, -1, a) if periodic[a] else _shift_fwd(minus, a)), 0.0)
        for a, (plus, minus) in enumerate(ends))


def load_couplings(nodes, eps, stamps):
    """Couplings between edges that carry lumped capacitors.

    A capacitor takes the share ``stamp / (eps + stamp)`` of the current that
    enters its edge. Only the rest, ``w = eps / (eps + stamp)``, displaces the
    dielectric, so an edge gives and takes a coupling with its ``w``. The
    diagonal ``w / eps`` is the loaded one. The loaded inverse permittivity is
    the mean of ``B M B`` over independent 0/1 diagonals ``B`` with mean ``w``,
    so it stays between zero and one whenever the unloaded ``M`` does.
    """
    if all(stamp is None for stamp in stamps):
        return nodes
    share = [None if stamp is None else e / (e + stamp) for e, stamp in zip(eps, stamps)]
    ends = [None if w is None else (w, jnp.roll(w, 1, a)) for a, w in enumerate(share)]

    def loaded(couplings):
        out = []
        for (a, b), coupling in zip(((0, 1), (0, 2), (1, 2)), couplings):
            for axis, shape in ((a, (2, 1)), (b, (1, 2))):
                pair = ends[axis]
                if pair is not None:
                    weight = jnp.stack(pair).reshape(shape + pair[0].shape)
                    coupling = (coupling * weight).astype(coupling.dtype)
            out.append(coupling)
        return tuple(out)

    return replace(nodes, cross=loaded(nodes.cross), cross_reverse=(
        None if nodes.cross_reverse is None else loaded(nodes.cross_reverse)))


def add_node_increment(updated, before, curls, nodes, eps, sigma, dt, *, periodic, boundary=None):
    """Add what the neighbouring edges' displacement currents contribute.

    An edge gives its neighbours only the current that displaces its own
    dielectric: the curl less the conduction current of the edge's own
    semi-implicit step, ``(curl - sigma E) / (1 + s)`` with
    ``s = sigma dt / (2 eps)``. It takes theirs with the same ``w = 1 / (1 + s)``.
    The step ``E1 = E0 - 2 L S E0`` of a field without curl shrinks only while
    ``S^1/2 L S^1/2 <= 1``. Each node triplet is a positive 3 x 3 matrix, so the
    couplings between normalized edges are at most 2, and the bound holds for any
    shape when ``2 s w`` is at most one. Beyond it, where one step takes more than
    the edge's own field, ``w`` is multiplied by ``(2 s w)^-1/2``. So resistors and
    conducting material only take energy out. The share of a lumped capacitor is
    in the couplings (:func:`load_couplings`).

    The backward pass keeps the operands and forms the intermediate arrays again.
    """
    step = partial(_node_increment, dt=dt, periodic=periodic, boundary=boundary)
    return jax.checkpoint(step)(updated, before, curls, nodes, eps, sigma)


def _node_increment(updated, before, curls, nodes, eps, sigma, *, dt, periodic, boundary):
    share = tuple(w * jnp.sqrt(0.5 / jnp.maximum(1.0 - w, 0.5)) for w in (
        1.0 / (1.0 + sig * (dt / (2.0 * EPS_0)) / e) for sig, e in zip(sigma, eps)))
    displaced = tuple((curl - sig * old.astype(curl.dtype)) * w
                      for curl, sig, old, w in zip(curls, sigma, before, share))
    cross = off_diagonal(displaced, nodes, periodic=periodic, boundary=boundary)
    return tuple(jnp.where(active, new + (dt / EPS_0) * value * w, new).astype(new.dtype)
                 for new, value, w, active in zip(updated, cross, share, nodes.active))
