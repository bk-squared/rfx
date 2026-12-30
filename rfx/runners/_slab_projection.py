"""Redistribute one step of owned surface samples, preserving face dot products."""
from functools import partial

import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from rfx.measurement.ntff_witness import project_face
from rfx.stepping.slab import place


class FaceExchange:
    """A face is contracted by one rank in the single-device sample order.

    Rounding the spatial partials separately can change which poles pass
    identification even when the surface spectra agree exactly.
    """

    def __init__(self, parts):
        ranks = len(parts)
        self.groups = [tuple(range(rank, 6, ranks)) for rank in range(ranks)]
        self.counts = [[shape[1] * shape[2] for shape in part[-2][:6]] for part in parts]
        self.totals = [sum(col) for col in zip(*self.counts)]
        self.cells = tuple(sum(self.totals[f] for f in group) for group in self.groups)
        self.width = max(sum(row[f] for f in group) for row in self.counts for group in self.groups)

    def place_weights(self, weights, mesh):
        nf, nd = weights[0].shape[:2]
        packed = np.zeros((mesh.size, nf, nd, max(self.cells), 4, 2), weights[0].dtype)
        for rank, group in enumerate(self.groups):
            start = 0
            for face in group:
                stop = start + self.totals[face]
                packed[rank, :, :, start:stop] = weights[face]
                start = stop
        return place(packed, NamedSharding(mesh, P("x")))

    def send(self, samples, owner):
        outgoing = []
        for group in self.groups:
            block = jnp.zeros((self.width, 4), samples[0].dtype)
            start = 0
            for face in group:
                stop = start + self.counts[owner][face]
                block = block.at[start:stop].set(samples[face].reshape(-1, 4))
                start = stop
            outgoing.append(block)
        return jnp.stack(outgoing)

    def _contract(self, received, weights, *, group):
        offsets = [0] * len(self.groups)
        start = 0
        values = jnp.zeros((6, *weights.shape[:2], 2), weights.dtype)
        for face in group:
            pieces = []
            for src, row in enumerate(self.counts):
                stop = offsets[src] + row[face]
                pieces.append(received[src, offsets[src]:stop])
                offsets[src] = stop
            end = start + self.totals[face]
            value = project_face(weights[:, :, start:end], jnp.concatenate(pieces))
            values = values.at[face].set(value)
            start = end
        return values

    def project(self, outgoing, weights, rank):
        received = lax.all_to_all(outgoing, "x", split_axis=0, concat_axis=0)
        branches = [partial(self._contract, group=group) for group in self.groups]
        local = lax.switch(rank, branches, received, weights)
        return sum(lax.psum(local, "x"))
