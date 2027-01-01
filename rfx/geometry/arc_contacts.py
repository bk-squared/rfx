"""Where other metal touches a drawn bend: one test on the distance between the two drawings.

The arc is divided into tiles of half a cell. A tile is divided further until a point of it lies within the reach of the
other drawing, or none can.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

REFINED = 4
ROUNDING = 1.01
MOST_TILES = 200_000


def _to_blocks(points, blocks):
    return np.minimum.reduce([np.linalg.norm(np.maximum(np.maximum(low - points, points - high), 0), axis=1) - r
                              for low, high, r in blocks])


def _to_segment(points, start, stop, radius):
    way = stop - start
    share = np.clip((points - start) @ way / (way @ way), 0, 1)
    return np.linalg.norm(points - start - share[:, None]*way, axis=1) - radius


def _to_arc(points, bend):
    along = "xy".index(bend.axis)
    offset = points - np.array(bend.center, dtype=float)
    half, radius = bend.length/2, float(bend.radius)
    s, up, beside = offset[:, along], offset[:, 2], np.maximum(np.abs(offset[:, 1 - along]) - bend.width/2, 0)
    most = np.arcsin(min(half, radius)/radius)
    angle = np.arctan2(s, radius - up)
    away = [np.hypot(s - radius*np.sin(a), up - radius + radius*np.cos(a)) for a in (np.clip(angle, -most, most), most, -most)]
    if half > radius:
        away.append(np.hypot(np.abs(s) - np.clip(np.abs(s), radius, half), up - radius))
    return np.hypot(np.minimum.reduce(away), beside)


def distance_to(piece):
    """The distance from points to the drawing of a piece, negative inside a solid, or None where no formula is known."""
    from rfx.geometry.csg import Cylinder, Sphere
    from rfx.geometry.smoothing import _sdf_cylinder, _sdf_sphere
    from rfx.geometry.via import Via

    shape = piece.shape
    if piece.arc:
        return lambda points: _to_arc(points, shape)
    if piece.blocks:
        return lambda points: _to_blocks(points, piece.blocks)
    if piece.slanted:
        parts: list[Callable[..., Any]] = [lambda points, segment=segment: _to_segment(points, *segment) for segment in piece.slanted]
        if piece.straight:
            parts.append(lambda points: _to_blocks(points, piece.straight))
        return lambda points: np.minimum.reduce([part(points) for part in parts])
    if isinstance(shape, Via):
        boxes = [(np.array(box.corner_lo, dtype=float), np.array(box.corner_hi, dtype=float), 0.) for box in shape._mask_components(0.)]
        return lambda points: _to_blocks(points, boxes)
    formula: Callable[..., Any] | None = _sdf_sphere if isinstance(shape, Sphere) else _sdf_cylinder if isinstance(shape, Cylinder) else None
    return None if formula is None else lambda points: formula(*points.T, shape, np)


class Touch(NamedTuple):
    """Points at which a drawing touches an arc, one for each touched tile, and blocks that hold the points of each contact."""

    points: np.ndarray
    blocks: list


class Arc:
    """The drawn arc of a bend, by the length along it and the position across it."""

    def __init__(self, bend):
        self.bend, self.along = bend, "xy".index(bend.axis)
        self.across = 1 - self.along
        self.half, self.radius = float(bend.length)/2, float(bend.radius)
        self.bent = min(self.half, self.radius)

    def length(self, s):
        inside = np.clip(s, -self.bent, self.bent)
        return self.radius*np.arcsin(inside/self.radius) + s - inside

    def at(self, t, w):
        quarter = self.radius*np.arcsin(self.bent/self.radius)
        inside = np.clip(t, -quarter, quarter)
        points = np.zeros((len(t), 3))
        points[:, self.along] = self.radius*np.sin(inside/self.radius) + t - inside + self.bend.center[self.along]
        points[:, self.across] = w
        points[:, 2] = self.bend.center[2] + self.radius*(1 - np.cos(inside/self.radius))
        return points

    def touch(self, distance, reach, low, high, nodes):
        """The contacts with a drawing between *low* and *high*. ``reach`` gives how far a contact may lie from each point.

        ``nodes`` holds the grid lines along and across the bend. The arc is also read on its two ends and on each line between
        two tiles across it: two of them hold one contact only where that line is touched too.
        """
        middle, width = float(self.bend.center[self.along]), float(self.bend.width)/2
        centre = float(self.bend.center[self.across])
        s = _tiles(nodes[0], max(low[self.along], middle - self.half), min(high[self.along], middle + self.half)) - middle
        w = _tiles(nodes[1], max(low[self.across], centre - width), min(high[self.across], centre + width))
        t = self.length(np.clip(s, -self.half, self.half))
        cell = .5*min(np.diff(line).min() for line in nodes)
        t = np.append(np.concatenate([np.linspace(a, b, max(1, int(np.ceil((b - a)/cell - 1e-9))), endpoint=False)
                                      for a, b in zip(t[:-1], t[1:], strict=True)]), t[-1])
        rows = sorted([*zip(w[:-1], w[1:], strict=True), *((y, y) for y in w)])
        rows = [row for k, row in enumerate(rows) if k == 0 or row != rows[k - 1]]
        t = np.concatenate((t[:1], t, t[-1:]))
        first, second = np.meshgrid(np.arange(len(t) - 1), np.arange(len(rows)), indexing="ij")
        first, second, bounds = first.ravel(), second.ravel(), np.array(rows)
        tiles = np.stack((t[first], t[first + 1], bounds[second, 0], bounds[second, 1]))
        root, found = first*len(rows) + second, np.full(((len(t) - 1)*len(rows), 2), np.nan)
        while tiles.shape[1]:
            spot = (tiles[0] + tiles[1])/2, (tiles[2] + tiles[3])/2
            points = self.at(*spot)
            away, near, radius = distance(points), ROUNDING*reach(points), np.hypot(tiles[1] - tiles[0], tiles[3] - tiles[2])/2
            hit = away <= near
            found[root[hit]] = np.stack(spot, axis=1)[hit]
            going = np.isnan(found[root, 0]) & (away - radius <= near) & (radius > near/REFINED)
            tiles, root = tiles[:, going], root[going]
            if tiles.shape[1] > MOST_TILES:
                break
            halves = (tiles[0] + tiles[1])/2, (tiles[2] + tiles[3])/2
            parts = [np.stack((a, b, c, d)) for a, b in ((tiles[0], halves[0]), (halves[0], tiles[1]))
                     for c, d in ((tiles[2], halves[1]), (halves[1], tiles[3]))]
            split = tiles[2] < tiles[3]
            keep = [np.ones(len(root), dtype=bool), split, tiles[0] < tiles[1], split & (tiles[0] < tiles[1])]
            tiles, root = (np.concatenate([part[:, on] for part, on in zip(parts, keep, strict=True)], axis=1),
                           np.concatenate([root[on] for on in keep]))
        found = found.reshape(len(t) - 1, len(rows), 2)
        met = ~np.isnan(found[..., 0])
        return Touch(self.at(*found[met].T), self._blocks(met, found, bounds, distance, reach))

    def _blocks(self, met, found, bounds, distance, reach):
        """A block for each run of touched tiles across the bend, one for neighbours along it that touch over the same run."""
        blocks: list = []
        before: dict = {}
        for i in np.flatnonzero(met.any(axis=1)):
            now = {}
            for first, last in np.flatnonzero(np.diff(np.r_[False, met[i], False].astype(np.int8))).reshape(-1, 2):
                key = i - 1, int(first), int(last)
                ends = [self._end(found[i, k], bounds[k][side], distance, reach) for k, side in ((first, 0), (last - 1, 1))]
                points = np.concatenate((self.at(*found[i, first:last].T), self.at(*np.array(ends).T)))
                low, high = points.min(axis=0), points.max(axis=0)
                if key in before:
                    n = before[key]
                    blocks[n] = np.minimum(blocks[n][0], low), np.maximum(blocks[n][1], high)
                else:
                    n = len(blocks)
                    blocks.append((low, high))
                now[i, int(first), int(last)] = n
            before = now
        return blocks

    def _end(self, spot, limit, distance, reach):
        """How far a contact goes on across the bend from a touched point, up to the *limit* of its tile."""
        held, open_ = spot[1], limit
        for _ in range(16):
            points = self.at(spot[:1], np.array([open_]))
            if distance(points)[0] <= ROUNDING*reach(points)[0]:
                held = open_
                if held == limit:
                    break
                open_ = (held + limit)/2
            else:
                limit = open_
                open_ = (held + open_)/2
        return spot[0], held


def _tiles(nodes, low, high):
    """Ends of the half cells between *low* and *high*. The two may be one place."""
    high = max(low, high)
    lines = np.sort(np.concatenate((nodes, (nodes[1:] + nodes[:-1])/2)))
    return np.concatenate(([low], lines[(lines > low) & (lines < high)], [high]))
