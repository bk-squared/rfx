"""Surface crossings of imported solids along the lines through staircase facets."""
import numpy as np

from rfx.errors import RfxRefusal
from rfx.geometry._mesh_scanline import _orient, _owned

CLOSE = 1e-3


def _ranges(counts):
    """Expand disjoint runs to pairs of run number and offset within the run."""
    run = np.repeat(np.arange(len(counts)), counts)
    return run, np.arange(len(run)) - (np.cumsum(counts) - counts)[run]


def _candidates(triangles, sample, active, reach):
    """Bin projected triangles on the transverse lines and visit only lines with a marked facet.

    ``reach``: how far along the two axes a facet's own line lies from the one through the centres at most.
    """
    low, high = triangles.min(axis=1) - reach, triangles.max(axis=1) + reach
    i, j = (np.searchsorted(s, lo) for s, lo in zip(sample, low.T))
    last = [np.searchsorted(s, hi, side="right") for s, hi in zip(sample, high.T)]
    width = last[1] - j
    counts = (last[0] - i) * width
    stops = np.cumsum(counts)
    start = 0
    while start < len(stops):
        limit = (stops[start - 1] if start else 0) + 131072
        stop = max(start + 1, np.searchsorted(stops, limit, side="right"))
        face, offset = _ranges(counts[start:stop])
        face += start
        row, col = np.divmod(offset, width[face])
        line = (row + i[face]) * len(sample[1]) + col + j[face]
        use = active[line]
        if use.any():
            yield face[use], line[use]
        start = stop


class MeshLines:
    """The open surface of imported solids together, on one line for each facet of the stairs normal to one axis.

    All solids, and the analytic shapes with them, are cut by the same line, so a face buried in other metal is never
    open. The line runs through the two cell centres. The rasteriser moves the samples of each solid by up to a rounding
    of its faces. Where that decides whether a centre is filled, the line lies on the samples of the solid that holds
    the metal centre (:meth:`homes`): with the exact signs and the edge ownership of the rasteriser there is then always
    a crossing on it.
    """

    def __init__(self, images, axis, lines, widths, flat, cells, held, steps, cell):
        self.axis, self.lines, self.flat, self.cells, self.held = axis, lines, flat, cells, held
        self.across, self.steps, self.cell = [(axis + 1) % 3, (axis + 2) % 3], steps[:, axis], cell
        self.turn = held - np.stack([line[i] for line, i in zip(lines, cells)], axis=1)
        self.key = cells[self.across[0]] * len(lines[self.across[1]]) + cells[self.across[1]]
        faces, self.solids, self.places = {}, [], []
        for shape, shift in images:
            if id(shape) not in faces:
                faces[id(shape)] = self._faces(shape)
            self.solids.append((shape._shell_winding, *faces[id(shape)], shift))
            places = [shape._scan_line(a, lines[a] + shift[a], widths[a]) for a in range(3)]
            self.places.append(np.stack([place[i] for place, i in zip(places, cells)], axis=1) + self.turn)
        self.home = np.full(len(held), -1)

    def _faces(self, shape):
        """The triangles that a line can cross, the side they face it from and their normals."""
        triangles = np.asarray(shape._mesh.triangles, dtype=np.float64)
        a, b, c = triangles[:, :, self.across].transpose(1, 0, 2)
        side = _orient(a, b, c)[1]
        triangles, side = triangles[side != 0], side[side != 0]
        a, b, c = triangles.transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        length = np.linalg.norm(normals, axis=1)
        return triangles, side, normals / np.where(length > 0., length, 1.)[:, None]

    def _crossings(self, k, rows, home, aside, near):
        """Facet, place, change of the filled volume, normal and closeness to an edge of each crossing of one solid.

        A place is 0 at the centre outside and 1 at the metal one. ``aside``: how far the lines lie from their homes.
        """
        winding, triangles, side, normals, shift = self.solids[k]
        points = np.where((home == k)[:, None], self.places[k][rows], self.held[rows] + shift) + aside
        lines, steps, cell = [self.lines[a] + shift[a] for a in self.across], self.steps[rows], self.cell[rows]
        reach = [np.abs(points[:, a] - line[self.cells[a][rows]]).max(initial=0.) + near * cell.max(initial=0.)
                 for a, line in zip(self.across, lines)]
        active = np.zeros(len(lines[0]) * len(lines[1]), dtype=bool)
        active[self.key[rows]] = True
        order = np.argsort(self.key[rows], kind="stable")
        keys, hits = self.key[rows][order], []
        for face, line in _candidates(triangles[:, :, self.across], lines, active, np.array(reach)):
            low = np.searchsorted(keys, line)
            run, offset = _ranges(np.searchsorted(keys, line, side="right") - low)
            face, facet = face[run], order[low[run] + offset]
            point = points[facet][:, self.across]
            corners = triangles[face][:, :, self.across].transpose(1, 0, 2)
            owns, weights, edge, by = np.ones(len(face), bool), [], np.zeros(len(face), bool), np.ones(len(face), bool)
            for i in range(3):
                p, q = corners[i], corners[(i + 1) % 3]
                area, sign = _orient(p, q, point)
                owns &= _owned(p, q, sign, side[face])
                margin = near * cell[facet] * np.linalg.norm(q - p, axis=1)
                edge |= np.abs(area) <= margin
                by &= area * side[face] >= -margin
                weights.append(area)
            weights = np.column_stack((weights[1], weights[2], weights[0]))
            passed = np.flatnonzero(by & ~owns)
            there, row = face[passed], facet[passed]
            ahead = np.sign(steps[row])[:, None] * (triangles[there, :, self.axis] - points[row, self.axis, None])
            between = self._between(ahead, weights[passed], normals[there], np.abs(steps[row]), cell[row], near)
            self.along[row[between]] = True
            if not owns.any():
                continue
            weights, face, facet = weights[owns], face[owns], facet[owns]
            x = (weights * triangles[face, :, self.axis]).sum(axis=1) / weights.sum(axis=1)
            place = 1. + (x - points[facet, self.axis]) / steps[facet]
            hits.append((facet, place, side[face] * np.where(steps[facet] < 0., -1, 1), normals[face], edge[owns]))
        if not hits:
            return None
        facet, place, sign, normal, edge = (np.concatenate(v) for v in zip(*hits))
        order = np.lexsort((place, facet))
        facet, place, sign, normal, edge = facet[order], place[order], sign[order], normal[order], edge[order]
        count = np.cumsum(sign if winding else np.ones(len(sign), dtype=int))
        filled = count != 0 if winding else count % 2 != 0
        if filled[np.r_[np.flatnonzero(np.diff(facet)), len(facet) - 1]].any():
            raise RfxRefusal("add_wall_loss requires closed MeshShape crossings. Check the imported shell for holes.")
        return facet, place, np.diff(filled.astype(int), prepend=0), normal, edge

    def _between(self, corners, weights, normals, steps, cell, near):
        """Which triangles that the lines pass on an edge lie there between the two cell centres of the facet.

        ``corners`` are measured from the metal centre along the way into the metal. A triangle that runs nearly along the line may lie anywhere on
        its length there: all of it within the margin of the edge counts.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            place = (weights * corners).sum(axis=1) / weights.sum(axis=1)
            reach = 2 * near * cell * np.hypot(*normals[:, self.across].T) / np.abs(normals[:, self.axis])
        reach = np.where(np.isfinite(place + reach), reach, np.inf)
        place = np.where(np.isfinite(place), place, 0.)
        ends = [np.clip(place + way * reach, corners.min(axis=1), corners.max(axis=1)) for way in (-1, 1)]
        return (ends[0] <= CLOSE * cell) & (ends[1] >= -steps - CLOSE * cell)

    def _spans(self, solids, rows, home, aside, *, level, same, near):
        """The metal intervals of the solids together on the line of each facet, with the normals of the open faces.

        ``several``: other faces are met at the entry too, or an edge passes close by. ``self.along`` marks the lines
        that pass a triangle on its edge without crossing it, as those in the surface of a solid do.
        """
        self.along = np.zeros(len(rows), dtype=bool)
        hits = [hit for k in solids if (hit := self._crossings(k, rows, home, aside, near)) is not None]
        if not hits:
            return None
        facet, place, change, normals, edge = (np.concatenate(v) for v in zip(*hits))
        order = np.lexsort((place, facet))
        facet, place, change, normals, edge = facet[order], place[order], change[order], normals[order], edge[order]
        apart = np.diff(place) * np.abs(self.steps[rows][facet[1:]]) > same * self.cell[rows][facet[1:]]
        starts = np.r_[0, np.flatnonzero((np.diff(facet) != 0) | apart) + 1]
        group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(facet)]))
        filled = np.cumsum(np.add.reduceat(change, starts)) > 0
        open_ = np.diff(filled, prepend=False)
        normals = np.abs(normals * self.flat)
        length = np.linalg.norm(normals, axis=1)
        normals /= np.where(length > 0., length, 1.)[:, None]
        facing = np.where(change == np.where(filled, 1, -1)[group], normals[:, self.axis], -1.)
        best = np.maximum.reduceat(facing, starts)[group]
        spread = np.where(facing >= best - level, normals.sum(axis=1), np.inf)
        choice = np.lexsort((*normals.T, spread, group))[starts]
        other = np.any(np.abs(normals - normals[choice][group]) > level, axis=1)
        several = np.logical_or.reduceat(edge | other, starts)[open_][::2]
        facet, place, normals = facet[starts][open_], place[starts][open_], normals[choice][open_]
        return facet[::2], place[::2], place[1::2], normals[::2], normals[1::2, self.axis], several

    def homes(self, **limits):
        """Choose the line of each facet, and tell which metal centres the solids hold.

        The centres of the grid are taken where the solids hold the metal one there and not the one outside.
        """
        def ends(home, solids, rows):
            """Whether these solids hold the metal centre, and whether they hold it and not the one outside."""
            inside, outside = np.zeros(len(rows), dtype=bool), np.zeros(len(rows), dtype=bool)
            if home >= 0:
                self.held[rows] = self.places[home][rows] - self.solids[home][4]
            spans = self._spans(solids, rows, np.full(len(rows), home), np.zeros((len(rows), 3)), **limits)
            if spans is not None:
                facet, enter, leave = spans[:3]
                inside[facet[(enter <= 1.) & (leave >= 1.)]] = True
                outside[facet[(enter <= 0.) & (leave > 0.)]] = True
            return inside, inside & ~outside

        every, drawn = range(len(self.solids)), self.held.copy()
        holds, settled = ends(-1, every, np.arange(len(drawn)))
        for k in every:
            rows = np.nonzero(~settled)[0]
            rows = rows[ends(k, [k], rows)[0]] if len(rows) else rows
            if len(rows):
                settled[rows] = ends(k, every, rows)[1]
                self.home[rows[settled[rows] | (self.home[rows] < 0)]] = k
                holds[rows] = True
        self.held[:] = drawn
        for k in np.unique(self.home[self.home >= 0]):
            self.held[self.home == k] = (self.places[k] - self.solids[k][4])[self.home == k]
        return holds

    def entries(self, rows, aside, *, grazed, beyond, band, slack, **limits):
        """The first entries on the lines for the two passes of drawn_normals: through metal, then grazing contacts.

        An entry counts from ``band`` before the centre outside to ``beyond`` past the metal one, in cells, and farther
        away where the plane of its face passes within ``slack`` of the centre. A line goes through metal that it is in
        at the metal centre, or that it leaves before only after ``grazed`` of depth along both face normals. Metal that
        it only touches there comes second. Then follow where the lines that start in metal leave it, and the lines that
        lie in the surface of a solid.
        """
        spans = self._spans(range(len(self.solids)), rows, self.home[rows], aside, **limits)
        if spans is None:
            return [], [], self.along
        facet, enter, leave, normals, behind, several = spans
        length = (np.abs(self.steps) / self.cell)[rows][facet]
        facing, slack = normals[:, self.axis], slack[facet]
        ahead = (enter >= -band / length) | (-enter * length * facing <= slack)
        meets = (leave > 0.) & ahead & ((enter <= 1. + beyond / length) | ((enter - 1.) * length * facing <= slack))
        starts = [(facet[inside := (leave > 0.) & ~ahead], leave[inside])]
        facet, enter, leave, normals, behind, several, length = (
            v[meets] for v in (facet, enter, leave, normals, behind, several, length))
        facing = normals[:, self.axis]
        through = (leave >= 1.) | ((leave - enter) * length * np.minimum(facing, behind) >= 2 * grazed)
        passes = []
        for strong in (True, False):
            take = np.flatnonzero(through == strong)
            first = take[np.unique(facet[take], return_index=True)[1]]
            passes.append((facet[first], enter[first], normals[first], several[first]))
        return passes, starts, self.along
