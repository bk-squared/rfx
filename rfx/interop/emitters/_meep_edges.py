"""Realize rfx's E and H materials and check their ordered Meep geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from rfx.core.yee import EPS_0, _edge_mean_four
from rfx.geometry.rasterize_grid import unpadded_high_walls
from rfx.grid import C0
from rfx.interop.emitters._meep_lattice import refuse


@dataclass(frozen=True)
class _Medium:
    name: str
    ident: str
    is_metal: bool
    epsilon: float = 1.0
    mu: float = 1.0
    d_conductivity: float = 0.0
    e_chi3: float = 0.0
    susceptibilities: tuple[tuple[str, float, float, float], ...] = ()


@dataclass(frozen=True)
class _Object:
    index: int
    kind: str
    ident: str
    is_metal: bool
    center: tuple[float, float, float]
    size: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axes: tuple[tuple[float, float, float], ...] = ()
    radius: float = 0.0
    height: float = 0.0
    continued: tuple[str, ...] = ()


def susceptibility(omega, delta, kappa, unit_m):
    """Meep frequency, linewidth and strength for an SI Lorentz or Drude pole."""
    scale = unit_m / (2 * math.pi * C0)
    if omega:
        return "lorentzian", omega * scale, 2 * delta * scale, kappa / omega**2
    return "drude", math.sqrt(kappa) * scale, 2 * delta * scale, 1.0


def combine_terms(poles):
    """One Meep susceptibility per distinct response, with summed strengths."""
    strengths: dict = {}
    for kind, f, gamma, strength in poles:
        key = kind, f, gamma
        strengths[key] = strengths.get(key, 0.) + strength
    return tuple((*key, value) for key, value in sorted(strengths.items()) if value)


def _electric(medium):
    return medium.epsilon, medium.d_conductivity, medium.e_chi3, combine_terms(medium.susceptibilities)


_FREE, _PEC = 0, 1
_AIR = _electric(_Medium("", "", False))


def _components():
    for electric in (True, False):
        for axis in range(3):
            yield electric, axis, tuple(slice(int((a == axis) == electric), None, 2) for a in range(3))


def _groups(columns):
    """Index distinct rows of a slab one scalar column at a time."""
    rows: list[tuple] = [()]
    index = 0
    for column in columns:
        low = column.min()
        if low == column.max():
            rows = [(*row, float(str(low))) for row in rows]
            continue
        values, inverse = np.unique(column.ravel(), return_inverse=True)
        width = len(values)
        pairs, index = np.unique(index * width + inverse, return_inverse=True)
        rows = [(*rows[p // width], float(str(values[p % width]))) for p in pairs]
    return rows, index


def _slabs(shape):
    axis = int(np.argmax(shape))
    step = max(1, 262144 // (math.prod(shape) // shape[axis]))
    for k in range(0, shape[axis], step):
        yield tuple(slice(k, k + step) if a == axis else slice(None) for a in range(3))


def _samples(model, electric, axis, indices, walls):
    """Read only the incident cells of one slab, in the uniform update's order.

    rfx advances E with the mean eps_r of the four cells and then solves the Kerr law with the eps_r of the
    cell at the edge index. In terms of D with the mean eps_r, that is chi3 times mean over cell.
    """
    materials, _, lorentz = model.assembly[:3]
    shape = model.grid.shape
    high = [np.minimum(i, n - 2) if w else i for i, n, w in zip(indices, shape, walls)]
    low = [(i - 1) % n if p else np.maximum(i - 1, 0) for i, n, p in zip(indices, shape, model.periodic)]
    if not electric:
        mu = np.broadcast_to(np.asarray(materials.mu_r), shape)
        before = high.copy()
        before[axis] = low[axis]
        left, right = mu[np.ix_(*before)], mu[np.ix_(*high)]
        yield np.where(left == right, right, 2 / (1 / left + 1 / right))
        return
    a, b = (i for i in range(3) if i != axis)
    corners = [np.ix_(*(low[j] if j in back else high[j] for j in range(3)))
               for back in ((), (a,), (b,), (a, b))]

    def mean(cells):
        values = np.broadcast_to(np.asarray(cells), shape)
        return _edge_mean_four([values[corner].astype(materials.eps_r.dtype, copy=False) for corner in corners])

    eps = mean(materials.eps_r)
    yield eps
    yield mean(materials.sigma)
    if model.assembly[6] is None:
        yield np.asarray(0.)
    else:
        own = np.ix_(*indices)
        chi, cell = np.asarray(model.assembly[6])[own], np.broadcast_to(np.asarray(materials.eps_r), shape)[own]
        yield np.where(eps == cell, chi, chi * (eps / cell))
    if lorentz is not None:
        for mask in lorentz[1]:
            yield mean(mask)


def _release_enclosed_faces(target):
    """Leave mu_r free on an H face whose four E edges are metal: its H never changes in either solver."""
    metal = target == _PEC
    if not metal.any():
        return
    for electric, axis, view in _components():
        if electric:
            continue
        enclosed = np.ones(target[view].shape, bool)
        for a in (a for a in range(3) if a != axis):
            edges = metal[tuple(slice(0, None, 2) if b == a else s for b, s in enumerate(view))]
            before = np.arange(enclosed.shape[a])
            for k in (before, (before + 1) % edges.shape[a]):
                enclosed &= np.take(edges, k, axis=a)
        target[view][enclosed] = _FREE


def _targets(model, media, unit_m, field_unit):
    """Zero is unconstrained, one is PEC, tuples constrain E and scalars constrain H."""
    walls = unpadded_high_walls(model.grid)
    shape = tuple(2 * n - int(not p) for n, p in zip(model.grid.shape, model.periodic))
    target = np.zeros(shape, np.uint8)
    codes = {_AIR: 2, 1.: 3}
    lorentz = model.assembly[2]
    poles = [susceptibility(float(p.omega_0), float(p.delta), float(p.kappa), unit_m)
             for p in lorentz[0]] if lorentz else []
    scale = unit_m / (C0 * EPS_0)
    for electric, axis, view in _components():
        size = target[view].shape
        for slab in _slabs(size):
            indices = [np.arange(n)[s] for n, s in zip(size, slab)]
            rows, index = _groups(_samples(model, electric, axis, indices, walls))
            keys = []
            for row in rows:
                if electric:
                    eps, sigma, chi, *weights = row
                    terms = combine_terms((*term[:3], term[3] * weight) for term, weight in zip(poles, weights, strict=True))
                    key = eps, sigma * scale / eps, chi * field_unit**2, terms
                else:
                    key = row[0]
                keys.append(codes.setdefault(key, len(codes) + 2))
            if len(codes) + 1 > np.iinfo(target.dtype).max:
                target = target.astype(np.min_scalar_type(len(codes) + 1))
            part = target[view][slab]
            values = np.asarray(keys, dtype=target.dtype)[index]
            part[...] = values.reshape(part.shape) if values.ndim else values
            if electric and model.pec_edges is not None:
                part[np.asarray(model.pec_edges[axis])[np.ix_(*indices)]] = _PEC
        if electric:
            for a, wrap in enumerate(model.periodic):
                if a != axis and not wrap:
                    np.moveaxis(target[view], a, 0)[[0, -1]] = _FREE
    _release_enclosed_faces(target)
    mixed = [code for key, code in codes.items() if isinstance(key, tuple) and key[1] and (key[2] or key[3])]
    if mixed:
        for slab in _slabs(shape):
            bad = np.isin(target[slab], mixed)
            if bad.any():
                point = np.unravel_index(bad.argmax(), bad.shape)
                node = tuple((int(i) + (s.start or 0)) // 2 for i, s in zip(point, slab))
                names = ", ".join(repr(m.name) for m in media if m.d_conductivity or m.e_chi3 or m.susceptibilities)
                raise refuse(f"a mixed E edge at padded index {node} in a design with {names}",
                             "Meep's D_conductivity would also multiply the Kerr or pole response")
    return target, codes


def _extent(obj):
    if obj.kind == "sphere":
        return np.full(3, obj.radius)
    if obj.kind == "cylinder":
        return np.where(obj.axes[0], obj.height / 2, obj.radius)
    if obj.axes:
        return np.abs(np.asarray(obj.axes)).T @ np.asarray(obj.size) / 2
    return np.asarray(obj.size) / 2


def _images(objects, periods, dx):
    """Emit seam images in paint order without repeating through a PML."""
    for obj in objects:
        reaches = _extent(obj)
        shifts = []
        size = list(obj.size)
        for a, (period, center, reach) in enumerate(zip(periods, obj.center, reaches)):
            offsets = [0.]
            if period:
                if obj.kind == "block" and not obj.axes and size[a] >= period - dx * 1e-8:
                    size[a] += 2 * period
                else:
                    if center - reach <= dx * 1e-6:
                        offsets.append(period)
                    if center + reach >= period - dx * 1e-6:
                        offsets.append(-period)
            shifts.append(offsets)
        for offset in product(*shifts):
            yield replace(obj, center=tuple(float(c + d) for c, d in zip(obj.center, offset)), size=tuple(size))


def _distance(obj, xyz, margin):
    if obj.kind == "block":
        return np.maximum.reduce([np.abs(sum(v * q for v, q in zip(axis, xyz))) - width / 2 - margin
                                  for axis, width in zip(obj.axes, obj.size)])
    if obj.kind == "sphere":
        return np.sqrt(sum(q**2 for q in xyz)) - obj.radius
    axis = obj.axes[0].index(1.)
    radial = np.sqrt(sum(q**2 for a, q in enumerate(xyz) if a != axis)) - obj.radius
    return np.maximum(radial, np.abs(xyz[axis]) - obj.height / 2 - margin)


def _paint(front, lines, obj, code, dx, surface=None):
    """Paint one primitive on a component grid and retain even buried seams."""
    margin = 1e-6 * dx if obj.index >= 0 else 0.
    reach = margin if obj.kind == "block" and not obj.axes else 3e-6 * dx
    half = _extent(obj)
    bounds = tuple(slice(line.searchsorted(c - h - reach), line.searchsorted(c + h + reach, side="right"))
                   for line, c, h in zip(lines, obj.center, half))
    if any(s.start == s.stop for s in bounds):
        return
    local = [line[s] - c for line, s, c in zip(lines, bounds, obj.center)]
    if obj.kind == "block" and not obj.axes:
        front[bounds] = code
        if surface is not None:
            for a, (x, h) in enumerate(zip(local, half)):
                face = np.abs(np.abs(x) - h) <= 3e-6 * dx
                np.moveaxis(surface[bounds], a, 0)[face] = True
        return
    for slab in _slabs(front[bounds].shape):
        xyz = np.ix_(*(line[s] for line, s in zip(local, slab)))
        distance = _distance(obj, xyz, margin)
        front[bounds][slab][distance <= 0.] = code
        if surface is not None:
            surface[bounds][slab] |= np.abs(distance) <= 3e-6 * dx


def _replay(target, codes, media, objects, dx, pads, needed=None):
    """Apply last-object ownership to each Yee sublattice, one component at a time."""
    lookup = {m.ident: m for m in media}
    split = False
    for electric, axis, view in _components():
        want = target[view]
        lines = [(np.arange(n) + s.start * .5 - pad) * dx for n, s, pad in zip(want.shape, view, pads)]
        front = np.full(want.shape, codes[_AIR if electric else 1.], target.dtype)
        surface = None if needed is None else needed[view]
        for obj in objects:
            medium = lookup[obj.ident]
            code = codes.get(_electric(medium) if electric else medium.mu, _FREE)
            if medium.is_metal:
                code = _PEC if electric else codes[1.]
                if needed is not None:
                    continue
            _paint(front, lines, obj, code, dx, surface)
        if needed is None:
            wrong = (front != want) & (want != _FREE)
            if wrong.any():
                idx = np.unravel_index(wrong.argmax(), wrong.shape)
                point = tuple(int(i) for i in idx)
                component = ("E" if electric else "H") + "xyz"[axis]
                keys = {value: key for key, value in codes.items()}
                keys.update({_PEC: "metal", _FREE: "unrecognized medium"})
                raise RuntimeError(f"Internal Meep replay mismatch at {component}{point} on the padded grid: "
                                   f"expected {keys[want[idx]]}, painted {keys[front[idx]]}")
        else:
            surface |= front != want
            front.fill(0)
            for obj in objects:
                if obj.is_metal:
                    _paint(front, lines, obj, _PEC, dx, surface)
            if electric:
                split |= bool(np.any((want != _FREE) & ((front == _PEC) != (want == _PEC))))
            else:
                split |= bool(np.any((front == _PEC) & (want != _FREE) & (want != codes[1.])))
            surface &= want > _PEC
    return split


def _boxes(target, needed, codes, metal=False):
    """Grow each seed across compatible planes, tracking E and H independently."""
    electric = np.zeros(len(codes) + 2, dtype=target.dtype)
    magnetic = np.zeros_like(electric)
    for key, code in codes.items():
        (electric if isinstance(key, tuple) else magnetic)[code] = code
    flat = needed.reshape(-1)
    offset = 0
    while offset < flat.size:
        offset += int(flat[offset:].argmax())
        if not flat[offset]:
            break
        seed = np.unravel_index(offset, target.shape)
        region = [slice(i, i + 1) for i in seed]
        e, h = electric[target[seed]], magnetic[target[seed]]
        if metal:
            e, h = _PEC, codes[1.]
        for axis in range(3):
            for step in (1, -1):
                last_e, last_h = e, h
                gap = 0
                plane = region.copy()
                k = region[axis].stop if step == 1 else region[axis].start - 1
                while 0 <= k < target.shape[axis]:
                    plane[axis] = slice(k, k + 1)
                    active = needed[tuple(plane)].any()
                    gap = 0 if active else gap + 1
                    if gap > 1:
                        break
                    values = target[tuple(plane)]
                    es, hs = electric[values], magnetic[values]
                    ne, nh = e or es.max(), h or hs.max()
                    if np.any((es != 0) & (es != ne)) or np.any((hs != 0) & (hs != nh)):
                        break
                    e, h = ne, nh
                    if active:
                        region[axis] = slice(min(k, region[axis].start), max(k + 1, region[axis].stop))
                        last_e, last_h = e, h
                    k += step
                e, h = last_e, last_h
        needed[tuple(region)] = False
        bounds = [(int(s.start), int(s.stop - 1)) for s in region]
        yield bounds, (int(e), int(h))


def _block(bounds, ident, metal, dx, pads):
    center = tuple(((a + b) / 4 - pad) * dx for (a, b), pad in zip(bounds, pads))
    size = tuple((b - a + 1) * .5 * dx for a, b in bounds)
    return _Object(-1, "block", ident, metal, center, size)


def realize_yee(model, objects, media, unit_m, field_unit):
    """Return the checked media and geometry in the script's paint order."""
    dx = float(model.grid.dx) / unit_m
    pads = tuple(int(p) for p in model.grid.axis_pads)
    periods = tuple(n * dx if p else 0. for n, p in zip(model.grid.shape, model.periodic))
    originals = tuple(_images(objects, periods, dx))
    target, codes = _targets(model, media, unit_m, field_unit)
    needed = np.zeros(target.shape, bool)
    split = _replay(target, codes, media, originals, dx, pads, needed)
    keys = {code: key for key, code in codes.items()}
    corrections = []
    extra: dict = {}
    for bounds, pair in _boxes(target, needed, codes):
        if pair not in extra:
            eps, loss, chi, poles = keys.get(pair[0], _AIR)
            mu = keys.get(pair[1], 1.)
            ident = f"yee_{len(extra)}"
            extra[pair] = _Medium(ident, ident, False, eps, mu, loss, chi, poles)
        corrections.append(_block(bounds, extra[pair].ident, False, dx, pads))
    metals = tuple(o for o in originals if o.is_metal)
    if split:
        metal_id = metals[0].ident
        np.equal(target, _PEC, out=needed)
        plates = (_block(bounds, metal_id, True, dx, pads)
                  for bounds, _ in _boxes(target, needed, codes, metal=True))
        metals = tuple(_images(plates, periods, dx))
    del needed
    blocks = tuple(_images(corrections, periods, dx))
    geometry = tuple(o for o in originals if not o.is_metal) + blocks + metals
    emitted = (*media, *extra.values())
    _replay(target, codes, emitted, geometry, dx, pads)
    return emitted, geometry, len(blocks)
