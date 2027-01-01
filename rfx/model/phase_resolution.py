"""Scalar passive phase-wavenumber envelope on [0, freq_max]."""

import heapq
import math

from rfx.core.yee import EPS_0
from rfx.errors import RfxRefusal
from rfx.model.volume_order import _read, visible_geometry


def _number(x):
    x = getattr(x, "si", x)
    if callable(x) or getattr(x, "ndim", 0) != 0:
        raise RfxRefusal("A spatial material map needs dx_override= or Simulation(dx=) and a local wavelength check.")
    value = float(x)
    if not math.isfinite(value) or value < 0:
        raise RfxRefusal("Phase resolution requires finite passive scalar parameters. Check the material declaration.")
    return value


def _spectrum(mat, freq_max):
    """Terms of y epsilon at y = (f/freq_max)^2, with positive loss."""
    omega = 2*math.pi*float(freq_max)
    mu = _number(_read(mat, "mu_r", 1.))
    eps = _number(_read(mat, "eps_r", 1.))
    loss = _number(_read(mat, "sigma", 0.))/(omega*EPS_0)
    debye = [(_number(p.delta_eps), omega*_number(p.tau))
             for p in _read(mat, "debye_poles", ()) or ()]

    def background(y):
        x = math.sqrt(y)
        value = complex(y*eps, x*loss)
        for strength, t in debye:
            value += strength*y/complex(1., -x*t)
        return value

    oscillators = []
    for pole in _read(mat, "lorentz_poles", ()) or ():
        strength = _number(pole.kappa)/omega**2
        if not strength:
            continue
        r = _number(pole.omega_0)/omega
        b = 2*_number(pole.delta)/omega
        if 0 < r <= 1 and b == 0:
            raise RfxRefusal("An undamped pole inside the band has no finite wavelength bound. "
                             "Specify physical damping or choose a band below the pole.")
        a = r*r
        t = b*b-2*a
        real_peak = a*r/(r+b) if r else 0.
        imag_peak = (t+math.hypot(t, math.sqrt(12.)*a))/2
        oscillators.append((strength, a, b, real_peak, imag_peak))
    return mu, background, oscillators


def _term(y, strength, a, b):
    if y == 0:
        return complex(-strength if a == b == 0 else 0.)
    return strength*y/complex(a-y, -b*math.sqrt(y))


def phase_bound(mat, freq_max):
    """Upper bound on max f Re sqrt(mu epsilon(f)) divided by freq_max.

    Both background components increase. Each oscillator has at most one
    interior maximum per component. Bisect the largest interval envelope
    toward 0.1% excess over a sample. Only the upper bound sets the pitch.
    """
    mu, background, poles = _spectrum(mat, freq_max)

    def index(z):
        size = abs(z)
        if z.real < 0:
            return math.sqrt(mu/2)*z.imag/math.sqrt(size-z.real)
        return math.sqrt(mu*(size+z.real)/2)

    def interval(lo, hi):
        upper = point = background(hi)
        for s, a, b, yr, yi in poles:
            left, right = _term(lo, s, a, b), _term(hi, s, a, b)
            point += right
            re = max(left.real, right.real)
            if a and b and lo <= yr <= hi:
                r = math.sqrt(a)
                re = max(re, s*a/(b*(2*r+b)))
            im = max(left.imag, right.imag)
            if b and lo <= yi <= hi:
                im = max(im, _term(yi, s, a, b).imag)
            upper += complex(re, im)
        return index(upper), index(point)

    bound, best = interval(0., 1.)
    heap = [(-bound, 0., 1.)]
    while -heap[0][0] > best*1.001:
        _, lo, hi = heap[0]
        mid = (lo+hi)/2
        if mid == lo or mid == hi or len(heap) >= 4096:
            break
        heapq.heappop(heap)
        for start, end in ((lo, mid), (mid, hi)):
            upper, sample = interval(start, end)
            best = max(best, sample)
            heapq.heappush(heap, (-upper, start, end))
    bound = -heap[0][0]
    if not math.isfinite(bound):
        raise RfxRefusal("No finite phase wavelength bound. Check the pole strengths and damping.")
    return bound


def bulk_skin_depth(mat, freq_max):
    """Attenuation length in a conducting volume, including all poles."""
    from rfx.grid import C0
    if not _read(mat, "sigma", 0.):
        return None
    mu, background, poles = _spectrum(mat, freq_max)
    z = background(1.) + sum(_term(1., s, a, b) for s, a, b, _, _ in poles)
    if z.imag <= z.real or mu == 0:
        return None
    return C0/(2*math.pi*float(freq_max)*math.sqrt(mu*(abs(z)-z.real)/2))


def geometry_bound(geometry, materials, freq_max, pec_threshold=1.e6):
    """Vacuum and distinct bulk materials surviving later volume writes."""
    result = 1.
    seen = set()
    for _, _, name, metal in visible_geometry(geometry, materials, pec_threshold):
        mat = materials.get(name, {})
        if name not in seen and not metal and not _read(mat, "surface_only", False):
            result = max(result, phase_bound(mat, freq_max))
            seen.add(name)
    return result
