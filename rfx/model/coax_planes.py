"""Physical TE11/TE21 clearance budget for a uniform TEM voltage ladder."""
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq
from scipy.special import jvp, yvp

from rfx.errors import RfxRefusal, RfxUnsupported
from rfx.grid import C0

KAPPA = 0.54
TOLERANCE = 1e-2
JUNCTION_TOLERANCE_FRACTION = 0.8
SOURCE_TOLERANCE_FRACTION = 0.1
JUNCTION_AMPLITUDE = A0 = 1.0
SOURCE_TE11_AMPLITUDE = A_SRC = 1.44e-3
SOURCE_TE21_AMPLITUDE = A_21 = 6.64e-3
TE11_RATE_FACTOR = 1.0
TE21_RATE_FACTOR = 0.9313
PTFE_EPS_R = 2.1
SHORTEST_LINE_FRACTION = 0.75
BIN_COUNT = 41
PLANE_COUNT = N_PLANES = 12
DECAY_LENGTHS = 40
SPACING_ROUNDING = 1e-9
CLEARANCE_SCAN_FACTOR = 50
GAP_FLOOR_CELLS = 2
LINE_EXTRA_CELLS = 5
RADIUS_RATIO_LIMIT = 100.0
LOAD_PHASES, LOAD_MAGNITUDES = 24, (1.0, 0.3)
TE11_PHASES, TE21_PHASES = 12, 6
CUTOFF_SCAN = (0.01, 12, 1e-3)
_ang = lambda n: np.exp(2j * np.pi * np.arange(n) / n)
G, P1, P2 = [x.ravel() for x in np.meshgrid(
    np.concatenate([m * _ang(LOAD_PHASES) for m in LOAD_MAGNITUDES]),
    _ang(TE11_PHASES), _ang(TE21_PHASES), indexing='ij')]


class CoaxPlaneRuleResult(NamedTuple):
    """Cell distances, search witnesses and the first two TE cutoffs."""
    start_cells: int
    spacing_cells: int
    clearance_a: int
    clearance_b: int
    clearance_cells: int
    shield_gap_cells: int
    min_line_cells: int
    start_fallback: bool
    clearance_fallback: bool
    search_bound: int
    cutoff_wavenumber_te11: float
    cutoff_wavenumber_te21: float
    cutoff_frequency_te11: float


class _LineInputs(NamedTuple):
    dz: float
    frequencies: object
    beta: object
    alpha_te11: object
    alpha_te21: object
    spacing: int
    search_bound: int
    gap: int
    cutoff_wavenumber_te11: float
    cutoff_wavenumber_te21: float
    cutoff_frequency_te11: float


def layout_kappa(layout_tolerance):
    """Only the two measured layout budgets are admitted."""
    if isinstance(layout_tolerance, bool) or layout_tolerance not in (1e-2, 1e-3):
        raise RfxUnsupported('layout_tolerance must be 1e-2 or 1e-3')
    return 0.54 if layout_tolerance == 1e-2 else 1.09


def coax_freq_min(freq_min, freq_max):
    """Resolve the closed measurement band before layout or stepping."""
    low = freq_max / 10 if freq_min is None else float(freq_min)
    if not np.isfinite(low) or not 0 < low < freq_max:
        raise RfxRefusal(f'coaxial line: freq_min must satisfy 0 < freq_min < freq_max; got freq_min {low:.6g} Hz and freq_max {freq_max:.6g} Hz; pass freq_min= inside that band')
    return low


def _cutoff_wavenumber(inner, outer, m):
    cr = outer / inner
    x = np.arange(*CUTOFF_SCAN)
    def fn(t):
        return jvp(m, t) * yvp(m, cr * t) - jvp(m, cr * t) * yvp(m, t)
    y = fn(x)
    finite = np.isfinite(y[:-1]) & np.isfinite(y[1:])
    indices = np.flatnonzero(finite & (np.sign(y[:-1]) != np.sign(y[1:])))
    if not indices.size:
        raise RfxUnsupported(f'coaxial line: cutoff scan holds no TE{m}1 root for ratio {cr:.6g}')
    i = indices[0]
    root = brentq(fn, x[i], x[i + 1]) / inner
    if not np.isfinite(root) or root <= 0:
        raise RfxUnsupported(f'coaxial line: invalid TE{m}1 cutoff root')
    return root


def _fit_reflection(z, V):
    D = float(np.diff(z).mean())
    z0 = float(z.mean())
    h = np.sum((V[..., :-2] + V[..., 2:]) * V[..., 1:-1].conj(), -1) / np.sum(abs(V[..., 1:-1]) ** 2, -1) / 2
    g = np.arccosh(h + 0j) / D
    g = np.where(g.imag < 0, g.conj(), g)
    e1, e2 = np.exp(g[..., None] * (z - z0)), np.exp(-g[..., None] * (z - z0))
    a11, a22 = np.sum(abs(e1) ** 2, -1), np.sum(abs(e2) ** 2, -1)
    a12 = np.sum(e1.conj() * e2, -1)
    b1, b2 = np.sum(e1.conj() * V, -1), np.sum(e2.conj() * V, -1)
    det = a11 * a22 - abs(a12) ** 2
    A = (a22 * b1 - a12 * b2) / det
    B = (a11 * b2 - a12.conj() * b1) / det
    return B * np.exp(g * z0) / (A * np.exp(-g * z0))


def _line_inputs(inner, outer, eps_r, dz, freq_max, freq_min, kappa):
    from .coax_line import coax_shield_gap_cells
    kc1, kc2 = (_cutoff_wavenumber(inner, outer, m) for m in (1, 2))
    fc1 = kc1 * C0 / (2 * np.pi * np.sqrt(eps_r))
    if freq_max >= fc1:
        raise RfxUnsupported(f'coaxial line: freq_max {freq_max/1e9:.6g} GHz is at or above the TE11 cutoff {fc1/1e9:.6g} GHz; lower freq_max below {fc1/1e9:.6g} GHz')
    f = np.linspace(freq_min, freq_max, BIN_COUNT)
    b = 2 * np.pi * f * np.sqrt(eps_r) / C0
    a1, a2 = np.sqrt(kc1 ** 2 - b ** 2), np.sqrt(kc2 ** 2 - b ** 2)
    return _LineInputs(dz, f, b, a1, a2,
        int(np.ceil(kappa / b[-1] / dz - SPACING_ROUNDING)),
        int(np.ceil(DECAY_LENGTHS / (a1[-1] * dz))),
        coax_shield_gap_cells(outer, dz), kc1, kc2, fc1)


def _start_error(z, beta, alpha_te11, alpha_te21):
    b, a1, a2 = (x[:, None, None] for x in (beta, alpha_te11, alpha_te21))
    V = (np.exp(1j * b * z) + G[:, None] * np.exp(-1j * b * z)
         + JUNCTION_AMPLITUDE * P1[:, None] * np.exp(-a1 * z)
         + JUNCTION_AMPLITUDE * P2[:, None] * np.exp(-a2 * z))
    return abs(_fit_reflection(z, V) - G).max(-1)


def _source_error(z, beta, alpha_te11, alpha_te21, source_position):
    b, a1, a2 = (x[:, None, None] for x in (beta, alpha_te11, alpha_te21))
    V = (np.exp(1j * b * z) + G[:, None] * np.exp(-1j * b * z)
         + SOURCE_TE11_AMPLITUDE * P1[:, None] * np.exp(-a1 * (source_position - z))
         + SOURCE_TE21_AMPLITUDE * P2[:, None] * np.exp(-a2 * (source_position - z)))
    return abs(_fit_reflection(z, V) - G).max(-1)


def _start_errors(inputs):
    def error(n, selection):
        z = inputs.dz * (n + inputs.spacing * np.arange(PLANE_COUNT))
        values = _start_error(z, inputs.beta[selection], TE11_RATE_FACTOR * inputs.alpha_te11[selection], TE21_RATE_FACTOR * inputs.alpha_te21[selection])
        if not np.all(np.isfinite(values)):
            raise RfxUnsupported(f'coaxial line: plane fit error is not finite at {n} cells in the first-plane offset search')
        return values
    return lambda n: float(error(n, slice(1))[0]), lambda n: error(n, slice(None))


def _source_errors(inputs, start):
    z = inputs.dz * (start + inputs.spacing * np.arange(PLANE_COUNT))
    def error(n, selection):
        values = _source_error(z, inputs.beta[selection], TE11_RATE_FACTOR * inputs.alpha_te11[selection], TE21_RATE_FACTOR * inputs.alpha_te21[selection], z[-1] + n * inputs.dz)
        if not np.all(np.isfinite(values)):
            raise RfxUnsupported(f'coaxial line: plane fit error is not finite at {n} cells in the source clearance search')
        return values
    return lambda n: float(error(n, slice(1))[0]), lambda n: error(n, slice(None))


def _bisect(error, threshold, bound):
    if error(bound) > threshold:
        return None
    if error(0) <= threshold:
        return 0
    lo, hi = 0, bound
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if error(mid) > threshold:
            lo = mid
        else:
            hi = mid
    return hi


def _search(one, every, threshold, bound):
    n1 = _bisect(one, threshold, bound)
    if n1 is None:
        return None, False
    checked = every(n1)
    if not np.all(np.isfinite(checked)):
        raise RfxUnsupported('coaxial line: non-finite all-bin layout error')
    if checked.max() <= threshold:
        return n1, False
    return _bisect(lambda n: every(n).max(), threshold, bound), True


def _closed_form_clearance(inputs, start, junction_threshold, source_threshold):
    a1t = TE11_RATE_FACTOR * float(inputs.alpha_te11[-1])
    a2t = TE21_RATE_FACTOR * float(inputs.alpha_te21[-1])
    g = a1t * start * inputs.dz - np.log(JUNCTION_AMPLITUDE / junction_threshold)
    cc = np.arange(0, CLEARANCE_SCAN_FACTOR * inputs.search_bound + 1)
    two = np.exp(g) * (SOURCE_TE11_AMPLITUDE * np.exp(-a1t * cc * inputs.dz) + SOURCE_TE21_AMPLITUDE * np.exp(-a2t * cc * inputs.dz))
    ok = np.flatnonzero(two <= source_threshold)
    return int(cc[ok[0]]) if ok.size else None


@lru_cache(maxsize=128)
def _coax_plane_rule(inner, outer, eps_r, dz, freq_max, freq_min, kappa, tolerance):
    inputs = _line_inputs(inner, outer, eps_r, dz, freq_max, freq_min, kappa)
    if inputs.spacing < 1:
        raise RfxRefusal(f'coaxial line: kappa {kappa:.6g} rad gives a plane spacing of 0 cells; use a larger kappa')
    phase = inputs.beta[-1] * inputs.spacing * dz
    if phase >= np.pi:
        raise RfxRefusal(f'coaxial line: phase step {phase:.6g} rad is at or above pi; use a smaller kappa or a finer dz')
    tc, ts = JUNCTION_TOLERANCE_FRACTION * tolerance, SOURCE_TOLERANCE_FRACTION * tolerance
    start_one, start_every = _start_errors(inputs)
    start, sf = _search(start_one, start_every, tc, inputs.search_bound)
    if start is None:
        raise RfxUnsupported(f'coaxial line: no first-plane offset up to {inputs.search_bound} cells keeps fit error at or below {tc:.6g}; use a larger tolerance=')
    ca = _closed_form_clearance(inputs, start, tc, ts)
    if ca is None:
        raise RfxUnsupported(f'coaxial line: closed-form source clearance exceeds scan bound of {CLEARANCE_SCAN_FACTOR * inputs.search_bound} cells; use a larger tolerance=')
    source_one, source_every = _source_errors(inputs, start)
    cb, cf = _search(source_one, source_every, ts, inputs.search_bound)
    if cb is None:
        raise RfxUnsupported(f'coaxial line: no source clearance up to {inputs.search_bound} cells keeps fit error at or below {ts:.6g}; use a larger tolerance=')
    clearance = max(ca, cb)
    length = start + (PLANE_COUNT - 1) * inputs.spacing + clearance + inputs.gap + LINE_EXTRA_CELLS
    return CoaxPlaneRuleResult(start, inputs.spacing, ca, cb, clearance, inputs.gap, length,
        sf, cf, inputs.search_bound, inputs.cutoff_wavenumber_te11, inputs.cutoff_wavenumber_te21, inputs.cutoff_frequency_te11)


def coax_plane_rule(*, inner_radius, outer_radius, eps_r, dz, freq_max, freq_min=None, kappa=None, tolerance=None):
    """Search the declared 41-bin, 3456-load clearance model in float64.

    The one-bin bisection is accepted only after checking every declared bin.
    The only cache contains complete results for concrete scalar inputs.
    """
    supplied = dict(inner_radius=inner_radius, outer_radius=outer_radius, eps_r=eps_r,
        dz=dz, freq_max=freq_max, kappa=KAPPA if kappa is None else kappa,
        tolerance=TOLERANCE if tolerance is None else tolerance)
    values = {}
    for name, value in supplied.items():
        try:
            values[name] = float(value)
        except (TypeError, ValueError) as error:
            raise RfxRefusal(f'coaxial line: {name} must be a concrete real number, because the plane layout is fixed before tracing; got {type(value).__name__}') from error
    if freq_min is not None:
        try:
            freq_min = float(freq_min)
        except (TypeError, ValueError) as error:
            raise RfxRefusal(f'coaxial line: freq_min must be a concrete real number, because the plane layout is fixed before tracing; got {type(freq_min).__name__}') from error
    for name in ('inner_radius', 'outer_radius', 'eps_r', 'dz', 'freq_max', 'kappa'):
        if not np.isfinite(values[name]) or values[name] <= 0:
            raise RfxRefusal(f'coaxial line: {name} must be a finite positive number; got {values[name]!r}')
    inner, outer = values['inner_radius'], values['outer_radius']
    if outer <= inner:
        raise RfxRefusal(f'coaxial line: outer_radius must exceed inner_radius; got inner {inner*1e3:.6g} mm and outer {outer*1e3:.6g} mm')
    low = coax_freq_min(freq_min, values['freq_max'])
    t = values['tolerance']
    if not np.isfinite(t) or not 0 < t < 1:
        raise RfxRefusal(f'coaxial line: tolerance must satisfy 0 < tolerance < 1; got {t!r}')
    if outer / inner >= RADIUS_RATIO_LIMIT:
        raise RfxUnsupported(f'coaxial line: outer to inner radius ratio {outer/inner:.6g} is at or above {RADIUS_RATIO_LIMIT:g}')
    return _coax_plane_rule(inner, outer, values['eps_r'], values['dz'], values['freq_max'], low, values['kappa'], t)


def shorter_line_frequency(rule, **line):
    """A ``freq_max`` at which the same line needs fewer cells than ``rule``, with that count, or None.

    The planes close up as ``freq_max`` rises, and the decay lengths before
    them grow towards the TE11 cutoff. The sum is smallest near 0.75 of it.
    """
    freq_max = float(f'{SHORTEST_LINE_FRACTION * rule.cutoff_frequency_te11:.3g}')
    try:
        cells = coax_plane_rule(freq_max=freq_max, **line).min_line_cells
    except (RfxRefusal, RfxUnsupported):
        return None
    return (freq_max, cells) if cells < rule.min_line_cells else None
