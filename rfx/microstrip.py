"""Closed-form microstrip transmission-line synthesis and analysis.

Host-side (numpy/math) analytical helpers for the single most common RF
design task: *what trace width gives a target characteristic impedance on
a given substrate?* The analysis functions are closed-form; width synthesis
is a numerical inversion of the analysis. None of them runs a simulation,
and they are intentionally decoupled from JAX.

Formula source
--------------
Characteristic impedance and effective permittivity use the
**Hammerstad–Jensen** quasi-static synthesis/analysis equations as
presented in:

    E. Hammerstad and O. Jensen, "Accurate Models for Microstrip
    Computer-Aided Design," IEEE MTT-S International Microwave Symposium
    Digest, 1980, pp. 407-409.

and reproduced in standard references (e.g. Pozar, *Microwave
Engineering*, 4th ed., §3.8; Wadell, *Transmission Line Design
Handbook*). The effective-permittivity term uses the Hammerstad form

    eps_eff = (eps_r + 1)/2 + (eps_r - 1)/2 * (1 + 12 h / w)^(-1/2)

with the thin-line ``(w/h < 1)`` correction term, and the impedance is
the standard two-regime Wheeler/Hammerstad expression. Width synthesis
inverts that analysis numerically (bisection on the impedance over
``0.05 <= w/h <= 20``), so the width is monotonic in the target impedance;
the Wheeler closed form (Pozar eqs. 3.197) is kept only as the extrapolation
for targets outside that range.

Accuracy
--------
The quasi-static Hammerstad–Jensen model is accurate to roughly **1 %**
for ``0.05 <= w/h <= 20`` and ``eps_r <= ~13`` at low frequency. It
ignores conductor thickness, dispersion (frequency dependence of
``eps_eff``), and surface roughness, so it is a starting-point synthesis
tool — not a substitute for a full-wave solve. All lengths are in metres.
 ``_ETA_0`` is the free-space wave impedance in ohms."""

from __future__ import annotations

from rfx.errors import AccuracyWarning
from dataclasses import dataclass
import math
import warnings

_ETA_0 = 376.730313668


def _validate_geometry(height: float, eps_r: float, *, width: float | None = None) -> None:
    """Validate common microstrip inputs, raising ValueError on bad input."""
    if width is not None and not (width > 0.0):
        raise ValueError(f"width must be positive (metres), got {width!r}")
    if not (height > 0.0):
        raise ValueError(f"height must be positive (metres), got {height!r}")
    if not (eps_r >= 1.0):
        raise ValueError(f"eps_r must be >= 1.0, got {eps_r!r}")


def microstrip_eps_eff(width: float, height: float, eps_r: float) -> float:
    """Effective relative permittivity of a microstrip line (Hammerstad).

    Parameters
    ----------
    width : float
        Conductor (trace) width in metres.
    height : float
        Substrate (dielectric) thickness in metres.
    eps_r : float
        Substrate relative permittivity (dimensionless, >= 1).

    Returns
    -------
    float
        Effective relative permittivity ``eps_eff`` seen by the quasi-TEM
        mode (``1 <= eps_eff <= eps_r``).

    Notes
    -----
    Uses the Hammerstad form (Pozar §3.8, eq. 3.195); the
    ``(w/h < 1)`` branch adds the ``(1 - w/h)^2`` thin-line correction.
    """
    _validate_geometry(height, eps_r, width=width)
    u = width / height
    if u >= 1.0:
        f = (1.0 + 12.0 / u) ** -0.5
    else:
        f = (1.0 + 12.0 / u) ** -0.5 + 0.04 * (1.0 - u) ** 2
    return (eps_r + 1.0) / 2.0 + (eps_r - 1.0) / 2.0 * f


def microstrip_impedance(
    width: float, height: float, eps_r: float
) -> tuple[float, float]:
    """Characteristic impedance and eps_eff of a microstrip line (analysis).

    Parameters
    ----------
    width : float
        Conductor (trace) width in metres.
    height : float
        Substrate (dielectric) thickness in metres.
    eps_r : float
        Substrate relative permittivity (dimensionless, >= 1).

    Returns
    -------
    (z0, eps_eff) : tuple of float
        ``z0`` is the characteristic impedance in ohms; ``eps_eff`` is the
        effective relative permittivity.

    Notes
    -----
    Two-regime Wheeler/Hammerstad expression (Pozar §3.8, eq. 3.196):

    * ``w/h <= 1``: ``z0 = eta_0 / (2*pi*sqrt(eps_eff))
      * ln(8 h/w + w/(4 h))``
    * ``w/h >= 1``: ``z0 = eta_0 / (sqrt(eps_eff)
      * (w/h + 1.393 + 0.667 ln(w/h + 1.444)))``
    """
    _validate_geometry(height, eps_r, width=width)
    eps_eff = microstrip_eps_eff(width, height, eps_r)
    u = width / height
    sqrt_eff = math.sqrt(eps_eff)
    if u <= 1.0:
        z0 = _ETA_0 / (2.0 * math.pi * sqrt_eff) * math.log(8.0 / u + u / 4.0)
    else:
        z0 = _ETA_0 / (sqrt_eff * (u + 1.393 + 0.667 * math.log(u + 1.444)))
    return z0, eps_eff


_WH_LOW = 0.05
_WH_HIGH = 20.0


def _width_ratio_closed_form(z0: float, eps_r: float) -> float:
    """Wheeler/Hammerstad closed-form ``w/h`` for ``z0`` (Pozar eq. 3.197).

    Used only for targets outside the impedance range of the validated
    ``w/h`` interval, where it is an extrapolation.
    """
    b = _ETA_0 * math.pi / (2.0 * z0 * math.sqrt(eps_r))
    if b > 1.0:
        u_wide = (2.0 / math.pi) * (
            b - 1.0 - math.log(2.0 * b - 1.0)
            + (eps_r - 1.0) / (2.0 * eps_r)
            * (math.log(b - 1.0) + 0.39 - 0.61 / eps_r)
        )
    else:
        u_wide = float("-inf")

    a = (
        z0 / 60.0 * math.sqrt((eps_r + 1.0) / 2.0)
        + (eps_r - 1.0) / (eps_r + 1.0) * (0.23 + 0.11 / eps_r)
    )
    u_narrow = 8.0 * math.exp(a) / (math.exp(2.0 * a) - 2.0)

    return u_wide if u_wide >= 2.0 else u_narrow


def microstrip_width(z0: float, height: float, eps_r: float) -> float:
    """Trace width that yields a target characteristic impedance (synthesis).

    Solves the inverse problem: *given* a desired ``z0`` (e.g. 50 ohm), a
    substrate thickness, and a substrate permittivity, return the
    microstrip conductor width.

    Parameters
    ----------
    z0 : float
        Target characteristic impedance in ohms (> 0).
    height : float
        Substrate (dielectric) thickness in metres.
    eps_r : float
        Substrate relative permittivity (dimensionless, >= 1).

    Returns
    -------
    float
        Conductor (trace) width in metres.

    Notes
    -----
    The width is found by bisection on :func:`microstrip_impedance` over
    ``0.05 <= w/h <= 20``, so the result is the width whose analysis impedance
    is ``z0`` and the function is monotonic in ``z0`` across ``w/h = 2``. For
    a target outside the impedance range of that interval, the Wheeler/Hammerstad
    closed form (Pozar §3.8, eq. 3.197) is returned as an extrapolation, with an
    :class:`~rfx.errors.AccuracyWarning`.
    """
    if not (z0 > 0.0):
        raise ValueError(f"z0 must be positive (ohm), got {z0!r}")
    _validate_geometry(height, eps_r)

    def impedance_at(u: float) -> float:
        return microstrip_impedance(u * height, height, eps_r)[0]

    z_max = impedance_at(_WH_LOW)
    z_min = impedance_at(_WH_HIGH)
    if z_min <= z0 <= z_max:
        # Impedance falls as w/h rises, so bisect in log(w/h) for the crossing.
        low, high = _WH_LOW, _WH_HIGH
        while high > low * (1.0 + 1e-13):
            middle = math.sqrt(low * high)
            if impedance_at(middle) > z0:
                low = middle
            else:
                high = middle
        return math.sqrt(low * high) * height

    u = _width_ratio_closed_form(z0, eps_r)
    warnings.warn(
        f"microstrip_width: z0={z0!r} ohm is outside the impedance range "
        f"[{z_min:.4g}, {z_max:.4g}] ohm of the Hammerstad-Jensen validated range "
        f"w/h in [0.05, 20] (eps_r={eps_r!r}); the returned width "
        f"(w/h={u:.3g}) is an extrapolation with degraded accuracy.",
        AccuracyWarning,
        stacklevel=2,
    )
    return u * height


def _require_range(name: str, value: float, low: float, high: float, of: str) -> None:
    if not (low <= value <= high):
        raise ValueError(f"{name} = {value:.4g} is outside {low:g} to {high:g}, the range of {of}")


def microstrip_open_end_extension(width: float, height: float, eps_r: float) -> float:
    """Length in metres by which the fringing field extends an open strip end.

    A strip that ends open behaves as if it were this much longer than its
    metal. Closed form of Kirschning, Jansen and Koster (Electronics Letters
    17(3), 1981), with the coefficients as the Qucs technical documentation
    gives them, eqs. 11.184-11.190, and the quasi-static
    :func:`microstrip_eps_eff`. Its stated error is 2.5 % for ``width / height``
    from 0.01 to 100 and ``eps_r`` from 1 to 50; other inputs raise
    ``ValueError``. ``width`` and ``height`` in metres.
    """
    e = microstrip_eps_eff(width, height, eps_r)
    u = width / height
    model = "the open-end formula of Kirschning, Jansen and Koster"
    _require_range("width / height", u, 0.01, 100.0, model)
    _require_range("eps_r", eps_r, 1.0, 50.0, model)
    q1 = (0.434907 * (e ** 0.81 + 0.26) / (e ** 0.81 - 0.189)
          * (u ** 0.8544 + 0.236) / (u ** 0.8544 + 0.87))
    q2 = 1.0 + u ** 0.371 / (2.358 * eps_r + 1.0)
    q3 = 1.0 + 0.5274 * math.atan(0.084 * u ** (1.9413 / q2)) / e ** 0.9236
    q4 = 1.0 + 0.0377 * (6.0 - 5.0 * math.exp(0.036 * (1.0 - eps_r))) * math.atan(0.067 * u ** 1.456)
    q5 = 1.0 - 0.218 * math.exp(-7.5 * u)
    return height * q1 * q3 * q5 / q4


@dataclass(frozen=True)
class OpenStubResonance:
    """One notch of an open shunt stub, with the parts of its estimate.

    ``frequency`` in Hz is where the stub is an odd number of quarter waves
    long: ``order * c / (4 * effective_length * sqrt(eps_eff))`` with
    ``order`` 1, 3, 5, ... The lengths are in metres:
    ``effective_length = length + open_end + junction``. ``junction`` is how
    far the point where the stub meets the line lies inside the edge of the
    through line, and is negative when it lies outside. ``eps_eff`` and
    ``junction`` are taken at ``frequency``. ``junction_limit`` in Hz is the
    first higher mode of the junction model, above which no notch is returned.
    """

    frequency: float
    order: int
    effective_length: float
    length: float
    open_end: float
    junction: float
    eps_eff: float
    junction_limit: float


def open_stub_resonances(length: float, width: float, height: float, eps_r: float, *,
                         through_width: float, count: int = 1) -> tuple[OpenStubResonance, ...]:
    """Estimate where an open stub on a microstrip line notches the transmission.

    No simulation runs. The stub leaves a straight through line at a right
    angle and ends open; ``S21`` has a notch where it is a quarter wave long,
    and again at three quarters, five quarters and so on.

    Parameters
    ----------
    length : float
        Stub length in metres, from the edge of the through line to the open
        end of the metal.
    width, height, eps_r : float
        Stub width and substrate thickness in metres, relative permittivity
        of the substrate.
    through_width : float
        Width of the through line in metres.
    count : int
        How many notches to return, lowest first.

    Returns
    -------
    tuple of OpenStubResonance

    Notes
    -----
    The electrical length is the metal, plus the fringing field at the open
    end (:func:`microstrip_open_end_extension`), plus the junction term
    ``through_width / 2 - d``, where ``d`` is the distance of the stub's
    reference plane from the centre of the through line in Hammerstad's
    T-junction model (E. Hammerstad, IEEE MTT-S Digest 1981, pp. 54-56, with
    the coefficients as the Qucs technical documentation gives them, eqs.
    11.207-11.216)::

        d = D * (0.5 - r * (0.05 + 0.7 exp(-1.6 r) + 0.25 r q - 0.17 ln r))

    with ``D = eta_0 h / (Z sqrt(eps_eff))`` the parallel-plate width of the
    through line, ``Z`` its impedance, ``r`` its impedance over that of the
    stub, ``q = (f / f_p)**2`` and ``f_p = Z / (2.5e-6 h)``. The permittivity
    of the stub is that of Kirschning and Jansen at the notch frequency.

    Zero metal thickness, no loss, no cover, one stub on one side of the
    line. Two stubs opposite each other, a bent stub, or a neighbour closer
    than a few substrate thicknesses are not in the model.

    ``ValueError`` where the estimate has no basis: ``width / height`` of
    either strip outside 0.1 to 100, ``eps_r`` outside 1 to 20 or a substrate
    thicker than 0.13 free-space wavelengths at the notch (the range of
    Kirschning and Jansen), a notch above ``junction_limit``, or a junction
    term above a quarter of ``length``, where the strip is no longer a stub.
    """
    from rfx.measurement.msl_planes import kirschning_jansen_eps_eff

    if not (length > 0.0):
        raise ValueError(f"length must be positive (metres), got {length!r}")
    if not (through_width > 0.0):
        raise ValueError(f"through_width must be positive (metres), got {through_width!r}")
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count!r}")
    _validate_geometry(height, eps_r, width=width)
    dispersion = "the dispersion formula of Kirschning and Jansen"
    _require_range("width / height", width / height, 0.1, 100.0, dispersion)
    _require_range("through_width / height", through_width / height, 0.1, 100.0, "this estimate")
    _require_range("eps_r", eps_r, 1.0, 20.0, dispersion)
    z_stub, eps_static = microstrip_impedance(width, height, eps_r)
    z_line, eps_line = microstrip_impedance(through_width, height, eps_r)
    open_end = microstrip_open_end_extension(width, height, eps_r)
    ratio = z_line / z_stub
    plate = _ETA_0 * height / (z_line * math.sqrt(eps_line))
    limit = z_line / (2.5e-6 * height)

    def at(frequency):
        plane = plate * (0.5 - ratio * (
            0.05 + 0.7 * math.exp(-1.6 * ratio)
            + 0.25 * ratio * (frequency / limit) ** 2 - 0.17 * math.log(ratio)))
        eps = float(kirschning_jansen_eps_eff(eps_static, width, height, eps_r, frequency))
        return through_width / 2.0 - plane, eps

    def quarter_waves(frequency):
        junction, eps = at(frequency)
        return 4.0 * frequency * (length + open_end + junction) * math.sqrt(eps) / 299792458.0

    found = []
    for order in range(1, 2 * count, 2):
        high = limit
        while quarter_waves(high) < order:
            high *= 2.0
        low = 0.0
        while high - low > 1e-12 * high:
            middle = 0.5 * (low + high)
            low, high = (middle, high) if quarter_waves(middle) < order else (low, middle)
        junction, eps = at(high)
        notch = f"open_stub_resonances: the notch of order {order} at {high / 1e9:.3g} GHz"
        if high > limit:
            raise ValueError(f"{notch} lies above {limit / 1e9:.3g} GHz, the first higher mode of the "
                             "junction model on this substrate. Run the structure instead.")
        if high * height > 0.13 * 299792458.0:
            raise ValueError(f"{notch}: the substrate is {high * height / 299792458.0:.3g} free-space "
                             f"wavelengths thick, above 0.13, the limit of {dispersion}. Run the structure instead.")
        if abs(junction) > length / 4.0:
            raise ValueError(f"{notch}: the junction shifts the end of the stub by {junction * 1e3:.3g} mm, more "
                             f"than a quarter of its {length * 1e3:.3g} mm. It is no longer a stub. "
                             "Run the structure instead.")
        found.append(OpenStubResonance(
            high, order, length + open_end + junction, length, open_end, junction, eps, limit))
    return tuple(found)
