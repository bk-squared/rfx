"""Notice when the built absorber returns the lowest frequency a model reads."""
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.preflight._common import PreflightWarning, _fmt_freq
from rfx.preflight._not_judged import is_tracer_error, not_judged
from rfx.preflight._subjects import absorber_region, finding_subjects

RETURN_BAR = 1e-2
MOST_LAYERS = 256
_SOURCE = "_validate_cfg_absorber_band"


def lowest_read(sim):
    """(frequency, reader) of the lowest declared bin, or None; a traced bin raises ValueError."""
    from rfx.api._spec import _LineModePlaneEntry
    band = np.array([sim._freq_max / 10, sim._freq_max])
    readers = [("microstrip S-matrix" if isinstance(e, _LineModePlaneEntry) else f"{word} '{getattr(e, 'name', None) or i}'",
                band if e.freqs is None else e.freqs)
               for word, entries in (("DFT plane", sim._dft_planes), ("flux monitor", sim._flux_monitors),
                                     ("waveguide port", sim._waveguide_ports), ("Floquet port", sim._floquet_ports))
               for i, e in enumerate(entries)]
    if sim._ntff is not None:
        readers.append(("far-field box", sim._ntff[2]))
    if sim._current_moments is not None:
        readers.append(("current-moment monitor", sim._current_moments[3]))
    if sim._msl_ports:
        readers.append(("microstrip S-matrix, default band", band))
    lows = []
    for name, freqs in readers:
        if is_tracer(freqs):
            raise ValueError("traced read frequencies")
        bins = np.asarray(freqs, dtype=float).ravel()
        bins = bins[bins > 0]
        if bins.size:
            lows.append((float(bins.min()), name))
    return min(lows) if lows else None


def _validate_cfg_absorber_band(self, _w) -> None:
    """Warn when an absorbing face returns more than 1 % of the lowest declared read frequency."""
    from rfx.boundaries.absorber_reflection import normal_reflection
    from rfx.boundaries.cpml import band_peak_shift
    try:
        low = lowest_read(self)
        if low is None:
            return
        depths = {face: n for face, n in self._preflight_face_layers().items() if n > 0}
        if not depths:
            return
        grid = self._build_realized_grid()
        cells = {face: grid.boundary_cell(*face.split("_")) for face in depths}
        if is_tracer(grid.dt) or any(is_tracer(cell) for cell in cells.values()):
            raise ValueError("traced mesh")
    except (ValueError, TypeError, AttributeError, KeyError, IndexError, NotImplementedError) as exc:
        if is_tracer_error(exc) or str(exc).startswith("traced"):
            not_judged(None, _SOURCE)
        return
    freq, reader = low
    profile = dict(kappa_max=float(self._cpml_kappa_max or 1.0), alpha_max=band_peak_shift(self._freq_max))
    returned = {}
    for face, depth in depths.items():
        value = normal_reflection(freq, cells[face], grid.dt, depth, **profile)
        if value > RETURN_BAR:
            returned[face] = value
    if not returned:
        return
    worst = max(returned, key=returned.get)
    settings = []
    for face in returned:
        axis, side = face.split("_")
        if getattr(getattr(self._boundary_spec, axis), f"{side}_thickness") is not None:
            settings.append(f"{axis}.{side}_thickness")
    pitches = {float(cells[face]) for face in returned}
    start = max(depths[face] for face in returned) + 1
    enough = next((n for n in range(start, MOST_LAYERS + 1)
                   if all(normal_reflection(freq, pitch, grid.dt, n, **profile) <= RETURN_BAR
                          for pitch in pitches)), None)
    percent = 100 * returned[worst]
    if enough:
        if len(settings) < len(returned) or enough > self._cpml_layers:
            settings.append("cpml_layers")
        changes = " and ".join(f"{key}={enough}" for key in settings)
        advice = (f"With {changes} it is below 1 %. Then repeat with 1.5 times as many layers to see "
                  "that the result stays.")
    else:
        advice = f"No common depth through {MOST_LAYERS} layers suffices. Do not read this frequency."
    _w.warn(
        PreflightWarning(
            f"The absorber returns {percent:.{0 if percent >= 10 else 1}f} % of a wave at {_fmt_freq(freq)}, the lowest "
            f"frequency read here ({reader}): face {worst} with {depths[worst]} layer"
            + ("s" if depths[worst] != 1 else "")
            + (f", and {len(returned) - 1} more face(s)" if len(returned) > 1 else "")
            + f". The value is for a wave that meets the face head-on in air. {advice}",
            **finding_subjects(self, region=absorber_region(self, returned)),
            code="absorber_low_frequency",
            severity="warning",
            loc=", ".join(returned),
            source=_SOURCE,
        ),
        stacklevel=3,
    )


_validate_cfg_absorber_band.__qualname__ = "_PreflightMixin._validate_cfg_absorber_band"
