"""Ring-down completion of wire-port S-parameters.

Physics
-------
A resonator hit by a short pulse keeps ringing long after the pulse has
passed. A DFT of a record cut while it still rings misses the part the record
has not reached, and every S-parameter built from those DFTs is wrong by that
part. After the source has turned off, the discrete update is one fixed
linear map, so every port voltage and port current is a finite sum of the same
damped oscillations, ``y_n = sum_k r_k lambda_k**n``. Identify the slow ones
on the last part of the record and the unrecorded tail of each spectrum is a
closed form::

    Y_inf(f) = Y_T(f) + dt * sum_k r_k lambda_k**(N+1) z**(N+1) / (1 - lambda_k z)
    z = exp(-j 2 pi f dt),   N = index of the LAST recorded sample,
    Y_T(f) = dt * sum_{n=0..N} y_n z**n.

The analytic model uses a slot-relative ``n dt`` clock. Physical port
stamps add a common E phase, which cancels in S; channel-level comparisons
use the shared physical-clock DFT. ``1 - lambda_k z`` is evaluated as
``-expm1(s_k dt - j 2 pi f dt)`` so a slow pole next to a bin keeps its
digits.

The method (every rule fixed here, none tuned per board)
-------------------------------------------------------
1. Window: samples ``[n_start, n_stop)`` of the record.
2. Anti-alias decimation of every channel with ``rfx.harminv``'s own plan and
   FIR stage (``_decimation_plan`` toward ``4 x freq_max`` sampling, harminv's
   default pencil fraction and model capacity; a capacity-keeping fallback
   only on memory refusal; zero-phase FIR of order ``20 q``, with ten outputs
   dropped at each end).
   The reference is the run's ``freq_max``: a fixed reference below the band
   filters the band's own modes out before the pencil sees them.
3. One multichannel matrix pencil: each channel's Hankel pair, scaled by that
   channel's RMS over the decimated window, stacked side by side; rank = number
   of singular values above ``sv_rel`` of the largest; eigenvalues with
   ``|lambda| > 1 + unit_tol`` are discarded and counted, eigenvalues that are
   not finite or exactly zero are dropped and counted.
4. Transition-band guard: when the window was decimated (``D > 1``), a
   decimated pole with ``|arg lambda| > guard * pi`` is dropped before the
   residue fit. Such a pole sits in the anti-alias filter's transition band
   (no in-band content) and its original-rate frequency lies on the branch cut
   of ``log(lambda) / (D dt)``, so which side it maps to is decided by rounding
   and the completed spectrum would jump with it.
5. Host residues per channel use the same filtered window and exponential
   basis as identification, transported to the original window reference.
   Undecimated windows keep the original residue fit.
6. Completion by the closed form above, per channel.

The error witness ``WE`` identifies the poles a second time on a window that
starts twice as early, ``[n_start / 2, N)``, and completes the SAME record with them; the
largest difference of the two answers is the witness. On the research boards
it read the actual error within 0.84-3.2x wherever the record resolves the
structure (R-i). It needs the sources off over its window too; when
they are not, the two-window witness ``W2`` (the shorter window
``[n_start, split * N)``, which read the actual error 0.003-22x there) is
judged in its place. Otherwise ``W2`` is reported, not judged.
``W2`` is a consistency diagnostic, not an error bound.

What this module does inside ``Simulation.run(..., ringdown=RingdownSpec())``
--------------------------------------------------------------------------
For every wire port (``add_port(..., extent=...)``, impedance > 0) it places
read-only probes on the port's Ez (Ex, Ey) edges and on the H samples of its
Ampere loop before the run, and removes them from everything the run returns.
After the run it reads the port's REALIZED cells, metrics and DFT
accumulators from the run itself, rebuilds the port voltage and current step
by step, and checks that the rebuilt series, accumulated the way the run
accumulates them, reproduce the run's own accumulators to within
``W0_REL_BAR`` of each array's peak (W0; the same differences in ULPs are
reported as information). It then completes the spectra and assembles the
S-matrix with the assembly the run itself uses
(``rfx.measurement.port_s.port_s_from_record``). When W0, W1 or the pole
identification fails, the run is returned as it is, uncompleted, with the
failed check in ``Result.ringdown.report`` and a warning.
Main-completion memory refusals raise :class:`IdentificationMemoryRefused`.

With ``until_identified=True`` (:class:`RingdownStop`)
-------------------------------------------------------
``n_steps`` is the longest record. The lane steps in chunks of
:data:`STOP_CHUNK`; at records growing :data:`STOP_GROWTH` apart the port
channels of the record so far are rebuilt and completed as above, and the run
ends at the first record ``T`` where every source is off over ``[T/4, T]``, WE
is within ``witness_tol`` at :data:`STOP_CONSECUTIVE` checks in a row, and
``T`` is at least :data:`STOP_FLOOR_DECAY_TIMES` decay times of the slowest
pole that can move the completed S by the bar -- a floor no in-record witness
can supply, since a pair no window separates is completed as one mode while
every window agrees -- and the completion reads passive with no growing pole.
The result is what ``run(n_steps=T, ringdown=...)`` returns, with the stop
report in ``Result.ringdown.stop``.

The stopping floor uses amplitude decay times ``tau = Q / (pi * f) = 1 / alpha``.
"""

from __future__ import annotations
from rfx._traced_inputs import admit_traced_inputs

from rfx.errors import AccuracyWarning, RfxRefusal, RfxUnsupported; from rfx._warning_origin import user_stacklevel  # noqa: E702

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rfx.measurement.ringdown_tail import plain_dft, tail_dft

from rfx._internal._grid_metric import field_index
from rfx.ringdown._identification_record import (
    identification_record, _finish_host, _forward_recipe, _host_identify, _identify_kwargs,
)
from rfx.ringdown._pole_output import RingdownForwardResult, select_pole, pole_selection_reason
from rfx.ringdown._witness_records import _read_witness_records, _check_witness_records
from rfx._gradient_witness_registry import GRADIENT_WITNESS_BAR, _GRADIENT_WITNESSES
from rfx.ringdown._sensitivity import sensitivity_truncation_error, required_t_over_tau
from rfx.ringdown._growth_judge import (
    GROWING_POLE_RULE, GrowingPoleJudgement, growing_poles, judge_growing_poles)
from rfx.ringdown._pencil import (
    IdentificationMemoryRefused,
    _check_run_identification_memory,
    _witness_identification,
    _check_identification_memory,
    _identification_plan,
    _decimate,
    _fit_residues,
    _pencil,
    _on_nearest_bin,
    _to_original_rate,
    decimation_plan,
)
import inspect
import math
import warnings
from dataclasses import dataclass, field, replace as _dc_replace
from functools import partial
from importlib import import_module
from typing import Any, NamedTuple

import numpy as np

from rfx.measurement.ringdown_model import RingdownModel, RingdownPole, _as_2d, _cmul
from rfx.sparams.passivity_warning import warn_if_singular_value_exceeds_one
from rfx.measurement.ringdown_resolution import _static_pole, _zero_frequency

_harminv = import_module("rfx.harminv")

from rfx.ringdown._constants import (
    _HARMINV_DEFAULTS, PENCIL_PARAMETER, HARMINV_MAX_MODES, IDENTIFY_MEMORY_BOUND_BYTES)

TRACED_POLE_BUDGET = 512

__all__ = [
    "RingdownSpec",
    "RingdownModel",
    "RingdownPole",
    "RingdownWitness",
    "RingdownReport",
    "RingdownResult",
    "identification_record",
    "identify",
    "decimation_plan",
    "IdentificationMemoryRefused",
    "IDENTIFY_MEMORY_BOUND_BYTES",
    "plain_dft",
    "tail_dft",
    "complete_spectra",
    "two_window_witness",
    "early_start_witness",
    "RingdownForwardResult",
    "static_pole_bound",
    "gradient_witness",
    "pole_slope",
    "PoleSlope",
    "select_pole",
    "pole_selection_reason",
    "GRADIENT_WITNESS_BAR",
    "sensitivity_truncation_error",
    "required_t_over_tau",
    "RingdownStopCheck",
    "RingdownStopReport",
]



@dataclass(frozen=True)
class RingdownSpec:
    """Opt-in ring-down completion for ``Simulation.run(..., ringdown=...)``.

    Parameters
    ----------
    identification_probes : tuple of (position, component) pairs
        Read-only field channels appended after port V/I for pole identification.
        Positions are physical (x, y, z); components are ex/ey/ez/hx/hy/hz.
        Port residues and S assembly retain their original channels. These
        extra channels have no W0-style accumulator witness. With probe_freqs=None,
        port channels are always included. With probe_freqs set, a model driven
        only by soft sources is identified and completed on these channels alone.
    probe_freqs : tuple or None
        Positive concrete frequency bins for completing the identification probes
        without ports. Spectra use each field kind's physical DFT clock. WE and
        W2 use each channel's peak over these bins as their relative scale.
    probe_normalization : {"incident", None}
        With "incident" (closed-box plane wave at normal incidence, ey and ez
        channels), each completed channel and every witness operand is divided
        by the incident E spectrum at the channel's x plane
        (:mod:`rfx.ringdown._incident_norm`), so the error is judged on that scale.
    window_start : float
        Start of the identification window as a fraction of the record; the
        window is ``[window_start * T, T]``. The source must be off there
        (and over ``[window_start / 2 * T, T]`` for ``WE`` to be formed).
    guard : float
        Transition-band guard, as a fraction of the decimated Nyquist
        frequency (method step 4).
    witness_tol : float
        Bar of the error witness ``WE`` (``W2`` when ``WE`` cannot be
        formed): the largest ``|S_A - S_B|`` over every bin and entry, in
        units of ``|S|`` (an S-parameter of a passive port is at most 1, so
        this is an absolute difference).
    freq_max : float or None
        Decimation reference in Hz; ``None`` uses the run's ``freq_max``.
    split : float
        End of the second, shorter window of ``W2`` as a fraction of the
        record: ``[window_start * T, split * T]``.
    sv_rel, unit_tol : float
        Pencil rank threshold and unit-circle tolerance (method step 3).
        The default ``sv_rel`` sits just above single-precision rounding:
        with a smaller one a float32 record yields poles made of noise. It
        also drops every mode weaker than about that fraction of the window,
        so a ``precision="float64"`` record of a high-Q structure can be
        completed from a shorter run with a smaller value, such as 1e-10.
        Judge that by ``WE``, not by the number of poles.
    passivity_tol : float
        Bar of the passivity witness: ``max |S_kk| <= 1 + passivity_tol``.
    source_off_tol : float
        Every source's waveform over the window must stay at or below this
        fraction of its peak over the record; ``run()`` refuses otherwise.
    """

    window_start: float = 0.5
    guard: float = 0.9
    witness_tol: float = 1.0e-3
    freq_max: float | None = None
    split: float = 0.9
    sv_rel: float = 1.0e-6
    unit_tol: float = 1.0e-6
    passivity_tol: float = 1.0e-3
    source_off_tol: float = 1.0e-6
    identification_probes: tuple = ()
    probe_freqs: tuple | None = None
    probe_normalization: str | None = None

    def __post_init__(self):
        admit_traced_inputs("RingdownSpec", locals())
        if self.probe_normalization not in (None, "incident"):
            raise ValueError(f"RingdownSpec.probe_normalization must be 'incident' or None, got {self.probe_normalization!r}")
        if self.probe_freqs is not None:
            bins = host_bins(self.probe_freqs, np.float64, caller="RingdownSpec", argument="probe_freqs")
            if bins.ndim != 1 or not bins.size or not np.all(np.isfinite(bins) & (bins > 0)):
                raise ValueError("RingdownSpec.probe_freqs must be 1-D, non-empty, finite and positive")
            object.__setattr__(self, "probe_freqs", tuple(float(f) for f in bins))
        probes = []
        for position, component in self.identification_probes:
            position = tuple(float(v) for v in position)
            if len(position) != 3 or not all(math.isfinite(v) for v in position):
                raise ValueError("identification probe position must have three finite coordinates")
            if component not in ("ex", "ey", "ez", "hx", "hy", "hz"):
                raise ValueError(f"invalid identification probe component: {component!r}")
            probes.append((position, component))
        object.__setattr__(self, "identification_probes", tuple(probes))
        if not (0.0 < float(self.window_start) < float(self.split) < 1.0):
            raise ValueError(
                "RingdownSpec needs 0 < window_start < split < 1 (the two "
                f"windows [window_start, 1] and [window_start, split] of the "
                f"record); got window_start={self.window_start}, "
                f"split={self.split}")
        if not (0.0 < float(self.guard) <= 1.0):
            raise ValueError(
                f"RingdownSpec.guard must lie in (0, 1], got {self.guard}")
        for name in ("witness_tol", "sv_rel", "unit_tol", "passivity_tol",
                     "source_off_tol"):
            v = float(getattr(self, name))
            if not (v > 0.0 and math.isfinite(v)):
                raise ValueError(f"RingdownSpec.{name} must be positive, got {v}")
        if self.freq_max is not None and not (float(self.freq_max) > 0.0):
            raise ValueError(
                f"RingdownSpec.freq_max must be positive or None, got {self.freq_max}")


class RingdownWitness(NamedTuple):
    """One check of a completed number: the measured value, its bar, pass/fail, the rule.

    ``judged`` is False for a witness reported as information: its ``ok``
    is its own reading against its bar and does not enter ``report.ok``.
    """

    name: str
    value: float
    bar: float
    ok: bool
    rule: str
    note: str = ""
    judged: bool = True


@dataclass(frozen=True)
class RingdownReport:
    """What a completed spectrum rests on: the window, the poles, the witnesses.

    When a check that decides whether the completion can be trusted at all
    fails (W0, W1, the identification), nothing is completed: ``failure``
    names the check and its number, ``completed`` is False, and the fields that
    need a model stay ``None``. ``s_accumulator_roundoff`` is information, not
    a check: ``max |S of the float64 DFT of the rebuilt record - Result.s_params|``,
    the arithmetic discrepancy between compensated live running sums and
    the float64 sum of the same record. It is not physical accuracy and may
    increase or decrease. ``w0_relative`` holds W0's judged number per
    array (``max |rebuilt - run| / max |run|``); ``w0_ulps`` the same
    differences in ULPs at each array's peak, as information.
    ``identification_channels`` lists the extra (component, snapped index)
    channels. ``identification_amplitude_shares`` has one row per ``poles``
    entry and one column per extra channel: |residue| / window RMS. This
    includes any TM pole the user identifies by frequency; no mode type or
    observability threshold is inferred. These channels have no W0-style
    accumulator witness; the shares are information only. With an incident
    normalization, ``incident_spectra`` holds the (nf, P) divisor.

    ``tail_share`` takes its maximum over the identification-probe channels
    as well as the port channels when ``identification_probes`` is set.
    Pole ``amplitude`` and the strong-pole set used for
    ``slowest_decay_over_window`` use those channels too.
    """

    n_record: int
    dt: float
    window_steps: tuple
    window_s: tuple
    short_window_steps: tuple
    freq_max_hz: float
    witnesses: tuple
    failure: str | None = None
    decimation_factors: tuple | None = None
    rank: int | None = None
    n_kept: int | None = None
    n_growing_discarded: int | None = None
    n_invalid: int | None = None
    n_guard_dropped: int | None = None
    short_rank: int | None = None
    short_n_kept: int | None = None
    long_window_steps: tuple | None = None
    long_rank: int | None = None
    long_n_kept: int | None = None
    poles: tuple = ()
    growing_pole_rule: str = ""
    w0_ulps: dict | None = None
    s_accumulator_roundoff: float | None = None
    w0_relative: dict | None = None
    tail_share: float | None = None
    slowest_decay_over_window: float | None = None
    discarded_growth_max: float | None = None
    discarded_growth_f_hz: float | None = None
    identification_channels: tuple = ()
    identification_amplitude_shares: tuple = ()
    probe_normalization: str | None = None
    incident_spectra: np.ndarray | None = field(default=None, compare=False)

    @property
    def completed(self) -> bool:
        """True when the requested port S or probe spectra were produced."""
        return self.failure is None

    @property
    def ok(self) -> bool:
        """True when the completion was produced and every judged witness reads ok."""
        return self.completed and all(w.ok for w in self.witnesses if w.judged)

    def _warn_failed_witnesses(self, result: str, field: str) -> None:
        if not self.completed or self.ok:
            return
        failed = ", ".join(f"{w.name} {w.value:.3e} (bar {w.bar:.3e})"
                           + (f" -- {w.note}" if w.note else "")
                           for w in self.witnesses if w.judged and not w.ok)
        warnings.warn(
            f"ring-down completion: witness failed -- {failed}; "
            f"{result}.ringdown.{field} is not supported by its own check "
            f"(see {result}.ringdown.report).", AccuracyWarning, stacklevel=user_stacklevel())

    def witness(self, name: str) -> RingdownWitness:
        for w in self.witnesses:
            if w.name == name:
                return w
        raise KeyError(f"no witness named {name!r}; have "
                       f"{[w.name for w in self.witnesses]}")

    def summary(self) -> str:
        """A few lines for a log: window, poles kept, every witness."""
        head = (f"ring-down completion: record {self.n_record} steps "
                f"({self.n_record * self.dt * 1e9:.4g} ns), window "
                f"[{self.window_s[0] * 1e9:.4g}, {self.window_s[1] * 1e9:.4g}] ns, "
                f"decimation reference {self.freq_max_hz / 1e9:.4g} GHz")
        if self.completed:
            head += (f", decimation {self.decimation_factors or (1,)}, rank "
                     f"{self.rank}, {self.n_kept} poles kept ({self.n_guard_dropped} "
                     f"dropped by the guard, {self.n_growing_discarded} growing "
                     f"discarded); tail share {self.tail_share:.3g}, slowest decay "
                     f"{self.slowest_decay_over_window:.3g} windows")
        if not self.completed:
            head += f"; NOT COMPLETED: {self.failure}"
        elif self.s_accumulator_roundoff is not None:
            head += (f"; Result.s_params' own accumulator round-off "
                     f"{self.s_accumulator_roundoff:.2e} (information)")
        lines = [head]
        for w in self.witnesses:
            status = ("ok" if w.ok else "FAILED") if w.judged else "not judged"
            lines.append(f"  {w.name}: {w.value:.3e} (bar {w.bar:.3e}) {status}"
                         + (f" -- {w.note}" if w.note else ""))
        return "\n".join(lines)


class RingdownResult(NamedTuple):
    """``Result.ringdown``: the completed S-matrix, its bins and its report.

    ``s_params`` has the shape and dtype of ``Result.s_params`` and is
    evaluated at the same bins (``freqs`` is ``Result.freqs``; rfx accumulates
    at those bins rounded to float32, and so does the completion). It is
    ``None`` when the report says the completion was not produced. ``stop``
    is the :class:`RingdownStopReport` of ``run(..., until_identified=True)``
    and ``None`` otherwise. In probe mode, ``s_params`` is None and
    ``probe_spectra`` holds complex128 (nf, P) spectra at the declared float64
    bins; it is None if completion failed. Read ``report.completed``.
    """

    s_params: np.ndarray | None
    freqs: np.ndarray
    report: RingdownReport
    stop: object = None
    probe_spectra: np.ndarray | None = None




from rfx.measurement.ringdown_tail import _given_spectra


def complete_spectra(series, dt, freqs, model: RingdownModel, n_record: int, *, unit_tol=1e-6) -> np.ndarray:
    """Plain DFT of samples ``0 .. n_record - 1`` plus the closed-form tail after them.

    ``series`` holds the channels ``model`` was identified from, in the same
    order; another number of channels raises. Select a channel afterwards.
    """
    from rfx.measurement.ringdown_tail import plain_dft, completion_tail as tail_dft
    Y, one_d = _as_2d(series)
    n_record = int(n_record)
    if not (0 < n_record <= Y.shape[0]):
        raise ValueError(f"n_record={n_record} outside a series of {Y.shape[0]} samples")
    if float(dt) != float(model.dt):
        raise ValueError(f"dt={dt} differs from the model's dt={model.dt}")
    if Y.shape[1] != model.c.shape[1]:
        raise ValueError(
            f"the series has {Y.shape[1]} channel(s) and the model {model.c.shape[1]}: pass every "
            "channel the model was identified from, in the same order, and select afterwards")
    out = plain_dft(Y[:n_record], dt, freqs) + tail_dft(model, n_record - 1, freqs, unit_tol=unit_tol)
    return out[:, 0] if one_d else out



def identify(series, dt, n_start, n_stop, *, freq_max, guard=0.9,
             sv_rel=1.0e-6, unit_tol=1.0e-6) -> RingdownModel:
    """Poles and residues of samples ``[n_start, n_stop)`` of ``series (n, C)``.

    Method steps 2-5 of the module docstring. ``guard=None`` turns the
    transition-band guard off (for tests of the guard itself). The poles the
    pencil discards as growing are kept aside (``s_growing``) and sized by a
    raw joint fit (``growing_amplitude``); above factor 1 completion uses
    the kept slice of the filtered joint fit over the same columns.
    """
    return _identify(series, dt, n_start, n_stop, freq_max=freq_max, guard=guard,
                     sv_rel=sv_rel, unit_tol=unit_tol, svd="full")


def _fit_host_residue_domain(window, s, dt, *, factors, n_ref, retained=None,
                             column_reference=False, fit=None):
    """One private host operation for kept, joint and record-end fits.

    The injected raw callable remains coefficient-only. Model constructors
    and traced completion do not receive this context or its diagnostics.
    """
    from rfx.measurement.residue_domain import (
        _ResidueDomain, _diagnostic_memory_bytes, _host_memory_components)

    factors = tuple(factors)
    raw_fit = _fit_residues if fit is None else fit
    diagnostics = False
    if factors:
        nd = len(window)
        for q in factors:
            nd = (nd + q - 1)//q - 20
        itemsize = 8 if np.isrealobj(window) else 16
        _check_identification_memory(
            len(window), (nd, window.shape[1]), r=len(s),
            bound=IDENTIFY_MEMORY_BOUND_BYTES, pencil_parameter=PENCIL_PARAMETER,
            factors=factors)
        window = np.asarray(window, dtype=np.float64 if itemsize == 8 else np.complex128)
        if retained is None:
            retained = _decimate(window, factors)
        parts = _host_memory_components(
            len(window), (nd, window.shape[1]), len(s), factors, itemsize,
            pencil_parameter=PENCIL_PARAMETER)
        source_visible = sum(value for name, value in parts.items()
                             if not name.startswith('diagnostic_'))
        diagnostics = (source_visible + parts['diagnostic_rows']
                       + _diagnostic_memory_bytes(window.shape[1])
                       <= IDENTIFY_MEMORY_BOUND_BYTES)
    elif retained is None:
        retained = window
    return _ResidueDomain(window, retained, factors, float(dt), int(n_ref)).fit(
        s, raw_fit, column_reference=column_reference, diagnostics=diagnostics)


class _IdentificationWindow(NamedTuple):
    """Pole extraction context, with no host residue fit or public result."""

    window: np.ndarray
    retained: np.ndarray
    factors: tuple
    D: int
    dt: float
    freq_max: float
    n_ref: int
    extracted: tuple


class _CompletionPoleView(NamedTuple):
    """Only the pole metadata read by the shared completion-mask operation."""

    s: np.ndarray
    dt: float
    D: int

    def pole(self, k):
        """Use the model's pole-row arithmetic; amplitude is not a mask input."""
        return RingdownModel._pole_row(
            int(k), self.s.imag / (2.0 * np.pi), -self.s.real,
            np.abs(np.exp(self.s * self.dt)), np.full(self.s.size, np.nan))


def _extract_identification(series, dt, n_start, n_stop, *, freq_max, guard,
                            sv_rel, unit_tol, svd="full", thin=False):
    """Share the base normalization, planning and pencil-check order."""
    Y, _ = _as_2d(series)
    n_start, n_stop = int(n_start), int(n_stop)
    if not (0 <= n_start < n_stop <= Y.shape[0]):
        raise ValueError(f"window [{n_start}, {n_stop}) outside {Y.shape[0]} samples")
    if guard is not None and not (0.0 < float(guard) <= 1.0):
        raise ValueError(f"guard must lie in (0, 1] or be None, got {guard}")
    dt, freq_max = float(dt), float(freq_max)
    win = Y[n_start:n_stop]
    win = win.astype(np.float64 if np.isrealobj(win) else np.complex128)
    factors, _kept = _identification_plan(win.shape[0], dt, freq_max, win.shape[1],
                                          **({'thin': True} if thin else {}))
    Yd = _decimate(win, factors) if factors else win
    D = int(np.prod(factors)) if factors else 1
    from rfx.ringdown._pencil import _partial_fits

    if svd == "partial" and not _partial_fits(Yd.shape, 32):
        _check_identification_memory(
            win.shape[0], Yd.shape, bound=IDENTIFY_MEMORY_BOUND_BYTES,
            pencil_parameter=PENCIL_PARAMETER)
        svd = "full"
    if svd == "full":
        _check_identification_memory(
            win.shape[0], Yd.shape, bound=IDENTIFY_MEMORY_BOUND_BYTES,
            pencil_parameter=PENCIL_PARAMETER)
        extracted = _pencil(Yd, float(sv_rel), float(unit_tol))
    else:
        extracted = _pencil(Yd, float(sv_rel), float(unit_tol), svd=svd, n_win=win.shape[0])
    return _IdentificationWindow(win, Yd, factors, D, dt, freq_max, n_start, extracted)


def _identify_completion_poles(*args, **kwargs):
    """Canonical extracted joint poles, completion mask and roles."""
    from rfx.measurement.ringdown_joint import identify_completion_poles
    import sys
    return identify_completion_poles(*args, context=sys.modules[__name__], **kwargs)


def _identify(*args, **kwargs):
    """Shared identification and role-specific joint coefficient tables."""
    from rfx.measurement.ringdown_joint import identify
    import sys
    return identify(*args, context=sys.modules[__name__], **kwargs)


class TwoWindowWitness(NamedTuple):
    """``W2`` and the two completions it compares."""

    value: float
    spectra: np.ndarray
    spectra_short: np.ndarray
    model: RingdownModel
    model_short: RingdownModel


def two_window_witness(series, dt, freqs, n_record, n_start, *, freq_max,
                       split=0.9, guard=0.9, sv_rel=1.0e-6, unit_tol=1.0e-6,
                       observable=None, plain=None) -> TwoWindowWitness:
    """Complete ``series[:n_record]`` from ``[n_start, n_record)`` and from ``[n_start, split*n_record)``.

    Both completions add their tail after the SAME last sample
    (``n_record - 1``), so the difference is the window's influence alone.
    ``observable`` maps a ``(nf, C)`` spectra array to the quantity compared
    (default: the spectra themselves); ``value`` is the largest absolute
    difference of the two observables. ``plain`` may carry the plain DFT of
    ``series[:n_record]`` at ``freqs`` when the caller already has it.
    """
    from rfx.measurement.ringdown_tail import plain_dft, completion_tail as tail_dft
    n_record, n_start = int(n_record), int(n_start)
    n_split = int(round(float(split) * n_record))
    if not (n_start < n_split < n_record):
        raise ValueError(
            f"the short window [{n_start}, {n_split}) must end inside the record "
            f"of {n_record} samples")
    Y, _ = _as_2d(series)
    Y = Y[:n_record]
    kw = dict(freq_max=freq_max, guard=guard, sv_rel=sv_rel, unit_tol=unit_tol)
    main, short = (Y, dt, n_start, n_record), (Y, dt, n_start, n_split)
    with _host_identify("main", identify, *main, **kw):
        model = identify(*main, **kw)
    with _host_identify("short", identify, *short, **kw):
        model_short = identify(*short, **kw)
    if plain is None:
        plain = plain_dft(Y, dt, freqs)
    else:
        plain = _given_spectra(plain, np.size(freqs), Y.shape[1], "plain")
    spectra = plain + tail_dft(model, n_record - 1, freqs, unit_tol=unit_tol)
    spectra_short = plain + tail_dft(model_short, n_record - 1, freqs, unit_tol=unit_tol)
    obs = (lambda a: a) if observable is None else observable
    value = _witness_peak(obs(spectra), obs(spectra_short))
    return TwoWindowWitness(value, spectra, spectra_short, model, model_short)


def _long_window_start(n_record, window_start) -> int:
    """First sample of ``WE``'s window ``[window_start / 2 * T, T]``."""
    return int(round(0.5 * float(window_start) * int(n_record)))


class EarlyStartWitness(NamedTuple):
    """``WE`` and the completion it compares with the main one."""

    value: float
    spectra_long: np.ndarray
    model_long: RingdownModel
    n_start_long: int


def early_start_witness(series, dt, freqs, n_record, window_start, *, freq_max,
                        guard=0.9, sv_rel=1.0e-6, unit_tol=1.0e-6,
                        observable=None, plain=None, spectra=None) -> EarlyStartWitness:
    """Complete ``series[:n_record]`` from ``[window_start T, T]`` and from ``[window_start/2 T, T]``.

    The second window starts twice as early (at half the first one's start) and
    contains it: with the default ``window_start`` 0.5 it spans 0.75 T against
    0.5 T. Both
    completions add their tail after the SAME last sample (``n_record - 1``);
    ``value`` is the largest absolute difference of the two observables
    (``observable`` as in :func:`two_window_witness`). ``spectra`` may carry
    the completion from ``[window_start T, T]`` and ``plain`` the plain DFT of
    ``series[:n_record]`` when the caller already has them.
    """
    from rfx.measurement.ringdown_tail import plain_dft, completion_tail as tail_dft
    n_record = int(n_record)
    n_start = int(round(float(window_start) * n_record))
    n_long = _long_window_start(n_record, window_start)
    if not (0 <= n_long < n_start < n_record):
        raise ValueError(
            f"a record of {n_record} samples is too short for the windows "
            f"[{n_long}, {n_record}) and [{n_start}, {n_record})")
    Y, _ = _as_2d(series)
    Y = Y[:n_record]
    kw = dict(freq_max=freq_max, guard=guard, sv_rel=sv_rel, unit_tol=unit_tol)
    if plain is None:
        plain = plain_dft(Y, dt, freqs)
    else:
        plain = _given_spectra(plain, np.size(freqs), Y.shape[1], "plain")
    if spectra is not None:
        spectra = _given_spectra(spectra, np.size(freqs), Y.shape[1], "spectra")
    main, earlier = (Y, dt, n_start, n_record), (Y, dt, n_long, n_record)
    if spectra is None:
        with _host_identify("main", identify, *main, **kw):
            model = identify(*main, **kw)
        spectra = plain + tail_dft(model, n_record - 1, freqs, unit_tol=unit_tol)
    with _host_identify("earlier_start", identify, *earlier, **kw):
        model_long = identify(*earlier, **kw)
    spectra_long = plain + tail_dft(model_long, n_record - 1, freqs, unit_tol=unit_tol)
    obs = (lambda a: a) if observable is None else observable
    value = _witness_peak(obs(spectra), obs(spectra_long))
    return EarlyStartWitness(value, spectra_long, model_long, n_long)



_LOOP_LEGS = {
    "ez": (("hy", 0), ("hx", 1)),
    "ex": (("hz", 1), ("hy", 2)),
    "ey": (("hx", 2), ("hz", 0)),
}
_AXIS_OF = {"ex": 0, "ey": 1, "ez": 2}


def _refuse_stencil_order(sim, caller: str) -> None:
    """The completion works in the grid's ``dt``; the (2,4) stencil does not step at it."""
    order = getattr(sim, "_stencil_order", 2)
    if order != 2:
        raise RfxUnsupported(
            f"{caller}(ringdown=...) is not supported with stencil_order={order}: "
            "the completion's decimation, pole mapping and DFT phases use the "
            "grid's dt, and the (2,4) stencil steps at 0.857 of it. Not "
            "supported in this version; use stencil_order=2.")


def _lane_resolver(lane: str, grid):
    """The position -> index function the lane's runner resolves probes with."""
    if lane == "uniform":
        return grid.position_to_index
    from rfx.runners.nonuniform import pos_to_nu_index
    return lambda pos: pos_to_nu_index(grid, pos)


from rfx.ringdown._geometry import _user_geometry
from rfx.ringdown._host_bins import host_bins
from rfx.ringdown._pole_slope import PoleSlope, pole_slope


def _node_position(grid, idx) -> tuple:
    if not hasattr(grid, "nominal_cells"):
        return tuple(float(grid.node_of(ax, int(idx[ax]))) for ax in range(3))
    from rfx.model.graded_grid import host_node_of
    return tuple(host_node_of(grid, ax, int(idx[ax])) for ax in range(3))


def _channel_index(keys):
    """The first column of each key; a port's channel comes before an identification probe on the same edge."""
    index: dict = {}
    for n, key in enumerate(keys):
        index.setdefault(key, n)
    return index


def _ringdown_probe_entries(grid, keys, n_port_keys=0):
    """The run's extra probes: the port channels, summed over whole cells, then the declared field probes."""
    from rfx.api._spec import _EdgeVoltageProbeEntry, _ProbeEntry
    return tuple((_EdgeVoltageProbeEntry if n < n_port_keys else _ProbeEntry)(
        position=_node_position(grid, idx), component=comp, allow_in_absorber=True)
        for n, (comp, idx) in enumerate(keys))


def _read_port_metas(lane: str, result, grid, boundary=None, port_ids=None) -> list:
    """Realized cells, metrics and accumulators of every wire port, from the run."""
    import jax.numpy as jnp

    wps = getattr(result, "wire_port_sparams", None)
    if not wps:
        raise RuntimeError(
            "run(ringdown=...) found no wire-port accumulators on the run's "
            "result; the port metadata it needs is missing.")
    out = []
    for port_id, (meta, accs) in zip(range(len(wps)) if port_ids is None else port_ids, wps, strict=True):
        if lane == "uniform":
            mid = (int(meta.mid_i), int(meta.mid_j), int(meta.mid_k))
            comp = str(meta.component)
            live = tuple(tuple(int(v) for v in c) for c in (meta.live_cells or (mid,)))
            z0, excite, freqs = meta.impedance, bool(meta.excite), meta.freqs
            acc3 = (accs[0], accs[1], accs[3])
        else:
            mid = (int(meta[0]), int(meta[1]), int(meta[2]))
            comp = str(meta[3])
            live = tuple(tuple(int(v) for v in c) for c in meta[13])
            z0, excite = meta[4], bool(meta[7])
            freqs = jnp.asarray(np.asarray(result.freqs), dtype=jnp.float32)
            acc3 = (accs[0], accs[1], accs[3])
        if mid not in live:
            raise RuntimeError(
                f"wire port metadata: midpoint {mid} is not among its live cells {live}")
        from rfx.measurement.ports import lumped_wire_owner
        from rfx.probes.probes import _port_curl_boundary
        boundary = boundary or _port_curl_boundary(grid, (False, False, False))
        owner = lumped_wire_owner(grid, comp, live, nu=lane != 'uniform',
                                  pmc_faces=boundary.pmc_faces, periodic=boundary.periodic,
                                  port_id=port_id, kind='wire')
        out.append(_PortMeta(mid=mid, component=comp, z0=z0, excite=excite,
                             live_cells=live, k_mid=live.index(mid), accs=acc3, freqs=freqs, meta=meta, owner=owner))
    return out


def _port_layout(pm: _PortMeta, col: dict) -> tuple:
    """Where one port's channels sit among the probe columns.

    ``col`` maps a probe key ``(component, (i, j, k))`` to its column.
    Returns ``(e_cols, h_cells)``: the columns of the port's live E edges in
    live-cell order, and ``(H name, local index in the 2x2x2 neighbourhood,
    column)`` for every Ampere-loop H sample (the one behind the midpoint is
    absent at index 0, where the runner reads zero). Raises ``KeyError`` when
    a live edge or loop sample was not probed.
    """
    h_cells = []
    for channel in pm.owner.channels:
        if channel.sample_stage != 'post-injection':
            continue
        for node in channel.nodes:
            key = (node.component, (node.i, node.j, node.k))
            if key not in col:
                raise KeyError(f'{pm.owner.id}: missing probe column for node {key}')
            if channel.kind == 'H':
                local = tuple(a-b+1 for a, b in zip(key[1], pm.mid))
                if not all(v in (0, 1) for v in local):
                    raise ValueError(
                        f'{pm.owner.id}: node {key} outside the local 2x2x2 neighbourhood')
                h_cells.append((node.component, local, col[key]))
    e_cols = [col[(pm.component, c)] for c in pm.live_cells]
    return e_cols, h_cells


def _port_arrays(ts: np.ndarray, layout) -> tuple:
    """One port's ``e (n, n_live)`` and ``{H name: (n, 2, 2, 2)}`` from probe columns ``ts``."""
    e_cols, h_cells = layout
    e = ts[:, e_cols]
    h = {name: np.zeros((ts.shape[0], 2, 2, 2), dtype=ts.dtype)
         for name in ("hx", "hy", "hz")}
    for hname, (a, b, c), j in h_cells:
        h[hname][:, a, b, c] = ts[:, j]
    return e, h


def _rebuild_channels(lane: str, pms, e_cols, h_cols) -> np.ndarray:
    """The float64 port channels ``(n, 2P)``: ``V_port, I`` per port.

    The float64 rebuild of the port voltage and current from the probe
    samples, with the shared table (:func:`_port_vi`) and the port's
    metrics as Python floats. ``run(ringdown=...)`` identifies and completes
    these; ``forward(ringdown=...)``'s host identification sees the same.
    """
    cols = []
    for p, pm in enumerate(pms):
        e64 = np.asarray(e_cols[p]).astype(np.float64).T
        h64 = {k: np.moveaxis(np.asarray(v).astype(np.float64), 0, -1)
               for k, v in h_cols[p].items()}
        _v, v_port, i_val = _port_vi(lane, pm, None, e64,
                                     h64["hx"], h64["hy"], h64["hz"])
        cols += [np.asarray(v_port, dtype=np.float64),
                 np.asarray(i_val, dtype=np.float64)]
    return np.stack(cols, axis=1)


from rfx.measurement.ringdown_port_s import (
    _PortMeta, _assemble, _assemble_core, _port_vi, _s_observable, measured_s,
)


def _witness_peak(a, b=None, *, axis=None):
    """Peak magnitude or difference, omitting shared NaNs and failing empty or inconsistent comparisons."""
    a = np.asarray(a, dtype=np.complex128)
    skip = np.isnan(a)
    if b is not None:
        b = np.asarray(b, dtype=np.complex128)
        skip = skip & np.isnan(b)
        with np.errstate(invalid="ignore"):
            a = a - b
    peak = np.max(np.abs(a), where=~skip, initial=-np.inf, axis=axis)
    peak = np.where(np.isfinite(peak), peak, np.inf)
    return float(peak) if axis is None else peak


def _passivity_value(S, driven) -> float:
    """``max |S_kk|`` over the driven ports ``driven``: the passivity witness's
    number. ``driven=None`` reads ``max |S|`` over everything (a synthetic
    observable). The report (:meth:`RingdownRun._complete`) and the early stop
    (:func:`_judge_record`) share it."""
    if driven is None:
        return _witness_peak(S)
    return max(_witness_peak(S[p, p, :]) for p in driven)


def _relative_at_peak(rebuilt, rfx_values) -> float:
    """``max |rebuilt - rfx| / max |rfx|``: W0's judged number for one array."""
    d = _witness_peak(rebuilt, rfx_values)
    if d == 0.0 or not math.isfinite(d):
        return d
    peak = _witness_peak(rfx_values)
    return d / peak if peak > 0.0 else math.inf


def _ulps(rebuilt, rfx_values) -> float:
    """``max |rebuilt - rfx|`` in units of the spacing of the rfx array's own
    real dtype at that array's peak (the cross-trace ULP reading)."""
    d = _witness_peak(rebuilt, rfx_values)
    if d == 0.0 or not math.isfinite(d):
        return d
    real = np.asarray(rfx_values).real.dtype
    peak = _witness_peak(rfx_values)
    return d / float(np.spacing(np.asarray(peak, dtype=real)))


W0_REL_BAR = 1.0e-4
W1_BAR = 1.0e-4
CONSISTENCY_BAR = 1.0e-3


class _NotCompleted(Exception):
    """A check that decides whether the completion can be trusted at all failed."""

    def __init__(self, name, value, bar, message):
        super().__init__(message)
        self.name, self.value, self.bar, self.message = name, value, bar, message


class RingdownRun:
    """One ``run(..., ringdown=spec)``: probes in, run, probes out, complete.

    Built by ``Simulation.run`` once the lane, the step count and the grid are
    known; :meth:`run` wraps the lane's runner call. Everything that can refuse
    the request does so here, before the run. A malformed time-series shape
    can still raise after the run. A completion that cannot be formed returns
    the plain result unchanged; a formed completion whose judged witness fails
    still carries its completed S in ``Result.ringdown.s_params``. Either way
    the reason is in ``Result.ringdown.report`` with a warning.
    """

    caller = "run"
    probe_mode = False

    def __init__(self, sim, spec: RingdownSpec, *, lane: str, n_steps: int, grid, bins=None, warn_identification=True):
        if lane not in ("uniform", "graded"):
            raise ValueError(f"lane must be 'uniform' or 'graded', got {lane!r}")
        self.sim, self.spec, self.lane = sim, spec, lane
        self.probe_mode = spec.probe_freqs is not None
        self.bins = None if bins is None else host_bins(bins, np.float64, caller=self.caller, argument="s_param_freqs" if self.caller == "run" else "port_s11_freqs")
        if self.probe_mode:
            self.bins = np.asarray(spec.probe_freqs, dtype=np.float64)
        from rfx.core.yee import CurlBoundary
        self.port_boundary = CurlBoundary(pmc_faces=sim._boundary_spec.pmc_faces(),
                                          periodic=sim._periodic_flags())
        self.n_steps = int(n_steps)
        self.grid = grid
        self.dt = grid.dt
        self.echo_bound: dict[str, Any] | None = None
        self.echo_dt: float | None
        try:
            self.echo_dt = float(grid.dt)
        except (TypeError, ValueError):
            self.echo_dt = None
        self.n_start = int(round(float(spec.window_start) * self.n_steps))
        self.n_split = int(round(float(spec.split) * self.n_steps))
        self.n_long = _long_window_start(self.n_steps, spec.window_start)
        self.n_long_stop = self.n_long + self.n_steps - self.n_start
        if not (0 < self.n_start < self.n_split < self.n_steps):
            raise ValueError(
                f"a record of {self.n_steps} steps is too short for the windows "
                f"[{self.n_start}, {self.n_steps}) and [{self.n_start}, {self.n_split})")
        self.freq_max = float(spec.freq_max if spec.freq_max is not None
                              else sim._freq_max)
        self.wire_port_ids = tuple(i for i, pe in enumerate(sim._ports)
                                   if float(pe.impedance) > 0.0 and pe.extent is not None)
        self.wire_entries = [sim._ports[i] for i in self.wire_port_ids]
        self.source_off, self.source_ratio_long = self._check_sources_off()
        self.probe_keys = self._plan_probes(warn_identification=warn_identification)
        self.incident_spectra = import_module("rfx.ringdown._incident_norm").incident_normalization(self)


    def _check_sources_off(self) -> tuple:
        """Every source's waveform over the window, as a fraction of its peak.

        The tables are evaluated the way the runners build them:
        ``waveform(float32(n) * dt)`` for ``n = 0 .. n_steps - 1``. Returns
        ``(rows, largest ratio over WE's window [n_long, n_steps))``; only
        the main window refuses.
        """
        from rfx.measurement.record_end import source_end_step
        from rfx.ringdown._plane_wave import (_require_source_off_rows, drive_label, plane_wave_entries,
                                              still_on_message)
        from rfx.sources._sampling import field_time_step

        entries = [pe for pe in self.sim._ports
                   if (pe.is_soft_source or bool(pe.excite))
                   and pe.waveform is not None] + plane_wave_entries(self)
        _, samples = source_end_step(
            [(pe.waveform, 0.) for pe in entries], self.n_steps, field_time_step(self.dt, self.sim._precision),
            tolerance=self.spec.source_off_tol, return_detail=True)
        _require_source_off_rows(entries, samples, self.caller, self.probe_mode)
        rows = []
        ratio_long = 0.0
        for pe, (w, peak, _) in zip(entries, samples, strict=True):
            ratio = 0.0 if peak == 0.0 else float(np.max(w[self.n_start:]) / peak)
            label = drive_label(pe)
            if not ratio <= float(self.spec.source_off_tol):
                raise ValueError(still_on_message(pe, self.caller, ratio, self.spec.source_off_tol, (
                    self.n_start * float(self.dt), self.n_steps * float(self.dt))))
            rows.append((label, ratio))
            if peak != 0.0:
                ratio_long = max(ratio_long, float(np.max(w[self.n_long:]) / peak))
        return tuple(rows), ratio_long

    def _plan_probes(self, *, warn_identification=True) -> tuple:
        """(component, index) of every port-channel probe, deduplicated, in order.

        The E edges of each port's extent span and the H samples of an Ampere
        loop at each of them, with one extra edge below the span (a sub-cell
        extent drives the edge on either side of its node) unless that edge
        would lie in the absorber pad. Which of these are the port's live
        edges and midpoint is read from the run itself after it has run; this
        only has to cover them.
        """
        resolve = _lane_resolver(self.lane, self.grid)
        keys = []
        seen, declared = set(), set()

        def add(comp, idx, *, wire=True):
            key = (comp, tuple(int(v) for v in idx))
            taken = declared if not wire and comp.startswith("e") else seen
            if key not in taken and (not wire or tuple(map(int, resolve(p := _node_position(self.grid, key[1])))) != key[1] or field_index(self.grid, p, comp) == key[1]):
                taken.add(key)
                keys.append(key)

        pads = tuple(int(getattr(self.grid, f"pad_{ax}_lo", 0)) for ax in "xyz")
        for pe in self.wire_entries:
            comp = str(pe.component)
            axis = _AXIS_OF[comp]
            end = list(pe.position)
            end[axis] += float(pe.extent)
            i0 = tuple(int(v) for v in resolve(tuple(pe.position)))
            i1 = tuple(int(v) for v in resolve(tuple(end)))
            lo, hi = min(i0[axis], i1[axis]), max(i0[axis], i1[axis])
            for k in range(max(lo - 1, pads[axis]), hi + 1):
                cell = list(i0)
                cell[axis] = k
                add(comp, cell)
                for hname, back_axis in _LOOP_LEGS[comp]:
                    add(hname, cell)
                    if cell[back_axis] > 0:
                        back = list(cell)
                        back[back_axis] -= 1
                        if self.lane == "graded" and back[back_axis] < pads[back_axis]:
                            raise NotImplementedError(
                                f"{self.caller}(ringdown=...): the wire port at "
                                f"{tuple(float(v) for v in pe.position)} sits on "
                                f"the {'xyz'[back_axis]}-low face, so its Ampere "
                                f"loop reads {hname} inside the absorber pad, "
                                "where the graded lane's probes cannot be placed. "
                                "Move the port at least one cell inside.")
                        add(hname, back)
        from rfx.measurement.identification import resolve_identification_probes
        self.n_port_keys = len(keys)
        self.identification_keys = resolve_identification_probes(
            self.spec.identification_probes, self.grid, pads, add, warn_duplicates=warn_identification)
        for comp, idx in keys:
            pos = _node_position(self.grid, idx)
            got = tuple(int(v) for v in field_index(self.grid, pos, comp))
            if got != idx:
                raise RuntimeError(
                    f"port-channel probe {comp}{idx}: its node position {pos} "
                    f"resolves to {got}")
        return tuple(keys)

    def _identification_columns(self):
        """The column of each identification probe: its own on an E edge, which a port's channel reads as a voltage."""
        column = _channel_index(self.probe_keys)
        column.update((key, n) for n, key in enumerate(self.probe_keys) if n >= self.n_port_keys)
        return [column[key] for key in self.identification_keys]

    def _append_identification(self, Y, ts_all, n_user):
        columns = [n_user + j for j in self._identification_columns()]
        return np.concatenate((Y, np.asarray(ts_all[:, columns], dtype=np.float64)), axis=1)


    def run(self, call):
        """Scope the probes to the lane call, then complete."""
        from rfx.measurement.identification import ringdown_probes

        _check_run_identification_memory(self)
        probes = self.sim._probes
        n_user = len(probes)
        with ringdown_probes(probes, _ringdown_probe_entries(self.grid, self.probe_keys, self.n_port_keys), "RingdownRun.run"):
            kwargs = {"keep_wire_port_sparams": True} if self.lane == "uniform" else {}
            result = call(**kwargs)
        return self._finish(result, n_user)


    def _finish(self, result, n_user: int):
        self.echo_bound = result.settling_echo_bound
        if self.probe_mode:
            from rfx.ringdown._probe_channels import finish_probe_run
            return finish_probe_run(self, result, n_user)
        full = result.time_series
        ts_all = np.asarray(full)
        n_int = len(self.probe_keys)
        if ts_all.ndim != 2 or ts_all.shape != (self.n_steps, n_user + n_int):
            raise RuntimeError(
                f"run(ringdown=...): the run returned a time series of shape "
                f"{ts_all.shape}, expected ({self.n_steps}, {n_user} user + "
                f"{n_int} port-channel probes)")
        stripped = _user_geometry(result._replace(
            time_series=full[:, :n_user]),
            n_user, n_int)
        S, report, nc = _finish_host(self, result, ts_all, n_user)
        if nc is not None:
            refused_s = (np.full_like(np.asarray(result.s_params), np.nan)
                         if nc.name == 'echo_bound' else None)
            value_note = 'NaN' if nc.name == 'echo_bound' else 'None'
            warnings.warn(
                f"ring-down completion not produced -- {nc.name} failed: "
                f"{nc.message} Result.ringdown.s_params is {value_note}; every other "
                "output of this run is as without ringdown=.", AccuracyWarning, stacklevel=user_stacklevel())
            return stripped._replace(ringdown=RingdownResult(
                s_params=refused_s, freqs=result.freqs, report=report))
        report._warn_failed_witnesses("Result", "s_params")
        warn_if_singular_value_exceeds_one(S, result.freqs, extractor="run(ringdown)")
        return stripped._replace(ringdown=RingdownResult(
            s_params=S, freqs=result.freqs, report=report))

    def _host_report(self, result, ts_all, n_user: int):
        """W0, W1, the float64 completion and its witnesses, on the host.

        ``result`` carries the run's ``wire_port_sparams``, ``s_params`` (in
        ``run()``'s layout), ``grid`` and ``freqs``; ``ts_all`` the probe
        series, the port-channel probes from column ``n_user`` on. Returns
        ``(S, report, None)``, or ``(None, report, failure)`` when a check
        that decides whether the completion can be trusted at all failed.
        Memory refusals raise; other failed checks are reported. A probe layout
        missing a table node raises ``ValueError`` before identification.
        """
        if self.probe_mode:
            from rfx.ringdown._probe_channels import host_probe_report
            return host_probe_report(self, result, ts_all, n_user)
        dt = float(result.grid.dt)
        ref_hz = max(self.freq_max, float(np.max(np.asarray(result.freqs,
                                                            dtype=np.float64))))
        base: dict[str, Any] = dict(n_record=self.n_steps, dt=dt,
                    window_steps=(self.n_start, self.n_steps),
                    window_s=(self.n_start * dt, self.n_steps * dt),
                    short_window_steps=(self.n_start, self.n_split),
                    long_window_steps=(self.n_long, self.n_steps),
                    freq_max_hz=ref_hz)
        witnesses, state = [], {}
        try:
            S, report_extra = self._complete(result, ts_all, n_user, dt, ref_hz,
                                             witnesses, state)
        except _NotCompleted as nc:
            witnesses.append(RingdownWitness(nc.name, float(nc.value), float(nc.bar),
                                             False, nc.message))
            report = RingdownReport(**base, witnesses=tuple(witnesses),
                                    failure=f"{nc.name}: {nc.message}",
                                    w0_ulps=state.get("w0_ulps"),
                                    w0_relative=state.get("w0_relative"),
                                    s_accumulator_roundoff=state.get(
                                        "s_accumulator_roundoff"))
            return None, report, nc
        report = RingdownReport(**base, witnesses=tuple(witnesses),
                                w0_ulps=state.get("w0_ulps"),
                                w0_relative=state.get("w0_relative"),
                                s_accumulator_roundoff=state.get(
                                    "s_accumulator_roundoff"), **report_extra)
        from rfx.ringdown._echo import close_completion
        return close_completion(self, S, report, grid=result.grid, dt=dt)

    def _check_solver_step(self, result, step=None) -> None:
        """The run stepped at the grid's ``dt``, or ``_NotCompleted``.

        The completion (decimation plan, pole mapping ``log(lambda)/(D dt)``,
        DFT and replay phases) works in ``grid.dt``. A result that reports the
        step its solver took (``Result.dt`` / ``ForwardResult.dt``) must have
        taken that one; ``stencil_order=4`` steps at 0.857 of it (refused
        before the run). ``step`` overrides the result's own field.
        """
        from rfx.core.jax_utils import is_tracer

        step = getattr(result, "dt", None) if step is None else step
        if step is None or is_tracer(step):
            return
        step_f, grid_f = float(step), float(result.grid.dt)
        if step_f != grid_f:
            raise _NotCompleted(
                "solver_dt", step_f / grid_f, 1.0,
                f"the solver stepped at dt = {step_f:.6g} s and the grid's dt is "
                f"{grid_f:.6g} s (ratio {step_f / grid_f:.4g}); the completion's "
                "decimation, pole mapping and DFT phases use the grid's dt.")

    def _read_metas_checked(self, result, run_grid) -> list:
        """The wire ports as the run realized them, or ``_NotCompleted`` (W0)."""
        try:
            pms = _read_port_metas(self.lane, result, run_grid, self.port_boundary,
                self.wire_port_ids)
        except RuntimeError as exc:
            raise _NotCompleted("W0", math.nan, W0_REL_BAR, str(exc)) from None
        if len(pms) != len(self.wire_entries):
            raise _NotCompleted(
                "W0", math.nan, W0_REL_BAR,
                f"the run reports {len(pms)} wire ports, the model declares "
                f"{len(self.wire_entries)}.")
        return pms

    def _layouts_checked(self, pms, col) -> list:
        """:func:`_port_layout` of every port, refusing missing nodes before identification."""
        out = []
        for p, pm in enumerate(pms):
            try:
                out.append(_port_layout(pm, col))
            except KeyError as exc:
                raise ValueError(f"wire port {p}: {exc}") from None
        return out

    def _rebuild_inputs(self, result, ts_all, n_user):
        """The port metadata the run realized and the probe samples it covers."""
        self._check_solver_step(result)
        run_grid = result.grid
        for comp, idx in self.probe_keys:
            got = tuple(int(v) for v in field_index(run_grid, _node_position(self.grid, idx), comp))
            if got != idx:
                raise _NotCompleted(
                    "W0", math.nan, W0_REL_BAR,
                    f"port-channel probe {comp}{idx} resolved to {got} on the "
                    "run's own grid.")
        col = {key: n_user + j for key, j in _channel_index(self.probe_keys).items()}
        pms = self._read_metas_checked(result, run_grid)
        e_cols, h_cols = [], []
        for layout in self._layouts_checked(pms, col):
            e, h = _port_arrays(ts_all, layout)
            e_cols.append(e)
            h_cols.append(h)
        return pms, e_cols, h_cols

    def _error_witnesses(self, Y, dt, f_bins, ref_hz, observable, plain, w2, state) -> list:
        """``WE`` judged and ``W2`` reported, or ``W2`` judged when ``WE`` cannot be formed.

        ``WE`` compares the completion from ``[ws T, T]`` with the one from
        ``[ws/2 T, T]``; it is formed when every source is at or below
        ``source_off_tol`` of its peak over ``[ws/2 T, T]``. A failed
        identification on that window is a failed ``WE``.
        """
        spec = self.spec
        tol = float(spec.witness_tol)
        ws = float(spec.window_start)
        we_rule = (f"max |S| difference between the completions from [{ws:g} T, T] "
                   f"and [{0.5 * ws:g} T, T]")
        w2_rule = (f"max |S| difference between the completions from [{ws:g} T, T] "
                   f"and [{ws:g} T, {spec.split:g} T]")
        r_long = float(self.source_ratio_long)
        if not r_long <= float(spec.source_off_tol):
            why = (f"a source reaches {r_long:.3e} of its peak in [{0.5 * ws:g} T, T], "
                   f"above source_off_tol = {spec.source_off_tol:.1e}")
            return [
                RingdownWitness("WE", math.nan, tol, False, we_rule,
                                f"not formed: {why}", judged=False),
                RingdownWitness("W2", w2.value, tol, w2.value <= tol, w2_rule,
                                f"judged in place of WE, which could not be formed "
                                f"({why}); on synthetic close-mode pairs, the graded and "
                                "uniform box fixtures, and a metal cavity with a 2.7 % mode pair, W2 read the actual error 0.003-22x"),
            ]
        try:
            we = early_start_witness(
                Y, dt, f_bins, self.n_steps, ws, freq_max=ref_hz, guard=spec.guard,
                sv_rel=spec.sv_rel, unit_tol=spec.unit_tol, observable=observable,
                plain=plain, spectra=w2.spectra)
            we_value, we_note = we.value, ""
            state["long_rank"] = we.model_long.rank
            state["long_n_kept"] = int(we.model_long.s.size)
        except (TimeoutError,): raise
        except Exception as exc:  # noqa: BLE001
            we_value, we_note = math.nan, (f"the identification on [{0.5 * ws:g} T, T] failed: {exc}; "
                       "a WE that cannot be read fails")
        return [
            RingdownWitness("WE", we_value, tol, we_value <= tol, we_rule, we_note),
            RingdownWitness("W2", w2.value, tol, w2.value <= tol, w2_rule,
                            "information (WE is the judged error witness)",
                            judged=False),
        ]

    def _complete(self, result, ts_all, n_user, dt, ref_hz, witnesses, state):
        from rfx.measurement.ringdown_tail import plain_dft
        from rfx.stepping.ringdown_emulation import _emulate_accumulators
        pms, e_cols, h_cols = self._rebuild_inputs(result, ts_all, n_user)

        ulps, rel = {}, {}
        dt_run = result.grid.dt
        replayed = []
        for p, pm in enumerate(pms):
            emu, per_step = _emulate_accumulators(self.lane, pm, e_cols[p],
                                                  h_cols[p], dt_run)
            replayed.append(per_step)
            for name, a, b in zip(("v_mid", "i", "v_port"), emu, pm.accs):
                ulps[f"port{p}/{name}"] = _ulps(a, b)
                rel[f"port{p}/{name}"] = _relative_at_peak(a, b)
        freqs32 = pms[0].freqs
        S_run = np.asarray(result.s_params)
        S_check = _assemble(self.lane, pms, [pm.accs[2] for pm in pms], freqs32, dt)
        for j in range(S_run.shape[0]):
            for k in [p for p, pm in enumerate(pms) if pm.excite]:
                ulps[f"S[{j},{k}]"] = _ulps(S_check[j, k], S_run[j, k])
                rel[f"S[{j},{k}]"] = _relative_at_peak(S_check[j, k], S_run[j, k])
        state["w0_ulps"], state["w0_relative"] = ulps, rel
        worst = max(rel, key=rel.get)
        w0 = rel[worst]
        w0_rule = ("the port V/I rebuilt from probes, accumulated the run's way "
                   "in the run's dtype, and the lane's S assembly on the run's own "
                   "accumulators, against the run: max |difference| / max |run| per "
                   "array")
        w0_note = (f"largest in ULPs at the array's peak: {max(ulps.values()):.3g} "
                   f"({max(ulps, key=ulps.get)}; information)")
        if not w0 <= W0_REL_BAR:
            if np.isnan(measured_s(pms, S_run)).all() and np.isnan(measured_s(pms, S_check)).all():
                raise _NotCompleted("W0", w0, W0_REL_BAR, "No measured S bin remains after drive cancellation.")
            raise _NotCompleted(
                "W0", w0, W0_REL_BAR,
                f"{worst} differs from the run by {w0:.3g} of its peak ({ulps[worst]:.3g} "
                f"ULPs; bar {W0_REL_BAR:g} of the peak): the rebuilt port channels are "
                "not the ones the run accumulated.")
        witnesses.append(RingdownWitness("W0", w0, W0_REL_BAR, True, w0_rule, w0_note))

        Y = _rebuild_channels(self.lane, pms, e_cols, h_cols)
        Y = self._append_identification(Y, ts_all, n_user)
        f_bins, to_s = _s_observable(self.lane, pms, freqs32, dt)

        plain = plain_dft(Y, dt, f_bins)
        Y32 = np.stack([np.asarray(c, dtype=np.float64)
                        for per_step in replayed for c in per_step], axis=1)
        S_plain = to_s.measured(plain).astype(np.complex128)
        w1 = _witness_peak(S_plain, to_s.measured(plain_dft(Y32, dt, f_bins)))
        measured = measured_s(pms, S_run)
        roundoff = _witness_peak(S_plain, measured)
        state["s_accumulator_roundoff"] = roundoff
        w1_rule = ("max |S of the float64 DFT of the float64 rebuild of the port "
                   "V/I - S of the float64 DFT of the float32 per-step V/I the W0 "
                   "replay accumulated| (no tail)")
        if not w1 <= W1_BAR:
            raise _NotCompleted(
                "W1", w1, W1_BAR,
                f"the port channels fed to the completion give an S that differs "
                f"by {w1:.3e} (bar {W1_BAR:.0e}) from the S of the channels W0 "
                "tied to the run: they are not the port's voltage and current.")
        witnesses.append(RingdownWitness("W1", w1, W1_BAR, True, w1_rule))

        spec = self.spec
        try:
            w2 = two_window_witness(
                Y, dt, f_bins, self.n_steps, self.n_start, freq_max=ref_hz,
                split=spec.split, guard=spec.guard, sv_rel=spec.sv_rel,
                unit_tol=spec.unit_tol, observable=to_s.measured, plain=plain)
        except IdentificationMemoryRefused:
            raise
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise _NotCompleted("identification", math.nan, math.nan,
                                f"{exc}.") from None
        S = to_s(w2.spectra)
        model = w2.model

        valid = ~np.all(np.isnan(S_plain) & np.isnan(measured), axis=(0, 1))
        growth = judge_growing_poles(model, self.n_steps, f_bins[valid], np.abs(plain[valid]),
                                     unit_tol=spec.unit_tol)
        g = np.asarray(model.growing_amplitude, dtype=np.float64)
        if g.size:
            kg = int(np.argmax(g))
            g_max = float(g[kg])
            g_f = float(np.asarray(model.s_growing)[kg].imag / (2.0 * np.pi))
        else:
            g_max, g_f = 0.0, math.nan
        driven = [p for p, pm in enumerate(pms) if pm.excite]
        s_diag = _passivity_value(S, driven)
        s_plain = _passivity_value(S_run, driven)
        p_bar = 1.0 + float(spec.passivity_tol)
        p_note = (f"plain record max |S_kk| = {s_plain:.6g}"
                  + ("; the plain record reads non-passive without the completion (the board or port itself, or a record cut while it still rings)"
                     if s_plain > p_bar else ""))
        src_ratio = max((r for _l, r in self.source_off), default=0.0)
        witnesses += self._error_witnesses(Y, dt, f_bins, ref_hz, to_s.measured, plain, w2, state)
        witnesses += [
            RingdownWitness("growing_poles", float(np.max(growth.share_per_bin)),
                            1e-2, growth.ok,
                            GROWING_POLE_RULE + ". Poles the pencil discarded as "
                            "growing are sized and reported (the largest, with its "
                            "frequency: its size at the record's end relative to "
                            "its channel's RMS over the window) but not judged",
                            f"{growth.status}: {growth.reason}; "
                            f"{growth.n_kept_growing} kept growing; "
                            + (f"{growth.n_exempt} zero-frequency exempt; {g.size} "
                            f"discarded as growing, the largest {g_max:.3g} at "
                            f"{g_f / 1e9:.4g} GHz (reported, not judged)"
                            if g.size else
                            f"{growth.n_exempt} zero-frequency exempt; none discarded "
                            "as growing")),
            RingdownWitness("passivity", s_diag, p_bar, s_diag <= p_bar,
                            "max |S_kk| over the driven ports", p_note),
            RingdownWitness("source_off", src_ratio, float(spec.source_off_tol),
                            src_ratio <= float(spec.source_off_tol),
                            "largest source waveform over the window, as a "
                            "fraction of its peak"),
        ]
        tail = w2.spectra[valid] - plain[valid]
        tail_share = float(np.max(np.max(np.abs(tail), axis=0)
                                  / np.maximum(np.max(np.abs(w2.spectra[valid]), axis=0),
                                               1e-300)))
        amp = np.asarray(model.amplitude, dtype=np.float64)
        alpha = -model.s.real
        strong = amp >= 1.0e-3
        window_s = (self.n_steps - self.n_start) * dt
        if np.any(strong):
            a_min = float(np.min(alpha[strong]))
            slowest = math.inf if a_min <= 0 else 1.0 / a_min / window_s
        else:
            slowest = 0.0
        rms = np.where(model.window_rms > 0, model.window_rms, 1.0)
        shares = np.abs(model.c[:, 2 * len(pms):]) / rms[None, 2 * len(pms):]
        shares = shares[np.argsort(-np.nan_to_num(amp, nan=-1.0), kind="stable")]
        extra = dict(
            identification_channels=self.identification_keys,
            identification_amplitude_shares=tuple(tuple(float(v) for v in row) for row in shares),
            decimation_factors=model.factors, rank=model.rank,
            n_kept=int(model.s.size),
            n_growing_discarded=model.n_growing_discarded,
            n_invalid=model.n_invalid, n_guard_dropped=model.n_guard_dropped,
            short_rank=w2.model_short.rank, short_n_kept=int(w2.model_short.s.size),
            long_rank=state.get("long_rank"), long_n_kept=state.get("long_n_kept"),
            poles=model.poles(), growing_pole_rule=GROWING_POLE_RULE,
            tail_share=tail_share, slowest_decay_over_window=slowest,
            discarded_growth_max=g_max, discarded_growth_f_hz=g_f)
        return S, extra



STOP_FLOOR_DECAY_TIMES = 0.5
STOP_GROWTH = 1.25
STOP_CHUNK = 250
STOP_CONSECUTIVE = 2
FLOOR_POLE_RULE = (
    "the slowest pole whose own unrecorded tail, at the requested bins and "
    "through the S observable, moves the completed S by at least witness_tol "
    "of its peak; a static field (|f| < 1/record and |1 - |lambda|| < "
    "unit_tol) is left out")


class RingdownStopCheck(NamedTuple):
    """One check of ``run(..., until_identified=True)`` at a record of ``n_record`` steps.

    ``sources_off`` is condition (a), every source at or below
    ``source_off_tol`` of its peak over ``[window_start/2 T, T]``
    (``source_ratio_long`` the largest ratio); ``we`` / ``we_ok`` condition
    (b), the error witness WE against ``witness_tol`` (NaN when it was not
    formed); ``consecutive`` the checks in a row, this one included, that held
    (a) and (b) (condition (c) is ``consecutive >= STOP_CONSECUTIVE``).

    Condition (d), the floor: ``tau_own_s`` / ``own_pole`` are this check's
    slowest pole that counts (:func:`_floor_pole`); ``tau_slowest_s`` /
    ``floor_pole`` the decay time the floor uses -- the largest over the checks
    the consecutive rule rests on, read at the check ``floor_from`` --,
    ``record_over_tau`` the record in units of it and ``floor_ok`` the
    condition. ``zero_frequency_poles`` are the static-field poles the floor
    left out and ``n_below_bar`` the ringing poles whose tail cannot move the
    completed S by the bar.

    ``passivity`` / ``passive_ok`` and ``n_growing`` / ``growing_ok`` are the
    report's passivity and growing-pole witnesses on this record's completion
    (a stop needs both). ``seconds`` is the wall time of the check.
    """

    n_record: int
    record_s: float
    sources_off: bool
    source_ratio_long: float
    we: float
    we_ok: bool
    consecutive: int
    tau_slowest_s: float
    record_over_tau: float
    floor_ok: bool
    stop: bool
    seconds: float
    note: str = ""
    floor_pole: object = None
    zero_frequency_poles: tuple = ()
    tau_own_s: float = math.nan
    own_pole: object = None
    floor_from: int = 0
    n_below_bar: int = 0
    passivity: float = math.nan
    passive_ok: bool = False
    n_growing: int = 0
    growing_ok: bool = False
    growing_status: str = "cannot judge"
    growing_reason: str = "not reached"


def _stop_decision(consecutive_before: int, sources_off: bool, we_ok: bool,
                   floor_ok: bool, *, passive_ok: bool = True,
                   growing_ok: bool = True) -> tuple:
    """``(consecutive, stop)`` of a check, given the run of checks before it.

    ``consecutive`` counts the checks in a row, this one included, with the
    sources off and WE within its bar; the run stops when that count reaches
    :data:`STOP_CONSECUTIVE`, the record is past the floor, and this check's
    completion reads passive and the growing-pole judge passes.
    """
    run = int(consecutive_before) + 1 if (sources_off and we_ok) else 0
    return run, bool(run >= STOP_CONSECUTIVE and floor_ok and passive_ok
                     and growing_ok)


def _tail_influence(model: RingdownModel, n_record: int, f_bins, spectra,
                    observable) -> tuple:
    """``(influence (K,), peak)``: how far each pole's own tail can move the answer.

    ``influence[k] = max |obs(spectra) - obs(spectra - tail_k)|`` over every
    bin and entry, ``tail_k`` pole ``k``'s term of the completion's tail at
    the requested bins with the pole moved onto the nearest bin that has a value, within
    ``1 / T`` (:func:`_on_nearest_bin`, ``T`` the record), ``obs`` the
    observable (the lane's S assembly) and ``peak = max |obs(spectra)|``. The
    observable is called once, on every copy stacked along the bins, and must
    return the bins on its last axis (the lanes' S) or its first (a map of the
    spectra themselves).
    """
    from rfx.measurement.ringdown_tail import _pole_tails
    record_s = int(n_record) * float(model.dt)
    full = np.asarray(observable(spectra))
    peak = _witness_peak(full)
    by_bin = np.moveaxis(full, -1 if full.shape[-1] == len(f_bins) else 0, 0).reshape(len(f_bins), -1)
    read = np.isfinite(by_bin).any(axis=1)
    shifted = _dc_replace(model, s=_on_nearest_bin(model.s, np.asarray(f_bins)[read] if read.any() else f_bins, record_s))
    tails = _pole_tails(shifted, int(n_record) - 1, f_bins)
    nf, K, C = tails.shape
    if K == 0:
        return np.zeros(0), peak
    stacked = (np.asarray(spectra, dtype=np.complex128)[None, :, :]
               - np.moveaxis(tails, 1, 0)).reshape(K * nf, C)
    out = np.asarray(observable(stacked))
    if out.shape[-1] == K * nf and full.shape[-1] == nf:
        axis = -1
    elif out.shape[0] == K * nf and full.shape[0] == nf:
        axis = 0
    else:
        raise ValueError(
            f"the observable returned {out.shape} for {K} stacked copies of "
            f"{nf} bins ({full.shape} for one); the bins must be its first or "
            "last axis")
    out = np.moveaxis(out, axis, -1)
    full = np.moveaxis(full, axis, -1)
    out = out.reshape(out.shape[:-1] + (K, nf)).astype(np.complex128)
    axes = tuple(range(out.ndim - 2)) + (-1,)
    return _witness_peak(out, full[..., None, :], axis=axes), peak


def _floor_pole(model: RingdownModel, record_s: float, influence, peak: float,
                spec: RingdownSpec) -> tuple:
    """``(tau, the pole that sets it, static poles left out, poles below the bar)``.

    A pole counts for the floor when its own unrecorded tail moves the
    completed answer by at least ``witness_tol`` of its peak
    (:func:`_tail_influence`): a mode is weighed by what it does to the S a
    user receives, so a weakly coupled high-Q mode (small in time, tall in
    frequency) counts and a pole whose tail cannot move the answer by the bar
    does not. A static field (:func:`_static_pole`) is left out: it does not
    ring, and its decay time without end would hold the stop for ever; a
    decaying low-frequency mode counts like any other. ``tau = 1 / alpha =
    Q / (pi f)`` of the slowest counted pole is returned: ``inf`` when it does
    not decay, 0.0 with no pole when none counts.
    """
    tol = float(spec.witness_tol)
    static, counted, below = [], [], 0
    for k in range(int(np.size(model.s))):
        p = model.pole(k)
        if _static_pole(p, record_s, spec.unit_tol):
            static.append(p)
        elif float(influence[k]) >= tol * float(peak):
            counted.append(p)
        else:
            below += 1
    if not counted:
        return 0.0, None, tuple(static), below
    slow = min(counted, key=lambda p: p.decay_per_s)
    tau = math.inf if slow.decay_per_s <= 0.0 else 1.0 / slow.decay_per_s
    return tau, slow, tuple(static), below


def _judge_record(Y, dt: float, f_bins, n_record: int, n_start: int,
                  spec: RingdownSpec, *, ref_hz: float, observable,
                  driven=None) -> dict:
    """Conditions (b) and (d) and the report's passivity and growing-pole
    witnesses of the early stop, on a record of ``n_record`` samples.

    ``Y (n, C)`` are the port channels, ``observable`` the map from completed
    spectra to what WE compares (the lane's S-matrix in ``run()``, bins on its
    last axis), ``driven`` the driven ports for the passivity witness (``None``:
    every entry). The main completion is the one from ``[n_start, n_record)``,
    WE is :func:`early_start_witness` on it and passivity and growing poles
    are read as :meth:`RingdownRun._complete` reads them. Returns the check's
    fields; the floor's own-check reading is ``tau_own_s`` / ``own_pole``.
    """
    from rfx.measurement.ringdown_tail import plain_dft, completion_tail as tail_dft
    kw = dict(freq_max=ref_hz, guard=spec.guard, sv_rel=spec.sv_rel,
              unit_tol=spec.unit_tol)
    try:
        plain = plain_dft(Y, dt, f_bins)
        model = identify(Y, dt, n_start, n_record, **kw)
        spectra = plain + tail_dft(model, n_record - 1, f_bins, unit_tol=spec.unit_tol)
    except IdentificationMemoryRefused:
        raise
    except (ValueError, np.linalg.LinAlgError) as exc:
        return dict(note=f"the identification on [{spec.window_start:g} T, T] "
                         f"failed: {exc}")
    note = ""
    try:
        we = early_start_witness(Y, dt, f_bins, n_record, spec.window_start,
                                 observable=observable, plain=plain, spectra=spectra, **kw).value
    except (TimeoutError,): raise
    except Exception as exc:  # noqa: BLE001
        we, note = math.nan, (f"the identification on "
                              f"[{0.5 * spec.window_start:g} T, T] failed: {exc}")
    record_s = n_record * dt
    influence, peak = _tail_influence(model, n_record, f_bins, spectra, observable)
    tau, pole, static, below = _floor_pole(model, record_s, influence, peak, spec)
    measured = observable(spectra)
    passivity = _passivity_value(measured, driven)
    magnitude = np.abs(plain)
    if driven is not None:
        magnitude[np.all(np.isnan(measured), axis=(0, 1))] = np.inf
    growth = judge_growing_poles(model, n_record, f_bins, magnitude,
                                 unit_tol=spec.unit_tol)
    return dict(we=float(we), we_ok=bool(we <= float(spec.witness_tol)),
                tau_own_s=tau, own_pole=pole, zero_frequency_poles=static,
                n_below_bar=int(below), note=note,
                passivity=float(passivity),
                passive_ok=bool(passivity <= 1.0 + float(spec.passivity_tol)),
                n_growing=growth.n_kept_growing, growing_ok=growth.ok,
                growing_status=growth.status, growing_reason=growth.reason)


def _first_check_record(n_off: int, window_start: float, chunk: int) -> int:
    """The shortest record ``T >= chunk`` with ``round(window_start / 2 * T) >= n_off``."""
    half = 0.5 * float(window_start)
    t = max(int(chunk), int(math.ceil(int(n_off) / half)))
    while int(round(half * t)) < int(n_off):
        t += 1
    return t


class _StopSchedule:
    """The check schedule and the stop rule, apart from where a check's numbers come from.

    :class:`RingdownStop` feeds it the numbers of a run's record; a test can
    feed it those of a synthetic one through :func:`_judge_record`. The first
    check is ``first_check``; after a check at ``T`` the next is due at the
    first chunk boundary at or past :data:`STOP_GROWTH` ``T``. The floor uses
    the largest decay time over the checks the consecutive rule rests on (the
    current one and the :data:`STOP_CONSECUTIVE` - 1 before it when they all
    held (a) and (b)), so one check's flickering pole set cannot let the stop
    through.
    """

    def __init__(self, first_check: int):
        self.first_check = int(first_check)
        self.next = self.first_check
        self.checks: list = []

    def due(self, steps_done: int) -> bool:
        return int(steps_done) >= self.next

    def record(self, n_record: int, record_s: float, fields: dict,
               seconds: float) -> RingdownStopCheck:
        """The check at ``n_record`` from its fields; returns it (``.stop``)."""
        f = dict(sources_off=False, source_ratio_long=math.nan, we=math.nan,
                 we_ok=False, tau_own_s=math.nan, own_pole=None,
                 zero_frequency_poles=(), n_below_bar=0, note="",
                 passivity=math.nan, passive_ok=False, n_growing=0,
                 growing_ok=False, growing_status="cannot judge",
                 growing_reason="not reached")
        f.update(fields)
        before = self.checks[-1].consecutive if self.checks else 0
        run, _ = _stop_decision(before, f["sources_off"], f["we_ok"], False)
        tau, pole, frm = f["tau_own_s"], f["own_pole"], int(n_record)
        if run >= STOP_CONSECUTIVE:
            for c in self.checks[-(STOP_CONSECUTIVE - 1):]:
                if c.tau_own_s > tau:
                    tau, pole, frm = c.tau_own_s, c.own_pole, c.n_record
        over = (math.nan if math.isnan(tau) else
                math.inf if tau == 0.0 else record_s / tau)
        floor_ok = bool(over >= STOP_FLOOR_DECAY_TIMES)
        run, stop = _stop_decision(before, f["sources_off"], f["we_ok"], floor_ok,
                                   passive_ok=f["passive_ok"],
                                   growing_ok=f["growing_ok"])
        check = RingdownStopCheck(
            n_record=int(n_record), record_s=float(record_s),
            sources_off=f["sources_off"], source_ratio_long=f["source_ratio_long"],
            we=f["we"], we_ok=f["we_ok"], consecutive=run, tau_slowest_s=tau,
            record_over_tau=over, floor_ok=floor_ok, stop=stop,
            seconds=float(seconds), note=f["note"], floor_pole=pole,
            zero_frequency_poles=f["zero_frequency_poles"], tau_own_s=f["tau_own_s"],
            own_pole=f["own_pole"], floor_from=frm, n_below_bar=f["n_below_bar"],
            passivity=f["passivity"], passive_ok=f["passive_ok"],
            n_growing=f["n_growing"], growing_ok=f["growing_ok"],
            growing_status=f["growing_status"], growing_reason=f["growing_reason"])
        self.checks.append(check)
        self.next = max(int(n_record) + 1, int(math.ceil(STOP_GROWTH * n_record)))
        return check


@dataclass(frozen=True)
class RingdownStopReport:
    """``Result.ringdown.stop``: where ``run(..., until_identified=True)`` ended and why.

    ``fired`` is True when the stop rule ended the run at ``n_stop`` steps;
    False when the record reached the maximum ``n_max`` (``run()``'s
    ``n_steps``) without it, ``reason`` then naming the condition the last
    check failed. ``checks`` holds every check in order; the schedule is
    ``first_check``, then the first chunk boundary (``chunk`` steps) at or
    past ``growth`` times the last check. ``floor_rule`` says which poles set
    the floor.
    """

    fired: bool
    n_stop: int
    n_max: int
    dt: float
    chunk: int
    growth: float
    first_check: int
    floor_decay_times: float
    floor_rule: str
    consecutive: int
    checks: tuple
    reason: str

    @property
    def check_seconds(self) -> float:
        """Wall time of every check together, in seconds."""
        return float(sum(c.seconds for c in self.checks))

    def summary(self) -> str:
        """A few lines for a log: where the run ended, why, and every check."""
        lines = [
            f"ring-down early stop: {'stopped' if self.fired else 'did not stop'} "
            f"at {self.n_stop} of at most {self.n_max} steps "
            f"({self.n_stop * self.dt * 1e9:.4g} ns); {len(self.checks)} checks, "
            f"{self.check_seconds:.3g} s in them",
            f"  {self.reason}"]
        for c in self.checks:
            frm = "" if c.floor_from == c.n_record else f", read at T = {c.floor_from}"
            lines.append(
                f"  T = {c.n_record} ({c.record_s * 1e9:.4g} ns): sources "
                f"{'off' if c.sources_off else 'ON'}, WE {c.we:.3e} "
                f"({'ok' if c.we_ok else 'not ok'}), {c.consecutive} in a row, "
                f"record {c.record_over_tau:.3g} decay times of the floor pole "
                f"({_pole_text(c.floor_pole)}, {c.tau_slowest_s * 1e9:.4g} ns{frm}; "
                f"{'past' if c.floor_ok else 'below'} the floor"
                + (f"; {len(c.zero_frequency_poles)} static pole(s) left out"
                   if c.zero_frequency_poles else "")
                + f"; {c.n_below_bar} below the bar), max|S_kk| {c.passivity:.4g}"
                + ("" if c.passive_ok else " (not passive)")
                + f", growing-pole judge {c.growing_status} ({c.n_growing} kept growing)"
                + f", {c.seconds * 1e3:.0f} ms" + (f" -- {c.note}" if c.note else ""))
        return "\n".join(lines)


def _pole_text(p) -> str:
    """``f GHz, Q`` of a pole for a log line; ``no pole`` for None."""
    if p is None:
        return "no pole"
    return f"{abs(p.f_hz) / 1e9:.5g} GHz, Q {p.q:.4g}"


class RingdownStop:
    """``run(..., ringdown=spec, until_identified=True)``: the stop and its result.

    Built by ``Simulation.run`` with the maximum record ``n_max`` (its
    ``n_steps``). Before the run it applies every refusal of
    ``run(n_steps=n_max, ringdown=spec)`` (it builds that run's
    :class:`RingdownRun`), so a model whose sources are still on in the
    maximum record's window is refused before a step is taken. The lane's
    runner steps in chunks of :data:`STOP_CHUNK` and calls
    :meth:`after_chunk` after each; on the schedule (:class:`_StopSchedule`)
    it checks

    (a) every source at or below ``source_off_tol`` of its peak over
        ``[window_start/2 T, T]``, evaluated as ``run(n_steps=T,
        ringdown=spec)`` evaluates it (so WE can be formed);
    (b) WE, formed on the port channels of the record so far exactly as that
        run forms it, at or below ``witness_tol``;
    (c) (a) and (b) at :data:`STOP_CONSECUTIVE` checks in a row;
    (d) the record at least :data:`STOP_FLOOR_DECAY_TIMES` decay times of the
        slowest pole that can move the completed S by the bar
        (:func:`_floor_pole`), the largest such decay time over the checks
        (c) rests on;
    (e) the report's passivity and growing-pole witnesses ok on this record,
    (f) its identification window contains at least 2.05 longest round trips,

    and ends the run at the first check where all six hold. The result is
    ``RingdownRun(n_steps=T)`` finishing the ``T``-step record -- the code
    ``run(n_steps=T, ringdown=spec)`` runs -- with the stop report in
    ``Result.ringdown.stop``. When the record reaches ``n_max`` without a
    stop, the result is the completion of the whole record and the report
    says which condition the last check failed.
    """

    def __init__(self, sim, spec: RingdownSpec, *, lane: str, n_max: int, grid):
        self.sim, self.spec, self.lane, self.grid = sim, spec, lane, grid
        self.base = RingdownRun(sim, spec, lane=lane, n_steps=int(n_max), grid=grid)
        self.n_max = int(n_max)
        self.dt = float(grid.dt)
        self.chunk = int(STOP_CHUNK)
        self.first_check = self._first_check()
        self.schedule = _StopSchedule(self.first_check)
        self.n_user = None

    @property
    def checks(self) -> list:
        return self.schedule.checks

    def _first_check(self) -> int:
        """The shortest record whose WE window can be free of every source.

        From the maximum record's source tables (``waveform(float32(n) dt)``,
        as :meth:`RingdownRun._check_sources_off` builds them): ``n_off`` is
        the first step after which every driven source stays at or below
        ``source_off_tol`` of its peak, and the first check is the shortest
        record ``T >= STOP_CHUNK`` with ``round(window_start / 2 * T) >=
        n_off`` (:func:`_first_check_record`). Condition (a) is still
        evaluated at every check.
        """
        from rfx.measurement.record_end import source_end_step
        from rfx.ringdown._plane_wave import _require_source_off_rows
        from rfx.sources._sampling import field_time_step

        entries = [pe for pe in self.sim._ports
                   if (pe.is_soft_source or bool(pe.excite)) and pe.waveform is not None]
        _, samples = source_end_step(
            [(pe.waveform, 0.) for pe in entries],
            self.n_max, field_time_step(self.base.dt, self.sim._precision), tolerance=self.spec.source_off_tol,
            return_detail=True)
        _require_source_off_rows(entries, samples, self.base.caller)
        n_off = max((off for _, _, off in samples), default=0)
        return _first_check_record(n_off, self.spec.window_start, self.chunk)


    def run(self, call):
        """Scope the probes to the lane call with the stop, then complete."""
        from rfx.measurement.identification import ringdown_probes

        probes = self.sim._probes
        n_user = len(probes)
        self.n_user = n_user
        with ringdown_probes(probes, _ringdown_probe_entries(self.grid, self.base.probe_keys, self.base.n_port_keys), "RingdownStop.run"):
            kwargs = {"keep_wire_port_sparams": True} if self.lane == "uniform" else {}
            result = call(stop_fn=self.after_chunk, stop_interval=self.chunk,
                          **kwargs)
        n_rec = int(np.shape(result.time_series)[0])
        fin = (self.base if n_rec == self.n_max else
               RingdownRun(self.sim, self.spec, lane=self.lane, n_steps=n_rec,
                           grid=self.grid, warn_identification=False))
        if fin.probe_keys != self.base.probe_keys:
            raise RuntimeError(
                "run(until_identified=True): the port-channel probes planned for "
                f"{n_rec} steps differ from those the run carried.")
        out = fin._finish(result, n_user)
        return out._replace(ringdown=out.ringdown._replace(stop=self._report(n_rec)))

    def after_chunk(self, steps_done: int, peek) -> bool:
        """The lanes' ``stop_fn``: check when the schedule says so; True to stop."""
        steps_done = int(steps_done)
        if not self.schedule.due(steps_done):
            return False
        return self._check(steps_done, peek).stop

    def _check(self, T: int, peek) -> RingdownStopCheck:
        """Conditions (a)-(f) at a record of ``T`` steps, recorded on the schedule."""
        import time

        t0 = time.perf_counter()
        spec = self.spec

        def finish(**fields):
            return self.schedule.record(T, T * self.dt, fields,
                                        time.perf_counter() - t0)

        try:
            rr = RingdownRun(self.sim, spec, lane=self.lane, n_steps=T, grid=self.grid, warn_identification=False)
        except ValueError as exc:
            return finish(note=f"(a) not held: {exc}")
        ratio_long = float(rr.source_ratio_long)
        if not ratio_long <= float(spec.source_off_tol):
            return finish(source_ratio_long=ratio_long,
                          note=f"(a) not held: a source reaches {ratio_long:.3e} of "
                               f"its peak in [{0.5 * spec.window_start:g} T, T]")

        partial = peek()
        echo_bound = partial.settling_echo_bound
        self.base.echo_bound = echo_bound
        if not np.isfinite(echo_bound["tau_max"]):
            from rfx.errors import RfxRefusal
            raise RfxRefusal("until_identified: cannot judge: echo delay bound unavailable; use fixed n_steps")
        from rfx.measurement.record_end import ECHO_BOUND_FACTOR, echo_bound_reason
        if ((T - round(float(spec.window_start) * T)) * self.dt
                < ECHO_BOUND_FACTOR * echo_bound['tau_max']):
            return finish(note='(f) not held: ' + echo_bound_reason(echo_bound))

        rr.echo_bound = self.base.echo_bound
        ts_all = np.asarray(partial.time_series)
        try:
            pms, e_cols, h_cols = rr._rebuild_inputs(partial, ts_all, self.n_user)
        except _NotCompleted as nc:
            return finish(sources_off=True, source_ratio_long=ratio_long,
                          note=f"the port channels could not be rebuilt: {nc.message}")
        dt = float(partial.grid.dt)
        ref_hz = max(rr.freq_max, float(np.max(np.asarray(partial.freqs,
                                                          dtype=np.float64))))
        Y = _rebuild_channels(self.lane, pms, e_cols, h_cols)
        Y = rr._append_identification(Y, ts_all, self.n_user)
        f_bins, to_s = _s_observable(self.lane, pms, pms[0].freqs, dt)
        driven = [p for p, pm in enumerate(pms) if pm.excite]
        return finish(sources_off=True, source_ratio_long=ratio_long,
                      **_judge_record(Y, dt, f_bins, T, rr.n_start, spec,
                                      ref_hz=ref_hz, observable=to_s.measured,
                                      driven=driven))

    def _report(self, n_rec: int) -> RingdownStopReport:
        spec = self.spec
        tol = float(spec.witness_tol)
        checks = self.checks
        fired = bool(checks) and checks[-1].stop
        if fired:
            c, p = checks[-1], checks[-2]
            frm = ("" if c.floor_from == c.n_record else
                   f", read at the check at {c.floor_from} steps")
            reason = (
                f"stopped at {c.n_record} steps: every source off over "
                f"[{0.5 * spec.window_start:g} T, T], WE within {tol:g} here "
                f"({c.we:.3e}) and at the check before ({p.n_record} steps, "
                f"{p.we:.3e}), the record is {c.record_over_tau:.3g} decay times "
                f"of the slowest pole that moves S by the bar "
                f"({_pole_text(c.floor_pole)}, {c.tau_slowest_s * 1e9:.4g} ns{frm}), "
                f"past the floor of {STOP_FLOOR_DECAY_TIMES:g}, and the completion "
                f"reads passive (max|S_kk| {c.passivity:.4g}), growing-pole judge "
                f"{c.growing_status} ({c.n_growing} kept growing)"
                + (f"; {len(c.zero_frequency_poles)} static-field pole(s) left out "
                   "of the floor" if c.zero_frequency_poles else ""))
        elif not checks:
            reason = (f"did not stop: the record reached the maximum of "
                      f"{self.n_max} steps before the first check at "
                      f"{self.first_check} steps")
        else:
            c = checks[-1]
            failed = []
            if not c.sources_off:
                failed.append("(a) a source is still on over "
                              f"[{0.5 * spec.window_start:g} T, T]"
                              + (f" ({c.note})" if c.note else ""))
            elif not c.we_ok:
                failed.append(f"(b) WE {c.we:.3e} above its bar {tol:g}"
                              + (f" ({c.note})" if c.note else ""))
            elif c.consecutive < STOP_CONSECUTIVE:
                failed.append(f"(c) {c.consecutive} check(s) in a row held (a) and "
                              f"(b), {STOP_CONSECUTIVE} needed")
            if c.sources_off and not c.floor_ok:
                failed.append(f"(d) the record is {c.record_over_tau:.3g} decay "
                              f"times of the slowest pole that moves S by the bar "
                              f"({_pole_text(c.floor_pole)}, "
                              f"{c.tau_slowest_s * 1e9:.4g} ns), below the floor "
                              f"of {STOP_FLOOR_DECAY_TIMES:g}")
            if c.sources_off and not c.passive_ok and not math.isnan(c.passivity):
                failed.append(f"(e) the completion reads non-passive, max|S_kk| "
                              f"{c.passivity:.4g} above "
                              f"{1.0 + float(spec.passivity_tol):g}")
            if c.sources_off and not c.growing_ok:
                failed.append(f"(e) growing-pole judge {c.growing_status} "
                              f"({c.n_growing} kept growing): {c.growing_reason}")
            reason = (f"did not stop: the record reached the maximum of "
                      f"{self.n_max} steps; at the last check ({c.n_record} "
                      f"steps) " + "; ".join(failed))
        return RingdownStopReport(
            fired=fired, n_stop=int(n_rec), n_max=self.n_max, dt=self.dt,
            chunk=self.chunk, growth=STOP_GROWTH, first_check=self.first_check,
            floor_decay_times=STOP_FLOOR_DECAY_TIMES, floor_rule=FLOOR_POLE_RULE,
            consecutive=STOP_CONSECUTIVE, checks=tuple(checks), reason=reason)



def static_pole_bound(n_window: int, n_channels: int, dt: float, freq_max: float) -> int:
    """The most poles :func:`identify` can keep on a window of ``n_window`` samples.

    The pencil's eigenvalue count is its rank, at most ``min(M, C L)`` for the
    stacked ``M x (C L)`` Hankel matrix of ``C`` channels; ``L`` and ``M``
    follow from the memory-bounded identification plan and pencil shape.
    ``forward(ringdown=...)`` pads to the smaller of
    this algebraic bound and :data:`TRACED_POLE_BUDGET` for a fixed traced shape.
    """
    _factors, kept = _identification_plan(int(n_window), float(dt), float(freq_max), int(n_channels))
    L = int(_harminv._pencil_columns(int(kept), PENCIL_PARAMETER))
    return max(1, int(min(int(kept) - L, int(n_channels) * L)))


def gradient_witness(grad, grad_other, *, against: str = "early_start",
                     ringdown=None, bar: float = GRADIENT_WITNESS_BAR,
                     bin_axis: int | None = None,
                     pole_target: float | None = None) -> RingdownWitness:
    """The witness of a completed gradient: two gradients of one objective, compared.

    In probe mode differentiate ``probe_spectra`` and ``probe_spectra_long``.

    ``grad`` is the gradient of an objective through
    ``ForwardResult.ringdown.s_params``. ``grad_other`` is the gradient of
    the SAME objective through

    * ``against="early_start"`` (the witness):
      ``ringdown.s_params_long`` of the same call, the completion that uses
      the record only up to ``(1 - window_start/2) T``, with a window of the
      main one's length -- one extra backward pass. A mode that the record does
      not hold and its derivative does (a source or a probe on a node of the
      mode, before the design breaks the symmetry) is missing from both
      completed tails; the two gradients then differ because they end at
      different samples. ``ringdown`` must be that call's
      ``ForwardResult.ringdown`` (traced or concrete): WE is formed only when
      every source is off (at or below ``source_off_tol`` of its peak) over
      ``[window_start/2 T, T]``, and, when its status is concrete, only
      when neither completion failed (a failed one is NaN in value and
      gradient). When it is not formed, the returned witness is not judged,
      its value is NaN, and its note gives the reason and the fallback. In
      the two-cotangent pattern below a failed long window, or one whose
      derivative is refused, makes the MAIN gradient NaN too: that window's
      zero cotangent times its NaN multiplier reaches the port channels both
      windows share. An objective built on ``s_params`` alone keeps its
      gradient;
    * ``against="longer_record"`` (the fallback): ``ringdown.s_params`` of the
      same model on a record 1.5-2x longer.

    With ``pole_target`` set, a concrete early-start result must select a
    unique pole in BOTH windows. Otherwise the witness cannot judge: its
    value is NaN, ``judged`` and ``ok`` are False, and the note names why.
    The slopes of a selected pole's f and 1/Q have no completed tail. When a
    mode is missing from the record they are wrong in both windows, by different
    amounts: the witness then fails, except at record lengths where the two
    happen to agree. On a structure with a symmetry plane that the parameter
    breaks, add an identification probe off the plane, or repeat the witness at
    a second record length.
    With ``against="longer_record"``, pass ``ringdown=(res_T, res_2T)`` in
    gradient order. Both results must be concrete and unbatched. Each main
    window must complete and, with ``pole_target``, select a unique pole.
    Selections further apart than the finer window's radius cannot be judged.
    The note names failing records or reports both selected poles and the
    record ratio. A pair without ``pole_target`` checks completion only;
    without a pair, omit ``pole_target`` to compare gradients as supplied.

    Both gradients are pytrees of the same structure (the parameters). The
    value is the worst leaf's ``max |grad - grad_other| / max |grad|``.
    Pass ``bin_axis`` when a gradient carries a frequency axis: each bin of
    each leaf is normalized by its own reference maximum over remaining axes,
    and the worst bin is returned. Exactly zero reference bins are skipped
    and counted in ``note``; no nonzero bins means the witness is not judged.
    A scalar objective's gradient is already per objective. Near a stationary
    point its reference maximum can be tiny, making this relative comparison
    misleading; inspect the gradient magnitude too. NaNs fail the check.
    A concrete result reporting a refused guard derivative cannot be
    judged. Its traced witness note also names the affected window.

    One forward pass serves both gradients of the early-start form::

        def both(p):
            r = sim.forward(eps_override=p, n_steps=n, port_s11_freqs=bins,
                            ringdown=RingdownSpec())
            return (loss(r.ringdown.s_params), loss(r.ringdown.s_params_long)), r.ringdown

        (l, l_long), pullback, rd_out = jax.vjp(both, p, has_aux=True)
        (g,) = pullback((1.0, 0.0))
        (g_long,) = pullback((0.0, 1.0))
        w = gradient_witness(g, g_long, ringdown=rd_out)

    One forward per record also supplies concrete results for a pole check::

        def one(Rs, n):
            r = sim_of(Rs).forward(n_steps=n, port_s11_freqs=bins, ringdown=spec).ringdown
            return r.pole(f)[1], r
        (q_T, res_T), g_T = jax.value_and_grad(lambda x: one(x, n_T), has_aux=True)(Rs0)
        (q_2T, res_2T), g_2T = jax.value_and_grad(lambda x: one(x, n_2T), has_aux=True)(Rs0)
        w = gradient_witness(g_T, g_2T, against="longer_record", pole_target=f,
                             ringdown=(res_T, res_2T))
    """
    import jax

    if pole_target is not None and against == "longer_record" and ringdown is None:
        raise ValueError('pole_target with against="longer_record" needs '
                         "ringdown=(result of grad's record, result of grad_other's record)")
    if against not in _GRADIENT_WITNESSES:
        raise ValueError(f"against must be one of {sorted(_GRADIENT_WITNESSES)}, "
                         f"got {against!r}")
    if bin_axis is not None and not isinstance(bin_axis, (int, np.integer)):
        raise ValueError("bin_axis must be an integer or None")
    name, rule = _GRADIENT_WITNESSES[against]
    records = None
    record_note = ""
    if against == "longer_record" and ringdown is not None:
        records = _read_witness_records(ringdown)
        reasons = [f"{label}: {reason}" for label, result in zip(("grad", "grad_other"), records)
                   if (reason := _derivative_reason(result, main_only=True))]
        if reasons:
            return RingdownWitness(name, math.nan, float(bar), False, rule,
                                   "cannot judge: " + "; ".join(reasons), judged=False)
    if against == "early_start":
        if not isinstance(ringdown, RingdownForwardResult):
            raise TypeError(
                "gradient_witness(..., against='early_start') needs ringdown= "
                "(the ForwardResult.ringdown of the call whose gradients these "
                "are): it says whether WE can be formed on that record.")
        plan = ringdown._ctx.plan
        r_long = float(plan.source_ratio_long)
        tol = float(plan.spec.source_off_tol)
        from rfx.ringdown import _jax as rj
        from rfx.core.jax_utils import is_tracer
        status = ringdown._status
        reason = _derivative_reason(ringdown)
        if reason:
            return RingdownWitness(name, math.nan, float(bar), False, rule,
                                   "cannot judge: " + reason, judged=False)
        if pole_target is not None and not any(is_tracer(a) for a in
                (status, ringdown.poles, ringdown.poles_long)):
            reasons = [f"{window}: {reason}" for window, poles, mask, code in (
                ("main", ringdown.poles, ringdown.pole_mask, status[0]),
                ("long", ringdown.poles_long, ringdown.pole_mask_long, status[1]))
                if (reason := pole_selection_reason(
                    poles, mask, pole_target, ringdown._pole_window_s(), status=code))]
            if reasons:
                return RingdownWitness(name, math.nan, float(bar), False, rule,
                                       "cannot judge: " + "; ".join(reasons), judged=False)
        if not is_tracer(status):
            st = np.asarray(status).ravel()
            windows = ("[window_start T, T]", "[window_start/2 T, (1 - window_start/2) T]")
            failed = [w for w, code in zip(windows, st)
                      if int(code) != rj.STATUS_OK]
            if failed:
                reasons = "; ".join(
                    f"{w}: {_status_reason(code, kept_count=count, pole_budget=budget)}"
                    for w, code, count, budget in zip(
                        windows, st,
                        np.asarray(ringdown._pole_counts), np.asarray(ringdown._pole_budgets))
                    if int(code) != rj.STATUS_OK)
                return RingdownWitness(
                    name, math.nan, float(bar), False, rule,
                    f"not formed: the completion is NaN on {', '.join(failed)} ({reasons}). "
                    "The witness of this gradient is the same gradient from a record "
                    "1.5-2x longer: gradient_witness(g, g_longer, against='longer_record')",
                    judged=False)
        if not r_long <= tol:
            ws = float(plan.spec.window_start)
            return RingdownWitness(
                name, math.nan, float(bar), False, rule,
                f"not formed: a source reaches {r_long:.3e} of its peak in "
                f"[{0.5 * ws:g} T, T], above source_off_tol = {tol:.1e}, so the "
                "completion from that window fits the drive, not the ringing. The "
                "witness of this gradient is the same gradient from a record "
                "1.5-2x longer: gradient_witness(g, g_longer, against='longer_record')",
                judged=False)
    from rfx.measurement.ringdown_joint import gradient_boundary
    boundary = gradient_boundary(ringdown) if against == "early_start" else None
    if boundary is not None:
        return RingdownWitness(name, math.nan, float(bar), False, rule,
            f"not formed: {boundary}; use the same gradient from a record 1.5-2x longer",
            judged=False)
    leaves_a, tree_a = jax.tree_util.tree_flatten(grad)
    leaves_b, tree_b = jax.tree_util.tree_flatten(grad_other)
    if tree_a != tree_b:
        raise ValueError(f"the two gradients have different structures: {tree_a} "
                         f"and {tree_b}")
    leaf_pairs = []
    for a, b in zip(leaves_a, leaves_b):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            raise ValueError(f"gradient leaves of shapes {a.shape} and {b.shape}")
        if bin_axis is not None and not -a.ndim <= bin_axis < a.ndim:
            raise ValueError(f"bin_axis={bin_axis} outside gradient leaf shape {a.shape}")
        leaf_pairs.append((a, b))
    if records is not None:
        cannot_judge_note, record_note = _check_witness_records(records, pole_target)
        if cannot_judge_note is not None:
            return RingdownWitness(name, math.nan, float(bar), False, rule,
                                   cannot_judge_note, judged=False)
    values, skipped = [], 0
    for a, b in leaf_pairs:
        if not a.size:
            continue
        a, b = a.astype(np.complex128), b.astype(np.complex128)
        axes = None if bin_axis is None else tuple(i for i in range(a.ndim) if i != bin_axis % a.ndim)
        num, den = np.max(np.abs(a - b), axis=axes), np.max(np.abs(a), axis=axes)
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            values.append(math.nan)
        elif bin_axis is None:
            values.append(float(num / den) if den > 0 else (0.0 if num == 0 else math.inf))
        else:
            skipped += int(np.count_nonzero(den == 0))
            values.extend(np.asarray(num / np.where(den > 0, den, 1.0))[den > 0].ravel())
    value = float(np.max(values)) if values else math.nan
    rule += "; normalized independently per leaf" + (" and per bin" if bin_axis is not None else "")
    note = f"skipped {skipped} zero-reference bins" if bin_axis is not None else ""
    note = "; ".join(part for part in (record_note, note) if part)
    return RingdownWitness(name, value, float(bar), bool(value <= bar), rule, note,
                           judged=bool(values))


def _status_reason(code: int, consistency=None, *, kept_count, pole_budget) -> str:
    """Why a traced completion or its derivative was refused."""
    from rfx.ringdown import _jax as rj
    code = int(code)
    if code == rj.STATUS_FAILED:
        return "the host identification failed"
    if code == rj.STATUS_GUARD_CAPACITY:
        return "derivative refused: guard poles exceed the available pole slots"
    if code == rj.STATUS_GUARD_RANK:
        return "derivative refused: guard poles make the augmented fit rank deficient"
    if code == rj.STATUS_GUARD_NONFINITE:
        return "derivative refused: guard poles give a non-finite augmented fit"
    if code == rj.STATUS_TRACED_FIT_RANK:
        return "the traced filtered residue basis is numerically rank deficient at the working precision"
    if code == rj.STATUS_TRACED_POLE_STEP_RANK:
        return "the traced filtered pole-derivative system is numerically rank deficient at the working precision"
    if code == rj.STATUS_TRACED_FIT_NONFINITE:
        return "the traced filtered residue fit produced non-finite evidence or overflow at the working precision"
    if code == rj.STATUS_JOINT_BASIS_RANK:
        return "joint-basis-rank-loss: the raw joint residue basis is numerically rank deficient"
    if code == rj.STATUS_JOINT_CAPACITY:
        return f"joint-pole-capacity: J has {int(kept_count)} columns for {int(pole_budget)} slots"
    if code == rj.STATUS_OVER_BUDGET:
        return (f"the identification kept {int(kept_count)} poles, more than the "
                f"{int(pole_budget)} slots the traced completion reserves for this window "
                f"(min of the pencil's capacity and TRACED_POLE_BUDGET = {TRACED_POLE_BUDGET})")
    if code == rj.STATUS_INCONSISTENT:
        c = "" if consistency is None else f" (read {float(consistency):.3g}, bar {CONSISTENCY_BAR:g})"
        return ("the in-program consistency check failed: the rebuilt port V/I "
                f"are not the run's own{c}")
    if code == rj.STATUS_PRECONDITION:
        return ("a precondition checked before the completion failed (the "
                "solver's step or the port's probed span; see the report's failure)")
    return f"status {code}"


from rfx.ringdown._forward_context import _ForwardReportContext, report_context


def _derivative_reason(result, *, main_only=False):
    """Read guard failures independently of window completion and pole selection."""
    from rfx.core.jax_utils import is_tracer

    codes = getattr(result._coefficient_records, "derivative_status", None)
    if codes is None or is_tracer(codes) or is_tracer(result._status):
        return ""
    codes = np.asarray(codes).reshape(-1, 2)
    status = np.asarray(result._status).reshape(-1, 2)
    windows = ("main",) if main_only else ("main", "long")
    return "; ".join(
        f"{window}: {_status_reason(code, kept_count=-1, pole_budget=-1)}"
        for i, window in enumerate(windows)
        for code in sorted({int(c) for c, s in zip(codes[:, i], status[:, i]) if int(c) and not int(s)}))


class _DerivativeReportContext(_ForwardReportContext):
    """Keep the value witness and add the derivative reason to its note."""

    def __init__(self, ctx):
        super().__init__(ctx.plan, ctx.metas, ctx.grid, ctx.bins, ctx.step,
                         traced_axes=ctx.traced_axes, ports=ctx.ports, meta_traced=ctx.meta_traced)
        self.identification_recipe = ctx.identification_recipe
        self.identification_failure = ctx.identification_failure

    def report(self, res):
        report = super().report(res)
        reason = _derivative_reason(res)
        if not reason:
            return report
        witnesses = tuple(
            w._replace(note="; ".join(filter(None, (w.note, reason)))) if w.name == "traced" else w
            for w in report.witnesses)
        return _dc_replace(report, witnesses=witnesses)


def _rdt_nan(result):
    """The real dtype of the run's S (for a NaN consistency reading)."""
    import jax.numpy as jnp
    return jnp.real(jnp.asarray(result.s_params)).dtype


class RingdownForward(RingdownRun):
    """One ``forward(..., ringdown=spec)``: probes in, forward, probes out, traced completion.

    Request preconditions are checked before the call, as in :class:`RingdownRun`.
    Main-window memory refusals raise with the needed and allowed memory.
    Long-window refusals and other host identification failures produce
    NaN completed S-parameters in the traced JAX arrays; their checks run lazily
    on the concrete result (:attr:`RingdownForwardResult.report`).
    """

    caller = "forward"

    def run(self, call):
        """Scope the probes to the lane call, then complete (traced)."""
        from rfx.measurement.identification import ringdown_probes

        _check_run_identification_memory(self)
        probes = self.sim._probes
        n_user = len(probes) or (len(self.sim._ports) if self.lane == "uniform" else 0)
        with ringdown_probes(probes, _ringdown_probe_entries(self.grid, self.probe_keys, self.n_port_keys), "RingdownForward.run"):
            result = call()
        self.sim = None
        return self._finish_forward(result, n_user)

    def _finish_forward(self, result, n_user: int):
        full = result.time_series
        n_int = len(self.probe_keys)
        if tuple(full.shape) != (self.n_steps, n_user + n_int):
            raise RuntimeError(
                f"forward(ringdown=...): the call returned a time series of shape "
                f"{tuple(full.shape)}, expected ({self.n_steps}, {n_user} user + "
                f"{n_int} port-channel probes)")
        channels = full[:, n_user:]
        stripped = _user_geometry(result._replace(time_series=full[:, :n_user]), n_user, n_int)
        completed = self._traced(result, channels)
        warn_if_singular_value_exceeds_one(completed.s_params, completed.freqs, extractor="forward(ringdown)")
        return stripped._replace(ringdown=completed, settling_echo_bound=completed._echo_index)

    def _traced(self, result, channels) -> RingdownForwardResult:
        if self.probe_mode:
            from rfx.ringdown._probe_channels import traced_probe_completion
            return traced_probe_completion(self, result, channels)
        import jax
        import jax.numpy as jnp

        from rfx.ringdown import _jax as rj
        from rfx.core.dft_utils import half_step_current_phase

        accs = tuple(tuple(a) for _meta, a in (result.wire_port_sparams or ()))
        bins = (self.bins if self.bins is not None
                else np.asarray(result.freqs, dtype=np.float64))
        ctx = report_context(self, result, bins)
        cells = tuple(getattr(result.grid, store) for _axis, store in ctx.traced_axes)
        from rfx.ringdown._forward_context import drive_sources
        sources = drive_sources(meta for meta, _ in (result.wire_port_sparams or ()))
        status_fail = jnp.asarray([rj.STATUS_PRECONDITION, rj.STATUS_PRECONDITION],
                                  dtype=jnp.int32)
        try:
            self._check_solver_step(result)
            pms = self._read_metas_checked(result, result.grid)
            layouts = self._layouts_checked(
                pms, _channel_index(self.probe_keys))
        except _NotCompleted as exc:
            _forward_recipe(ctx, channels, failure=exc.message)
            nan = result.s_params * jnp.nan
            pole_nan = jnp.reshape(jnp.sum(result.s_params) * jnp.nan, (1,)).astype(rj.working_dtypes()[1])
            empty_mask = jnp.zeros(1, jnp.int32)
            return RingdownForwardResult(nan, nan, result.freqs, channels, accs,
                                         result.s_params, status_fail,
                                         jnp.asarray(jnp.nan, dtype=_rdt_nan(result)),
                                         jnp.full(2, -1, jnp.int32), jnp.zeros(2, jnp.int32), ctx,
                                         poles=pole_nan, poles_long=pole_nan,
                                         pole_mask=empty_mask, pole_mask_long=empty_mask,
                                         cells=cells, sources=sources)
        pms = [pm._replace(accs=None) for pm in pms]
        host_pms = pms
        if self.lane == "graded":
            if ctx.grid is not result.grid:
                host_result = result._replace(wire_port_sparams=tuple(zip(ctx.metas, accs)))
                host_pms = [pm._replace(accs=None) for pm in self._read_metas_checked(host_result, ctx.grid)]
        acc_dtype = jnp.result_type(accs[0][3])
        used = sorted({j for e_cols, h_cells in layouts for j in e_cols}
                      | {j for e_cols, h_cells in layouts for _h, _l, j in h_cells}
                      | set(self._identification_columns()))
        pos = {j: i for i, j in enumerate(used)}
        local = [([pos[j] for j in e_cols], [(h, lidx, pos[j]) for h, lidx, j in h_cells])
                 for e_cols, h_cells in layouts]
        raw = channels[:, np.asarray(used)]
        dt = float(result.grid.dt)
        f_bins = np.asarray(pms[0].freqs, dtype=np.float32).astype(np.float64)
        ref_hz = max(self.freq_max, float(np.max(bins)))
        spec, lane = self.spec, self.lane
        rdt, cdt = rj.working_dtypes()
        n = self.n_steps

        cols = []
        for pm, (e_idx, h_cells) in zip(pms, local):
            e = jnp.stack([raw[:, j] for j in e_idx], axis=0).astype(rdt)
            h = {name: jnp.zeros((2, 2, 2, n), dtype=rdt) for name in ("hx", "hy", "hz")}
            for hname, (a, b, c), j in h_cells:
                h[hname] = h[hname].at[a, b, c].set(raw[:, j].astype(rdt))
            _v, v_port, i_val = _port_vi(lane, pm, None, e, h["hx"], h["hy"], h["hz"])
            cols += [v_port, i_val]
        identification_cols = [pos[j] for j in self._identification_columns()]
        cols += [raw[:, j].astype(rdt) for j in identification_cols]
        Y = jnp.stack(cols, axis=1)

        _forward_recipe(ctx, channels, dt=dt, raw=raw, pms=host_pms, used=used, local=local,
                        columns=identification_cols, arguments=_identify_kwargs(spec, ref_hz),
                        callee=identify)

        def identify_window(w_raw, n_record=n):
            arrays = [_port_arrays(w_raw, lay) for lay in local]
            Yw = _rebuild_channels(lane, host_pms, [a[0] for a in arrays],
                                   [a[1] for a in arrays])
            Yw = np.concatenate((Yw, np.asarray(w_raw[:, identification_cols], dtype=np.float64)), axis=1)
            return _identify_completion_poles(
                Yw, dt, 0, Yw.shape[0], n_record=n_record, **_identify_kwargs(spec, ref_hz))

        from rfx.measurement.dft import phase
        stamp = phase(0, f_bins, dt, 'E', dtype=cdt) / dt
        half = jnp.asarray(np.asarray(half_step_current_phase(f_bins, dt))
                           .astype(np.complex128), dtype=cdt)

        def to_s(spectra):
            vp = [(spectra[:, 2 * p] * stamp).astype(acc_dtype) for p in range(len(pms))]
            return _assemble_core(lane, pms, vp, pms[0].freqs, dt)

        from rfx.measurement.ringdown_tail_jax import plain_dft
        plain = plain_dft(Y, dt, f_bins)
        worst = []
        for p in range(len(pms)):
            for ours, theirs in ((plain[:, 2 * p] * stamp, accs[p][3]),
                                 (plain[:, 2 * p + 1] * stamp * half, accs[p][1])):
                theirs = jnp.asarray(theirs)
                ours = ours.astype(theirs.dtype)
                worst.append(jnp.max(jnp.abs(ours - theirs))
                             / jnp.maximum(jnp.max(jnp.abs(theirs)), jnp.finfo(
                                 jnp.real(theirs).dtype).tiny))
        consistency = jax.lax.stop_gradient(jnp.max(jnp.stack(worst)))
        consistent = consistency <= CONSISTENCY_BAR
        out, status, pole_counts, pole_budgets = [], [], [], []
        poles, masks, records, digests, derivative_status = [], [], [], [], []
        for n0, n1 in ((self.n_start, n), (self.n_long, self.n_long_stop)):
            factors, _retained = _identification_plan(n1 - n0, dt, ref_hz, Y.shape[1])
            k_max = min(static_pole_bound(n1 - n0, Y.shape[1], dt, ref_hz),
                        TRACED_POLE_BUDGET)
            s0, mask, st, tail_arg, count, *guard, digest = rj._host_poles_with_digest(
                identify_window if n1 == n else _witness_identification(partial(identify_window, n_record=n1)),
                raw[n0:n1], k_max, dt, f_bins, guard=True)
            spectra, aux = rj.completion(Y[:n1], dt, f_bins, n0, s0, mask.astype(rdt),
                                         tail_arg, plain=plain if n1 == n else plain_dft(Y[:n1], dt, f_bins),
                                         return_aux=True, factors=factors, guard=guard)
            derivative_status.append(aux.get("derivative_status", jnp.int32(rj.STATUS_OK)))
            st = jnp.where(st == rj.STATUS_OK, aux.get('fit_status', rj.STATUS_OK), st)
            S = to_s(spectra)
            st = jnp.where(consistent, st, rj.STATUS_INCONSISTENT)
            out.append(S * jnp.where(st == rj.STATUS_OK, 1.0, jnp.nan).astype(S.real.dtype))
            poles.append(aux["s"] * jnp.where(st == rj.STATUS_OK, 1., jnp.nan))
            masks.append(jnp.where(mask == 3, 0, mask))
            records.append(aux.get("coefficient_record"))
            status.append(st)
            pole_counts.append(count)
            pole_budgets.append(k_max)
            digests.append(digest)
        from rfx.ringdown._echo import forward_closing_factor
        closing = forward_closing_factor(self, dt, result.settling_echo_bound, dtype=rdt)
        out = [value * closing for value in out]
        return RingdownForwardResult(out[0], out[1], result.freqs, channels, accs,
                                     result.s_params, jnp.stack(status), consistency,
                                     jnp.stack(pole_counts), jnp.asarray(pole_budgets), _DerivativeReportContext(ctx),
                                     poles=poles[0], poles_long=poles[1],
                                     pole_mask=masks[0], pole_mask_long=masks[1],
                                     cells=cells, sources=sources, echo_index=result.settling_echo_bound,
                                     coefficient_records=rj._WindowRecords(records, jnp.stack(derivative_status)))._with_window_digests(digests)


_LAZY_EXPORTS = {
    "_emulate_accumulators": "rfx.stepping.ringdown_emulation",
    "plain_dft": "rfx.measurement.ringdown_tail",
    "tail_dft": "rfx.measurement.ringdown_tail",
}


def __getattr__(name):
    from rfx._moved_names import resolve_moved
    return resolve_moved(__name__, _LAZY_EXPORTS, name)


from rfx.ringdown._admission import (
    refuse_run_request, refuse_run_lane, refuse_forward_request,
    refuse_forward_lane, refuse_until_identified,
)
