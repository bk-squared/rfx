"""Whether a plane-wave run was long enough for the backscatter that ``compute_rcs`` returns."""
from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np

from rfx._warning_origin import user_stacklevel
from rfx.errors import AccuracyWarning, RfxRefusal
from rfx.measurement.ntff_witness import (NTFFWitness, WitnessMemoryRefused, judge_far_field,
                                          prepare_projection)
from rfx.measurement.record_end import echo_bound_reason, holds_echoes, steps_that_hold_echoes

SCOPE = ("monostatic_rcs only; the angles of theta_obs and phi_obs are not judged, and in a null of the pattern the "
         "part after the record can be a larger share")
_TAIL = "ntff:witness-E-tail"
_SMALL = 1e-2


class BackscatterRecord:
    """The far-field check on the exact backscatter direction, set up before the run.

    ``box`` is the surface to run with: it records the backscatter against time when the record can be judged, and is
    the caller's own box when it cannot; ``reason`` then says why. ``uncovered`` says that the incident pulse has not
    left the box when the record ends, and ``records`` is 2 where a reference run is subtracted.
    """

    def __init__(self, box, grid, materials, n_steps, *, target, uncovered, direction, tfsf, source_end, records=1):
        from rfx.measurement.echo_bound import realized_echo_bound
        from rfx.runners.ntff_identification import identification_settings
        from rfx.sources.tfsf import line_source_value

        self.box, self.n_steps, self.status, self.reason = box, int(n_steps), "undetermined", uncovered
        self.shortest, self.advice = None, "Run again with twice the steps and compare"
        self.freqs = np.asarray(box.freqs, dtype=float)
        self.dt = dt = float(grid.dt)
        if not target:
            self.status, self.reason = "absent", "the model holds no target"
            return
        if source_end is None:
            return
        bound = realized_echo_bound(grid, materials, freqs=self.freqs)
        if uncovered or not holds_echoes(self.n_steps, source_end, bound, dt):
            self.reason = uncovered or echo_bound_reason(bound)
            self.shortest = steps_that_hold_echoes(source_end, bound, dt)
            if self.shortest:
                self.advice = (f"n_steps={self.shortest} is the shortest record that can be judged; the target may need "
                               "a longer one to settle")
            return
        drive = np.asarray(line_source_value(tfsf, jnp.arange(2 * self.n_steps) * dt, 1.0))
        declared = float(getattr(grid, "freq_max", None) or 0.0)
        try:
            self.box = prepare_projection(
                box, grid, NTFFWitness(tuple(range(len(self.freqs))), (direction,)), self.n_steps,
                freq_max=max(declared, float(self.freqs.max())), source_end=source_end, known_drives=(drive,),
                echo_bound=bound, records=records, **identification_settings())
        except WitnessMemoryRefused as refused:
            self.reason = f"cannot judge: {refused}"
            raising = "Ask for fewer frequencies in one call, raise" if refused.fewer_outputs_help else "Raise"
            self.advice = (f"The check needs at least {refused.needed_bytes / 1e9:.3g} GB, more than "
                           f"rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES allows. Another number of steps can need more or "
                           f"less, because a long record is thinned. {raising} that limit if the "
                           "computer has the memory, or compare two record lengths yourself")
        except RfxRefusal as refused:
            self.reason = f"cannot judge: {refused}"

    def _late_share(self, k, amplitude, run, reference):
        """What the second half of the record added at one frequency, at most, over the returned field."""
        late = np.asarray(run.witness_channels)[self.n_steps // 2:, k, 0]
        if reference is not None:
            late = late - np.asarray(reference.witness_channels)[self.n_steps // 2:, k, 0]
        return np.linalg.norm(np.abs(late).sum(axis=0)) * self.dt / max(amplitude, np.finfo(float).tiny)

    def judge(self, far_field, run, reference=None):
        """Return ``(settling_db, witness)`` for ``far_field``, that of ``run`` less that of ``reference`` if given."""
        rows = [(self.status, self.reason, np.nan)] * len(self.freqs)
        late = np.full(len(self.freqs), np.nan)
        if not self.reason:
            bins = judge_far_field(far_field, run, self.box.witness, reference=reference)["bins"]
            late = np.array([self._late_share(k, row["E"][0]["amplitude"], run, reference)
                             for k, row in enumerate(bins)])
            rows = []
            for entry in (row["E"][0] for row in bins):
                share = entry["bound"] / entry["amplitude"] if entry["amplitude"] > 0 else np.inf
                status = ("pass" if entry["status"] == "witnessed" else
                          "fail" if entry["reason"].startswith(_TAIL) else "undetermined")
                rows.append((status, entry["reason"], share))
        found = [row[0] for row in rows]
        status = next((s for s in ("undetermined", "fail", "absent") if s in found), "pass")
        reason = next((row[1] for row in rows if row[0] == status), "")
        db = None if status in ("undetermined", "absent") else float(20 * np.log10(max(max(row[2] for row in rows), 1e-30)))
        return db, dict(status=status, reason=reason, scope=SCOPE, freqs_hz=self.freqs.tolist(),
                        status_per_frequency=found, share_per_frequency=[float(row[2]) for row in rows],
                        second_half_per_frequency=late.tolist(),
                        reason_per_frequency=[row[1] for row in rows], shortest_judged_steps=self.shortest,
                        advice=self.advice if status in ("undetermined", "fail") else "")


def _in_ghz(freqs):
    """The frequencies in GHz, in the fewest digits, six at least, that keep those that differ apart."""
    different = len(np.unique(freqs))
    for digits in range(6, 18):
        text = [f"{f / 1e9:.{digits}g}" for f in freqs]
        if len(set(text)) == different:
            break
    return text


def _named(freqs, chosen):
    """Every chosen frequency; three or more neighbours among the requested ones are given as a range."""
    text = _in_ghz(freqs)
    runs: list[list[str]] = []
    after_chosen = False
    for k in np.argsort(freqs, kind="stable"):
        if chosen[k]:
            if not after_chosen:
                runs.append([])
            runs[-1].append(text[k])
        after_chosen = bool(chosen[k])
    return ", ".join(f"{run[0]} to {run[-1]}" if len(run) > 2 else ", ".join(run) for run in runs) + " GHz"


def warn_unsettled(witness, n_steps):
    """One warning for the frequencies whose backscatter may still change.

    An undetermined frequency is left out when the bound and what the second half of the record added are both small:
    the check then only fails to exclude that a remainder far below the value grows. The witness still says so.
    """
    freqs, found = np.asarray(witness["freqs_hz"]), np.asarray(witness["status_per_frequency"])
    share, parts = np.asarray(witness["share_per_frequency"]), []
    quiet = (share <= _SMALL) & (np.asarray(witness["second_half_per_frequency"]) <= _SMALL)
    found = np.where((found == "undetermined") & quiet, "small", found)
    if (found == "fail").any():
        worst = np.flatnonzero(found == "fail")[np.argmax(share[found == "fail"])]
        parts.append(f"at {_named(freqs, found == 'fail')} the target may still ring when the record ends: the "
                     f"bound on what follows is above 1 % of the amplitude (up to {100 * share[worst]:.3g} % at "
                     f"{_in_ghz(freqs)[worst]} GHz)")
    if (found == "undetermined").any():
        reasons = witness["reason_per_frequency"]
        first = reasons[int(np.flatnonzero(found == "undetermined")[0])]
        parts.append(f"at {_named(freqs, found == 'undetermined')} the record does not show whether the target still "
                     f"rings ({first})")
    if not parts:
        return
    warnings.warn(f"compute_rcs: {n_steps} steps may be too few for monostatic_rcs: {'; '.join(parts)}. "
                  f"{witness['advice']}. "
                  "The values are returned as computed.", AccuracyWarning, stacklevel=user_stacklevel())
