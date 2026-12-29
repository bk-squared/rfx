"""Whether a plane-wave run was long enough for the backscatter that ``compute_rcs`` returns."""
from __future__ import annotations

import warnings
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from rfx._warning_origin import user_stacklevel
from rfx.errors import AccuracyWarning, RfxRefusal
from rfx.measurement.ntff_witness import NTFFWitness, judge_far_field, prepare_projection
from rfx.measurement.record_end import echo_bound_reason, holds_echoes, steps_that_hold_echoes

SCOPE = ("monostatic_rcs only; the angles of theta_obs and phi_obs are not judged, and in a null of the pattern the "
         "part after the record can be a larger share")
_TAIL = "ntff:witness-E-tail"
_NAMED = 40
_SMALL = 1e-2


class BackscatterRecord:
    """The far-field check on the exact backscatter direction, set up before the run.

    ``box`` is the surface to run with: it records the backscatter against time when the record can be judged, and is
    the caller's own box when it cannot; ``reason`` then says why.
    """

    def __init__(self, box, grid, materials, n_steps, *, direction, tfsf, source_end):
        from rfx.measurement.echo_bound import realized_echo_bound
        from rfx.runners.ntff_identification import identification_settings
        from rfx.sources.tfsf import line_source_value

        self.box, self.n_steps, self.reason, self.enough_steps = box, int(n_steps), "", None
        self.freqs = np.asarray(box.freqs, dtype=float)
        self.dt = dt = float(grid.dt)
        bound = realized_echo_bound(grid, materials, freqs=self.freqs)
        if not holds_echoes(self.n_steps, source_end, bound, dt):
            self.reason = echo_bound_reason(bound)
            self.enough_steps = steps_that_hold_echoes(source_end, bound, dt)
            return
        drive = np.asarray(line_source_value(tfsf, jnp.arange(2 * self.n_steps) * dt, 1.0))
        declared = float(getattr(grid, "freq_max", None) or 0.0)
        try:
            self.box = prepare_projection(
                box, grid, NTFFWitness(tuple(range(len(self.freqs))), (direction,)), self.n_steps,
                freq_max=max(declared, float(self.freqs.max())), source_end=source_end, known_drives=(drive,),
                echo_bound=bound, **identification_settings())
        except RfxRefusal as refused:
            self.reason = f"cannot judge: {refused}"

    def judge(self, far_field, *runs):
        """Return ``(settling_db, witness)`` for the far field of the first run, less that of a second one if given."""
        rows = [("undetermined", self.reason, np.nan)] * len(self.freqs)
        late = np.full(len(self.freqs), np.nan)
        if not self.reason:
            channels = np.asarray(runs[0].witness_channels)
            for run in runs[1:]:
                channels = channels - np.asarray(run.witness_channels)
            bins = judge_far_field(far_field, SimpleNamespace(witness_channels=channels), self.box.witness)["bins"]
            late = np.linalg.norm(np.abs(channels[self.n_steps // 2:, :, 0]).sum(axis=0), axis=-1) * self.dt
            late = late / np.maximum([row["E"][0]["amplitude"] for row in bins], np.finfo(float).tiny)
            rows = []
            for entry in (row["E"][0] for row in bins):
                share = entry["bound"] / entry["amplitude"] if entry["amplitude"] > 0 else np.inf
                status = ("pass" if entry["status"] == "witnessed" else
                          "fail" if entry["reason"].startswith(_TAIL) else "undetermined")
                rows.append((status, entry["reason"], share))
        found = [row[0] for row in rows]
        status = next((s for s in ("undetermined", "fail") if s in found), "pass")
        reason = next((row[1] for row in rows if row[0] == status), "")
        db = None if status == "undetermined" else float(20 * np.log10(max(max(row[2] for row in rows), 1e-30)))
        return db, dict(status=status, reason=reason, scope=SCOPE, freqs_hz=self.freqs.tolist(),
                        status_per_frequency=found, share_per_frequency=[float(row[2]) for row in rows],
                        second_half_per_frequency=late.tolist(),
                        reason_per_frequency=[row[1] for row in rows], enough_steps=self.enough_steps)


def _named(freqs):
    text = ", ".join(f"{f / 1e9:.6g}" for f in freqs[:_NAMED])
    return text + (f" and {len(freqs) - _NAMED} more" if len(freqs) > _NAMED else "") + " GHz"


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
        parts.append(f"at {_named(freqs[found == 'fail'])} the target still rings when the record ends, and what "
                     f"follows may add more than 1 % of the amplitude (up to {100 * share[worst]:.3g} % at "
                     f"{freqs[worst] / 1e9:.6g} GHz)")
    if (found == "undetermined").any():
        reasons = witness["reason_per_frequency"]
        first = reasons[int(np.flatnonzero(found == "undetermined")[0])]
        parts.append(f"at {_named(freqs[found == 'undetermined'])} the record does not show whether the target still "
                     f"rings ({first})")
    if not parts:
        return
    enough = witness["enough_steps"]
    remedy = (f"Use n_steps={enough} or more, the shortest record that can be judged"
              if enough else "Run again with twice the steps and compare")
    warnings.warn(f"compute_rcs: {n_steps} steps may be too few for monostatic_rcs: {'; '.join(parts)}. {remedy}. "
                  "The values are returned as computed.", AccuracyWarning, stacklevel=user_stacklevel())
