"""External-solver emitters — the *projection* profile of the design interop.

``rfx/interop/_design.py`` carries the round-trip-complete rfx→rfx document.
This subpackage carries a projection onto a foreign
solver's input language, **explicitly lossy**, shipping its own itemised list
of approximations.  The two are deliberately separate artifacts, because a
reader of a single "portable-ish" schema cannot tell which fields survived.

An emitter is text in, text out: it consumes a ``rfx-design-ir/v2`` document
and returns a plain-text script.  Generation requires no licence and no
solver — that is what makes a CST/HFSS emitter possible at all, and it is why
generation is testable in CI while *execution* is target-dependent.

openEMS is the first target because it is the only one whose generated script
can also be executed in this environment (``/usr/bin/openEMS``, v0.0.35), so
emitter output can be checked rather than reviewed.  Meep is the second: its
emitter maps a uniform-mesh design onto Meep's Python interface with the Meep
pixel equal to rfx's cell and refuses every construct without a one-to-one
Meep counterpart.

Status: **provisional**.  See ``openems.py`` and ``meep.py`` for each target's
supported/refused fence.
"""

from __future__ import annotations

from rfx.interop.emitters.meep import (
    emit_meep_script,
    MEEP_EMITTER_VERSION,
    MeepPlan,
    plan_meep_projection,
)
from rfx.interop.emitters.openems import (
    emit_openems_script,
    OPENEMS_EMITTER_VERSION,
    OpenEMSPlan,
    plan_openems_projection,
)

__all__ = [
    "emit_meep_script",
    "emit_openems_script",
    "MEEP_EMITTER_VERSION",
    "MeepPlan",
    "OPENEMS_EMITTER_VERSION",
    "OpenEMSPlan",
    "plan_meep_projection",
    "plan_openems_projection",
]
