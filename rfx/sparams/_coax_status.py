"""Shared extraction status for coaxial calculators."""

import numpy as np


def coax_extraction_status(annulus_cells, recurrence_residual=None, *, traced: bool, s_params=None, settling=()) -> str:
    """Classify geometry resolution and, on concrete paths, fit cleanliness and record length.

    ``settling`` holds the settling witness of each drive. ``"passed"`` needs ``"pass"`` from all of them.
    A record that fails the check is ``"contaminated"``: its spectrum lacks the field that still rings. One that
    the check cannot judge is ``"undetermined"``, the word of the witness itself.

    On a traced path the recurrence-residual check is not evaluated: a Python
    branch cannot depend on a tracer. ``"differentiable"`` marks a geometry-resolved
    AD result, not a fit-clean one; inspect ``recurrence_residual`` for contamination.
    """
    if annulus_cells < 3.5:
        return "under_resolved"
    if traced:
        return "differentiable"
    if s_params is not None and not np.isfinite(s_params).all():
        return "contaminated"
    if not np.all(np.asarray(recurrence_residual) <= 0.1):
        return "contaminated"
    verdicts = {witness["status"] for witness in settling} - {"pass"}
    if verdicts:
        return "contaminated" if "fail" in verdicts else "undetermined"
    return "passed"
