"""The design document as part of a file that describes a run.

A data set, a report or a geometry index lists a few settings by hand. A
declaration outside that list would leave no trace in the file. Each of these
files therefore holds the whole design document as well, or the reason there is
none.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import h5py


def design_record(sim: Any) -> dict[str, Any]:
    """Return ``{"design": document}``, or ``design`` as None beside ``design_missing``.

    ``rfx.interop.simulation_from_design`` rebuilds the model from ``design``.
    A design the document cannot hold, such as a custom waveform or a traced
    value, does not stop the file from being written: ``design_missing`` names it.
    """
    from rfx.api import Simulation
    from rfx.interop._design import design_to_dict

    if not isinstance(sim, Simulation):
        return _missing(f"{type(sim).__name__} is not an rfx Simulation")
    try:
        return {"design": design_to_dict(sim)}
    except (TypeError, ValueError, NotImplementedError) as reason:
        return _missing(f"{type(reason).__name__}: {reason}")


def _missing(reason: str) -> dict[str, Any]:
    return {"design": None, "design_missing": reason}


def write_design(group: h5py.Group, sim: Any) -> None:
    """Write ``design_record`` into an HDF5 group: ``design`` as JSON text, or the reason as an attribute."""
    record = design_record(sim)
    if record["design"] is None:
        group.attrs["design_missing"] = record["design_missing"]
    else:
        group.create_dataset("design", data=json.dumps(record["design"], allow_nan=False))
