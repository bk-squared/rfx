"""Identification constants shared by the ring-down package and the measurement layer."""
import inspect
from importlib import import_module

_harminv = import_module("rfx.harminv")

_HARMINV_DEFAULTS = {
    k: v.default for k, v in inspect.signature(_harminv.matrix_pencil).parameters.items()
    if v.default is not inspect.Parameter.empty
}
PENCIL_PARAMETER = float(_HARMINV_DEFAULTS["pencil_parameter"])
HARMINV_MAX_MODES = int(_HARMINV_DEFAULTS["max_modes"])

IDENTIFY_MEMORY_BOUND_BYTES = 4 * 2**30
"""Host bound for the decimated pencil and blocked original-rate residue fit.

Fixed-record run and forward check both stages before stepping, with the pencil's
full reachable rank as the static stage-2 capacity, including growing poles.
"""
