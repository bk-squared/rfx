"""Stage 0 of the settling witness: its own record copies, admitted from shapes before any is made."""

import numpy as np

WITNESS_RECORD_COPIES = 13


def _row_samples(row):
    shape = getattr(row, "shape", None)
    if shape is not None:
        return int(np.prod(shape, dtype=np.int64))
    if not hasattr(row, "__len__"):
        return 1
    count = len(row)
    return count * _row_samples(row[0]) if count else 0


def record_samples(raw):
    """Samples in one record, read from its shape or lengths without converting it.

    A list record counts its rows times the size of its first row, read down to
    a scalar: a 0-d row is one sample and a 2-D row its whole shape. A record
    whose size cannot be read counts none; converting it fails later.
    """
    from rfx.core.jax_utils import is_tracer

    if is_tracer(raw):
        return 0
    shape = getattr(raw, "shape", None)
    if shape is not None:
        return int(np.prod(shape, dtype=np.int64)) if len(shape) else 0
    try:
        rows = len(raw)
        return rows * _row_samples(raw[0]) if rows else 0
    except (TypeError, IndexError, KeyError, RecursionError):
        return 0


def record_copies_refusal(records, identification):
    """The stage-0 reason when the witness's record copies would exceed the bound, else None.

    The count is measured in complex128 copies of every recorded sample: the
    witness's own traced bytes, with the pencil's and the residue fit's working
    arrays left to the stage 1 and stage 2 estimates, plus the window each
    identification copies. Over records of 1,024 to 1,000,000 samples the
    least-squares slope was 12.6 copies for two full-rank channels, 10.3 for a
    list record, 9.8 for eight channels and 4.8 for a two-decay record; the
    first three peak outside the identifications, the last at an
    identification start. Thirteen copies bound all four.
    Known drive waveforms and the caller's own conversions of the records are
    outside this count.
    """
    if identification.memory_bound is None:
        return None
    try:
        bound = identification.memory_bound()
    except ValueError as exc:
        return str(exc)
    samples = sum(record_samples(raw) for _, raw in records)
    needed = WITNESS_RECORD_COPIES * 16 * samples
    if needed <= bound:
        return None
    return (f"identification would need {needed / 2**30:.2f} GiB ({needed} bytes) at stage 0 "
            f"(record copies; {WITNESS_RECORD_COPIES} x {samples} complex samples), "
            f"above the {bound / 2**30:.2f} GiB bound; record fewer steps or probes, "
            "or raise rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES")
