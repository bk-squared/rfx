"""Stage 0 of the settling witness: its own record copies, admitted from shapes before any is made."""

import numpy as np

WITNESS_RECORD_COPIES = 9


def record_samples(raw):
    """Samples in one record, read from its shape or lengths without converting it."""
    from rfx.core.jax_utils import is_tracer

    if is_tracer(raw):
        return 0
    shape = getattr(raw, "shape", None)
    if shape is not None:
        return int(np.prod(shape, dtype=np.int64)) if len(shape) else 0
    try:
        rows = len(raw)
        if not rows:
            return 0
        first = raw[0]
        return rows * (len(first) if hasattr(first, "__len__") else 1)
    except (TypeError, IndexError, KeyError):
        return 0


def record_copies_refusal(records, identification):
    """The stage-0 reason when the witness's record copies would exceed the bound, else None.

    When a length group's second identification starts, the group holds five
    record-size arrays (active columns, scaled concatenation, two centred
    windows, the selection passed on); identification copies its window, and
    the first window's model keeps about 80 bytes per pole and channel with no
    more poles than half the samples, 2.5 copies: 8.5 copies of the group. The
    previous group leaves its second window and both models, 6 of its copies.
    Nine copies of every sample bound both. Known drive waveforms and the
    caller's own conversions of the records are outside this count.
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
