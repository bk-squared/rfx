"""Streaming NTFF multi-frequency accumulation.

NTFF DFT arrays scale as ``n_freqs × face_cells × 4`` complex64. For
broadband antenna sweeps (100+ frequency points) this dominates the
working set. ``ntff_sweep`` splits the frequency list into small
batches, reruns the simulation once per batch, and concatenates the
per-batch NTFFData along the frequency axis — trading wall-time for
memory.

Not JAX-differentiable; this is an orchestrator for post-processing
runs where the Simulation object is reused. For gradient-based
inverse design at a single frequency, keep using ``sim.forward`` with
a 1-frequency NTFF box.
"""

from __future__ import annotations

import numpy as np

from rfx._internal._precision import resolve_field_dtype
from rfx.errors import RfxRefusal
from rfx.farfield import NTFFData


def _concat_faces(per_batch: list[NTFFData]) -> NTFFData:
    """Stack per-batch NTFFData along the frequency axis (axis 0)."""
    def _cat(field):
        arrs = [getattr(b, field) for b in per_batch]
        arrs = [np.asarray(a) for a in arrs]
        return np.concatenate(arrs, axis=0)
    return NTFFData(
        x_lo=_cat("x_lo"), x_hi=_cat("x_hi"),
        y_lo=_cat("y_lo"), y_hi=_cat("y_hi"),
        z_lo=_cat("z_lo"), z_hi=_cat("z_hi"),
        c_x_lo=_cat("c_x_lo"), c_x_hi=_cat("c_x_hi"),
        c_y_lo=_cat("c_y_lo"), c_y_hi=_cat("c_y_hi"),
        c_z_lo=_cat("c_z_lo"), c_z_hi=_cat("c_z_hi"),
    )


def _batch_frequencies(result, requested, requested_by_hz):
    """Keep the DFT coordinates paired with their rows, including across batches."""
    values = getattr(getattr(result, "ntff_box", None), "freqs", None)
    if values is None:
        raise RfxRefusal("ntff_sweep requires the integrated frequencies from result.ntff_box.freqs.")
    actual = np.asarray(values, dtype=np.float64)
    if (actual.shape != requested.shape or not np.all(np.isfinite(actual))
            or any(np.shape(getattr(result.ntff_data, name))[:1] != actual.shape
                   for name in NTFFData._fields)):
        raise RfxRefusal("ntff_sweep needs one finite box frequency per requested bin and NTFF face row.")
    for target, hz in zip(requested, actual, strict=True):
        previous = requested_by_hz.setdefault(hz, target)
        if previous != target:
            raise RfxRefusal(
                f"ntff_sweep requested {previous} and {target} Hz, but both map to "
                f"{hz} Hz. Choose frequencies that remain distinct in the NTFF box."
            )
    return actual


def ntff_sweep(sim, freqs, *, batch_size: int | None = None,
               run_kwargs: dict | None = None) -> tuple[NTFFData, np.ndarray]:
    """Accumulate NTFF data over ``freqs`` in memory-bounded batches.

    Parameters
    ----------
    sim : Simulation
        Must already have ``add_ntff_box(...)`` called so the Huygens
        box corners are known. The frequency list is overridden per
        batch; the original list is restored before return.
    freqs : array-like of Hz
        Full sweep frequency list.
    batch_size : int, optional
        Per-batch frequency count. Default: full list (single run).
        Pick smaller values when the NTFF accumulator dominates memory.
    run_kwargs : dict, optional
        Forwarded to ``sim.run``. Multiple batches require a common record
        length, e.g. ``{"n_steps": 4000}``. A positive ``until_decay``
        overrides ``n_steps`` and is supported only in a single batch.

    Returns
    -------
    (NTFFData, np.ndarray)
        Concatenated NTFFData and the actual DFT frequencies in Hz as a
        float64 array in request order. The box stores float32 Hz even for
        float64 fields. Exact repeats are preserved. Distinct requests that
        round to the same bin raise ``RfxRefusal``.

    Notes
    -----
    - Each sub-run is fully independent; the per-batch cost is one
      full forward simulation.
    - Side effect: the sim's NTFF box's freqs field is restored on
      success or exception (try/finally).
    """
    resolve_field_dtype(sim._precision)
    if getattr(sim, "_ntff", None) is None:
        raise ValueError(
            "ntff_sweep requires sim.add_ntff_box(...) first — it "
            "inherits the box corners but overrides the freq list."
        )
    if getattr(sim, "_ntff_witness", None) is not None:
        raise RfxRefusal(
            "ntff_sweep cannot preserve NTFFWitness bins and projection records. "
            "Use sim.run() with the declared frequencies."
        )
    freqs = np.asarray(freqs, dtype=np.float64)
    if freqs.ndim != 1 or freqs.size == 0:
        raise ValueError("freqs must be a non-empty 1-D array of Hz")
    if batch_size is None or batch_size <= 0 or batch_size > len(freqs):
        batch_size = len(freqs)

    run_kwargs = {"compute_s_params": False, **(run_kwargs or {})}
    until_decay = run_kwargs.get("until_decay")
    if batch_size < len(freqs) and until_decay is not None and until_decay > 0:
        raise RfxRefusal(
            "ntff_sweep cannot use positive until_decay across multiple batches. "
            "The echo delay depends on the frequencies in each batch, so the "
            "integration times can differ. Use one batch or set a fixed n_steps "
            "and omit until_decay and radiated_flux_box."
        )

    original_box = sim._ntff
    corner_lo, corner_hi, _ = original_box
    batches: list[np.ndarray] = [
        freqs[i:i + batch_size] for i in range(0, len(freqs), batch_size)
    ]
    _sp_explicit = "skip_preflight" in run_kwargs
    per_batch_data: list[NTFFData] = []
    per_batch_freqs: list[np.ndarray] = []
    requested_by_hz: dict[float, float] = {}
    try:
        for _i, batch in enumerate(batches):
            sim._ntff = (corner_lo, corner_hi, batch)
            _rk = run_kwargs if _sp_explicit else {**run_kwargs, "skip_preflight": _i > 0}
            result = sim.run(**_rk)
            if result.ntff_data is None:
                raise RuntimeError(
                    "ntff_sweep: sim.run returned no ntff_data — "
                    "check that the NTFF box is valid."
                )
            per_batch_freqs.append(_batch_frequencies(result, batch, requested_by_hz))
            per_batch_data.append(result.ntff_data)
    finally:
        sim._ntff = original_box

    return _concat_faces(per_batch_data), np.concatenate(per_batch_freqs)
