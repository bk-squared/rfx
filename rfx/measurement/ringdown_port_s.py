"""Port completion assembly and measured-column witness projections."""
from typing import NamedTuple

import numpy as np


class _PortMeta(NamedTuple):
    """One wire port as the run realized it (read from the run's own metadata)."""

    mid: tuple
    component: str
    z0: object
    excite: bool
    live_cells: tuple
    k_mid: int
    accs: tuple
    freqs: object
    meta: object
    owner: object


def _port_vi(lane: str, pm: _PortMeta, metrics: dict, e, hx, hy, hz):
    """Evaluate recorded probe samples with the same table as the live scan."""
    from rfx.measurement.port_records import recorded_port_vi
    return recorded_port_vi(pm, e, hx, hy, hz)


def _assemble(lane: str, pms, spectra_vp, freqs32, dt):
    """The lane's own S-matrix assembly on given V_port spectra per port.

    ``spectra_vp[p]`` is stamped at E's time, as the run's accumulators are,
    and enters the assembly in their dtype.
    Returns a numpy array shaped and typed like ``Result.s_params``.
    """
    import jax.numpy as jnp

    acc_dtype = np.asarray(pms[0].accs[2]).dtype
    S = np.asarray(_assemble_core(
        lane, pms, [jnp.asarray(np.asarray(a), dtype=acc_dtype) for a in spectra_vp], freqs32, dt))
    return S.astype(np.complex64) if lane == "uniform" else S


def _assemble_core(lane: str, pms, vp, freqs32, dt):
    """The run's S assembly as JAX operations (traceable): ``(P, P, nf)``.

    ``vp[p]`` is the port's V_port spectrum, stamped at E's time, in the dtype
    of the run's accumulators; the source voltage is in the port's own
    metadata. Uniform admission requires one port.
    """
    import jax.numpy as jnp
    from rfx.measurement.port_s import port_s_from_record
    return port_s_from_record(
        [(None, None, None, v) for v in vp], [pm.meta for pm in pms], wire_mode=True, dt=dt,
        freqs=jnp.asarray(np.asarray(freqs32), dtype=jnp.float32))


def _s_observable(lane: str, pms, freqs32, dt):
    """``(f_bins, to_s)``: the float64 bins and the map from completed port
    spectra ``(nf, 2P)`` (``V_port, I`` per port) to the lane's S-matrix.

    S reads V_port alone; its stamp at E's time is applied here, as the run's
    accumulators carry it. :meth:`RingdownRun._complete` and the early stop's
    check (:class:`RingdownStop`) both judge ``WE`` through this one map.
    """
    from rfx.measurement.dft import host_stamp

    f_bins = np.asarray(freqs32, dtype=np.float32).astype(np.float64)
    stamp = host_stamp(f_bins, dt, ('E',))
    nf = int(f_bins.size)

    def to_s(spectra):
        spectra = np.asarray(spectra)
        columns = []
        for block in spectra.reshape(-1, nf, spectra.shape[1]):
            vp = [block[:, 2 * p] * stamp[:, 0] for p in range(len(pms))]
            columns.append(_assemble(lane, pms, vp, freqs32, dt))
        return np.concatenate(columns, axis=-1)

    to_s.measured = lambda spectra: measured_s(pms, to_s(spectra))
    return f_bins, to_s


def measured_s(pms, s_params):
    driven = [p for p, pm in enumerate(pms) if pm.excite]
    return np.asarray(s_params)[:, driven, :] if driven else np.asarray(s_params)
