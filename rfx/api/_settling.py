"""Select the records actually read by returned spectra for settling."""

from rfx.api._spec import ForwardResult
from rfx.sparams._record_selection import s_read_records, build_settling_witness


def run_settling_witness(self, result, coverage=None):
    """Judge retained records at the result's spectral read bins.

    sensitivities are judged by a separate witness
    """
    from rfx.sparams._tail_witness import result_read_bins

    prior = (getattr(result, "settling_witness", None)
             if not isinstance(result, ForwardResult) else None)
    if prior and prior.get("run_records_scored"):
        return result.settling_db, prior

    read = result
    if not isinstance(result, ForwardResult) and hasattr(result, "_replace"):
        read = result._replace(wire_port_sparams=None, lumped_port_sparams=None)
    bins = result_read_bins(read)
    dt = getattr(result, "dt", None)
    if dt is None:
        dt = getattr(getattr(result, "grid", None), "dt", None)
    from rfx.sparams._record_selection import prior_drive_rows
    rows = prior_drive_rows(result, bins, prior)
    db, detail = build_settling_witness(
        result, bins=bins, dt=dt, freq_max=self._freq_max,
        probe_info=self._settling_probe_selection(result),
        source_end=self._settling_source_end(result),
        port_source_end=self._settling_source_end(result, records=self._ports),
        prior_rows=rows, coverage=coverage, drive_ratios=_net_drives(self, result, dt))
    return db, {**detail, 'run_records_scored': True}


def _net_drives(self, result, dt):
    """How much of a static field the drives can leave per read frequency, sampled only when a plane is judged."""
    from rfx.measurement.static_tail import drive_ratios

    steps = getattr(getattr(result, "time_series", None), "shape", (0,))[0]
    return lambda freqs: drive_ratios(self, dt, steps, freqs) if steps else None


def settling_source_end(self, result, records=None, *, return_detail=False):
    from rfx.measurement.record_end import injection_end

    series = getattr(result, "time_series", None)
    shape = getattr(series, "shape", ())
    port_records = s_read_records(result)
    reading_port = bool(port_records) and (records is not None or not shape)
    if reading_port:
        series = port_records[0].samples
        shape = series.shape
    if not shape:
        return (None, "", []) if return_detail else None
    grid = getattr(result, "grid", None)
    dt = getattr(result, "dt", None)
    if dt is None:
        dt = getattr(grid, "dt", None)
    if records is None:
        internal = getattr(self, "_internal_probe_indices", ()) or ()
        count = 1 if len(shape) == 1 else shape[1]
        records = [p for i, p in enumerate(self._probes[:count]) if i not in internal]
    if self._coaxial_ports and reading_port and grid is not None:
        records = result.coax_port_metadata['coax_port:0:mode:0']['voltage_node_positions_m']
    return injection_end(
        series.shape[0], dt, records=tuple(records), grid=grid, sim=self,
        waveguide_ports=getattr(result, "waveguide_ports", None),
        tfsf_angle_deg=getattr(result, "tfsf_angle_deg", None), return_detail=return_detail)
