"""Admission and geometry checks for wire reference planes."""
from rfx.errors import RfxRefusal


def refuse_partial_wire_reference_planes(ports):
    """Require a shared plane-wave opt-in on at least two wire ports in S order."""
    opted, not_opted = [], []
    for index, port in enumerate(ports):
        if port.extent is not None:
            target = opted if port.reference_plane_cells is not None else not_opted
            target.append(str(index))
    if opted and not_opted:
        raise RfxRefusal(
            "reference_plane_cells must be set on every wire port of the "
            f"S-parameter solve: set on port(s) {', '.join(opted)}, "
            f"not on port(s) {', '.join(not_opted)}; "
            "set it on all of them or on none")
    if opted and len(opted) + len(not_opted) < 2:
        raise RfxRefusal(
            "reference_plane_cells needs two or more wire ports in the S solve: "
            f"set on port {', '.join(opted)}, the only wire port; remove it, "
            "or add a second wire port with it")


def refuse_forward_reference_planes(sim, args) -> None:
    """Reference planes in forward() need the isolated drives of one device on a uniform mesh."""
    opted = [index for index, port in enumerate(sim._ports) if port.reference_plane_cells is not None]
    if not opted:
        return
    several = args.get("distributed") or len(args.get("devices") or ()) > 1
    lumped = [index for index, port in enumerate(sim._ports) if port.is_port and port.extent is None]
    reason = ("several devices" if several else "a graded mesh" if sim._uses_nonuniform_mesh else
              "ringdown=" if args.get("ringdown") is not None else
              f"the one-cell lumped port {lumped[0]} in the same model" if lumped else None)
    if reason:
        raise RfxRefusal(
            f"forward() does not form reference-plane S-parameters with {reason}: "
            f"add_port(reference_plane_cells=...) is set on port {opted[0]}; use a uniform mesh, one device, "
            "wire ports only and no ringdown=, or remove the option")
    if args.get("port_s11_freqs") is not None:
        refuse_partial_wire_reference_planes(sim._port_sparameter_entries())


def _refplane_reject_msl_ladder_in_plane_zone(
    sim, grid, port_entry, *, line_axis, outboard_sign, i_port, i_far,
):
    """Crossing guard, microstrip leg: no microstrip de-embedding probe may
    sit inside a lumped/wire port's reference-plane zone.

    A microstrip port is not a point: its N-probe de-embedding ladder
    reaches back toward the DUT by ``n_probe_offset + n * n_probe_spacing``
    cells, so the port position can sit far outside the plane zone while an
    inner rung sits INSIDE it (on the probe-fed microstrip fixture the feed
    snaps to index 77, far beyond a 2N plane at 53, while the default
    ``n_probes=5`` ladder's last rung is index 51 — invisible to the
    port-position check above).

    The ladder walked here is the one the S-matrix drivers actually probe:
    ``_resolve_msl_auto_offsets`` re-derives auto probe offsets and
    auto spacings from the registered geometry, and the resolved
    ladder can be LONGER than the registration ladder (a widened spacing)
    or SHORTER (a short feed floors the spacing at two cells). Walking
    ``sim._msl_ports`` as registered would miss a crossing the run makes,
    or report one it never makes. The resolver is idempotent (it restarts
    from the stored lower edge every call), so the result is the same
    whether the caller installed the registered or the resolved entries.
    Its clearance warnings are suppressed here: they belong to the driver
    that probes the ladder, which has already emitted them once.

    Message class stays "reach past another port" (frozen by
    tests/locks/test_refplane_port_waves.py::
    test_refplane_crossing_guard_rejects_planes_past_other_port), with the
    offending rung named. Line-axis indices only (conservative): a
    TRANSVERSELY separated microstrip port on a parallel trace also trips.
    """
    import warnings

    from rfx.api._sparams import _resolve_msl_auto_offsets
    from rfx.sources.msl_port import (
        MSLPort,
        msl_axis_roles,
        msl_probe_x_coords_n,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        entries = _resolve_msl_auto_offsets(sim, list(sim._msl_ports), grid)
    axis_index = {"x": 0, "y": 1, "z": 2}
    for msl_entry in entries:
        x_feed, y_centre, z_lo = (float(c) for c in msl_entry.position)
        port_model = MSLPort(
            feed_x=x_feed,
            y_lo=y_centre - float(msl_entry.width) / 2.0,
            y_hi=y_centre + float(msl_entry.width) / 2.0,
            z_lo=z_lo,
            z_hi=z_lo + float(msl_entry.height),
            direction=msl_entry.direction,
            impedance=float(msl_entry.impedance),
            excitation=msl_entry.waveform,
        )
        prop_axis_name = msl_axis_roles(msl_entry.direction)[0]
        prop_axis = axis_index[prop_axis_name]
        probe_coords = msl_probe_x_coords_n(
            grid, port_model,
            n_probes=int(msl_entry.n_probes),
            n_offset_cells=int(msl_entry.n_probe_offset),
            n_spacing_cells=int(msl_entry.n_probe_spacing),
        )
        for rung, rung_coord in enumerate(probe_coords):
            rung_point = list(msl_entry.position)
            rung_point[prop_axis] = float(rung_coord)
            rung_index = int(
                grid.position_to_index(tuple(rung_point))[line_axis])
            in_zone = (
                (i_port < rung_index <= i_far) if outboard_sign > 0
                else (i_far <= rung_index < i_port))
            if in_zone:
                raise ValueError(
                    "reference_plane_cells: the reference planes of the "
                    f"port at {port_entry.position} (indices up to "
                    f"{i_far} on axis {line_axis}) reach past another "
                    f"port at {msl_entry.position} — its MSL de-embedding "
                    f"probe {rung} at {prop_axis_name} = {rung_coord:.6g} m "
                    f"(index {rung_index}) lies inside the plane zone. "
                    "Reduce N so both planes stay on the uniform line "
                    "between the ports, or reduce n_probes / "
                    "n_probe_offset / n_probe_spacing so the ladder stays "
                    "outboard of the 2N plane (an AUTO offset/spacing is "
                    "the resolved value the run probes, not the "
                    "registration default). Note: this check compares "
                    "line-axis indices only (conservative), so a "
                    "TRANSVERSELY separated MSL port on a different "
                    "parallel trace also trips it.")


def _refplane_reject_planes_off_the_uniform_line(
    grid, port_entry, plane_specs, *, line_axis,
):
    """Domain / absorber guard: both reference planes must lie INSIDE the
    declared domain and clear of the absorber.

    ``grid.pad_{axis}_{lo,hi}`` is the CPML stack, which pads OUTSIDE
    the declared domain, so the declared domain occupies indices
    ``[pad_lo, n-1-pad_hi]`` on this axis. A plane landing outside that
    span, or within a face's own absorber thickness of it, is not on the
    uniform line: it reads the open end / absorber-side standing wave
    instead (measured on the probe-fed microstrip fixture: a ``"+x"`` feed
    silently built its 2N plane five cells from the trace's open end).
    This is a DISTINCT message class from "reach past another port" — the
    two failures have different remedies (move the planes inboard vs.
    reduce N). Driven off the BUILT specs' own ``plane_index`` so it reads
    exactly the planes that were registered.
    """
    pad_lo = (grid.pad_x_lo, grid.pad_y_lo, grid.pad_z_lo)[line_axis]
    pad_hi = (grid.pad_x_hi, grid.pad_y_hi, grid.pad_z_hi)[line_axis]
    n_axis = int(grid.shape[line_axis])
    dom_lo = int(pad_lo)
    dom_hi = n_axis - 1 - int(pad_hi)
    axis_name = "xyz"[line_axis]
    for plane_spec in plane_specs:
        slot = int(plane_spec.plane_slot)
        plane_index = int(plane_spec.plane_index)
        if plane_index < dom_lo or plane_index > dom_hi:
            raise ValueError(
                "reference_plane_cells: reference plane "
                f"slot {slot} of the port at {port_entry.position} "
                f"lands at index {plane_index} on axis {line_axis} "
                f"({axis_name}), OUTSIDE the declared "
                f"domain (indices {dom_lo}..{dom_hi}; the "
                "absorber stack pads outside that span). "
                "Reduce N so both planes stay on the "
                "uniform line inside the domain.")
        if (plane_index < dom_lo + int(pad_lo)
                or plane_index > dom_hi - int(pad_hi)):
            raise ValueError(
                "reference_plane_cells: reference plane "
                f"slot {slot} of the port at {port_entry.position} "
                f"lands at index {plane_index} on axis {line_axis} "
                f"({axis_name}), within the absorber "
                f"thickness of a declared-domain face "
                f"(domain {dom_lo}..{dom_hi}, absorber "
                f"{pad_lo}/{pad_hi} cells lo/hi, so the "
                "clear span is "
                f"{dom_lo + int(pad_lo)}.."
                f"{dom_hi - int(pad_hi)}). The plane is "
                "in the boundary near field, not on the "
                "uniform line. Reduce N, or point the port "
                "direction so the planes go INTO the DUT.")
