"""Standalone openEMS run and S-parameter extraction for the exported script."""


def reference_header(ports):
    """Name each port's reference before the user runs openEMS."""
    lines = ["S-PARAMETER REFERENCES",
             "  S holds power waves at each port's declared impedance, on its feed plane."]
    for port in ports:
        drawn = "" if port.impedance == port.declared_ohm else (
            f" It is drawn as {port.impedance:g} ohm, because this script holds a part of the structure.")
        lines.append(f"  Port {port.number} uses the declared impedance {port.declared_ohm:g} ohm.{drawn}")
    lines.append("  port_references in the JSON holds both, and the impedance openEMS measured in each run.")
    return lines


RUNNER = '''
def _reference(port):
    z = np.broadcast_to(np.asarray(port.Z_ref, dtype=complex), FREQS_HZ.shape)
    valid = np.isfinite(z) & (z.real > 0)
    if not valid.all():
        raise RuntimeError(
            "Port %d needs a finite reference impedance with positive real "
            "part at %s Hz." % (port.number, FREQS_HZ[~valid].tolist())
        )
    return z


def _impedance_json(z):
    return {"z_ref_real_ohm": z.real.tolist(), "z_ref_imag_ohm": z.imag.tolist()}


def _waves(port):
    """Waves into and out of the structure at the port's impedance, on its feed plane."""
    line = _reference(port)
    inward, outward = np.asarray(port.uf_inc), np.asarray(port.uf_ref)
    if port.number in MSL_PORTS:
        turn = np.exp(1j * np.real(port.beta) * port.measplane_shift * UNIT)
        inward, outward = inward * turn, outward / turn
    voltage = inward + outward
    current = (inward - outward) / line
    resistor = EXPORTED_OHM[port.number - 1]
    return ((voltage + resistor * current) / (2 * np.sqrt(resistor)),
            (voltage - resistor * current) / (2 * np.sqrt(resistor)))


def _scattering(a, b):
    """S = B A^-1 over all drives. A partial set takes its undriven ports as matched."""
    if len(DRIVEN_PORTS) == len(DECLARED_OHM):
        return np.linalg.solve(a.swapaxes(1, 2), b.swapaxes(1, 2)).swapaxes(1, 2)
    return np.stack([b[:, :, i] / a[:, driven - 1, i, None] for i, driven in enumerate(DRIVEN_PORTS)], axis=-1)


def _run_one(driven_number, sim_root, threads):
    sim_dir = os.path.abspath(os.path.join(sim_root, "drive_%d" % driven_number))
    if os.path.isdir(sim_dir):
        shutil.rmtree(sim_dir)
    os.makedirs(sim_dir, exist_ok=True)

    fdtd, csx, ports = _build(driven_number)
    csx.Write2XML(os.path.join(sim_dir, "geometry.xml"))

    original_cwd = os.getcwd()
    try:
        if threads:
            fdtd.Run(sim_dir, verbose=0, cleanup=True, numThreads=threads)
        else:
            fdtd.Run(sim_dir, verbose=0, cleanup=True)
    finally:
        try:
            os.chdir(original_cwd)
        except OSError:
            os.chdir("/tmp")

    for port in ports:
        port.CalcPort(sim_dir, FREQS_HZ)

    driven = [p for p in ports if p.number == driven_number][0]
    incident = np.atleast_1d(np.asarray(driven.uf_inc, dtype=complex))

    peak = float(np.max(np.abs(incident))) if incident.size else 0.0
    if not np.isfinite(peak) or peak == 0.0:
        raise RuntimeError(
            "port %d injected no incident wave (peak |uf_inc| = %r). openEMS "
            "silently drops an excitation whose edges miss the mesh lines; "
            "check %s for 'Unused primitive'." % (driven_number, peak, sim_dir)
        )
    trace_peak = None
    for name in list(getattr(driven, "U_filenames", []) or []):
        trace = os.path.join(sim_dir, name)
        if not os.path.exists(trace):
            continue
        raw = np.loadtxt(trace, comments="%")
        if not raw.size:
            continue
        peak_here = float(np.max(np.abs(np.atleast_2d(raw)[:, 1])))
        trace_peak = peak_here if trace_peak is None else max(trace_peak, peak_here)
    if trace_peak == 0.0:
        raise RuntimeError(
            "port %d time trace is identically zero: the excitation never "
            "entered the grid." % driven_number
        )

    z_ref = np.column_stack([_reference(port) for port in ports])
    waves = [_waves(port) for port in ports]
    return [np.column_stack(side) for side in zip(*waves)], peak, trace_peak, z_ref


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sim-dir", default="openems_run",
                        help="scratch directory for the solver runs")
    parser.add_argument("--output", default="openems_sparams.json",
                        help="where to write the S-parameter JSON")
    parser.add_argument("--threads", type=int, default=0,
                        help="numThreads for FDTD.Run (0 = openEMS default)")
    args = parser.parse_args(argv)

    sim_root = os.path.abspath(args.sim_dir)
    references = {
        str(number): {"declared_ohm": declared, "exported_ohm": exported, "openems_by_drive": {}}
        for number, (declared, exported) in enumerate(zip(DECLARED_OHM, EXPORTED_OHM), 1)
    }
    waves = []
    diagnostics = {}
    for driven in DRIVEN_PORTS:
        pair, peak, trace_peak, z_ref = _run_one(driven, sim_root, args.threads)
        waves.append(pair)
        for number, z in enumerate(z_ref.T, 1):
            references[str(number)]["openems_by_drive"][str(driven)] = _impedance_json(z)
        diagnostics[str(driven)] = {
            "incident_peak_abs": peak,
            "port_ut_peak_abs": trace_peak,
            **_impedance_json(z_ref[:, driven - 1]),
        }

    s = _scattering(*(np.stack(side, axis=-1) for side in zip(*waves)))
    if not np.isfinite(s).all():
        raise RuntimeError("Nonfinite S-parameters. Check the incident wave at each frequency.")
    s_matrix = {}
    key = "S%d%d" if len(DECLARED_OHM) < 10 else "S%d_%d"
    max_abs = float(np.max(np.abs(s)))
    for index, driven in enumerate(DRIVEN_PORTS):
        for received, values in enumerate(s[:, :, index].T, 1):
            s_matrix[key % (received, driven)] = [[float(v.real), float(v.imag)] for v in values]

    payload = {
        "schema": "rfx-openems-emitted-sparams/v1",
        "emitter": EMITTER,
        "source_rfx_version": SOURCE_RFX_VERSION,
        "design_ir_schema": DESIGN_IR_SCHEMA,
        "approximations": APPROXIMATIONS,
        "grid": {
            "delta_unit_m": UNIT,
            "line_counts": [len(X_LINES_MM), len(Y_LINES_MM), len(Z_LINES_MM)],
            "boundary": list(BOUNDARY),
            "nrts": NRTS,
            "end_criteria": END_CRITERIA,
        },
        "freqs_hz": [float(f) for f in FREQS_HZ],
        "driven_ports": list(DRIVEN_PORTS),
        "s_matrix": s_matrix,
        "port_references": references,
        "port_diagnostics": diagnostics,
        "passivity": {
            "max_abs_s": max_abs,
            "documented_envelope": 1.05,
            "within_envelope": bool(max_abs <= 1.05),
        },
    }

    if max_abs > 2.0:
        raise RuntimeError(
            "max |S| = %r on a passive structure: the setup is broken "
            "(check the excitation guard and the port geometry), not physics."
            % max_abs
        )
    if max_abs > 1.05:
        sys.stderr.write(
            "WARNING: max |S| = %r exceeds the documented 1.05 passivity "
            "envelope. Suspect the extraction/normalisation path first, then "
            "confirm with an energy witness before attributing anything to "
            "physics.\\n" % max_abs
        )

    output = os.path.abspath(args.output)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    with open(output, "w") as handle:
        handle.write(text)
    sys.stdout.write("wrote %s (max |S| = %r)\\n" % (output, max_abs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
