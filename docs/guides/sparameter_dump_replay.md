# S-Parameter Dump Replay Harness

This guide defines the compact raw-dump schema used for E3 S-parameter
evidence. It is validation infrastructure: it does not make a solver claim by
itself, but it lets a reviewer recompute a production S-matrix from raw phasors
without calling the production extractor under review.

## Schema

Use `rfx.PortDumpMetadata` plus `save_port_vi_dump_npz(...)` to write a compact
`.npz` file with these fields:

| Field | Required | Meaning |
|---|---:|---|
| `metadata_json` | yes | JSON object with schema version, commit hash, geometry/material/grid/boundary setup, port definitions, waveform, `dt`, phase convention, current convention, and reference-plane convention |
| `freqs_hz` | yes | Frequency grid, shape `(n_freqs,)` |
| `voltages` | yes | Raw complex V phasors, shape `(n_driven, n_ports, n_freqs)` |
| `currents` | yes | Raw complex I phasors, same shape as `voltages` |
| `port_impedances_ohm` | yes | Reference per port, or one for all: finite, positive and real. The replay refuses a complex reference |
| `port_names` | yes | Port names in S-matrix order |
| `driven_port_indices` | yes | Which physical port was driven for each raw dump row |
| `production_smatrix` | recommended | Production output to compare against, shape `(n_ports, n_ports, n_freqs)` |
| `reference_plane_offsets_m` | optional | Per-port raw-plane to reported-reference-plane offset |
| `propagation_constants` | optional | Per-port/frequency propagation constants used for reference-plane shifts |
| `drive_source_voltages` | with `diagonal_frame="power_wave"` | Source voltage W of each drive in the sign of `voltages`, shape `(n_driven, n_freqs)` |

The S-matrix convention is always:

```text
S[receiver_port, driven_port, frequency_index]
```

## Lumped/wire replay formula

rfx's lumped and wire S-matrix is formed from the voltage over each port's
whole gap and the source voltage of the driven port. A dump of it records
`diagonal_frame="power_wave"`, `drive_source_voltages` and `dt_s`:

```text
c = cos(pi f dt_s)
S[i, j, f] = 2 c (V_i / W_j) sqrt(Z_j / Z_i) - delta_ij
```

`dump.voltages` and `drive_source_voltages` carry the same sign, so the
convention drops out. The loop currents stay in the dump and are not read:
they leave out the port cell's displacement current and the current of an
element on the port's edge. With `drive_source_voltages` and no frame named,
the replay uses this one. The column of a port that was not driven is NaN.

## Frames of older dumps

A dump written before that frame existed replays as it was recorded, with the
power-wave split on V and I, role-selected per port (issue #308):

```text
a      = (V + Z0 I) / (2 sqrt(Z0))     # incident, at the driven port
b      = (V - Z0 I) / (2 sqrt(Z0))     # reflected, at the driven port
b_recv = -(V + Z0 I) / (2 sqrt(Z0))    # arriving, at a passive receive port
S[driven, driven, f] = b[driven, f] / a[driven, f]
S[recv,   driven, f] = b_recv[recv, f] / a[driven, f]   (recv != driven)
```

The receive channel is the production receive wave `(V_fdtd - Z0 I)` expressed
in this schema's into-DUT voltage convention (`V = -V_fdtd`); its overall sign
is pinned empirically by the DC falsifier on the canonical 2-port thru
(S21(DC) -> +1).

### The driven diagonal, and `diagonal_frame`

The `b/a` above is the standard reflection for a pair that really is (voltage
into the DUT, current into the DUT). rfx's own older LUMPED dump is not quite that
pair: it stores `-V_fdtd` as its into-DUT voltage, which is right at a passive
receive port and inconsistent at the driven one. From 2026-09-21 until the
power-wave frame a driven lumped port's production diagonal was the terminal reflection

```text
S[driven, driven, f] = (V_fdtd - Z0 I) / (V_fdtd + Z0 I)    with V_fdtd = -V
```

so such a dump records `diagonal_frame="driven_terminal"` in its metadata and
the replay reads it in that frame. Everything else — a dump from another
source, and every dump written before the key existed — omits the key and
replays with `b/a`, which is what its recorded production S used. The
off-diagonal channel is the same either way.

On the known-load line the lumped known-load measurement,
reading a driven lumped port with `b/a` gives `|S11| = 4.757` where the closed
form is `0.333` — the reciprocal of the physical reflection.

By default current is positive into the DUT. If a dump uses current positive
out of the DUT, record `current_convention="positive_out_of_dut"`; replay flips
the sign before wave decomposition.

Reference-plane shifts are explicit metadata. If `d > 0` means the reported
reference plane is farther into the DUT than the raw measurement plane, replay
applies:

```text
a_ref = a_raw exp(-gamma d)
b_ref = b_raw exp(+gamma d)
```

## MSL records

The loader also accepts `rfx.msl_nprobe_dump` with `raw_v` (drive, port,
probe, frequency) and `raw_i1` (drive, port, frequency). Probe zero defines
the S plane. It requires the actual `s_reference_impedances_ohm`; source/load
resistance and fitted Z0 cannot fill missing references in historical dumps.

MSL v3 uses voltage waves and v4 uses positive-real-reference power waves.
Replay solves the full recorded system `B = S A` for `multi_drive_solve`,
or reproduces the declared `single_ratio_fallback`. A record that lists
`single_ratio_frequency_indices` used the fallback at those frequencies only;
an older record used it at all of them, with a floor of 1e-30 in the
denominator. Replay keeps native MSL
current orientation, without the lumped receiving-role transformation above.
No reference-plane shifts are inferred. See the
[MSL power contract](msl_power_contract.md) for formulas, compatibility,
fallback limitations, and the distinction between algebraic replay and
electromagnetic accuracy.

## APIs and CLI

```python
from rfx import (
    PortDumpMetadata,
    save_port_vi_dump_npz,
    load_port_vi_dump_npz,
    replay_smatrix_from_port_vi_dump,
    compare_replayed_smatrix,
)

save_port_vi_dump_npz(
    "port_dump.npz",
    voltages=v_raw,
    currents=i_raw,
    freqs=freqs_hz,
    port_impedances=50.0,
    metadata={"commit_hash": "...", "diagonal_frame": "power_wave", "dt_s": dt},
    port_names=("in", "out"),
    production_smatrix=S_prod,
    drive_source_voltages=w_raw,
)

dump = load_port_vi_dump_npz("port_dump.npz")
replayed = replay_smatrix_from_port_vi_dump(dump)
report = compare_replayed_smatrix(replayed, type("P", (), {
    "s_params": dump.production_smatrix,
    "freqs": dump.freqs,
})())
```

Replay is available through `load_port_vi_dump_npz` and
`replay_smatrix_from_port_vi_dump`, as shown above.

## Promotion rule

A port family can cite dump replay as E3 only when the dump was produced from a
real simulation artifact, the replay script passes against production under a
stated tolerance, and the same claim also states the mesh/frequency/geometry
envelope. Synthetic algebra tests of this harness are E0 for the harness, not
physics validation of a port family.
