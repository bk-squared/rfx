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
the replay uses this one.

## Voltage and current records

A record without the source voltage is split into power waves. At every port
the replay takes the terminal voltage `V` and the current `I` into the DUT:

```text
a = (V + Z0 I) / (2 sqrt(Z0))     # into the DUT
b = (V - Z0 I) / (2 sqrt(Z0))     # out of the DUT
S[recv, driven, f] = b[recv, f] / a[driven, f]
```

Every receiving port must be closed with its own reference impedance.

The records may drive only some of the ports. The column of a port that was
not driven is NaN: no record measured it. `validate_port_smatrix` then reports
`nonfinite_sparams`, and `write_touchstone` refuses the matrix. Take the
measured column with `s_params[:, driven]`.

### Which voltage the record stores: `diagonal_frame`

| `diagonal_frame` | Record | How it is read |
|---|---|---|
| `port_branch` (default) | Terminal voltage and current into the DUT at every port: a circuit, a measurement, another solver | The formula above |
| `power_wave` | rfx's own lumped and wire dump, with `drive_source_voltages` and `dt_s` | The formula at the top |
| `driven_terminal` | A lumped dump of an earlier rfx, which stores `V = -V_fdtd` at every port | The formula above with `V_fdtd` |
| `negated_receive` | A lumped dump rfx wrote before this key existed | `b/a` on the stored pair at the driven port, `-(V + Z0 I) / (2 sqrt(Z0))` over the same `a` at the others. This is the S that such a file holds |

For new arrays, `save_port_vi_dump_npz` defaults to `power_wave` with `drive_source_voltages`
and `port_branch` without. Use `PortDumpMetadata` to state the convention explicitly.
Version 3 and later give `port_branch` one meaning. In a file or metadata dictionary with
version 1, version 2 or no version, `port_branch` can mean either receive sign. For multiple
ports the finite transmissions of the production S must identify one sign. A one-port
record reads the same either way. A version 1 `rfx.port_vi_dump` without the frame key
uses `negated_receive`.

Saving a resolved record writes its frame under version 3. An unresolved record stays
unresolved on resave. To replay it when you know the voltage convention, pass its arrays
and the frame directly to `replay_smatrix_from_vi_dump`.

On the known-load line, reading a driven lumped port of an rfx dump with `b/a`
on the stored pair gives `|S11| = 4.757` where the closed form is `0.333`, the
reciprocal of the physical reflection.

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
current orientation, without the frames above.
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
