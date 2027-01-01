# MSL S references, power, and replay

`compute_msl_s_matrix` and `compute_mixed_s_matrix` report `wave_reader` and, for a fallback,
`wave_reader_reason`. Both readers return S at the declared feed planes.

## Mode overlap

On a supported line, on one device or several, `mode_overlap` projects the transverse fields
onto forward and backward unit-voltage modes with the unconjugated reciprocity
product. E lies at probe zero. H lies half a cell farther along the positive
coordinate axis, with that displacement included in each mode. The DFT uses
each field's physical time. All drives share the same section solve at a bin.

For distance L from feed to probe and inward and outward modal voltages u and w,
the feed voltages are `U = u exp(gamma L)` and `W = w exp(-gamma L)`. Use
`gamma = line_gammas` and `Zc = modal_line_impedances`. Both are complex on every line, by one rule
whatever its loss: an absorber beside a lossless line gives its discrete mode a small growth or decay per metre too, and
the solved time steps show the same one.
`mode_bins` marks the frequencies read this way. The mode is not looked for where the wave turns by less than 1e-4 rad in
one time step, because the solve loses its digits there (0 Hz included); those frequencies, and one
where no mode holds more than half of the energy of the static field, use voltage and current, each frequency by itself.
Every frequency is returned at the declared real R, whichever reading it had and whatever other frequencies are asked for.
The feed pair is `V = k (U + W)`, `I = k (U - W)/Zc`. The factor k of each port and frequency makes `V I` of one wave the
power that its mode carries: `k**2 = Zc P`, where P is twice the power per volt squared, from the unconjugated product of the
mode's own E and H over the section. A microstrip mode has no voltage and current whose product is its power by itself: k² is
0.989, 0.968 and 0.952 on a 1.905 mm strip and 0.982, 0.949 and 0.928 on a 5.08 mm one (1.27 mm board of permittivity 6.15 in a
closed box, 1.5, 3 and 4.5 GHz). k leaves the diagonal of S, `Zc`, and S between two equal lines as they are. Form power waves with the
declared real R and solve `S A = B` directly. The fitted ladder and analytic
line estimates are diagnostics on this path.

## Voltage and current

The `voltage_current` reader forms power-wave S at each port's first voltage probe
plane (`probe 0`) and shifts the returned `S` to each port's declared feed
plane. With the measured voltage V, inward-oriented current I, and positive
real analytic line impedance Z for each port, the probe-0 wave definitions are

    a = (V + Z I) / (2 sqrt(Z))
    b = (V - Z I) / (2 sqrt(Z))
    B = S_probe0 A

After solving `B = S_probe0 A`, each entry is shifted from probe 0 to the
declared feed planes by

    S_feed[i, j, f] = D_i(f) * S_probe0[i, j, f] * D_j(f)
    D_p(f) = exp(-j * beta_p(f) * L_p)

where `L_p` is the realized feed-to-probe-0 distance and `beta_p(f)` is the
closed-form Hammerstad–Jensen + Kirschning–Jansen propagation constant (the
fitted diagnostic `result.beta` does not enter `S`).

`result.reference_impedances` contains the declared R values in `port_names` order.
They are each port's declared `add_msl_port(impedance=...)` (default 50 Ω).
The waves are formed at the analytic Hammerstad–Jensen line impedances,
reported in `result.line_impedances`, and referred to R once with the
real-reference power-wave transform; `result.Z0` is a fitted diagnostic and
enters neither (`tests/unit/sparams/test_port_reference_impedance.py`).
`rfx.renormalize_power_waves(S, reference_impedances, line_impedances)` takes S
back to the line reference. This API currently supports positive real
references; it does not implement complex-reference renormalization.

For a passive network expressed in power-consistent port variables,
`S.conj().T @ S <= identity` at each frequency. Equivalently, the largest
singular value is at most one. Column power tests check individual drives;
they can miss excess power under simultaneous coherent excitation.
The normalization guarantees the algebraic identity
`abs(a)**2 - abs(b)**2 = real(V * conj(I))`. Interpreting that quantity as
electromagnetic power additionally requires V/I to represent the power
carried by the fields. Peak rather than RMS phasors introduce a shared 1/2
factor; it cancels in S and power ratios.

This distinction matters for quasi-TEM microstrip probes. A uniform line
section with a dominant mode is the intended port model. Evanescent or
additional propagating modes, strong longitudinal fields, finite records,
and discretization can invalidate or bias the reduction from fields to
one V/I pair. A large reflection or a deep notch alone does not establish
that this model failed. The distinction between equivalent-circuit power,
modal fields, and reference impedances is discussed by Williams in
[Traveling Waves and Power Waves](https://www.nist.gov/system/files/documents/2017/05/09/MicrowaveCircuitTheory-proof.pdf).

`S` is the raw extraction. `enforce_passivity` defaults to `False` because the
projection cannot run on two of the three channels — never under tracing, and
never on `eps_override` even when concrete — so while it was the default the
measured `S` and the differentiated `S` were different functions wherever a
bin was non-passive. What is left in `S` is measured rather than hidden:
`sigma_max_excess` carries `max(sigma_max(S(f)) - 1, 0)` per bin and a warning
names the count and the worst value. Passing `enforce_passivity=True` clips
the assembled S singular values and preserves the changed raw values in
`S_raw` with `passivity_correction`. Projection,
`reliable`, `probe_clearance`, and `cond_a` do not certify RF accuracy.
The equal-reference MSL notch filter records retained with issue #726 still show raw
coherent power gain above one; this normalization change does not explain
or remove that residual.

## Compatibility

Legacy MSL extraction returned voltage-wave S. For unchanged measured V/I
and references, the new power matrix satisfies

    S_power[i, j] = sqrt(R[j] / R[i]) * S_voltage[i, j]

All equal-reference entries and every diagonal retain the same mathematical
definition. Internally, relative scales `sqrt(R[0])/sqrt(R[i])` leave equal
references exactly unscaled. For unequal references, transmission and
`cond_a` change to the power basis; the passivity projection now uses the
appropriate Euclidean power metric. Already projected legacy voltage S
cannot in general be repaired by rescaling it: recover the raw V/I or raw
voltage S first.

## Saved records

`raw_3probe_dump_path` produces `rfx.msl_nprobe_dump` v5, with power-wave
metadata, `s_reference_impedances_ohm` (line references),
`declared_reference_impedances_ohm`, and `feed_plane_shift`
(`reference_plane_offsets_m` and `shift_beta_rad_per_m`). `raw_v` and
`raw_i1` remain measured phasors at the probe planes; `production_smatrix` is
the unprojected V/I matrix at the declared feed planes and the analytic
`s_reference_impedances_ohm`. The dump lacks the full transverse fields needed
to reconstruct `mode_overlap`. Replay reports `wave_reader="voltage_current"`. Its assembly marker distinguishes the
full multi-drive solve from the legacy single-ratio fallback. A fallback
includes returning waves at receiving ports and is not a substitute for a
well-conditioned multi-drive solve.

`rfx.validation.load_port_vi_dump_npz` and
`replay_smatrix_from_port_vi_dump` replay v5 in the power basis to the
declared feed planes by applying the dump's recorded `feed_plane_shift`; a v5
record whose `feed_plane_shift` metadata is missing or does not match its V/I
records is refused. Legacy v4 (power basis) and v3 (historical voltage basis)
records replay at their recorded probe-0 planes; no feed-plane translation or
current sign change is inferred for them. A v3 record without actual S
references is rejected: source/load resistance and fitted Z0 are insufficient
substitutes. Such records need a separately verified historical
reconstruction. Use the replay APIs to compare a dump against its recorded
production result.

The normalization regressions use independently prescribed passive,
reciprocal two-port waves with unequal references through the public
extraction path, plus saved real-field v3 replay. They test wave algebra,
dump compatibility, and differentiation; they do not constitute a new
unequal-port FDTD accuracy benchmark.
