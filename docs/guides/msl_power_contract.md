# MSL S references, power, and replay

`compute_msl_s_matrix` forms power-wave S at each port's first voltage probe
plane (`probe 0`) and shifts the returned `S` to each port's declared feed
plane. With the measured voltage V, inward-oriented current I, and positive
real analytic reference R for each port, the probe-0 wave definitions are

    a = (V + R I) / (2 sqrt(R))
    b = (V - R I) / (2 sqrt(R))
    B = S_probe0 A

After solving `B = S_probe0 A`, each entry is shifted from probe 0 to the
declared feed planes by

    S_feed[i, j, f] = D_i(f) * S_probe0[i, j, f] * D_j(f)
    D_p(f) = exp(-j * beta_p(f) * L_p)

where `L_p` is the realized feed-to-probe-0 distance and `beta_p(f)` is the
closed-form Hammerstad–Jensen + Kirschning–Jansen propagation constant (the
fitted diagnostic `result.beta` does not enter `S`).

`result.reference_impedances` contains these R values in `port_names` order.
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
the unprojected result referred to the declared feed planes at
`s_reference_impedances_ohm` (`result.S`, or `result.S_raw` when
`enforce_passivity=True` clips, is `production_smatrix` referred to
`declared_reference_impedances_ohm`). Its assembly marker distinguishes the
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
reconstruction. `scripts/diagnostics/replay_port_vi_dump.py` provides the
same replay as a command-line comparison.

The normalization regressions use independently prescribed passive,
reciprocal two-port waves with unequal references through the public
extraction path, plus saved real-field v3 replay. They test wave algebra,
dump compatibility, and differentiation; they do not constitute a new
unequal-port FDTD accuracy benchmark.
