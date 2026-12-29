# Changelog

All notable changes to `rfx-fdtd` that affect user-visible behaviour are
recorded here. Dates follow local (KST) convention. Version bumps follow
SemVer — **BREAKING** entries are flagged in upper-case.

## [Unreleased]

## [2.3.1] - 2026-12-26

### Changed — the documentation is shorter: one Quick Start, one patch antenna page (#3742)

- First Run is now the first section of Quick Start, and the two patch antenna pages are one.
- The three teaching-film pages and the lens page's second design are gone. The scripts that made
  them stay in the repository.
- The figures that stay share one style and show the closed form or the other solver on the same
  axes where the page has one.

### Added — Compute realized gain and radiation efficiency from a lumped or wire port (#3675)

- Attach `meter = rfx.port_power(sim, port=0)` before `run()` or `forward()`.
  Use `meter(result, freqs).available` for realized gain and `.accepted`
  for radiation efficiency. On a probe-fed patch both agree with openEMS within 0.22 dB and 0.006.
- Declare the port's `radius` when you compare realized gain between meshes: without it the feed's
  reactance, and with it the mismatch, changes with every refinement.
- The meter appends one E probe per live port cell after existing probes, or after
  `forward()`'s default column per declared port when the model has no probe.
  Accepted power stays negative when an undriven load absorbs energy.

### Fixed — a wire-port radius runs with subpixel smoothing (#3675)

- On one device, uniform or graded, `run()` and `forward()` accept a wire-port
  radius with `subpixel_smoothing=True` or `"full_tensor"`.
- They refuse it, before stepping, with `"kottke_pec"`, conformal PEC, a traced
  permittivity or cross terms on the pin's edges, and where the smoothed
  permittivity on the pin and its four neighbours differs from the plain edge mean.
- Graded runs and the graded S-matrix scans accept only `False`, `True` and
  `"full_tensor"`. A `"kottke_pec"` request there ran as the diagonal smoothing.
- The 1 % size check reads a Box's fill per axis on fully filled lines. Standalone
  `preflight()` checks the cell mask and says so.

### Added — `rfx.ringdown.identification_record(result)` exports the series from which identification read its windows (#3674)

- For one concrete `run(ringdown=...)` or `forward(ringdown=...)` result on a uniform or graded mesh, the record contains a read-only float64 matrix at the original sample rate, `dt` and the step count `n_record`. Each row holds voltage and current for each wire port, then the identification probe fields. Column metadata gives the quantity, unit, port or probe, snapped cell and sample offset from the step start (1.0·dt for voltage and E, 0.5·dt for current and H).
- The record lists the final completion’s identification calls, named arguments, available status and use or skip reason for the `main`, `earlier_start` and `short` windows. It excludes stop checks under `until_identified=True`. A `run()` fit receives the whole series with absolute bounds. A `forward()` callback counts from zero in its slice and uses the full `n_record` as the completion horizon. It passes the recorded options to the pole extraction shared with `rfx.ringdown.identify` and skips the host residue fit. There is no `short` callback. The lazy `report` supplies the final completion status.
- Even without export, both paths record the channel layout and fit arguments. Each `run(ringdown=...)` retains the host probe record, hashes its internal columns and hashes the series passed to each final identification call. Copies and pickles can grow. Each `forward(ringdown=...)` hashes each window inside the existing identification callback and returns both SHA-256 digests in one uint32 leaf. If a precondition prevents the callbacks, there is no digest leaf.
- The export reconstructs port voltage and current without running identification, completion or the lazy report. The export changes no S-parameter, pole or report value. For `forward()`, it verifies only the callback windows. Rows outside them come from the supplied result and are unverified.
- The export raises `ValueError` for missing inputs, traced values, a batched result, mismatched window bytes, port weights, layout, realized cell widths, `dt` or options, and loss of probe precision within a callback window. Select one batch element with `jax.tree_util.tree_map(lambda a: a[i], result)`.

### Changed — the documents say that `boundary="upml"` returns up to 38 % of the wave (#3674)

- With 12 layers the low faces return 18 to 23 % of a normally incident wave (eps_r 1 to 4) and the high faces 17 % of one at 45 degrees, on every mesh; `boundary="cpml"` returns 0.01 % or less.
  The support matrix used to say only that no reflection was measured. The absorber itself is unchanged; its fix is tracked in #3671.

### Fixed — A `precision="mixed"` run whose field passes the float16 range says so (#3674)

- The warning for non-finite values named the time step, conformal metal and
  metal in the absorber, but not float16's own limit of 65,504 V/m. It now
  names that limit first and says to lower the source amplitude or use
  `precision="float32"`.
- The support matrix and the simulation page state the limit, and that a field
  thousands of times weaker than the one near the source is lost in rounding.

### Changed — Energy windows side by side no longer cost memory for each other (#3673)

- `add_energy_windows` kept one weight per step for every window. It keeps one for
  each window that holds the step, so windows that do not overlap need one entry
  per step however many they are. For 877,670 steps and 5,390 windows in float64
  that is 34 MB, where the table before needed about 114 GiB by its measured size per entry. The sums do not change.

### Fixed — A Kerr material takes the absorber's and the sources' share of E through its own law (#3670)

- Each step solved D = ε0(ε_r + χ³|E|²)E after the curl alone and then added the CPML, an incident wave and the sources over ε_r. With 3χ³E²/ε_r = 0.5 a
  current sheet inside the material came out 43 % too strong on 0.25 mm cells; it is now 0.5, 0.1 and 0.03 % off on 1, 0.5 and 0.25 mm.
- A material that ran through the CPML reflected 6, 11 and 22 % at 0.1 as the cell shrank, and at 0.5 the field ran away on the two finer meshes. It now
  reflects 0.4 % at 0.1 and 2 % at 0.5 on all three.
- A material that ends on a domain face continues into the absorber with its χ³, as with its ε_r. It used to continue without χ³ and reflect twice as much.
- Refused: a Kerr material that reaches into `boundary="upml"`, and one under an oblique Bloch plane wave.
- Conductivity, impedance sheets and solved lumped elements on a Kerr material still act as in a linear one.

### Fixed — A Kerr material is solved to its cubic's root at every field strength (#3667)

- Each step recovers E from D = ε0(ε_r + χ³|E|²)E. The four fixed-point passes
  used before converge slowly as χ³|E|²/ε_r nears 1 and not beyond it: at
  χ³A² = 0.5 the phase shift of a continuous wave came out 1.58 to 1.84 times
  the converged one. At 0.3 the excess was 0.8 %, and at 0.2 it was 0.07 %.
- `forward()` differentiates the root exactly. `chi3=0` gives the same result.
- A negative `chi3` is stable inside the material up to
  |E|² = (ε_r − 0.981)/(3|χ³|), and up to less on a surface facing a lower
  permittivity. Past the limit the field can grow to NaN, which the warning now
  names, and a run that ends sooner can be finite and wrong.

### Fixed — The memory plan can count a gradient in lumped R, L or C alone (#3663)

- `estimate_ad_memory`, `explain_ad_memory` and `plan_ad_memory` take
  `design="loads"`. They counted full fields at every step even when only
  lumped values were traced. For R and L in series on 1.03 million cells and
  2,000 steps that gave 65 GB without checkpointing, where the measured peak
  is 0.13 GB. A lone R or C is added into the material arrays and does keep
  full fields; the new choice reads which case holds from a gradient in every
  R, L and C the model declares.
- Without it, a plan for a model with lumped elements now says what it counts.

### Fixed — The gradient in L or C of a solved lumped element stays finite for objectives a million times larger (#3662)

- `forward(rlc_values_override=...)` returned an infinite derivative for an
  inductor, or for a capacitor in series with another component, once the
  objective was large: for 4.7 pF on a 1 mm mesh, above about 3e12 per
  relative change of C. A sum of squared fields in V/m reaches that. The
  derivative divided by the square of C times the cell length, about 1e-29.
  It now divides by the square of C alone, and that limit is about 3e18. Runs
  without a traced value keep the same coefficients in float32; a float64 run
  can change in the last digit.

### Fixed — `add_polarized_source("rhcp")` radiates a circular wave (#3661)

- `"rhcp"`, `"lhcp"`, `"circular"` and complex weights drove Ex and Ey in step at
  `f0`, so the wave was linear there. Each component is now your waveform times
  its weight: a complex weight shifts the carrier's phase under the same envelope.
- The hand is the IEEE hand of the wave leaving toward +z, as `polarization_sense`
  reads it: `"rhcp"` is `(1, -1j)`. The former `(1, 1j)` is `"lhcp"`.
- Your waveform is kept. A `ModulatedGaussian` was replaced by a `GaussianPulse` for
  real weights, and a `CustomWaveform` stopped with an `AttributeError`.
- Without a waveform, a complex weight gets a `ModulatedGaussian` of bandwidth 0.5
  instead of 0.8, so Ex and Ey stay in quadrature down to a third of its centre.
- Refused: a complex weight on a waveform without a carrier, and a third weight.

### Fixed — The exported openEMS script keeps metal that sits on a mesh line (#3658)

- Mesh lines were written as `index × dx`, or as a port's own coordinate where a port
  sits, and box and cylinder corners as declared. At some cell sizes these differ in the
  last digit, and an openEMS build that compares coordinates exactly then drops the metal
  on that line: the whole ground plane in one exported microstrip line. A corner within
  rounding (1e-9 of a cell) of a line of the finished mesh now takes that line's value,
  for shapes and for ports. Every other corner stays as declared.

### Fixed — preflight says what the absorber holds of a body that crosses its face (#3651)

- `geometry_in_absorber` no longer says "geometry inside the absorber is physically meaningless".
  It says that the layers do not hold the body as drawn: they continue the material of the boundary
  nodes outward, so a solid body that fills those nodes goes on beyond the face. A PEC wire, a curved
  shape, a dispersive or Kerr material or a conductor that a port ends on can differ from that.

### Fixed — `kottke_pec` holds zero-radius PEC wires and pinned sheets on their own edges, as without smoothing (#3650)

- `compute_waveguide_s_matrix(subpixel_smoothing="kottke_pec")` solved the guide without the sheets declared by `add_pinned_sheet`, and held a zero-radius
  PEC `PolylineWire` only at the nodes that float rounding kept in its mask, so a post had gaps. The S-parameters were wrong with no warning.
- In every kind of run the same rounding closed the E edge past the wire's end and the transverse edges at some of its nodes, so a dipole's feed gap could
  become one cell shorter.
- Metal declared in the guides passed as `port_reference_sims` is not part of this change.
- Models without thin PEC metal are unchanged.

### Fixed — A closed-box plane wave refuses material placed outside its total-field box (#3646)

- `add_tfsf_source(closed_box=True)` now refuses a material, pole medium, sheet, PEC,
  lumped RLC element or design region that lies wholly outside the total-field box, in
  the scattered-field margin or the CPML. The stored field there is the scattered field
  only, so the incident wave never lit such an object: a 6 mm cube of εr 4 in the margin
  changed a probe 90 dB less than the same cube inside the box.
- `run()` and `forward()` both refuse it and name the object and the side: before the
  first step for concrete values, and from inside the run for traced ones.

### Fixed — ring-down identification: a weak channel carrying another channel's rounding no longer fills the pencil (#3645)

- `run(ringdown=)`, `forward(ringdown=)` and `rfx.ringdown.identify` scaled every channel to unit RMS before the
  pencil. A weak channel that carries the float32 rounding of stronger channels (a far-field channel in a pattern
  null, a sum that cancels) then put its noise above the rank cut. On a two-mode synthetic record with four such
  channels, the shortest window that places the dominant pole within 1e-2 half-bandwidths grew from 0.10 ns to
  0.40 ns, and shorter windows moved that pole by up to two half-bandwidths.
- Such a channel is now scaled down toward the noise of the channels kept at unit RMS, by a rule under which no
  divisor jumps as any channel's noise changes. Its own modes stay while they stand clear of its noise by more than
  the rank cut's ratio, as the synthetic's weak 4.42 GHz mode does. Records where no channel's noise reaches the cut
  keep unit RMS exactly, so their poles do not change, and single-channel extraction (`matrix_pencil`,
  `find_resonances`) is unchanged.

### Fixed — preflight no longer reports a body face a rounding residue past the domain face as geometry in the CPML (#3644)

- `geometry_in_absorber` now compares a face with the absorber boundary within `node_tie_tol`, the band in which the rasterizer takes a face as on its node. A substrate whose extent is computed as a sum, such as `1 * 1e-3 + 36 * 1e-3` on a 37 mm domain, no longer warns. An overshoot beyond the band (1.8e-8 m on a 0.5 mm cell at 37 mm) warns as before.

### Added — edge_aware_profile keeps a declared run of equal cells whole (#3643)

- Pass `uniform_blocks=[(lo, hi, cell)]` in metres to `edge_aware_profile`, or `{"y": [(lo, hi, cell)]}` per axis to `edge_aware_profiles`, to keep a wire port's four equal cells whole next to a sheet edge.
- A block that cannot stay whole raises `EdgeAwareProfileRefusal` naming the block and the constraint it conflicts with; blocks cannot be combined with `min_cell`.
- Without blocks every profile is unchanged.

### Fixed — preflight no longer calls a node-aligned one-cell body on a graded axis thinner than one cell (#3642)

On a graded axis, a dielectric body whose faces lie on nodes and that spans exactly one cell no longer gets the "below 1 cell resolution" warning. The body's faces are now compared with the summed node coordinates within their rounding, so the cell outside the body is no longer counted. The thickness comparison also has a relative tolerance. A body truly thinner than its cell still warns, with its true cell count.

### Fixed — Subpixel smoothing refuses a dielectric shape it cannot place (#3633)

- `True`, `"kottke_pec"` and `"full_tensor"` now refuse a dielectric shape with no signed
  distance function: `MeshShape`, `Via`, `PolylineWire`, `CurvedPatch` or a custom shape.
  Smoothing has no surface for such a body. It was drawn as a cell staircase, half a cell
  off on each E component, with no warning.
- On a triangulated sphere of εr 2.5 that moved the monostatic RCS from 0.41 dB below Mie
  to 0.88 dB above it.
- Use `subpixel_smoothing=False` for such a scene, or declare the body as a `Box`,
  `Sphere` or `Cylinder`.

### Fixed — Check field dimensions before drawing slices (#3628)

- `save_screenshot` and the Matplotlib backend of `plot_field_3d` now
  reject fields whose shape differs from the grid. One extra sample could
  move a central slice by a grid interval. Mismatched three-dimensional
  arrays now raise `ValueError` before drawing the field.

### Fixed — Check field layouts before writing VTK files (#3626)

- `save_field_vtk` now raises `ValueError` before writing if a component
  has a different shape from the grid. Flat vectors with one value per
  point in VTK order (x varying fastest) remain supported.

### Fixed — Preserve PNGs and close screenshot figures on export errors (#3622)

- `save_screenshot` closes the geometry figure it receives even when a
  component, overlay or save fails. It publishes the PNG only after saving
  succeeds. The destination directory must be writable.

### Fixed — Keep field VTK files intact on export failure (#3620)

- `save_field_vtk` publishes the file after the ASCII or PyVista writer
  finishes. A component or writer error leaves earlier files intact and new
  paths absent. The destination directory must be writable.

### Changed — The lumped source builder declares its port type (#3618)

- The port argument of `make_port_source` now names `LumpedPort`.
  Call syntax, material stamping and waveform values are unchanged.

### Fixed — Interrupted radiation pattern exports preserve earlier CSV files (#3613)

- `export_radiation_pattern` now replaces the destination only after the CSV
  write succeeds. A failed write leaves an existing file intact or a new
  path absent. The destination directory must be writable.

### Fixed — MeshShape public query types (#3610)

- Type checkers accept file paths as strings or Path objects and masks on
  uniform and graded grids. Projection results describe two single-use
  iterators of interval lists and two edge coverage arrays.
- Runtime type inspection needs the type-only names in scope.
  CAD dependencies still load only when requested.

### Added — `Simulation.add_energy_windows` accumulates weighted stored energy and per-label Ohmic loss over step windows in one run (#3607)

- Declare `(start, stop, weights)` windows and loss labels; `run()` and
  `forward()` both return `result.energy_windows[name]` with `stored` (one sum
  per window, joules) and `loss[label]` (one Ex, Ey, Ez row per window, watts).
- A loss label is a placed material name or a DC film as `thin_conductor[i]`.
- One fixed-length solve replaces dense field snapshots or one solve per window.
- `topology_optimize()` refuses a model that declares energy windows, because its
  objective would read them over the design; use `run()` or `forward()`.

### Fixed — Geometry JSON keeps both corners from one bounds call (#3604)

- Each geometry entry reads and calls `bounding_box` once. Changing bounds
  no longer combine corners from different calls.
- An error reading a declared method now leaves the destination untouched.
  Shapes without the method still export a null bounding box.

### Fixed — Graded grid accessors describe traced values (#3603)

- `NonUniformGrid` now annotates axis names and integer indices consistently
  with `Grid`. Cell widths, dual spacings, node coordinates and face widths
  include JAX arrays in their return types when tracing a profile.
- `shape` and `axis_pads` expose their three integer entries to type checkers.

### Fixed — Sweep exports reject incomplete S-parameter data (#3602)

- `export_training_data` previously omitted all spectra if one sample lacked
  S-parameters. It now raises `ValueError` before writing. Supply S-parameters
  for every sample or omit them from all samples.

### Fixed — OrientedBox bounds and mask types (#3601)

- `OrientedBox.mask` now accepts a graded grid in type checks. Bounds describe
  two three-coordinate corners and coordinate masks accept concrete sequences,
  NumPy arrays and JAX arrays. The sampling convention is unchanged.

### Fixed — Mesh bounds require two three-coordinate corners (#3600)

- `MeshShape.bounding_box()` now raises `ValueError` naming `MeshShape.bounds`
  for malformed corner dimensions. Previously a two- or four-coordinate
  corner could reach a mask reader before failing. Valid bounds are unchanged.

### Fixed — Graded grids in geometry mask annotations (#3596)

- Type checkers now accept both `Grid` and `NonUniformGrid` when calling
  `mask` on `Cylinder`, `Sphere` and `PolylineWire`. Mask values are unchanged.
- When inspecting these methods with `typing.get_type_hints`, pass
  `localns={"NonUniformGrid": rfx.NonUniformGrid}` to resolve the type-only import.

### Fixed — Preserve NTFF surface and port V/I files on failed NPZ writes (#3586)

- Both replay writers now replace the requested file only after the archive closes successfully. Failed saves preserve an older file or leave a new path absent, including when NumPy adds the .npz extension.

### Fixed — Reject unpaired sweep samples before saving training data (#3577)

- NPZ export now raises `ValueError` before writing if the output has no
  sample axis or the number of samples differs from the parameter count.
  Previously, two output samples could be saved with only one input row.

### Fixed — `forward(rlc_values_override=...)` refuses entries it would not apply (#3571)

- An element index no `add_lumped_rlc` element has, a key other than `"R"`, `"L"` and `"C"`,
  and a value for a component the element was declared without (an `"L"` override on an
  element with `L=0`) used to leave the run unchanged and give a zero gradient. They are now
  refused before stepping. `"R"` stays accepted on a series element with two or more
  components, whose solve reads it even when declared 0.
- A concrete override that is negative or non-finite is refused too, and so is zero, which
  would remove a component the element was declared with (zero `"R"` stays accepted on
  that series element).

### Fixed — Result exports report failed field reads (#3570)

- Optimization files, experiment reports and simulation datasets read each
  selected result property once. A failed property no longer silently drops
  a field or substitutes a different history or time step.

### Fixed — Preserve the frequency labels of sweep results (#3569)

- Training data export now rejects conflicting frequency vectors before writing
  the NPZ file. Previously, the last vector could relabel earlier samples.
  Stacked S-parameters accept matching vectors or no vectors at all.

### Fixed — Far-field phase memory now respects the budget on phi cuts (#3558)

- `compute_far_field_jax` batches directions and, when needed, frequency bins.
  With a 1 MB phase budget, a 360-point phi cut over eight bins used 1.77 MB
  of CPU XLA temporary memory, down from 11.03 MB and equal to the theta cut.
- `scattering_response` transforms only the requested NTFF bins. Selecting one
  of eight bins on a test cut reduced CPU XLA temporary memory from 2.86 MB
  to 0.49 MB, the same as a single-bin record.

### Fixed — Scene export reads shape bounds once (#3550)

- A declared bounding box that raises `AttributeError` during lookup now
  reports the error in the scene. Shapes without bounds still report null.

### Fixed — A short waveguide incident table retains a finite pulse in float16 (#3546)

- With a one-entry incident table the clock now uses at least float32.
  At the first sample of a 10 GHz TE10 pulse, all 144 aperture Ez values
  and their amplitude derivatives are finite. Previously all 144 were NaN.

### Fixed — CurvedPatch and Via expose types for bounds and masks (#3544)

- Shape queries describe NumPy and JAX coordinates and both uniform and graded grids. The Box mask also accepts both grid types in its annotation. No geometry, sampling or construction rules changed.

### Fixed — Grid now declares its six per-face padding depths for type checkers (#3543)

- The lower and upper pad counts on each axis are integers. They still come from the realized boundary depths, with no new default values.

### Fixed — PolylineWire bounds require three coordinates per point (#3542)

- `PolylineWire.bounding_box()` raises a `ValueError` naming `PolylineWire.points` for malformed point dimensions. Valid wires retain their two three-coordinate corners.

### Fixed — Public grid and shape methods now report their parameter and return types (#3541)

- Completed annotations on Grid, Box, Cylinder and Sphere, and typed the PolylineWire coordinate mask. Argument order, defaults, grid indices and shape masks are unchanged.

### Fixed — Touchstone layout comments must agree on port order (#3539)

- Automatic readers reject unknown or conflicting `rfx layout:` markers that
  could swap receiver and driven ports. An explicit layout still overrides them.
- The writer checks comment markers before opening the destination. Equivalent
  layout aliases keep their spelling in the file.

### Fixed — Port validation reports failed property reads (#3538)

- S-matrix normalization reads each selected attribute once. A declared
  property raising `AttributeError` now causes a schema error instead of
  silently selecting an alias or default. Missing and `None` fields still
  allow fallback, and explicit inputs still bypass the corresponding reads.

### Fixed — V/I replay rejects duplicate driven ports (#3534)

- Repeated entries in `driven_port_indices` now raise `ValueError` before two
  records can write the same S-matrix column. Unique subsets and reordered
  drives keep their previous results.

### Fixed — Ambiguous material CSV columns are rejected (#3533)

- `load_material_csv` raises `ValueError` naming a repeated header used for
  frequency, real permittivity or the selected loss data. Previously the last
  value silently won. Duplicate unused columns remain allowed.

### Fixed — Worst-case MMA warnings identify the calling script (#3530)

- When the largest objective entry becomes zero or negative, the warning now
  points to the line that called `rfx.minimize`. The reported iteration and
  optimization results are unchanged.

### Fixed — Failed waveform DC checks point to the calling script (#3527)

- On uniform and graded grids, the warning now identifies the line that called
  `Simulation.run(until_decay=...)` when the waveform DC check failed.
  The warning category, original error and simulation results are unchanged.

### Changed — Wire port measurements expose their input types (#3526)

- Voltage and current helpers now describe the field state, uniform or graded grid
  and optional PEC edge masks. Wire S-parameter extraction names the material
  array type. Arguments, defaults and computed values are unchanged.

### Fixed — Dielectric faces on Yee sample planes preserve mirror symmetry in both smoothers. (#3521)

- For a symmetric eps_r 11.7 slab with a through-hole, mirror differences
  fell from 60 Ex and 112 Ez edges to zero for `full_tensor`. For `True`,
  36 Ex differences with faces on node planes and 24 Ez differences with faces on cell-centre planes
  fell to zero. In 2.3.1 this holds where the face's coordinate equals the plane to the last digit, and an
  intersecting cylinder wall that passes through grid nodes stays asymmetric (#3641).
  Under tracing, a face is on or off a sample plane at the coordinate JAX holds (float32 unless x64 is on).
- At a graded face between eps_r 2 and 10 with widths 0.75h and 1.25h,
  tangential eps_r stays continuous at 6 for `True` and 7 for `full_tensor`.
- Under a covering layer, splitting the dielectric leaves Ex eps_r at 3.636
  and its permittivity slope at 0.826. A 2-to-6 transition gives 4.706.
- A face on a sample plane gets its full shape derivative even when the distance rounds to zero.

### Fixed — Reject failed signature property reads in memory certificates (#3515)

- A failed shape or weak_type property can no longer produce a valid certificate by looking absent. Both requested and compiled input signatures retain the failure reason. Genuinely optional attributes may still be omitted.

### Fixed — Reject conflicting Touchstone counts (#3514)

- Both readers reject conflicting port or frequency counts in either order. A later count matching the data previously hid a contradictory declaration. Numerically equal repetitions remain valid.

### Fixed — Reject unknown Touchstone options (#3512)

- Both Touchstone readers now reject explicit unsupported tokens such as THz or RX. Previously, a frequency of 1 THz could be read as 1 GHz. Omitted options keep their defaults.

### Fixed — Preserve dataset and JSON files on failed exports (#3510)

- Failed HDF5 and CSV dataset saves, geometry JSON exports and experiment reports now leave the previous file intact or a new destination absent. CSV compression still follows the requested filename.

### Fixed — smoothing setup no longer holds the whole grid in host float64 (#3509)

- `subpixel_smoothing="full_tensor"` and `True` build their host operands in
  x-slabs. On a 1.44 M-point slab with 25 holes, setup peak RSS falls from
  5.79 GB to 1.14 GB (`full_tensor`) and from 5.17 GB to 1.00 GB (`True`).
- Every realized operand and fill report is unchanged, byte for byte.

### Fixed — unreadable compiled scope metadata invalidates an AD memory certificate (#3503)

- A declared scope property that raises `AttributeError` now produces
  `scope_mismatch` even if another scope alias matches. Missing and `None`
  values still allow the next alias.

### Fixed — Preserve existing checkpoints on failed saves (#3502)

- Saving state, snapshots or materials now replaces the destination only after the complete HDF5 file closes. A failed write leaves the previous file intact or a new path absent.

### Fixed — the support matrix no longer lists graded meshes as refused by the lumped/wire S scan (#3501)

- `run(compute_s_params=True)` and `compute_lumped_wire_s_matrix_via_scan` on
  a graded mesh (`dx_profile`, `dy_profile` or `dz_profile`) return S on one
  device with an explicit `n_steps`, and already did before this change. The admission table and
  the support matrix said the scan refused them. No computed result changes.

### Fixed — Release simulations referenced by source callbacks (#3488)

- A callback referring to its own simulation no longer keeps the model alive through the saved geometry record after the caller drops it. Live models retain their solved rows for diagnostic rebuilds.

### Fixed — A timeout while reading the host mapping limit reaches the caller (#3485)

- If reading `vm.max_map_count` times out, the next solve retries the check.
  Missing or malformed limits remain silent and a low limit still warns
  at most once per process.

### Fixed — the low-level graded entries refuse a uniform Grid by name (#3481)

- `rfx.run_nonuniform` and `rfx.nonuniform.run_nonuniform_until_decay` implement
  only the graded update. Given a uniform `Grid` they failed inside their setup
  with `AttributeError: 'Grid' object has no attribute 'inv_dx_h'`; no step ran
  and no number was returned. Each now refuses a grid without per-cell widths by
  name before any setup and names `rfx.run`, `rfx.run_until_decay` or
  `Simulation` instead.

### Fixed — Avoid copying inspection data for terminal reports (#3476)

- After geometry inspection, terminal readback skips the retained inspection arrays it would discard. Both execution modes keep the caller's geometry available for reuse.

### Fixed — the low-level uniform-grid entries refuse a non-uniform grid instead of stepping it (#3475)

- `rfx.run`, `rfx.run_until_decay`, the waveguide extractors in
  `rfx.measurement.waveguide_s`, `extract_s_matrix` and `extract_s_matrix_wire`
  accepted a `NonUniformGrid` and stepped it with the uniform update (scalar
  `dx`). With a 3×3×3-cell σ = 1e7 S/m stamp on a z-graded grid, `rfx.run` reached
  max |E| 2.6e23 after 800 steps against 3.1e-5 on a flat profile; in a separate
  unstamped 200-step run, `extract_s_matrix_wire` read |S21| 0.0116 against 0.0030.
  `run_until_decay`'s default monitor, and both eager extractors without `n_steps`,
  failed with an `AttributeError`. Each now refuses a non-uniform grid by name
  before any field step; `Simulation.run()` and `forward()` are unchanged. Report: #3475.

### Fixed — Batch resume preserves completed work on a read timeout (#3474)

- If checking a saved artifact times out, batch resume now raises the original timeout before rerunning the case or replacing its files. This applies in both error handling modes.

### Changed — `compute_floquet_s_params` says beside its S that the record end cannot be judged (#3461)

- Its result carries `tail_status = "cannot judge"` and `tail_reason`. The helper reads accumulated DFT planes,
  which hold no time record, so no poles after the source ends can be identified and the record-end tail cannot
  be bounded. Its S11 and S21 are unchanged; they now never come back without that statement.
- The two entries are Python strings: a function under `jax.jit` or `jax.vmap` returns only the numeric entries.

### Changed — `gradient_record_length_witness` judges each parameter leaf as well as the whole gradient (#3459)

- Per frequency bin, `worst` is the larger of each leaf's largest element change over that leaf's largest
  gradient (floored at `floor_frac`, default 1e-3, of the bin's largest gradient; `leaf_rel_by_bin`) and the
  whole-vector `‖g_long − g‖ / ‖g_long‖` (`rel_by_bin`); `worst_form` says which decided.
- A change on one element of N comparable ones used to read about 1/√N of its size: one element of a
  1000-element leaf moving 5 % read 0.16 % and passed a 1 % bar; it now reads 4.8 % and fails.
- A non-finite gradient fails with `worst = nan`.
- The record ratio `ceil(factor * n_steps) / n_steps` must lie in 1.5–2, or the call raises `ValueError`.

### Fixed — AD memory certificates propagate interrupted dimension reads (#3457)

- A timeout while iterating an array shape or converting a dimension to an integer
  now reaches the caller of `ad_memory_compiled_certificate`. Invalid dimensions
  still produce the existing incomplete or mismatched scope report.

### Fixed — Compiled AD memory estimates propagate device statistics timeouts (#3447)

- `estimate_ad_memory(compiled=True)` now propagates the original `TimeoutError`
  when reading device memory statistics before or after compilation. Missing
  or invalid byte counts still raise `ADMemoryUnavailable`.

### Fixed — graded subpixel smoothing propagates mask timeouts (#3446)

- `run()` and `forward()` now propagate `TimeoutError` when sampling a material
  mask on a graded mesh. Other sampling failures still identify the affected shape.

### Fixed — AD memory reports propagate forward trace timeouts (#3444)

- `estimate_ad_memory()` and `explain_ad_memory()` now propagate the original
  `TimeoutError` when tracing the forward carry times out. Other trace failures
  still report `ADMemoryUnavailable` with the original cause.

### Fixed — SDF export propagates timeouts during mask evaluation (#3443)

- `export_geometry_sdf` now propagates `TimeoutError` when reading a shape mask or
  converting it to an array. Other mask failures still identify the affected geometry.

### Fixed — AD memory reports propagate metadata timeouts (#3440)

- A timeout from a context object's `to_json()` now reaches the caller of
  `ad_memory_preflight()` or `ad_memory_compiled_certificate()`, including
  through nested dictionaries and lists. Invalid JSON still raises a
  preflight `TypeError` or yields an incomplete certificate scope.

### Changed — `echo_delay_bound(sim=)` is refused inside `jax.jit`; a NaN bound never passes a record (#3439)

- `echo_delay_bound(grid, sim=sim)` reads a concrete declaration on the host.
  Called inside `jax.jit` it now raises `NotImplementedError`, whatever JAX's
  constant-folding setting, and names `Result.settling_echo_bound`, which
  `run()` and `forward()` attach. The low-level `materials=` form is unchanged.
- `with_echo_bound` judges a record whose bound is NaN as undetermined, with
  the reason "echo delay bound is NaN", instead of passing or failing it.

### Fixed — `echo_delay_bound(sim=)` gives a bound for scenes with PEC sheets and wires (#3439)

- A scene with a zero-thickness PEC sheet or a PEC wire was refused ("passed no
  pec_sheets"). It now gets a τ_max at or above the `settling_echo_bound` of
  every `run()` and `forward()` of the declaration on the same grid: eager or
  under `jax.jit` with only material values traced, with or without
  `subpixel_smoothing`, on a uniform or graded mesh. With a port, lumped RLC
  element, dispersive medium, or a smoothing shape whose eps_r is not a positive
  number, it is refused by name, pointing to `Result.settling_echo_bound`.
- Without sheets or wires the inputs are unchanged; the delay 2D/(c·g) is now
  formed in float64 on the host, so τ_max moves by a few float32 ULP and eager
  and compiled programs return one value.

### Fixed — Preserve timeouts when reading line-port frequencies (#3438)

- Microstrip and coaxial frequency reads now propagate the original `TimeoutError`.
  Previously these interruptions were reported as non-concrete frequencies.

### Fixed — Preflight propagates timeouts while identifying affected objects and regions (#3425)

- A timeout while attaching a subject or grid region now raises `TimeoutError`
  instead of returning an incomplete finding. Other annotation failures still
  preserve the finding's code, severity and message.

### Fixed — `rfx-diagnose` distinguishes broken optional imports from missing packages (#3423)

- A missing dependency or another import error now produces a warning with the
  cause. Only a missing optional package gets the installation hint.
  Optional failures still leave the exit code unchanged.

### Fixed — Fidelity reports distinguish missing bounds from a failed read (#3422)

- If a shape supplies the wrong number of corners, `fidelity_report()` now
  names the entity and reports the expected pair. A timeout while reading
  the bounds propagates. Shapes without bounds keep their existing finding.

### Fixed — Graded multi-device runs reject mismatched S-parameter record lengths (#3400)

- With a lumped port, requesting 140 steps for S11 on a 70-step run silently
  used 70 steps and shifted the reflection magnitude by up to 1.20 dB in the
  reported example. Set `n_steps` to the desired record length and omit
  `s_param_n_steps` or set it to the same value.

### Fixed — a continuous drive can no longer hide an unreadable drive in a decay run (#3398)

- When inferring the drive end, `run_until_decay` now raises `ValueError` naming the bad drive in either order.
  Previously, a continuous drive listed first could let a single NaN in a second source spoil four of six probe samples.
- Valid continuous drives still keep the run going to the step limit.

### Fixed — graded Lorentz fields agree across Arm CPU device counts (#3394)

- On a graded Lorentz box with float32 fields and JAX x64 enabled, splitting
  the grid across two CPU devices moved the 300-step Ez trace by up to
  1.03e-5 of its peak. The traces now match on the affected Arm CPU.
  Default precision and the material update are unchanged.

### Changed — `validate_port_smatrix` checks simultaneous port drives (#3369)

- A largest singular value above `passivity_limit + passivity_tol` now triggers
  `passivity_violation` at the worst frequency index. A two-port matrix with
  all entries 0.6 fails with `max_singular_value` 1.2 despite column power 0.72.
  Use `check_passivity=False` to skip this check and compare `max_column_power`
  with your previous power limit.

### Fixed — Fresnel illumination and Floquet scan angles (#3367)

- `extract_fresnel_from_planes` ignores cells below 1e-12 of peak incident power.
  With 60% dark cells and a magnitude ratio of 0.3 elsewhere, the default
  estimate rises from 0.0 to 0.3. An empty band or dark plane raises `ValueError`.
- `inject_floquet_source` raises `NotImplementedError` for nonzero `theta_deg`
  or `phi_deg`. Set both to zero for a uniform pulse. Simulation ports are unchanged.

### Added — Optional minimum cell width for edge-aware profiles (#3362)

Pass `min_cell` in metres to bound the smallest cell and keep the end cells pinned. Each displaced sheet edge produces a configuration warning and an entry in `demoted_edges`. Omitting the bound preserves the original profiles.

### Fixed — Preserve snapshot intervals and Richardson errors for small metrics (#3355)

- `load_snapshots` returns the saved snapshot interval even when the file
  contains a grid. An interval of five grid steps now loads as five steps.
  Files with only a grid step still return that step.
- `convergence_study` now detects flat samples relative to the metric scale.
  Scaling a cubic metric by `1e-35` preserves its fitted order of 3 and
  its 12.5% finest-grid relative error, previously reported as zero.

### Fixed — Graded `forward()` warns on NaN or Inf (#3352)

- Single-device and distributed solves now emit one `AccuracyWarning` when
  probe samples or measured S-parameters contain NaN or Inf in eager execution.
  The returned arrays are unchanged.

### Fixed — Run installation diagnostics without JAX (#3348)

- Use `python -m _rfx_diagnose` or `rfx-diagnose` to check an installation.
  Both commands report a missing or unsupported JAX and exit with status 1
  without a traceback.
- The documentation scan now fails if grep cannot read a scan target.

### Fixed — Ring-down identification checks both residue fits in forward() (#3335)

- For the same decimated window, `run()` and `forward()` now check the
  original and filtered fits against the memory limit at the joint pole count.
  A 900-sample, two-channel window decimated by two can need 27.74 MB for
  the filtered fit even when the original fit needs only 22.69 MB.
  Both paths now refuse that fit at a 24.03 MB limit.

### Fixed — graded Debye-only polarization uses the same precision on one and two CPUs (#3334)

- With JAX x64 enabled, splitting a float32 graded Debye box across two CPUs
  widened the polarization decay product. The probe difference reached
  6.75e-6 of the one-device peak over 300 steps. Both records now agree
  exactly on that case. Mixed Debye and Lorentz updates are unchanged. Float64 polarization keeps its precision.

### Changed — coaxial ports lay out their line from physical decay lengths on the realized grid, not fixed cell counts (#3326)

- The measurement planes start where the TE11 and TE21 evanescent modes from the feed have decayed to the port's
  `layout_tolerance` (default 1e-2), computed from the realized cell sizes; one rounding rule maps lengths to grid
  indices on uniform and graded meshes.
- Every calculator feed is shielded at the feed end, so the line seen by the extractor is closed.
- A frequency bin where the line's wave does not propagate is refused: its gamma and fit residual are NaN, and the
  calculators' keyword `layout_tolerance` must agree with the port declaration or the call is refused.
- Fill-only permittivity scaling ignores the shield cap’s PEC cells when checking uniformity;
  non-uniform dielectric fill is still refused.
- At or above 60% of `freq_max`, a port's `freq_min` now starts a default sweep through `freq_max`
  in both line calculators. Previously the 11 default bins could coincide or fall below the port band.

### Added — Lumped and wire S-matrix scans include conductor loss on one device (#3324)

- Uniform and graded per-drive scans now accept `add_wall_loss(...)` on PEC
  solids and faces, including multi-port runs. A single wire port on a uniform
  mesh already used the main record. Scans with `devices=` still refuse wall loss.
- Surface resistance stays fixed at `f0`. For concrete positive frequencies and
  fixed `f0`, `wall_loss_band_centre_rs` reports the ratio to the conductor's
  frequency-dependent resistance at both ends of the read band.

### Fixed — float32 pole storage in eager S matrices and material fitting with JAX x64 enabled (#3320)

- `extract_s_matrix`, `extract_s_matrix_wire` and `differentiable_material_fit` now keep Debye and Lorentz polarization in float32 alongside float32 fields. On a PEC box with one pole block, the largest absolute changes were 6.14e-8 in lumped reflection, 5.96e-8 in the two-wire matrix and 7.75e-7 in the normalized fit spectrum.
- With x64 off the same outputs were bit-identical. Refs #3282.

### Fixed — the current-source docstrings give the waveform in A·m, not amperes (#3315)

- `help()` on `rfx.model.source_coefficients.current_source_samples` and `make_current_source` said the waveform is a
  current in amperes; the code divides it by the cell volume, so it is a current moment in A·m, as the docs and
  `rfx/api/_source_semantics.py` already say. A reader who set the waveform to a current in amperes
  drove a source smaller by the element length.
  No result changes.

### Fixed — growth judge refused negligible unresolved poles under a long decay horizon (#3309)

- `judge_growing_poles` (settling check, record-end witness, probe channels, every
  solver path) no longer returns "cannot judge" just because the band condition
  `(1 + unit_tol)^(2H/D) <= 2` fails. It now bounds each unresolved or growing
  pole's tail through 2H for every rate within the resolution edge of
  zero or the fitted rate and gives up only when that bound exceeds 1e-2 or is non-finite.
  In a synthetic record with a slow resolved pole (H = 1.5e6 to 3.1e6 steps) and a
  1e-4 unresolved pair, 23 of 76 cases went from "cannot judge" (NaN settling, no
  far field) to pass. The pair's growth-inclusive share is at most 2.1e-6.
- New field `GrowingPoleJudgement.edge_share_per_bin` reports that bound.
- Each undamped tone reports its limiting bound even when growth prevents a verdict.

### Changed — pr-tests marks each pull-request head run full or reduced (#3308)

- The `changes` job sets the commit status `pr-tests-scope` (`full` or `reduced`) on the pull-request head, so the merge train lands a pull request alone only on a full fast-suite run and sends a reduced one to a batch.

### Fixed — with JAX x64 on, `compute_waveguide_s_matrix()` keeps the Debye/Lorentz carry float32 under `precision="float32"` and `"mixed"` (#3307)

- The waveguide S-matrix solve allocated the pole polarization carry in float64 under `jax_enable_x64` next to float32 (or float16) fields, unlike `run()`. On a two-port guide with one pole block the S-matrix moves to the float32-carry values by 2.4e-7 (Debye) and 4.6e-7 (Lorentz) of its peak at `"float32"`, and by 2.4e-3 and 1.1e-3 at `"mixed"`.
- `precision="float64"` keeps its float64 carry. Results with x64 off do not change. Same cause as #3282.

### Added — the settling witness names poles below its resolution edge (#3304)

- The ring-down settling witness reports every non-static pole its identification files as unresolved
  (|Re(s)·dt| below log1p(1e-6)/D) in a new field `undamped_poles`, rule `undamped within resolution`:
  |frequency|, decay per step, Q, height per channel (|residue| over that channel's whole-record peak) and the
  tail bound `judge_growing_poles` gave it.
- On a WR-90 guide whose εr 2.0 section traps a TE20 mode (#3288) the witness passed at −150 dB with
  `pole_contributions["non-decaying sinusoidal"]` 0.0 and no word of the Q ≈ 5e8 tone at 11.02 GHz that
  makes the permittivity gradient drift with record length; it now lists that tone.
- Labelling only: status, dB, verdicts and tail models are unchanged.

### Changed — waveguide absorber-depth advisory counts graded cells, not guide wavelengths (#3301)

- `compute_waveguide_s_matrix` now warns when an absorbing face on a port's
  propagation axis has fewer than 8 graded cells. Before, it warned below half
  a guide wavelength, which asked for many times the depth needed: in WR-90 at
  7-12 GHz, at 8 cells the absorber's reflection stayed below -48 dB on every
  counted bin of three meshes (lambda0/20 to /40) and two fills, and a depth in
  guide wavelengths did not carry across meshes. The warning says when the
  band (judged against the port's own fill), the fill, the mesh or the port's
  modes lie outside that measured range. The separate band-centre warning on the `port_reference_sims`
  path is removed; the same advisory now covers it. Still an advisory: nothing
  is refused and no default changes.

### Changed — pull requests that change only non-code paths can run fewer contract tests (#3297)

- CI selects contract files that read changed paths using measured reads and literal paths. New and modified contracts always run.
- Without a usable map all contracts run. Merge batches keep the full suite.

### Changed — `fidelity_report` moves three statement runs into private helpers; its report is unchanged (#3295)

- `fidelity_report` goes from 652 to 449 lines. Its domain per-axis loop, entity per-axis comparison and realized-conductor material block move unchanged into private helpers in `rfx/fidelity.py`.
- The returned report, printed text and warnings are byte-identical on every captured scene. No signature, message or public name changes.

### Fixed — `fidelity_report(sim, print_report=True)` no longer raises `KeyError: 'remedy'` on a non-Box sheet's area finding (#3292)

- When a non-Box zero-thickness sheet's realized area misses its drawn area by more than the tolerance, the finding now carries a remedy, and the printed report completes instead of stopping at that entity.

### Fixed — with JAX x64 on, the Debye/Lorentz carry no longer turns float64 under `precision="float32"` (#3282)

- Uniform `forward()` allocated the pole polarization carry in float64 under `jax_enable_x64` while `run()` kept float32, so the two entries gave different fields on a dispersive scene (3.8e-6 of the probe peak for one Debye pole, 6.6e-6 for one Lorentz pole). They are now bit-identical.
- The two multi-device paths did the same on both entries, so a dispersive run on several devices did not use the single-device float32 carry. They now allocate float32.
- `precision="float64"` keeps its float64 carry. Results with x64 off do not change.

### Added — traced face-centre NTFF metrics (#3270)

Single-device face-centre NTFF on fixed-topology graded meshes with pinned `dt` preserves traced cell areas, sample positions and normal collocation weights. Radiated power and directivity support JAX post-processing. Traced node-collocated, multi-device and subgridded NTFF remain refused; NumPy-only pattern and gain helpers on traced inputs raise `ntff:numpy-postprocessing`. Surface export requires a concrete profile and face DFT; traced inputs receive a named `ntff-surface` refusal.

### Fixed — an NTFF box on a traced graded axis is refused by name where it is not supported (#3270)

A node-collocated, multi-device or subgridded NTFF box now raises `TracedStructureRefusal` named `ntff:traced-graded-axis` before stepping when any graded axis has traced cell widths, even away from its faces. Face-centre boxes on one device are supported (entry above). S-parameter gradients on the traced mesh and the far field on a concrete profile remain supported.

### Changed — the repository no longer carries the project's internal design notes, investigation scripts and research folders (#3237)

- `docs/design_notes/`, `scripts/diagnostics/` and `validation/research/` are gone from the source tree. Nothing a user imports or runs depended on them.
- Eleven preflight, refusal and emitter messages that named a note or script path now state their rule without the path; the rule and its numbers are unchanged.
- The thirteen preflight, refusal and report messages that say "lattice ownership contract" now name `docs/public/model/conductors.mdx`, whose section "How conductors land on the lattice" states it and now uses that name.

### Added — `scattering_response`: the complex far-field scattering amplitude of a closed TF/SF box for any incidence, with its permittivity derivative (#3235)

- `rfx.scattering_response(sim, result, theta, phi, phase_reference)` reads a closed-box `run()` or `forward()` result (the same numbers from both) and returns F_θ, F_φ with E_s = E_inc(x0) F e^{−jkR}/R, where E_inc(x0) is the incident field measured at the phase reference, plus the realized incidence direction, polarisation basis, incident vector and cross-polar residual. Before, a phase-referenced amplitude existed only at normal +x incidence on the open slab with a second vacuum run (`compute_rcs(phase_reference=...)`).
- `jax.jvp` through `forward(eps_override=...)` gives dF/d(eps). On a dielectric sphere (εr 4, a = 0.5 λ) against Mie, on λ/60 away from pattern nulls: F within 0.51 dB, dF within 1.64 dB, both converging over λ/30, λ/45, λ/60.
- `measure_normal_incident_spectrum` still refuses an oblique box; its incident field at a node comes from `scattering_response`.

### Changed — the `precision` docstring states that `"float32"` promises float32 field storage only (#3225)

- With JAX's 64-bit mode on, records, accumulators and the TF/SF incident line of a float32 run follow JAX's default dtype (float64 or complex128).

### Fixed — graded grids keep declared PEC and PMC faces (#3223)

Graded grids now retain declared PEC and PMC faces and boundary depths. PMC
walls are respected by film admission, flux monitors, wall masks, and graded
single- and multi-device boundary setup. Inconsistent face declarations are
refused instead of silently selecting conflicting boundary models.

### Added — record only late snapshot frames with `SnapshotSpec.start_step` (#3222)

- `SnapshotSpec(start_step=a)` keeps global interval frames after completed step `a`; uniform and graded snapshot buffers and frame times cover only that window.
- `forward(snapshot=...)` returns the same snapshot window as `run()`. Invalid start steps and unsupported late-window paths are refused before stepping. The default `start_step=0` preserves the existing recording schedule.

### Fixed — recognize declared coaxial drives during preflight (#3219)

- Coaxial ports no longer produce a no-sources advisory; passive-only ports now do.
- Settling diagnostics identify realized coaxial and Floquet drive cells.

### Changed — nineteen more `rfx` modules have no code comments; eighteen conventions are docstring sentences (#3218)

- The 19 changed modules complete the comment sweep of `rfx.geometry`, `rfx.materials`,
  `rfx.measurement`, `rfx.model`, `rfx.probes`, `rfx.sparams` and `rfx.vmap_sweep`.
  `rfx._edge_profile_search` and 17 other scoped modules already have no comments.
  Eighteen conventions the code cannot show now stand as one docstring sentence per owner.
  Two literals whose comments gave their meaning are private named constants.
  The other ordinary comments were removed; tool directives remain.
- No refusal, message or computation in rfx changes.

### Changed — eighteen more `rfx` modules have no code comments; 22 conventions are docstring sentences (#3215)

- `rfx.api` (1 changed module), `rfx.runners` (9 changed modules), and
  `rfx.stepping` (8 changed modules) have no ordinary code comments remaining.
  The sweep adds 22 docstring sentences and 0 named constants and retains tool directives.
- No refusal, message or computation in rfx changes.

### Fixed — traced declarations retain host-check decisions or report when they cannot be judged (#3212)

- Geometry checks use declared nominal graded cells when available, and current-moment frequencies receive a named refusal when traced.

### Fixed — the multi-device pages no longer refuse surface-impedance sheets and microstrip ports that run on several devices (#3207)

- The documentation said a surface-impedance sheet (`surface_impedance_f0`) is refused on every multi-device path and a microstrip port is refused by `forward(distributed=True)`; both run there, on uniform and graded meshes. The Multi-Device page and the support matrix now carry one table of these features, with lumped RLC elements, read against the code's admission table by a documentation test.

### Fixed — every sheet conductor covers a tangential edge only when the whole edge lies inside its drawn outline (#3206)

- Cylinder, imported-mesh and custom sheets now follow the rule Box sheets already followed; two sheets drawn 0.6 mm apart on 1 mm cells stay two conductors, and point sampling no longer adds or drops edges.
- Volumes keep the cell-centre rule. Where a volume and a sheet with the same outline end on different edges (one cell at each end for an off-grid outline), preflight, run() and forward() report `volume_sheet_edge_mismatch`.
- Non-Box sheets get the same area-based size verdict as Box sheets.
- Empty traced sheets are refused, and imported mesh areas keep holes and overlaps without an extra dependency.

### Fixed — terminal readback sheet context ownership (#3202)

- `Simulation.port_terminal_readback()` and lumped-port terminal preflight now
  read surface-impedance sheet edges through `rfx.model.conductors`
  (`root.sheet_operator`, `RealizedConductors.sheet_context`, and
  `SheetConductors`) rather than calling `build_sheet_impedance_ctx` directly,
  keeping sheet context construction inside `rfx/model/conductors.py` without
  changing readback results.

### Fixed — Compensate port-spectrum accumulation in run and forward (#3198)

- `Simulation.run()` and `Simulation.forward()` retain compensation across port-spectrum scans, chunks and device-local partials, including indexed subgrid lumped spectra.
- `s_accumulator_roundoff` reports the arithmetic discrepancy between compensated live sums and the float64 sum of the same record; it may increase or decrease and is not physical accuracy.
- Eager `SParamProbe` updates, `extract_s_matrix`, `extract_s_matrix_wire`, `probe_loop`, `UniformSlabPorts.update`, `update_floquet_dft` and `update_overlap_dft` accumulate directly; `Simulation.run()` and `Simulation.forward()` use compensated accumulation.
- Measured in float32 on JAX 0.10.2 CPU: driver-vs-eager dump parity max|S_driver - S_eager| was 1.25e-7 (lumped) and 2.17e-7 (wire), both well below the 2e-3 parity bar.
- Active-case `Result.s_params` movement max|S_compensated - S_direct| was 5.96e-8 to 3.13e-7 across measured active lumped, wire, voltage-lock (uniform/graded wire/lumped), and no-RLC golden-forward cases.

### Fixed — `realized_geometry()`, `fidelity_report()`, and `preflight()` no longer allocate dense per-sheet `N * S` masks in host memory (#3196)

- Public entity masks remain NumPy arrays built on access from internal `SparsePlaneMask` storage.
- `interior_lattice_mask`, `sheet_spec_from_shape`, `SheetSpec.from_node_ranges`, `solved_sheet_span`, `conductor_width_axes`, `fidelity_report()`, and preflight sheet checks operate directly on 2-D plane footprints without expanding each sheet to the full 3-D grid.
- On a synthetic 3.27 M-cell graded box with 192 PEC sheets, peak host memory (`VmHWM`) drops from `4.89 GiB` to `0.65 GiB` for `realized_geometry()`, from `4.90 GiB` to `0.67 GiB` for `fidelity_report()`, and from `9.38 GiB` to `0.65 GiB` for `preflight()`.

### Fixed — conformal PEC no longer halves cut `Hx`/`Hy` metal areas on a PEC `Cylinder` flush with PEC/PMC domain plates (#3194)

- `build_cell_table` now continues flush or partly protruding (`< radius + 2` cells past the wall) axial end caps of a PEC `Cylinder` beyond unpadded (`pad == 0`) PEC or PMC domain wall plates before evaluating the signed distance, so cut vertical `Hx`/`Hy` faces preserve their true radial depth instead of collapsing to 50% area triangles.
- In a synthetic 16 mm × 16 mm × lz closed PEC cavity (`h = 0.5 mm`, centered `R = 1.75 mm` PEC cylinder), a flush cylinder (`height = lz`) now matches an extended cylinder (`height = lz + 10 mm`) to `0.000 MHz` (`0.000%`, `max |ΔEz| = 0.0`, `f0 = 20.848634 GHz` on both `nz = 2` and `nz = 4`), eliminating the prior `-358.8 MHz` (`-1.721%`) and `-184.6 MHz` (`-0.886%`) resonance shifts and restoring `nz = 1` support.
- Recessed cylinders with a capacitive gap (`> 1e-6` of the boundary cell) are left unchanged and never shorted to the wall plate; no script changes are required.

### Added — lumped-port terminal contact and discrete load readback (#3193)

- `Simulation.port_terminal_readback()` reads one-cell lumped-port PEC contacts,
  connectivity and discrete loads before any time steps.
- Preflight warns with `lumped.terminal_missing_contact` when a terminal lacks
  PEC contact and `lumped.terminal_contact_unavailable` when the check cannot
  establish contact. Both warnings are advisory.

### Fixed — NTFF preflight accepts integer frequencies above the int32 limit (#3175)

- With JAX x64 disabled, requesting 8,550,000,000 Hz now returns the same
  preflight report as 8.55e9 Hz. Python integer lists previously raised
  `OverflowError`, and NumPy integer arrays could give the wrong frequency
  in near-field warnings.

### Fixed — decimated ring-down completion uses the identification filter's signal and basis (#3174)

In `run(ringdown=)`, the settling check and traced `forward(ringdown=)`, kept completion, kept amplitude and non-decaying kept content now read a filtered joint fit over the guarded kept poles and every finite discarded-growing pole. Discarded-growing amplitude and finite-window content read a separate raw-window joint fit over those same poles. Both tables retain their role and window-reference provenance; a traced `forward(ringdown=)` report refits both on the host under the same rule, so it equals `run(ringdown=)`'s report exactly. The synthetic contract requires a 1000-fold tail-error reduction against the old raw completion across 12 contaminated records; this is not a physical-record accuracy claim. Factor 1 keeps its previous completion. Harminv amplitude and phase retain their current fitting window.

Traced completion includes discarded-growing pole motion, moving FIR gain and the full least-squares residue derivative. Joint capacity overflow refuses with `joint-pole-capacity`; working-precision basis rank loss, pole-derivative rank loss and non-finite evidence remain distinct failures. Conditional coefficient uncertainty and identified flags are diagnostic only.

The raw discarded-growing share is conditional on the identified joint poles. It can contain raw projection bias and does not bound unidentified modes or a missing post-window tail. A small filtered residual is not a bound on missing spectral content. Both joint objectives require memory for every active column; a memory refusal leaves the settling verdict undetermined.

Host record-end ratio witnesses retain double precision in their plain DFT and physical clock stamps. This avoids a float32 conversion amplifying cancellation near a deep null; the existing synthetic reflection-ratio contract keeps its original tolerance.

Records too short for the echo bound retain its cannot-judge reason when the two identification windows already disagree; the undetermined verdict and NaN settling dB are preserved.

### Fixed — Filled waveguide modes have zero propagation constant at the reported cutoff (#3151)

- `solve_waveguide_modes` now returns an evanescent TE10 below cutoff.
  For relative permittivity 4, the cutoff is half the vacuum cutoff
  (previously β became real at one quarter). Relative permeability 2 lowers it to
  1/√8. The mode indices account for the dielectric fill.
- Supply uniform, real, finite, positive material arrays. The scalar solver
  now raises `ValueError` for a varying permittivity or permeability.

### Added — Richardson extrapolation can report how it chose the order (#3148)

- Set `return_diagnostics=True` to unpack `estimate, order, info` from
  `richardson_extrapolation`. For values [1, 2, 1] at spacings [4, 2, 1],
  order 10 now comes with `order_source="bound"`, `monotone=False` and
  `clipped=True`. An exact tenth power can give 10 with `order_source="fit"`.
  The default two values and existing numerical bounds are unchanged.

### Fixed — HDF5 exports preserve the destination on serialization failure (#3127)

- Saving an optimization result, far field, simulation dataset or optimization
  trajectory now leaves the previous file unchanged on failure. If the path was
  absent, no partial export appears there.
- Successful saves replace the file after closing the new copy. This requires
  write access to the parent directory and space for both files during export.

## [2.3.0] - 2026-12-07

### Fixed — retain screenshot geometry and honor field amplitude thresholds (#3183)

`save_screenshot(state=...)` retains geometry, domain and port overlays on the field slice axes, including the Matplotlib 2D fallback. Previously the field figure replaced the geometry figure.

`plot_field_3d(threshold=...)` now hides amplitudes below the given fraction of the component’s absolute peak in the Matplotlib slices and PyVista volume opacity table. Previously changing the argument changed no displayed samples. This changes display only, not the simulated fields.

### Fixed — preserve realized field coordinates in VTK routes (#3182)

PyVista field display and both VTK writers now use the realized grid's axis-specific anchors, including nonuniform spacing and low-side padding. A graded 4 mm example previously exported far extents 37.5% short on x/y and 50% short on z.

Raw samples are now POINT_DATA at N common index anchors per axis, rather than CELL_DATA with N+1 synthetic coordinates; periodic axes have no extra closing node. External readers must use `point_data` instead of `cell_data` and N dimensions instead of N+1. This does not interpolate or collocate staggered Yee components, or change simulated field values.

### Fixed — Batch resume tracks case artifacts despite root name collisions (#3172)

- `run_batch_with_manifest` now binds case-local artifacts ahead of root
  namesakes. On resume, a case whose own artifact changed could previously
  be skipped instead of rerun when a same-named file existed at the output root.
- Check affected manifests for an artifact path without its case-folder prefix
  while the case folder contains a file of that name. Rerun the batch once
  with `resume=False` to rebuild artifact paths and hashes (#3171).
- Root-relative fallback and absolute in-root paths remain supported; use an
  absolute path to select the root namesake explicitly.

### Fixed — preserve shared preflight warning delivery under source validation (#3161)

- Keep warning classes, caller locations and once-per-call informational output
  unchanged while making the shared delivery site pass warning-category validation.

### Fixed — uniform-grid runs no longer retain precomputed H update coefficients (#3160)

- Compute the H update coefficients within the time step, removing three whole-grid arrays and twelve CPML face-window products from retained loop inputs.

### Fixed — Report broken JAX from rfx-diagnose (#3147)

- `rfx-diagnose` now reports missing or unsupported JAX as a critical import
  failure with exit code 1 instead of terminating before its report with a
  traceback. Its console entry point guards startup outside the simulator
  package; ordinary `import rfx` and healthy diagnostics are unchanged (#3147).

### Fixed — Fit Richardson order independently of spacing units (#3145)

- `richardson_extrapolation` estimates order with dimensionless, safeguarded
  bracketing: f=(16,4,1), h=(4,2,1)×10⁻⁵, guess 10 now gives (0,2), not (340/341,10).
  With default guess 2, the old dimensional stop affected orders above about
  8.1 at 0.1 mm, 6.4 at 10 µm and 5.25 at 1 µm, but not at 1 mm or coarser.
- It also avoids divergent Newton steps from a far guess: 7+3(h/mm)^4 at
  h=(4,2,1) mm with guess 10 gave (-98.6,0.5); it now gives limit 7, order 4.
- Non-monotone data selects order 10 and its finest-pair extrapolation; this
  bounded fit does not establish convergence. Nonfinite selected data or guess,
  or nonpositive spacing, return (nan,nan). Valid finite two-point and constant
  fallbacks, the signature and the [0.5,10] fitted-order interval stay (#3145).

### Fixed — Place numerical waveguide walls at the physical edge (#3144)
`solve_waveguide_modes(eps_cross=... or mu_cross=...)` now uses the physical
Dirichlet wall and consistent TM/TE edge gradients. TM cutoffs rise by 12.3%,
5.0%, and 2.5% at 8, 20, and 40 cells per side of a vacuum square guide;
TM profiles change by 10.5%, 4.9%, and 2.6% in relative L2. The TE10 wall row
changes from 0.398 to 0.199 of peak at 8 cells; the whole TE10 profile changes
by 13.3%, 3.5%, and 1.2% in relative L2 at 8, 20, and 40 cells per side.
TE cutoffs do not change.
Numerical kc-squared ties within relative 1e-9 of the group's smallest value
are ordered TE before TM, then by identified indices, before mode truncation.
The eigensolver's basis within a degenerate family remains arbitrary.
Simulation port builders and the existing material/beta formulation are unchanged.

### Fixed — eliminate exponential recursion when orthogonalizing higher-order discrete TE waveguide modes (#3141)

- `_discrete_te_mode_profiles` now builds each lower `TE(k,0)` or `TE(0,k)` mode once in ascending order and applies sequential Gram-Schmidt orthonormalization with dropped-cell masking, keeping mode construction `O(m)` instead of `O(2^m)` while preserving identical orthonormal profiles and `RfxRefusal` context.

### Fixed — probe resonance fits require twenty post-decay samples (#3136)

- Probe resonance extraction now raises `ValueError` when fewer than 20 samples
remain from `ceil(source_decay_time / dt)`, instead of including driven samples
to fill the window. Negative decay times are invalid. Zero decay uses the whole
record but also requires 20 samples: records of 10–19 samples formerly reached
the estimator, and shorter records formerly returned an empty list.
The refusal propagates through the deprecated probe alias, `Result.find_resonances`
and `quick_convergence(metric="resonance")`; direct `matrix_pencil` is unchanged.

### Fixed — return the actual `.npz` path written by `export_training_data` (#3134)

- `export_training_data` now appends `.npz` when `output_path` does not end with `.npz` (including dotted stems such as `synthetic.v1` -> `synthetic.v1.npz`), so the returned `Path` matches the file written by `np.savez`.

### Fixed — print node-indexed `pinned_sheet` rows in `fidelity_report(print_report=True)` (#3133)

- `fidelity_report(print_report=True)` now formats node-indexed `pinned_sheet` axis entries (`node_indices`, `realized_lo_um`, `realized_hi_um`, `realized_extent_um`) instead of raising `KeyError: 'declared_um'`, leaving the report schema and metric-declared rows unchanged.

### Fixed — render Box material geometry in 3D plots (#3130)

`plot_geometry_3d` now reads `Box.corner_lo`/`corner_hi` in Matplotlib 3D, its 2D fallback and PyVista, so Box entries are visible. Explicit `corner1`/`corner2` boxes remain supported. Curved or rotated shapes are not drawn as filled axis-aligned boxes from their enclosing bounds.

### Fixed — fall back from `.mp4` to `.gif` in `save_field_animation` when `ffmpeg` is unavailable (#3129)

- `save_field_animation` now checks `FFMpegWriter.isAvailable()` before selecting `FFMpegWriter`, falls back to `.gif` with `PillowWriter` when `ffmpeg` is unavailable or raises `FileNotFoundError` on save, and closes the figure in a `finally` block.

### Fixed — avoid quadratic identity-matrix allocation in 1-D gradient witness cotangents (#3128)

- `gradient_record_length_witness` now generates one 1-D unit cotangent vector per bin inside the pullback loop instead of allocating an `n_bins x n_bins` identity matrix up front, reducing auxiliary cotangent memory from `O(n_bins^2)` to `O(n_bins)` with bit-identical gradients for scalar, real 1-D, and complex 1-D observables.

### Fixed — refused Touchstone arguments preserve the destination (#3127)

- Unknown writer layouts are refused even at 1/2 ports; invalid format,
  layout and applicable two-port order are refused even with zero frequencies.
- Version 1.0 reverse two-port orders are refused before opening, as are
  invalid matrix formats and non-iterable comment sequences.
- Refused calls preserve existing bytes and create no missing file;
  an invalid format previously replaced 22 bytes with a 92-byte partial header.
- Valid writes retain their formatting and I/O-failure behavior. This addresses
  part of #3127; HDF5 destination preservation remains a separate follow-up.

### Fixed — Touchstone layout aliases preserve port orientation (#3126)

- Existing `legacy`/`column-major` headers now read in their written order;
  a 3-port S12=1 export previously returned S12=0 and S21=1.
- `TouchstoneData.layout` returns the canonical name for alias headers;
  reader `auto` is case-insensitive. Explicit unknown reader layouts are
  now refused even for 1/2-port files.
- Two-port version 1.0 exports now refuse `12_21`/`S12_S21` before opening:
  previously S12=1 returned S21=1. Use version 2.0 for these orders.

### Fixed — Refuse unrepresented per-port Kottke reference dielectrics (#3125)

- With flux normalization and `port_reference_sims`, `kottke_pec` now refuses
  before stepping if a reference dielectric outside PEC differs from the port
  medium. The error names the reference index and both permittivities.
  A local eps_r=4 block only in references on a vacuum device previously gave
  S11=0 and |S21|=1.000004 at 8 GHz, the vacuum-reference result; a mismatched
  uniformly filled reference already refused at setup. Use matched straight
  references in the port medium; omit them only for a homogeneous straight guide,
  not a junction. Smoothing off requires matching port sections and is not a
  validated remedy (non-passive comparison; settling undetermined). This refuses
  dropped input without adding per-reference tensors.

### Fixed — compute_waveguide_s_matrix() keeps informational audits out of warnings (#3124)

- `compute_waveguide_s_matrix()` moves `port_index_mirror_known_e_plane_offset`
  and `layout_measured_from_band_low_edge` from Python warnings to `[PREFLIGHT]` stdout.
- For mirrored two-port guides and near-cutoff bands, one-step warning counts fall
  from 5 to 4 and 8 to 5 on the uniform mesh, and 4 to 3 and 7 to 4 on the graded mesh.
- Each info item is printed once per call; `skip_preflight=True` suppresses these prints.
  Setup-audit warnings and errors are delivered with either skip setting.
- Under `-W error`, the mirror info carried by mirrored two-port guides no longer raises.
- `preflight_sparameters(calculator="waveguide")` still retains info items in `.infos`.

### Fixed — use the filled guide's permittivity in its Kottke reference tensor (#3123)

- With `subpixel_smoothing="kottke_pec"`, truthy `normalize` and port
  `eps_r != 1`, the reference inverse-permittivity tensor now uses the
  resolved port medium. For an eps_r=4 filled WR-90 guide, its assembled
  reference-update TE10 cutoff previously approached 6.557 GHz instead of
  3.279 GHz (nearly 100% high); the corrected operator is within 0.117%
  across three refining meshes. Filled-guide S was not measured.

### Fixed — run()'s preflight warning listed info items that preflight() does not warn about (#3118)

- The preflight `AccuracyWarning` ("preflight found N advisory issue(s)") that `run()`, `forward()`, `optimize()`,
  `topology_optimize()` and the S-parameter calculators raise through the shared gate now lists exactly the
  report's warnings not already delivered as a realization warning, in order. Info items stay in
  `preflight().infos`, `result.diagnostics` and the `[PREFLIGHT]` line.
- A PEC sheet off its declared node plane (info `sheet_plane_realized`): one advisory line fewer (2 to 1 on a
  10 mm PEC cube). A lossy thin film on a PEC domain face (info `dc_film_pec_face`): no advisory (1 to 0).
- A sheet whose plane ties at a half cell still reports `sheet_plane_realized` as a warning, in the advisory.
- Unknown severities still count as warnings; realization warnings and blocking errors are unchanged.

### Fixed — domain lengths by solved boundary kind (#3116)

A uniform TF/SF transverse period outside the existing 1% domain tolerance now
refuses, including `snap="declared"`: 14.3 mm with 1 mm cells realizes 15 mm;
use a whole number of cells. The old solved period exceeded the declaration by
less than one cell (0.993 cell in rfx’s fixtures). Explicit periodic/Bloch axes
already required dx to divide their periods; this is a backstop. Unprofiled
absorbing axes remain accepted: 10.3 mm realized as 11 mm adds one declared/realized
information row to `preflight()` instead of “All checks passed”, without a warning.
As documented, `preflight(strict=True)` raises for every finding, including this
new row; use a whole-cell length to remove it. Wall, magnetic-wall and profile rules stay.

### Fixed — describe the topology optimizer's unavailable simulation result (#3113)

- Clarify that `topology_optimize()` leaves `TopologyResult.final_result` as
  `None`: simulation results stay inside the differentiated objective, and no
  additional forward simulation is run for the final design. Behavior is unchanged.

### Fixed — bound short tails of unresolved decaying poles (#3111)

- Settling checks, ring-down early stops, the `growing_poles` entry of the
  `run(ringdown=)` report and the probe-channel check now bound short tails of
  unresolved decaying poles. Their judged shares increase by 2/(1 + exp(2H Re(s) dt)),
  up to a factor below 4/3 when the resolution band condition holds; shares
  over 1e-2 are refused. Growing-pole shares are unchanged.

### Fixed — select antenna bandwidth by interpolated width (#3109)

- `antenna_bandwidth` now selects the widest interpolated frequency band instead
  of the band containing the most samples. A disconnected-band example now returns
  2.8 Hz instead of 24/11 Hz. Equal widths retain the first band in input order.

### Fixed — reject complex reference impedances in `renormalize_power_waves` before float64 conversion (#3105)

- `_concrete` now preserves complex inputs without casting them to `float64`
  (avoiding silent imaginary-part truncation and `ComplexWarning`).
- `renormalize_power_waves` now raises `ValueError` for complex `z_from` or
  `z_to` in both concrete and traced (`jax.jit`) calls.

### Fixed — include default `settling_probe_info=None` probe witness when combining settling verdicts (#3104)

- `build_settling_witness` now includes a non-absent probe witness when
  `probe_info is None` (select all probe columns) instead of dropping it
  whenever S-port rows are present.
- Explicit `probe_info=()` still excludes probes, and `probe_info=None` with
  no probe `time_series` still leaves S-port verdicts intact.

### Fixed — align MSL power contract guide and dump docstring with feed-plane S and schema v5 (#3103)

- Document that `compute_msl_s_matrix` shifts returned S from probe 0 to each
  port's declared feed plane (`D_p = exp(-j beta_p L_p)`).
- Document `rfx.msl_nprobe_dump` v5 (`feed_plane_shift`), feed-plane replay of
  v5 dumps, and probe-plane replay of legacy v4/v3 dumps.

### Fixed — Coaxial ports run with vector padding (#3101)

- Uniform coaxial-port runs no longer raise `ValueError: vector padding: carry entry 'coax_sparam_accs' has no pad rule` before the first step on RTX A6000, 3090 and 3080 with jax 0.10.2 when the grid's cell count is a multiple of 4 and its z extent is not.
- `coax_sparam_accs`, `coax_time_records`, `coax_table` and `coax_freqs` now pass through padding unchanged. Results on other cards and grids do not change.

### Fixed — One device: the whole-grid setup arrays are released before the time loop starts, so they no longer occupy memory beside it (#3097)

- Before, a one-device `sim.run()` or `forward()` kept the whole-grid setup arrays alive while the time loop ran, beside the loop's own operands. These are the assembled materials, the conductor masks, the initial field carry and the stored step context.
- Now the run hands them to the time step and drops its own references first, on the uniform and graded paths. With `until_decay`, the run keeps the permittivity, permeability and conductivity arrays that its decay check reads. A lumped RLC shorted by a conductor is still refused, during setup.
- On one RTX A6000, with a 1024 × 64 × 192 float32 grid, a wire port, a DFT plane and a probe over 200 steps, eight grid-sized arrays (403 MB) are no longer held during the time loop, and the device memory peak falls from 1.864 GB to 1.688 GB (177 MB). On that scene the peak is now reached during setup, before the arrays are released, so it falls by less than their size.
- Fields, probes, port records and DFT planes are bit-identical to before, in seven CPU configurations: uniform, graded, `until_decay`, S parameters, `forward()` on both meshes, and a scene with conductors. On the A6000 scene, the final fields, the port record and the DFT plane are bit-identical as well.
- `Simulation.realized_geometry()` after a run still returns the full conductor arrays. It rebuilds them when the run has released its own.

### Fixed — settling warnings identify memory refusals (#3090)

- When every reported row is undetermined only because pole identification was
  refused by `rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES`, the warning reads
  "cannot judge (identification refused by the memory bound)" instead of
  "NOT PASSED" and no longer says truncation is suspect. The memory remedies stay.
- Every other warning keeps its text. No number or verdict changes.

### Fixed — DFT planes, flux monitors and point-probe DFTs keep a compensated running sum (#3085)

- The running DFT sums of `add_dft_plane_probe`, `add_flux_monitor` and the point-probe DFT helpers (`init_dft_probe`, `update_dft_probe`) were plain complex64 sums. Their error grew faster than the record: on a closed PEC box a DFT plane read through `run()` was off by 7.5e-6 of its peak at 36 500 steps and 3.2e-5 at 146 000 steps.
- Each sum now carries a compensation word (Kahan form, as the far-field face sums already did). The same plane now differs from its float64 sum by 3.1e-8 of its peak at 36 500 steps. The replay of kept records (`dft_time_records`) is compensated too (1.3e-6 to 4.5e-8 of its peak at 146 000 steps).
- Reverse-mode gradients are unchanged bit for bit: the compensation adds nothing to them. Forward-mode (jvp) tangents are summed in the same compensated form.
- A probe or monitor whose compensation is `None` (taken from a result, or built by hand) gains a compensation array on its first `update_*` call, so start a `jax.lax.scan` carry from `init_*`.
- Device memory: one extra complex64 array per accumulator while the run steps, 8 bytes per frequency and cell (3.3 MB for 41 frequencies on a 100 × 100-cell plane). Results carry the totals only.
- The port voltage and current DFTs, the far-field block sums and the adjoint design sums are still plain (see Known limitations).

### Changed — point probes use static field indices in the uniform one-device step (#3084)

- The compiled step no longer gathers and segment-sums each point probe on every step.
  Probe values are unchanged, except an exact −0.0 retains its sign.
- The table read had added 26.9 µs per step to the 81³ uniform one-device gradient at JAX 0.10.2 (RTX A6000).

### Changed — the microstrip chain battery is measured again with its strip and stub solved as drawn, on edge-aware graded cells and a 40-period record (#3082)

- The stored battery solved the drawn 600 µm strip 670 / 635 / 617.5 µm wide at 100 / 50 / 25 µm; the regenerated fixture solves it 600 µm wide at every mesh under `snap="strict"` and records S at the feed planes.
- The stub notch reads 3.698 / 3.702 / 3.703 GHz (the stored board read 3.681 GHz at 100 µm); the 100 µm mesh stays the coarsest inside the battery's bar.
- The plane-invariance stage reports the rotation of S against 0, with the probe-plane prediction beside it as context.
- The 100 µm drift lock pins the new records. No CI test judges the ladder or the 25 µm column power (1.0028, inside 1.02).
- The `compute_msl_s_matrix` and MSL reference-plane docstrings give the closed-form β range at the solved strip width first, then at the drawn width.

### Fixed — ring-down echo delay closing rule (#3080)
A settling pass becomes undetermined with NaN dB when its identification window contains fewer than 2.05 longest round trips of the realized domain and materials.
Ring-down completion uses the same limit and reports its reason when it cannot judge.
`until_decay` waits for the same window: the dielectric-box decay-drive stops increase from 550 to 650 steps (uniform) and from 700 to 800 (graded), both on the threshold.
When coverage and this limit both refuse a record, the coverage warning starts with "no ring-down settling witness" and includes both reasons.
`run(until_identified=True)` waits for the same window: on a lumped port driving a parallel-plate line shorted 310 mm away, the stop moves from 1,000 to 9,500 steps, and the window then holds at least 2.05 round trips.
A fail stays a fail; only a pass becomes "cannot judge".
The limit's largest refractive index is read on the device from the permittivity and permeability arrays the time step uses: material overrides, design regions, smoothed shapes, a coaxial line's fill and each `vmap_material_sweep` member's own arrays; a dispersive medium uses the static permittivity's magnitude plus each pole's largest |χ| over the read band to bound the index throughout the band.
The index is rounded up by one float32 unit in the last place and carries no derivative, so a record on the edge reads "cannot judge" and material gradients are unchanged.
`run()` and `forward()` return the same `settling_echo_bound` (D, g, n_max and tau_max as float32 arrays) on every path, under `jax.jit`, `vmap` and `grad`, with no host callback.
The slab R/T tutorial uses 4800 steps instead of 1200 so its identification window holds 2.05 longest round trips and both runs pass the settling witness.

### Fixed — The coax calculators no longer keep their probe planes at every time step (#3076)

- `compute_coaxial_line_reflection`, `compute_coaxial_two_port` and `compute_coax_msl_transition` kept every coax probe plane in full at every step, only to form one voltage per plane for the settling witness. On one GPU the one-port's device memory grew by about 194 B per (transverse cell × step): 10.6 GB at 19 000 steps and 21.0 GB at 38 000 steps on 53 × 53 transverse cells.
- Each coax plane's voltage is now sampled inside the step, and only that voltage is kept. S11 and S21 are unchanged bit for bit.
- The transition's microstrip planes still keep their records (see Known limitations).
- The coax source waveforms are still stored for the whole record: device memory still grows by 2.9 kB per step on the coax one-port above (see Known limitations).

### Fixed — Automatic z meshes retain conductor planes (#3075)

Previously, a model without `dx=` could be refused for the mesh rfx built for it: a PEC plate under FR-4
solved 6.81 % thicker than declared, and a sheet in air solved 0.17 mm off its declared plane with only a warning.
The automatic z mesh is kept unchanged unless a conductor would be refused on it; only then is z rebuilt with
every conductor plane on a node, no cell below a quarter of the local cell. A model that passes today keeps its mesh.
A sheet or lossy film whose solved plane misses its declared plane by more than 1 % of the thinner adjacent layer
is now refused on every mesh, an explicit `dx=` included (a warning under `snap="declared"`).
`add_refinement` on a model that needs this rebuild is refused with the conflict named. 2-D modes are unchanged.
The x/y refusal now prints the automatic `dx` and the `edge_aware_profiles(..., axes="xyz")` call that replaces the mesh.

### Fixed — Microstrip fits report their conditioning per bin, and the Z0 warning no longer advises refining the mesh (#3071)

`compute_msl_s_matrix` and `compute_mixed_s_matrix` return `fit_span_phase` and
`fit_amplification` beside `beta_railed` for each MSL port and frequency bin.
They describe the phase across the probes and how strongly the fit amplifies
a per-probe departure from one forward-plus-backward wave; they are not error estimates.
The fields do not affect S or its gradient. The Z0 warning now points to them
and explains that a finer mesh at fixed cell counts shortens the probe span.

### Fixed — The microstrip clearance advisories measure from the solved strip edge and no longer grow with the absorber depth (#3070)

- Before, the lateral and feed advisories added the absorber depth (layers × cell) to a 2 h_sub margin and stated a Z0 bias of up to 15 %. A deeper absorber therefore raised more advisories: on a line board with 14 cells of lateral clearance and a 2 mm feed, the lateral advisory fired from 16 layers (the default) up, the feed advisory from 24, and neither at 8.
- Now the lateral advisory reads the distance from the strip's solved edge to the absorber's inner face and warns below 0.733 h_sub (2.2 cells at 3 cells per h_sub). The feed advisory warns below 1.33 h_sub (4 cells). On other meshes the thresholds are at least 2.2 and 4 absorber end cells, and the text says that mesh was not measured. No Z0 bias figure is stated.
- These thresholds come from one line board at 3 cells per h_sub with 8 to 32 layers. At 2.2 cells, S with 8 layers differs from S with 32 by 2.8×10⁻³, falling to 1.9×10⁻⁴ at 36 cells; with 16 layers the difference is at most 6.1×10⁻⁵. Meeting a threshold does not make S passive with 8 layers (see the known limitations). PEC and PMC walls, and faces with no active absorber, keep 2 h_sub, now read from the solved edge: a strip drawn exactly 2 h_sub from such a face now warns.

### Fixed — edge-aware profiles search buildable conductor gaps (#3067)

- The strip/absorber scan builds 21 of 31 gaps, up from 8.
- At the other 10 gaps the refusal, available as `EdgeAwareProfileRefusal`,
  names the nearest closing gaps, 1.65 and 2.154 dx, and a smaller dx' route
  where one is found, separately for x and y/z with Simulation's dx unchanged.
- Search-built profiles minimize cell-size variation after the existing key.
- Below max_ratio 1.02, a failed construction explains the search cutoff.
- A face outside the axis span is refused as an input error; before, it
  built cells over the wrong span.
- Profiles that already build are preserved bit for bit.

### Fixed — settling warnings name a pole that grows after the source ends instead of advising a longer record (#3064)

- The record-end settling witness lists each growing pole once (conjugates and channels of one pole grouped): frequency, growth per step, e-folding steps and largest share at the read bins.
- When such a pole fails the witness, the warning names it and says that a longer record carries a larger error from it; it no longer advises a larger `n_steps` or `num_periods` for that row. Rows without a growing pole keep their text.
- Known limitations: a dielectric near a CPML face can hold a guide field that grows after the source ends. The CPML docstring now states the grading-order default the code uses, 3 (cubic).

### Changed — ten more `rfx` modules have no code comments; seven of their conventions are now docstring sentences (#3060)

- `rfx`, `rfx.geometry.smoothing`, `rfx.interop._design`, `rfx.optimize`, `rfx.optimizers`, `rfx.api._dispatch`,
  `rfx.boundaries.features`, `rfx._internal._periodic`, `rfx.subgridding.runner` and `rfx.progress` have no comments
  left other than tool directives. Seven conventions the code cannot show now stand as one docstring sentence on the
  module or function they belong to, where `help()` on that object shows them. One literal whose comment gave its
  meaning is a private named constant. The other comments were removed.
- No refusal, message or computation in rfx changes.

### Fixed — Preflight judges the side faces of a uniform-mesh TF/SF plane wave as the run solves them: periodic, with no absorber (#3055)

- On a uniform mesh, an open TF/SF plane wave makes the run solve its side faces as periodic (y and z, or z alone for an oblique method-B source): the absorber pads stay allocated, but the time step wraps them. Preflight read the declared absorber there instead. So a slab drawn across the whole side extent, as the plane wave needs, drew a "geometry in the absorber" advisory. A pole medium also drew "a pad without the pole". Neither holds: the pads are wrapped and carry the material, pole included. Both advisories are gone on those faces: the face depths and the preflight context's periodic flags now come from the run's own flags. The slab R/T tutorial's slab run loses its absorber advisory.
- Graded meshes keep their declared side absorbers, and a closed-box TF/SF source wraps no face; neither changes. No solver number changes: the time step already used these flags.

### Changed — The record-end coverage verdict names the step it computes, the drive's end plus a light-speed transit (#3052)

- An uncovered monitor's verdict (in `result.settling_witness["coverage"]`, its `reason`, and the `AccuracyWarning` that `run()` and `compute_rcs` give) now reads `cannot judge: the record ends at step N, before the drive has passed <monitor> (step M: the drive's end plus a light-speed transit)`. It said "before the field leaves <monitor>", but step M is a geometric bound: it counts neither repeated reflections nor slower travel in a material, so it does not show that the response has died away. Which monitors are covered, and every step number, are unchanged; only the text changed. Code that matched the old text has to match the new one.
- `examples/tutorials/rcs_scattering.py` and `slab_rt_flux_monitor.py` print and raise with the same wording. The slab tutorial now runs in `tests/contracts/test_tutorial_examples.py`, which asserts that both of its runs pass the ring-down witness.
- `docs/agent/recipe-rt-measurement.mdx`: the template uses one fixed record (`n_steps`) checked by the witness, as the tutorial does. With `run(until_decay=1e-5)` the vacuum reference run ended on the float32 floor with an `AccuracyWarning` in both measured cases (25,900 steps on the tutorial's slab, against its 1,200-step record), and `n_steps` is ignored; R and T came out the same as the tutorial's to three decimals, with the template's 20 CPML layers against the tutorial's 10.

### Fixed — The AR coating example's stack sits where it is declared and prints its evaluated optimum; the slab R/T tutorial records its ring-down witness (#3047)

- `examples/inverse_design/multilayer_ar_coating.py` (changed after 2.2.0 by #2753). In 2.2.0 it indexed its `eps_override` array without the 10-cell absorber pad, so the three coating layers sat 5 mm (10 cells) before their declared place; they now sit there. 2.2.0 also printed as final the εr one Adam update past the iterate whose cost it printed beside it; both now belong to the same iterate.
- Its default run's per-layer εr error against the TMM optimum: 2.2.0 [1.07, 0.38, 0.26] %, now [0.73, 0.17, 0.18] %, almost all of it from the final-iterate change. Printed costs move by at most 2.7e-4 relative; its three checks and their ratios (0.931, 0.467, 3 of 3 layers) are unchanged.
- `examples/tutorials/slab_rt_flux_monitor.py` puts a vector probe on each flux plane, so both runs form the ring-down witness (about -139 dB reference run, -92 dB slab run, bar -40 dB); the script stops if a run's witness does not pass. R and T are unchanged. `docs/agent/recipe-rt-measurement.mdx` shows the same.

### Fixed — multi-device runs inside a caller's `jax.jit`, and one grading check on both graded multi-device entries (#3046)

- `run(devices=..., report_every=...)` inside `jax.jit` with a graded wire port no longer ends the Python process (an XLA CPU compiler abort on jax 0.10.2 and 0.11.1). With a graded lumped port, its S-parameters now equal the eager call's.
- On CPU devices under a caller's `jax.jit`, multi-device fields, S-parameters and records equal the eager call bit for bit, apart from the 64-bit host fields the docstrings name. On GPUs the call stays refused by name, as before.
- The compiled multi-device step no longer holds every device's current-moment weights (61,600 B per device on a 2-device example) or a zero buffer the size of the largest device's snapshot. Plain calls are unchanged bit for bit.
- A traced cell-size profile on `run(devices=...)` or `forward(distributed=True)` on a graded mesh now gets the named `TracedStructureRefusal`, with or without preflight, instead of jax's `TracerArrayConversionError`.
- Both graded entries apply one grading check, with or without `skip_preflight`: a grading ratio above 5 is refused and one above 3 warns. Before, `forward(distributed=True, skip_preflight=True)` ran a ratio above 5, and `forward()` never warned above 3.

### Fixed — plot_time_series and the dashboard draw each probe at its sampling time (#3045)

Plots drew row n at n·dt, but E probes are sampled at (n + 1)·dt and H probes at (n + ½)·dt.
E curves were drawn one step early and H curves half a step early.
`components=` names each column's field; without it every column is drawn as an E probe, so an H probe
is drawn half a step late. `rfx plot --quantity time_series` reads a file that holds no probe components
and draws every column as an E probe.

### Changed — the `GaussianPulse` and `LorentzPoleMap` docstrings state what the code computes (#3043)

- `GaussianPulse.t0` is the centre of the Gaussian, `cutoff * tau`. The differentiated pulse is zero
  there, with its extrema near `t0 ± tau/√2`; the docstring called `t0` the peak. `amplitude` scales
  the pulse, whose extrema are about 0.858 times it; the docstring called it the peak amplitude.
- A `LorentzPoleMap` callable is read only at occupied cells, also under `jax.grad`, so it need not be
  finite outside its material, and its argument needs no clamping there.

### Changed — The `accuracy` levels of the auto-configuration no longer state an error percentage (#3038)

- The docstring of `auto_configure` gave about 10 %, 3 % and 1 % error for
  `accuracy="draft"`, `"standard"` and `"high"`. No test measures the error at
  those resolutions, so the percentages are removed; a mesh series decides the
  accuracy. The cell counts per wavelength and the margins are unchanged.

### Fixed — Plate-fed coaxial ports no longer get a false pin-short advisory (#3031)

A coaxial port fed through a hole in a ground plate no longer gets the false
pin-short advisory. At 1 mm spacing, the check counted the plate's metal on all
12 nodes of the pin's first ring; the run clears that metal from the bore.

`coaxial_port_junction_short` is retired. Unnamed metal at the reference plane
is cleared from the bore or refused by name. A contact named in `terminates=`
that also reaches the outer conductor is a declared short at the reference
plane, the shorted-line standard. The refusal for unnamed front metal now says
so.

### Fixed — the graded-node warning for a lossy thin conductor and the sheet-edge docstrings now say what rfx computes (#3029)

- The `thin_conductor_graded_node` preflight warning said a DC film is normalized by the occupied cell's width. A DC film and a surface-impedance sheet both spread their conductance over the node's dual spacing, so the folded sheet resistance is the declared one. The warning now says so.
- The `rfx.mesh_edges` docstring gave a free sheet's edge offset as 0.27 cell at a cell ratio of 1/2 and 0.60 at 2. The measured values are 0.28 and 0.56 to 0.57, as the support matrix already states; the 0.57 is extrapolated from two meshes, and the support matrix and the model-on-grid page now say so.
- The same docstring gave 0.37 cell for a strip three cells above a ground plane with square cells. That is a one-mesh value: the same gap meshed with 3, 6, 12 and 24 cells extrapolates to 0.352. Its 0.31 at cell ratios 1/2 and 1/4 are one-mesh values not re-measured, and the docstring now says so.
- No computed result, warning trigger or refusal changes.

### Changed — a compiled call no longer runs the cell time-step check on the host unless a cell can fail it (#3028)

Admitted JIT calls now test possible cell Courant refusals on the device before
running the unchanged ordered host check. On an RTX 4090, the staged check cost
25–44 ms per call and now costs 0.90–1.10 ms (161³ forward, 97³ gradient). On a 60³
design-loop grid the check adds 0.86 ms to a 9.5 ms call (9.0 %) at 200 steps and
0.75 ms to 36.4 ms (2.1 %) at 800 steps.
On CPU `jit(grad)` at 81³, the first call after a program without the check cost
246 / 388 ms more at 100 / 200 steps; the conditional removes that extra cost.
With a batched predicate, `vmap` still calls the host once per lane.

### Changed — 41 modules of `rfx.stepping` and `rfx.runners` have no code comments; some of their conventions are now docstring sentences (#3027)

- `rfx.stepping` and `rfx.runners` have no comments left other than tool directives, except 17 modules that open
  changes hold. Five conventions the code cannot show now stand as one docstring sentence on the function, class or
  module they belong to, where `help()` on that object shows them. One literal whose comment gave its meaning is a
  private named constant. The other comments were removed.
- No refusal, message or computation in rfx changes.

### Fixed — preflight judged probes and ports beside a coaxial port against the conductors before the port's stage: a probe inside the bore the port clears was warned "field will be zero", and a probe on the pin's tip was not warned (#3019)

- `preflight()` and the preflight of `run()` now read the coaxial port's conductors as the run builds them (bore
  cleared; pin, shell and cap stamped) in the port-inside-PEC check, on the uniform mesh. A probe inside the cleared
  bore is no longer warned `port_in_pec`; a probe on the pin's tip is warned, with `coaxial_port[0]` among its subjects
  and named as the conductor that kills it, in a model with a conductor of its own (with the coaxial port as the
  only conductor the check does not run, as before).
- A `terminates=` entry that touches both the pin and the shell is reported once as an info item
  `coax_declared_short`; a named load that touches only the pin is not.
- The run's fields, realization tables and records are unchanged. On the graded mesh, where `run()` refuses a coaxial
  port, the check reads the conductors as before and reports no `coax_declared_short`.

### Changed — 41 modules of `rfx.measurement` have no code comments; some of their conventions are now docstring sentences (#3017)

- `rfx.measurement` has no comments left other than tool directives, except two modules an open change holds. Some
  conventions the code cannot show now stand as one docstring sentence on the function, class or module they belong
  to, at most one each, where `help()` on that object shows them. Three literals whose comment gave their meaning are
  private named constants. The other comments were removed.
- No check, message or computation changes.

### Changed — 34 modules of `rfx.core`, `rfx.model` and the top-level package have no code comments; some of their conventions are now docstring sentences (#3007)

- `rfx.core`, 29 `rfx.model` modules, `rfx.simulation` and `rfx.nonuniform` have no comments left other than tool
  directives. Some conventions the code cannot show now stand as one docstring sentence on the function, class or
  module they belong to, at most one each, where `help()` on that object shows them. The other comments were removed.
- No check, message or computation changes.

### Added — Use a coaxial feed and reference-plane S11 in uniform single-device run() and forward(). (#3005)

Experimental `add_coaxial_port()` builds the line, matched feed, TEM drive and voltage planes.
S11 uses the built line impedance and is renormalized to the declared `impedance`; the coax calculators remain available.
Supports one top or bottom coax port, float32, three-dimensional second-order Yee and CPML on all six faces.
The whole port must fit inside a declared NTFF box, with room for the line and lateral absorber clearance.
Other S-port families, periodic axes, TF/SF, conformal PEC, subpixel smoothing and eps/sigma overrides are refused.
Graded, distributed and subgridded lanes are refused. Port dimensions and impedance are static; PEC occupancy gradients are available.
An antenna-level result against an independent solver is not yet shown.
The port's source end is a capped, shielded line end, so nothing leaves the line there and far-field and flux monitors see only the structure.
`realized_geometry()` reports the port's realized line impedance and pin cells before a run, or `run()`'s refusal in the port row.

### Changed — 15 modules of `rfx.sparams`, `rfx.geometry` and `rfx.interop` have no code comments; some of their conventions are now docstring sentences (#3002)

- The S-parameter stage modules for microstrip, mixed and waveguide ports, three `rfx.geometry` modules and the
  `rfx.interop` design codec and openEMS emitter have no comments left other than tool directives. Some conventions the
  code cannot show now stand as one docstring sentence on the function, class or module they belong to, at most one
  each, where `help()` on that object shows them. Two commented literals became private named constants, and the other comments were
  removed.
- No check, message or computation changes.

### Fixed — material-fit probe time base (#2998)

- Under `normalization="per_probe_max"`, the fit proxy and loss phase no longer
  carry +2πf·dt for E probes or +πf·dt for H probes. For E probes on 1 mm cells,
  this was 6.9° at 10 GHz and 20.6° at 30 GHz, biasing fitted poles against
  targets on rfx's time base. Magnitudes and `reference_probe` with probes of
  one kind are unchanged.

### Changed — 49 modules of `rfx.sources`, `rfx.boundaries`, `rfx.ringdown` and five small packages have no code comments; some of their conventions are now docstring sentences (#2996)

- 49 modules of `rfx.sources`, `rfx.boundaries`, `rfx.ringdown`, `rfx.dashboard`, `rfx.config`, `rfx._internal`,
  `rfx.materials` and `rfx.subgridding` have no comments left other than tool directives. Some conventions the code
  cannot show now stand as one docstring sentence on the function, class or module they belong to, at most one each, so
  `help()` shows them. Eight commented literals became private named constants, and the other comments were removed.
- No check, message or computation changes.

### Fixed — Consistent 2-D geometry cross-sections (#2993)

Two-dimensional models now use each volume's cross-section at the invariant z node,
with smoothing confined to the plane. An εr 4 box now retains εr 4 in its interior
when a declared z face lies within half a cell of that node; smoothing previously
could read 1.08–3.4. A volume wholly off the slice is refused by name, with guidance
to move its z extent onto the node. Faces exactly on the node count as present.
Z-normal sheets off the node receive the same presence refusal; sheets on the
node retain their existing footprint. PEC spacing and extent checks use the
realized in-plane cross-section.

### Fixed — clarify the wire-port warning's 1.4x figure (#2991)

- The wire-port warning now states that 1.4x is an observed value on one geometry, not a bound.

### Fixed — two declaration methods crashed when the scene was declared inside a user's `jax.jit` (#2976)

- `add_thin_conductor(..., surface_impedance_f0=...)` raised `ConcretizationTypeError` from its warning text, and
  `add_waveguide_port` given a NumPy `freqs` array raised `TracerArrayConversionError`, even with every input
  concrete. Both now run, and the scene gives the same fields as the eager build.
- Warnings still point at the user's line, and traced inputs stay traced.

### Fixed — a drawn PEC sheet on a traced graded mesh was refused even when its normal axis was not traced (#2973)

On a graded mesh with traced cell widths and declared `nominal_profiles`, a drawn zero-thickness PEC sheet (a Box with one zero extent, or a PEC `add_thin_conductor`) whose normal axis is concrete now resolves once on the nominal mesh and then stays on those nodes as the traced widths move them, exactly like `add_pinned_sheet` on the same node ranges: fields and their derivatives with respect to the widths are equal bit for bit. Before, it was refused. A traced normal axis, and a traced in-plane axis without `nominal_profiles`, stay refused, with the axis named. Sheet sizes on a traced mesh are now judged on the nominal mesh by the same rule as a concrete build, including the 1 % size refusal. When a PEC conductor's own dimension is traced as well (under `jax.jit`), no sheet size in that scene is judged, and one `sheet_size_unjudged` warning names the conductors and the sheets.

### Fixed — Wire ports with a radius admit pole materials away from the pin (#2972)

- `add_port(..., radius=...)` now runs when Debye, Lorentz or Drude material cells stay outside the port's electric
  stencil, on uniform and graded Yee meshes and the distributed paths that support radius.
- Pole cells that reach the live pin edges, their four parallel neighbours, or the cells averaged onto those edges are
  still refused, with an error naming the port and the cell.

### Changed — seventeen `rfx.api` modules have no code comments; some of their conventions are now docstring sentences (#2969)

- Seventeen `rfx.api` modules, among them the `Simulation` declaration module, `_preflight`, `_spec` and `_sparams`,
  have no comments left other than tool directives. Some conventions the code cannot show now stand as one docstring
  sentence on the function, class or module they belong to, at most one each, so `help()` shows them. Three commented
  literals became private named constants, and the other comments were removed.
- No check, message or computation changes.

### Changed — the `rfx.preflight` package has no code comments; some of its conventions are now docstring sentences (#2964)

- The 21 `rfx.preflight` modules that carried comments, among them `msl`, `waveguide`, `mesh`, `absorber` and `ports`,
  have no comments left other than tool directives. Some conventions the code cannot show now stand as one docstring
  sentence on the function, class or module they belong to, at most one each, so `help()` shows them. Three commented
  literals became private named constants, and the other comments were removed.
- No check, message or computation changes.

### Fixed — a lumped RLC element on an addressed edge of a switched `pinned_sheet_layout` sheet sat under the switched metal (#2962)

On a graded mesh, `forward(pinned_sheet_layout=...)` with a lumped RLC element (folded or solved) whose E edge is an addressed edge of a switched sheet now keeps that one edge free of the switched metal, as a design occupancy or design region does, and warns once (`Port occupancy release: lumped_rlc[i] ...`). Before, the scene was refused; before that refusal, a folded element at layout value 1 was shorted with no warning, its time series equal to the run without it. A concrete layout value 0 on that edge gives no warning. Runs with no element on an addressed edge are unchanged.

### Fixed — wall loss on the far wall of a waveguide port's section is refused like wall loss on the near wall (#2958)

- Wall loss (`add_wall_loss`) on a guide wall inside a waveguide port's section was refused on the port's lower transverse wall but reached the run on the upper one. The port's mode assumes a lossless PEC wall there, so that run used a wall the port does not model.
- Both wall nodes are now judged the same way for elements on the wall's E edges: wall loss, surface-impedance sheets, thin films and lumped elements. Plain PEC walls on either side stay accepted.

### Fixed — Ring-down completion and residue fit ran out of memory on long records (#2957)

`forward(ringdown=)` formed its completion arrays over the whole identification window (window samples × channels × padded poles), and the ring-down residue fit solved one window-long basis on the host. A long record therefore ran out of device memory after its field run, or its residue fit was refused at the 4 GiB identification bound. Both now run over balanced blocks of the record, each at least as long as the matrix it factors is wide, so their memory depends on the block size and the pole count, not on the record length. On a 24 GB card the forward-mode gradient of an 8 µs closed-box record (2.1 million samples, 8 channels, 512 padded poles) now completes: the completion adds 285 bytes per record sample (76 bytes in reverse mode). A residue fit whose memory estimate was 4.8–6.2 GB, and which was therefore refused, is now estimated at 88 MB. Results equal the unblocked fit to 3×10⁻¹¹ of the peak in double precision. In single precision they differ by no more than float32 solves in another sample order do, except the residue derivative of the shortest window tested (5×10⁻⁴ of its peak, inside the 10⁻² bar of the record-length gradient check).

### Fixed — `quick_convergence` moved a waveguide port's reported probe plane when it refined the mesh (#2952)

`quick_convergence` kept `probe_offset` and `ref_offset` as cell counts on every rung, so at a dx factor f the reported probe plane moved toward the source by `probe_offset·dx·(1 − f)` and the reported S21 phase moved by β times that length while the structure stayed the same. On an empty WR-90 guide with the default `probe_offset=10`, refining by 0.5 and 0.25 shifted the S21 phase by 0.66–1.41 rad and 0.98–2.11 rad over 8.2–12.4 GHz. Each rung now reports S21 between the factor-one model's planes in metres, and the waveguide offsets and a lumped port's `reference_plane_cells` scale with the factor (rounded half up, at least 1). Two offsets that would round to the same count are refused. Results at factor 1 are unchanged.

### Fixed — a current-moment monitor no longer builds Python objects per cell before the first step, so large monitors start (#2946)
- The measurement plan held one Python object per cell term of a current-moment monitor, an NTFF box and DFT and flux planes (about 38 kB per monitor cell) and built the moment and NTFF parts twice. A 97 x 97 x 20-cell monitor added 13.6 GB and 468 s to `run(n_steps=2)`, and a 32 GiB host could not start a run with about 460,000 monitor cells.
- The plan now holds them as arrays and its check compares them by content: the same monitor adds 0.27 GB and 7 s. NTFF boxes take 0.34 kB per face cell instead of 2.3 kB.
- Fields, moments, far-field data, DFT planes and flux are bit-identical to before on uniform and graded meshes, on one and several devices.

### Changed — twenty-seven more top-level `rfx` modules have no code comments; some of their conventions are now docstring sentences (#2941)

- Twenty-seven top-level `rfx` modules, among them `rfx.visualize`, `rfx.lumped`, `rfx.floquet`, `rfx.harminv`
  and `rfx.validation`, have no code comments left other than tool directives. Some conventions the code cannot show
  now stand as one docstring sentence on the function, class or module they belong to, at most one each, so `help()`
  shows them. The other comments were removed.
- No computation changes.

### Changed — the three coax calculators build their line section through one builder (#2940)

- `compute_coaxial_line_reflection`, `compute_coaxial_two_port` and `compute_coax_msl_transition` stamp the coax line,
  its feed resistors and its TEM plane sources through one function, `rfx.model.coax_line.build_coax_line`.
- No result changes: every array the three calculators pass to the time stepping and every S they return is
  byte-identical to before.

### Fixed — realized_geometry() inside a JAX transform refuses and names the traced input instead of returning None (#2934)

`Simulation.realized_geometry()` called inside `jax.jacfwd`, `jax.grad` or `jax.jvp` while a
material value, a thin-conductor or lumped value, or a waveguide call override is traced
returned None, so a check against it was skipped without a word. It now raises `RfxRefusal`
naming each traced input, for example `material['name'].eps_r`; call it outside the transform
on concrete values. A second lookup in the same trace refuses the same way. `run()` and
`forward()` under the trace are unchanged.

### Fixed — A traced input to compute_mixed_s_matrix gets a refusal that names it, instead of a raw JAX error (#2923)

`compute_mixed_s_matrix` is not differentiable. Under `jax.grad`, `jax.jvp`, `jax.jit` or `jax.vmap`, a traced value in its call arguments or in the simulation's declarations used to stop inside the calculator with a raw `ConcretizationTypeError` or `TracerArrayConversionError`. It now raises `NonDifferentiableEntry`, an `RfxRefusal`, at the call. The message names the traced input (for example `material 'sub' sigma`) and points to the differentiable routes: `compute_msl_s_matrix(eps_override=...)` for a microstrip-only model, and `forward(port_s11_freqs=...)` for lumped ports. Concrete calls are unchanged.

### Changed — twenty-seven modules of `rfx.probes`, `rfx.geometry` and `rfx.sparams` state their conventions in docstrings instead of code comments (#2919)

- Twenty-seven modules of `rfx.probes`, `rfx.geometry` and `rfx.sparams` have no code comments left other than tool
  directives. Some conventions the code cannot show now stand as one docstring sentence on the function, class or
  module they belong to, at most one each, so `help()` shows them: for example how a sample on a mesh face is
  classified, and that the MSL probe ladder comes back in increasing x for either port direction. The other
  comments were removed.
- No computation changes.

### Fixed — Conformal PEC cut cells at Box edges and corners take the exact Box overlap (#2895)

With `conformal_pec=True`, `conformal_pec="cut_cell_floor"` or `Boundary(conformal=True)`,
the open length and area of each cut cell along an axis-aligned PEC Box's edges and corners
now come from the exact overlap with the Box. Before, a linear rule on node distances was
wrong there by up to the whole offset: a PEC block in a closed cavity resonated as if its
faces sat 0.03 to 0.27 cell off their drawn planes. Two Boxes less than a cell apart now
leave their gap open. Cells that a sphere, a cylinder or a sheet continued into the absorber
also reaches keep that body's rule. Building the cell table takes longer with many Boxes:
8.6 s against 2.2 s for 160 random Boxes on 80 x 80 x 40 cells.

### Fixed — 2-D ports on a conductor that reaches the absorber stopped with an IndexError; they now get the same verdict as their 3-D extrusion (#2892)

A 2-D model (`2d_tez` or `2d_tmz`) with a CPML absorber and a lumped port on a conductor that reaches the absorber stopped in `run()` and `forward()` with an `IndexError`.
A TEz port across two plates now warns that both continue into the x-lo, x-hi absorber, at any declared z.
A TMz port beside a strip gives no termination warning, as in its 3-D extrusion.

### Removed — Simulation drops the ADI factor keyword and rfx drops the ADI name redirects (#2887)

- `Simulation(adi_cfl_factor=...)` now raises `TypeError` for every value, including `None`; versions 2.1 and 2.2 refused every value except `None`.
- `rfx.ADIState2D`, `ADIState3D`, `thomas_solve`, `adi_step_2d`, `run_adi_2d`, `adi_step_3d` and `run_adi_3d` now raise Python's default `AttributeError` instead of the removal message.
- `rfx.model.admit_solver` now takes only `solver`. Saved 2.0 Yee design documents still load, and a saved ADI design is still refused by its solver value.

### Fixed — Apply the Bloch phase to smoothed and dispersive electric fields (#2884)

Oblique Bloch plane waves now support diagonal subpixel smoothing, dielectric
Kottke smoothing, and Debye, Lorentz, Drude and mixed pole materials on the
uniform grid. Angle overrides use the same phase, and pole states preserve
the complex field polarization. Off-diagonal node coupling and the unsupported
PEC smoothing combinations remain refused. Combining poles with a permittivity
tensor, including a Kottke PEC occupancy override, now raises an error instead
of ignoring the tensor.

### Added — completed probe spectra divided by a closed-box plane wave's incident spectrum (#2877)

- `RingdownSpec(..., probe_freqs=..., probe_normalization="incident")` returns every completed `ey` or `ez` channel divided by the incident E spectrum the plane wave carries at the channel's x plane, at the same bins and on the channel's own clock. For a shield this is the transfer function in one run, with no empty-box twin; 20 log10 |1 / X| is the shielding effectiveness.
- `Result.ringdown.report.incident_spectra` holds the divisor and `report.probe_normalization` says it was applied. WE, W2, the traced witness, `tail_share` and `gradient_witness` read the divided spectra.
- On the 2.5 mm, 0.6 GHz closed box the divisor matches the empty box's own field at the probe within 1e-3 at every bin from 0.18 to 1.44 GHz.
- Refused, each with its reason: the option without `probe_freqs`, a model without a plane wave, an H or `ex` channel, a channel outside the total-field box, and a bin where the incident spectrum is below 1e-4 of its bound.
- With `s` or `p` polarization at `phi_deg != 0`, the divisor is the incident E along the polarization, so an empty box reads cos phi at an `ez` channel.

### Fixed — Return whole forward results through JAX transforms (#2873)

Whole `forward()` results can pass through `jax.jit`, `jax.vmap`, `jax.jvp`
and `jax.eval_shape`, and serve as auxiliary output for `jax.vjp`, `jax.grad`,
`jax.value_and_grad` and `jax.jacfwd` with `has_aux=True`. Host metadata stays
as computed during the trace. Read batched results one element at a time using
`jax.tree_util.tree_map(lambda a: a[i], result)`; settling diagnostics refuse
results whose array shapes changed. Read diagnostics on primal results, since
JVP tangents and Jacobians retain the result type without diagnostic meaning.

### Changed — the ring-down decimation plan and its tests keep no code comments (#2869)

- `rfx.ringdown._pencil` and three ring-down test files no longer carry the code comments added with the decimated first stage; one test docstring now states what its assertion needs.
- No computation changes.

### Changed — Refusals of traced and unsupported inputs carry rfx's own error types (#2867)

- These refusals now raise `rfx.errors.RfxRefusal` or `rfx.errors.RfxUnsupported` instead of a plain
  `ValueError` or `NotImplementedError`. They are still `ValueError` or `NotImplementedError` subclasses with the
  same messages, so existing `except` clauses still catch them; `except ValueError` now also catches the
  `RfxUnsupported` ones, and a logged `type(exc).__name__` reads the new class name.
- Covered: auto mesh with traced geometry, traced graded profiles and `dt`, traced waveguide-port inputs, a
  Floquet port on a graded z mesh, the coaxial drivers' grid and geometry limits, traced pole and thin-conductor
  parameters, a traced shape dimension under `jax.grad`, a traced `OrientedBox` or wire-port radius,
  `rlc_values_override` off the uniform forward lane, `gradient='adjoint'` limits, and closed-box or
  `CustomWaveform` TF/SF under a transform. Catch `rfx.errors.RfxError` to handle every rfx refusal at once.
- `Simulation(dx=...)` with a traced `dx` raises `TracedStructureRefusal` (an `RfxUnsupported`) at the declaration instead of a raw JAX tracer error in grid building, preflight or `add_msl_port`.

### Fixed — a check inside `jax.jit` or `jax.vmap` now judges and reports with the same numbers as the plain call (#2849)

Host checks staged under a trace (cell and pole time-step limits, mesh, port,
geometry and source admission) received every operand through the callback, so
without x64 a Python float or float64 NumPy value such as `dt` or the cell widths
arrived as float32. A traced run could print a time step, bounds and largest
stable step that differed from the plain call's in the eighth digit, and a cell
within about 2.4e-7 of a limit could be judged differently. Python scalars and
NumPy arrays now reach the check unchanged, while traced values and JAX arrays
still pass through the callback; the cell time-step refusal of a traced call
prints the plain call's message.

### Fixed — Second derivatives through forward(ringdown=) are NaN with a named warning, not a finite value that left out the pole terms (#2845)

- Second derivatives of the completed spectrum (`jax.hessian`, or `jax.grad`/`jvp`/`jacfwd`/`jacrev` nested) through `forward(ringdown=)` now return NaN with `rfx.errors.RingdownSecondDerivativeWarning`. Before, they returned a finite value without the terms through the identified poles: 0.32 of the peak off on a reproduced case.
- An entry of a joint second-order form that needs only the completed spectrum's first derivative is exact or NaN, never another finite number.
- First derivatives and every derivative of the in-record spectrum are exact and unchanged.
- `warnings.filterwarnings("error", category=RingdownSecondDerivativeWarning)` turns the NaN into an exception.

### Added — ring-down completes field probes under a closed-box plane wave at normal incidence (#2843)

- `run(ringdown=)` and `forward(ringdown=)` with `RingdownSpec(identification_probes=..., probe_freqs=...)` now accept a closed-box TF/SF plane wave along +x or −x (`ez`, `ey`, or `s`/`p` at theta 0) driven by the differentiated Gaussian. Before, every plane wave was refused.
- The source-off check judges the plane wave by the values its box faces read from the incident line, E and H each by its own peak, replayed alone for the record length; the plane wave's row must stay at or below `source_off_tol` (1e-6) over the identification window, as a soft source's does. On a 2.5 mm mesh at 0.6 GHz the pulse leaves the faces after 863 steps, and a 2,000-step record reads 1.7e-7 over its main window.
- `forward(ringdown=)` under `jax.grad` or `jax.jit` replays the line while the program is traced and reports the same level as the untraced call.
- Still refused, each with its reason: the open slab, port mode, a continuous wave, the modulated Gaussian and custom waveforms, oblique and y- or z-directed incidence, and a plane wave beside a soft source.

### Changed — twenty top-level `rfx` modules state their conventions in docstrings instead of code comments (#2842)

- `rfx.auto_config`, `rfx.fidelity`, `rfx.grid`, `rfx.io`, `rfx.eigenmode` and fifteen smaller top-level modules
  have no code comments left other than tool directives. A convention the code cannot show is now one docstring
  sentence on the function, class or module it belongs to, so `help()` shows it: for example what
  `FeatureInfo.estimated_Q` holds, the mesh plane of a PMC face and the Touchstone format read when a file names
  none. The other comments were removed.
- No computation changes.

### Fixed — A lumped RLC element under UPML without smoothing read the wrong permittivity (#2841)

- Under `boundary='upml'` with no subpixel smoothing, a lumped RLC element solved its
  current with the four-cell mean permittivity of its edge, while the UPML step uses
  the permittivity of the cell that owns the edge. Where those differ, the element's
  update denominator was scaled by their ratio (1.75/4.0 on an edge with one eps_r 4
  cell among four): there the field saw a series 50 ohm element as 21.875 ohm.
  Measured after the fix: 50.000 ohm (float32, 400 and 800 steps).
  The element now reads the same cell-owned permittivity and conductivity as the step.
  Runs with smoothing, with `boundary='cpml'`, and edges inside one material are unchanged.

### Fixed — an MSL or coaxial port on a traced mesh is refused by name (#2840)

- A model with an MSL or coaxial port whose `dx_profile`, `dy_profile` or `dz_profile` is traced under `jax.jit` or `jax.grad` is now refused with `TracedStructureRefusal`, naming the traced axes, when `run()`, `forward()` or an S-parameter entry admits the line ports.
- Before, a strip drawn with `add_pinned_sheet` stopped with a raw JAX `ConcretizationTypeError`. With preflight on, a Box strip stopped with a raw `TracerArrayConversionError`. No such model ran before or runs now; only the error changes.

### Changed — `rfx.subgridding` states its conventions in docstrings instead of code comments (#2838)

- Six `rfx.subgridding` modules have no code comments left. Some of the sign, staggering, unit and source
  conventions and the meanings of some values they held now sit in the docstrings of the functions and classes
  they describe, at most one sentence each, so `help()` shows them; the other comments were removed.
- No computation changes: every result of the subgridding lane is the same as before.

### Changed — The float32 pole-strength gradient underflow warning is on by default (#2820)

- A float32 reverse-mode gradient with respect to a traced Lorentz or Drude pole strength in SI units now raises `AccuracyWarning` when its cotangent falls below float32's normal range (exactly zero on CPU). Before, the check ran only with `RFX_POLE_UNDERFLOW_CHECK=1`.
- `RFX_POLE_UNDERFLOW_CHECK=0` turns it off; set it before tracing, since a cached compile keeps its setting. Where the backend cannot run a host callback (mps, or a GPU process without a CPU device) the default leaves it off, and `1` is refused by name.
- Measured cost per traced call: the upper bound of the median on/off time ratio is at most 1.026 on CPU and 1.016 on GPU. Results are unchanged.
- Under `jax.vmap` the check makes one host call per call, not one per lane, and reports the total flagged count.

### Changed — Type annotation in field-probe ring-down completion; results unchanged (#2813)

- A dictionary in field-probe ring-down completion now carries a type annotation, removing one mypy error. Nothing a user receives changes.

### Fixed — Subpixel smoothing at samples equidistant from two faces of a Box or Cylinder (#2799) (#2811)

- A smoothed sample at equal distance from two faces of a `Cylinder` (side and cap) or a `Box` took the normal of whichever face floating-point rounding picked. A plain run and a run with the shape's coordinates under `jax.jit` could then build a different permittivity there (up to 0.99 in ε on a test scene with 3 mm cells), and a mirror-symmetric body could get a mirror-asymmetric model (0.17 in ε). Such a sample now takes the bisector of the tied faces' normals, the same on every path and every smoothing option (`True`, `"kottke_pec"`, `"full_tensor"`). The tie tolerance is 16 float32 rounding units of the domain size, capped at 1 % of the smallest cell.
- A `Box` or `Cylinder` disc thinner than a cell and centred exactly on a sample plane keeps its slab normal and its thin-layer fill. Before, an exact zero coordinate gave no normal and ε 3.1 at fill 0.4, where the closed forms give 2.2 along the layer and 1.43 across it.
- On a closed-box test scene, the plain run's resonances that see such samples move by 4·10⁻⁴ to 9·10⁻³ of their frequency. Plain and traced runs now agree within 3·10⁻⁸; before, they differed by up to 1.1·10⁻².
- Samples away from ties are unchanged.

### Fixed — default frequency bins no longer depend on a first run under jax.disable_jit (#2808)

- After a run under `jax.disable_jit()`, every later run in the same process used default DFT frequency bins up to 1 float32 ULP off (S up to about 15 ULP), so `run()` and `forward()` on equal requests could disagree in those last bits.
- The default bins are now the same whether or not the first run was under `disable_jit`.

### Fixed — Advisory preflight reports a check it could not judge under a transform (#2806)

- Under `jax.jit`, `jax.grad`, `jax.vmap` or `jax.jvp`, an advisory preflight check that reads a traced value used to stop preflight with a raw JAX error, or to be skipped without a word. It now gives one `not_judged_traced` warning per check, naming the traced inputs, for example `not judged: _validate_mesh_quality reads a traced input (add(shape))`.
- A concrete model gets the same issues as before, and no extra work: the inputs are named only when a check cannot judge.
- Named rfx refusals and other validator errors keep their existing handling.
- `preflight(strict=True)` escalates these warnings like every other issue. `run()` and `forward()` use non-strict preflight, so they are unaffected.

### Fixed — Preserve DFT plane regions in design documents (#2805)

Design documents now carry a DFT plane’s `region`. Previously, a round trip silently rebuilt a full-plane DFT probe.

### Fixed — a float64 run built its grid widths, CPML profiles, source tables and smoothing operands in float32 (#2804)

- With `precision="float64"` inside `jax.enable_x64()`, the graded mesh's cell widths and metrics, the CPML grading
  profiles, source tables, the TF/SF auxiliary profiles and their corrections, the subpixel-smoothing and Kottke
  operands and the waveguide reference materials are now built in float64. Before, each carried float32 rounding,
  which moves these values by up to about 6e-8 relative (estimate).
- A check that runs on the host during a traced call (boundary, time-step and shape checks under `jax.jit` or
  `jax.grad`) now judges the run's float64 values. Before, the host received them rounded to float32.
- Float32 and mixed float16 runs keep their arithmetic, also with JAX x64 enabled. The affected arrays double in
  memory in float64 runs.

### Fixed — Preserve declarations when rebuilding at another cell size (#2802)

`quick_convergence` now carries every model declaration, including MSL and coax
feeds, monitors, dt pins and numerics options that were previously dropped.
Graded x/y meshes are preserved at factor one; other factors refuse declared or
inferred profiles, nominal profiles, minimum-cell pins, node-pinned sheets,
node-index DFT crops and frozen meshes. Use `convergence_study` with a factory
that declares each mesh. Cell counts remain counts; dt pins scale with dx.
Empty waveguide references preserve numerics and the device's built mesh,
including automatic wall snapping, while clearing device geometry and observers.

### Fixed — drives and RLC elements read the permittivity the field update uses (#2801)

- On an E edge whose update uses subpixel smoothing, the full tensor, conformal PEC
  weights, the Kottke inverse permittivity or UPML with smoothing, lumped, wire and
  MSL ports, current-kind soft sources and lumped RLC elements now use that edge's
  update permittivity. They used the cell permittivity before. On a smoothed
  dielectric face, a 50-ohm port injected 0.81 of its declared current, a soft
  source 0.64, and a series R-L coupled at 0.64. They now inject 1.000. Edges with
  no tensor are unchanged.
- A drive on an edge that `subpixel_smoothing="kottke_pec"` freezes is now refused
  by name. Before, it was admitted and injected field into an edge the metal holds
  at zero.

### Fixed — Cell time-step limits (#2795)

Runs now refuse cells whose ε (or ε∞) times μr is below the local time-step
limit, with their bounds, count, and largest stable step. Graded meshes still
accept a pinned `dt=` inside that limit. Subgridded coarse cells and conformal
`cut_cell_floor` use conservative limits. JIT-traced ε or μr on several devices
remain unjudged (#2755).

### Fixed — traced pole-map profiles that are not finite outside their material keep finite gradients (#2794)

- A traced pole-map callable whose value or derivative is not finite outside its
  material no longer gives a NaN gradient on uniform or graded meshes, including
  a map whose material a later declaration covers completely.
- Float32 reverse-mode gradients of maps move at rounding level (7e-8 to 1e-6
  relative); an SI-scale map's float32 gradient moves by up to about 5e-3 relative,
  inside its underflow-limited error. Use `RelativeStrength` for traced SI-scale strengths.
- Forward values are unchanged, except for a map whose material a later declaration
  covers completely, which moves by one float32 rounding step (7e-8 relative).

### Changed — Record-end warnings name the outputs read from each unguarded record (#2784)

Concrete `run()` and `forward()` results now warn once per group of records that read the
same outputs, naming those outputs: S-parameters, NTFF far fields, field-DFT planes, flux
monitors and current-moment far fields as applicable. An S warning no longer hides a
field-record warning; current-moment-only runs without probes also warn. Verdicts and
returned outputs are unchanged.

### Fixed — `forward(ringdown=...).ringdown.report` can be read after `jax.grad`, `jax.jvp` or `jax.jacfwd` on a graded mesh with traced cell widths (#2783)

Before, every such read raised `UnexpectedTracerError`, so a design step needed one extra concrete `forward()` to get
its record-end rows (W0, W1, WE, passivity). The report now judges the record the gradient came from, on the mesh that
design step realized, and a concrete run's report is unchanged.

### Fixed — A closed-box plane wave beside a soft source: run() refused what forward() ran, and declaration order decided admission (#2782)

- `run()`, `forward()` and `add_tfsf_source` now admit `add_source` beside a closed-box
  TF/SF plane wave in either declaration order; the source-first order, refused at
  declaration before, now also runs on `run(devices=...)`. On one device,
  `run(compute_s_params=False)` and `forward()` return the same fields bit for bit.
- A lumped or wire port (`add_port`) beside a plane wave stays refused in either order,
  with one message, before the model changes.
- An explicit S request no impedance port can answer (`run(compute_s_params=True)`,
  `forward(port_s11_freqs=...)`) is refused by one check on both entries, with the same
  text apart from the entry name.
- Waveguide refusals now name soft sources, which stay refused beside a waveguide port.

### Changed — the uniform time step pads z on compute capability 8.6 where the update loop was slow (#2777)

- On RTX A6000 and RTX 3090 GPUs (compute capability 8.6) with jax 0.10.2, a uniform single-device run whose cell count is a multiple of 4 while its z cell count is not steps 2.6 to 2.8 times faster (364 x 365 x 113, 364 x 365 x 29, and a box with a port at 364 cells in x).
- The step pads z to a multiple of 4 inside the time step. The grid, the fields and every reported number stay as they were: one step is bitwise or within 9 float32 last bits, and what a result reads is within 1e-4.
- Memory grows by up to 3/nz on those grids. Other devices, other jax versions, graded, multi-device and subgridded runs are not padded.

### Fixed — refuse lumped elements shorted by PEC (#2776)

- A lumped RLC element on a declared conductor’s PEC edge previously had no effect.
  Runs and forwards now refuse it by name before stepping, with a gap or placement remedy.
  Elements on declared PEC wall edges are also refused. Elements normal to a sheet,
  and edges released by a lumped port, remain admitted. Design occupancy retains
  its existing keep-free behavior.

### Fixed — a run no longer keeps preflight's whole-domain conductor masks alive until garbage collection (#2775)

- A `run()` or `forward()` with preflight on now frees preflight's copy of the model, and the whole-domain conductor masks it holds, when preflight returns, not at the next cyclic collection.
- Each released mask is 1 byte per cell; the time loop no longer runs beside them.

### Fixed — Lorentz fits keep resonances inside the measured frequency span (#2774)

- `fit_lorentz` bounds a free `eps_inf` at 1 and resonances inside the table, with weighted real/loss residuals and starts spread across the span. Tables without a frequency span raise `ValueError`.
- On a constant FR4 table (ε′ = 4.4, tan δ = 0.02, 1–40 GHz), worst tan δ error over 2–20 GHz falls from 48.74 / 30.01% to 10.55 / 2.65% at `n_poles=2 / 3`; worst ε′ error changes from 0.000288 / 0.512% to 1.585 / 1.506%.
- Predicted growth per step on 1 mm cubic cells at 0.99 of the vacuum Courant limit falls from 9.82 / 54.93 to 1; `run()` refused the previous fits.
- On a heavy-loss table (ε′ = 1.1, tan δ = 0.1, 1–40 GHz) the previous fit returned `eps_inf` 0.1, which `run()` accepted and which diverged at the default step; the fit now returns `eps_inf` 1, with worst tan δ errors of 13.6 / 14.6% over 2–20 GHz.
- On one SciPy build, a last-bit input change moves fitted parameters by less than 0.001% on FR4 and about 0.01% on the heavy-loss table; previously Δε moved by 97% and the low resonance by 82% (0.10 → 0.55 GHz). This does not promise identical poles across SciPy builds.
- Median fit time, measured on one 8-CPU cluster machine, rises from 0.55 to 0.89 s on FR4 (×1.64) and from 0.028 to 0.27 s on the single-resonance test tables (×9.4).

### Fixed — bound Debye fits to the measured frequency span and permittivity floor (#2773)

- `fit_debye` now keeps a free ε∞ ≥ 1 and relaxation times inside the table's span, weighting real and imaginary residuals by their own RMS values; on a datasheet table the previous fit could return ε∞ at its 0.5 bound, whose material diverges at the default time step.
- For ε′ = 4.4 and tan δ = 0.02 over 1–40 GHz, worst tan δ error over 2–20 GHz changes from 48.6 / 32.7 / 33.2% to 8.20 / 1.93 / 1.87% at 2 / 3 / 4 poles; worst ε′ error changes from 0.016 / 0.39 / 0.38% to 1.55 / 1.48 / 1.48%.
- `tau="placed"` places relaxation times logarithmically across the span and solves nonnegative strengths and a free ε∞ ≥ 1 by bounded linear least squares.
- Fits warn when ε∞ or pole strengths reach their floors. A fixed ε∞ below 1 is retained with a warning about the smaller time step it requires.
- `differentiable_material_fit` projects Adam updates to ε∞ ≥ 1, can leave an initial ε∞ of exactly 1, and refuses an initial ε∞ below 1.

### Fixed — Name traced positions and counts given to declaration methods (#2770)

- A traced position, corner, plane region, size, frequency count or block size given to
  `add_source`, `add_port`, `add_probe`, `add_flux_monitor`, `add_ntff_box` and seven other
  declaration methods now raises an rfx refusal naming the method and the parameter,
  instead of a raw JAX conversion error. Concrete calls are unchanged.

### Fixed — Name traced static inputs before simulation setup (#2768)

- A traced static input now raises an rfx refusal naming its method and parameter,
  instead of a raw JAX conversion error or a silently dropped tangent.

### Added — Complete field-probe spectra without wire ports (#2759)

- `RingdownSpec(probe_freqs=..., identification_probes=...)` completes a
  soft-source model's probe spectra on each field kind's physical DFT clock.
- `run()` returns `ringdown.probe_spectra`; `forward()` also provides the
  differentiable early-window twin `probe_spectra_long` and relative witnesses.
- Port S and probe completion require separate calls. Probe completion does
  not form passivity or port-accumulator witnesses and does not support early stop.

### Added — rfx.minimize offers method="gcmma", a conservative MMA for scalar objectives (#2757)

`rfx.minimize` accepts bounded scalar GCMMA with a conservativeness tolerance
of 50 units in the last place of the objective magnitude, in its value dtype.
Results report cumulative solves per iterate, inner caps and all subproblem
caps. Evaluation counts include trials; histories and best-iterate selection
cover gradient-evaluated iterates. Non-finite trials stop the run.

### Added — `rfx.minimize` optimises a few scalar parameters with Adam, projected Adam or MMA (#2753)

- `rfx.minimize(fun, x0, bounds=..., method=...)` takes a JAX-traceable objective of a 1-D parameter vector. `bounds` are SciPy-style `(min, max)` pairs, one per parameter.
- `method="projected_adam"` steps on the box variable and clips to the box. `method="mma"` is the method of moving asymptotes.
- With `worst_case=True`, MMA minimises the largest entry of a nonnegative vector objective, such as the reflectance at several frequencies.
- `MinimizeResult` reports the evaluated solution, its value, the parameter and objective histories, and the solve counts.
- `MMASubproblemCapWarning` names each MMA step taken from a subproblem that reached a solver cap; the result counts them.
- `examples/inverse_design/multilayer_ar_coating.py` runs through `rfx.minimize`. `--compare-methods --mesh fine` compares the methods.
- `optimize()` is unchanged.

### Added — Microstrip forward on multiple devices (#2749)

Microstrip ports in `laplace` and `uniform` modes now work with
`forward(distributed=True)` on uniform and graded meshes.
Uniform meshes carry fields; their existing override and design-variable
limits remain. Graded meshes carry material overrides and differentiable
probe and DFT-plane records. Eigenmode ports remain unsupported on slabs.
`compute_msl_s_matrix(devices=...)` still refuses `eps_override` and checkpoints.

### Changed — the documentation states the convergence order of each smoothing option and where `"full_tensor"` refuses (#2748)

- `subpixel_smoothing=True` keeps only the diagonal of the averaged tensor and is first order at a curved interface: an εr 38 cylinder's resonance reads about 1 % high at 0.5 mm.
- `"full_tensor"` is second order on uniform and graded one-device meshes. The `run()` / `forward()` docstrings had said it was uniform only.
- The support matrix lists where `"full_tensor"` refuses and `True` runs. No result changes.

### Added — forward() takes tfsf_angle_override= for the incidence-angle gradient of the uniform Bloch line (#2746)

On the uniform single-device mesh, an oblique Bloch plane wave (`method="bloch"`, nonzero declared
`angle_deg`) accepts `forward(tfsf_angle_override=deg)`. The reconstructed probe time series, and
anything formed from them, can then be differentiated with respect to the incidence angle in degrees
at a fixed carrier frequency, under `jax.grad`, `jax.jvp`, `jax.jit` and `jax.vmap`. The declaration
fixes the source kind and the auxiliary-grid size; declare the largest absolute angle you will use,
so the Bloch cutoff advisory covers the whole range. Refused by name: `run()`, normal incidence,
Method B, `closed_box=True`, the graded mesh, multi-device, `ringdown=`, the adjoint gradient,
traced source declarations, and a traced override at or beyond 90 degrees.

### Fixed — Refuse unsupported traced PEC dimensions by name (#2742)

- A traced PEC Cylinder radius, height or centre, or a traced PEC Sphere centre, under `jax.jit` or `jax.vmap` on a concrete mesh previously stopped with JAX's `ConcretizationTypeError`.
- These cases now raise `TracedShapeDimensionError`, which is still a `ConcretizationTypeError`, and name the traced fields.
- On a traced mesh these cases keep running under `jax.jit`.
- Dielectric shapes are unchanged.

### Changed — the refusal of more than 8 traced dispersion poles names the limit and the routes (#2741)

- Under `jax.jit` or `jax.vmap`, when the cells of Drude, Lorentz or Debye media are traced (a traced mesh profile, a traced `Sphere` radius), the time-step admission refuses more than 8 distinct poles. Its message now states that limit and why.
- It gives three routes: equal pole values (or one pole object) for poles of one medium, a concrete axis or shape, or, for a traced mesh profile, the gradient with `jax.grad` or `jax.jvp` without `jax.jit` or `jax.vmap`.
- No result changes.

### Changed — named warning for closed curved PEC smoothing (#2738)

- A closed curved PEC Sphere or Cylinder under `kottke_pec` now warns by body kind and material name: on a PEC sphere at ka 6 with cells of λ/20, extinction missed Mie by 20–51 % (staircase: 13–14 %), with a late field of 3–5 % of the peak.
- The warning recommends `subpixel_smoothing=False` (the staircase) or judging three refinements, and points to the closed curved metal body known limitation.
- Other PEC volumes keep the existing warning.

### Changed — graded runs with progress or a stop rule give the plain run's numbers (#2735)

- On a graded mesh, `run(report_every=...)`, `run(until_decay=...)`, `run(until_identified=True)` and a `stop_fn`
  now step each chunk with the same scan as the plain run, so the record equals the plain run of the same length bit
  for bit. Before, the chunked program compiled the absorber profiles and other fixed arrays in as constants while the plain run passed them as arguments, and the two rounded differently.
- What moves: a probe record by up to 2.1e-5 of its peak on a driven 600-step scene and up to 2.1e-3 of its peak on an
  11772-step lossy-wall cavity; the final field of a closed lossless box by up to 1.6e-4 of its peak after 1200
  steps; S-parameters and port records by up to 1.3e-6.
- An `until_decay` run can stop one or two energy checks earlier or later (50 to 100 steps in the tests) where its
  energy sat within rounding of the threshold.
- These runs now step at the plain run's speed: about 10 % slower per step than before on an 8.1 M-cell graded grid,
  plus a fixed cost per chunk that a longer `report_every` interval amortises.

### Fixed — Closed-box plane-wave runs no longer slow down with the record length (#2732)

`add_tfsf_source(closed_box=True)` padded its incident line by the record length, so each
time step cost more the longer the run. The line now has a fixed length and ends in a
matched lossy layer. On one RTX 3090, a 500,000-step run of an empty 50,000-cell box takes
52 s instead of 116 s. The incident field now carries an echo from the line ends: within
the source's band it is at most about 1.3e-6 of the incident peak. A continuous wave or a
waveform with a DC offset leaves a larger, decaying difference near the line's highest
frequency, far above the band.

### Added — One driven waveguide column from run() and forward() (#2731)

Declare several waveguide ports with amplitude 0.0 on all but one to obtain
that drive's power-wave S column on uniform and graded meshes.
Each `WaveguideSParamResult` now includes `driven_port` and `s_driven` at the
reported reference planes; without a driven port these are None and NaN.
An undriven port's own `s11` and `s21` are NaN, with one warning per call.
The two trailing defaulted fields break positional unpacking of the former
9-field result; access fields by name instead.

### Added — the microstrip S-matrix on several devices (#2729)

- `compute_msl_s_matrix(..., devices=...)` returns the same S-matrix and settling witness as one device, on uniform and graded meshes.
- Multi-device runs now return the per-step plane records the settling witness reads, each device contributing only the cells it owns.
- `eps_override`, `checkpoint_every` and `checkpoint_segments` are refused by name when combined with `devices`.

### Fixed — a float64 run built its material coefficients in float32 (#2724)

- With `precision="float64"` inside `jax.enable_x64()`, permittivity, conductivity, permeability, Kerr chi3, Drude and
  Lorentz pole weights, conformal-PEC edge fractions and the uniform current-source coefficient are now built in
  float64 on the uniform and graded single-device meshes. Before, they carried float32 rounding of up to about 1e-7
  relative (conductivity 1.03e-7, pole weights 9.8e-8, graded permittivity 8.3e-8, conformal fractions 5.0e-8).
- The uniform mesh's current-source amplitude was 4.55e-8 off the graded mesh's on identical cells; the two now agree
  to about 5e-12. A per-cell pole map on a graded float64 mesh now matches the scalar pole within 1e-9 (was 5e-8).
- Float32 and mixed-precision runs are unchanged bit for bit. In a float64 run these material arrays use twice the
  memory.

### Fixed — Empty traced shape refusal under `jax.jit` (#2723)

- A dielectric shape whose radius is traced (for example under `jax.jit` or `jax.vmap`) and that owns no cell is refused with the "rasterizes to ZERO cells" message, as it is outside a trace. Before, the refusal surfaced as an `UnexpectedTracerError` inside a `JaxRuntimeError`, with the message lost.
- For a Box, Sphere or Cylinder the message prints the drawn thickness (about 0.0002 m for a 0.2 mm disc between two cell centres, read from float32 values); for other shapes, such as a `PolylineWire`, it prints the thickness as unavailable.
- Eager refusals and traced shapes that own cells are unchanged. A gradient with respect to a shape dimension is still refused by name before this check, and a traced centre still fails earlier, at trace time, for a separate cause.

### Added — microstrip ports on multi-device runs (#2722)

- `run(devices=...)` drives and terminates Laplace and uniform microstrip feeds
  in either x or y direction, on uniform and graded meshes.
- Multi-device forward and eigenmode microstrip ports remain refused with a reason.

### Fixed — multi-device records join with less memory (#2722)

- Multi-device snapshot, plane, flux, far-field and current-moment records now
  join each device's owned data in bounded chunks, without first copying every
  device's carry onto every device. On two devices, this removes approximately
  1.25–3 returned-record sizes of join buffer memory per device.
  Each device still receives the complete returned record, so
  that record must fit on one device. Signed zeros and differentiation through
  the returned records are preserved.

### Changed — Traced shape bounds on a periodic axis (#2719)

- A shape whose bounds are traced (under `jax.jit`, `grad` or `vmap`) along a periodic axis of period L is now refused when the midpoint of its declared bounds lies outside [0, L]. Before, any bounds inside [−L, 2L] were admitted.
- What it prevents: such shapes ran with wrong smoothed permittivity at the opposite seam. Measured on 1 mm cells with L = 10 mm: εr 1.000 where 1.810 belongs for a shape ending 0.23 mm below 2L; 0.318 off for a shape starting 0.23 mm above −L on a mesh with 3 mm cells across; 2.800 where 3.610 belongs for a shape 9.87 mm long declared across the seam with its midpoint above L.
- Over-refusal: the rule is the midpoint, not the error, so it also refuses some declarations that read correctly, for example x ∈ [−9.77, 0.1] mm with L = 10 mm. With smoothing off the staircase cell mask was already right, so every refusal there is of this over-refusal kind.
- Remedy: shift the shape by a whole period so its midpoint lies in [0, L]; this is always possible. Concrete shapes and non-periodic axes are unchanged.

### Fixed — an S calculator measures the column of a port declared passive, where earlier versions refused a waveguide port at amplitude 0 or returned a zero column for an MSL port with excite=False (#2715)

- A waveguide port with amplitude 0.0 is driven at 1.0 for its own column; its S equals the matrix with every port
  driven, bit for bit.
- An MSL port with excite=False is excited for its own column with its own waveform or the calculator default.
- Nonzero declared amplitudes and the run()/forward() drive declarations are unchanged.

### Changed — the Lorentz and Drude poles' update coefficients and initial state are built in `rfx.model.dispersive_poles` (#2711)

- `init_lorentz`, `lorentz_e_coeffs`, `lorentz_pole_coeffs`, `pole_update_coeffs`, `mixed_e_component_coeffs`, `LorentzCoeffs`, `LorentzState` and the other moved names keep their import path `rfx.materials.lorentz`, which gives the same objects; the pole declarations and the per-step updates stay defined there.
- No field, S-parameter or gradient changes.

### Fixed — Ring-down identification refused short many-channel windows that a smaller decimation fits (#2704)

`rfx.ringdown.identify`, `early_start_witness` and `run(ringdown=)` refused a short window with many channels at a fine time step (`IdentificationMemoryRefused`). The cause was the decimation plan, which gave up when its largest first stage left too few samples. Such a window is now identified on the largest decimation that keeps the pencil's pole capacity and fits the memory bound. For example, a 72-channel, 1400-sample window at a 20 ps step and 600 MHz needed 4.47 GiB undecimated and now takes one stage of 8. Every window that was identified before keeps its plan and its results.

### Changed — the optimisation loop gains internal MMA and projected-Adam optimisers, not yet offered to users (#2701)

- An internal implementation of Svanberg's method of moving asymptotes (MMA, 2007 note) and a projected Adam now run through the same ask/tell loop as Adam; both stay internal until comparison runs decide whether `optimize()` offers them.
- Adam results remain unchanged bit for bit.

### Changed — optimisation loops share one internal Adam interface (#2695)

- Optimisation, multi-start, progressive and topology loops now run Adam through one internal ask/tell optimiser interface, the step that MMA will use.
- Adam results remain unchanged bit for bit, pinned by a CPU contract against the previous loops.

### Changed — A traced subpixel-smoothing build with two periodic axes is about four times faster (#2684)

With `subpixel_smoothing=True` (or the dielectric stage of `"kottke_pec"`) and a traced input to the permittivity build (a shape coordinate, a material value or a cell size, as under `jax.grad` or `jax.jit`), the build merges the medium pieces along each sample's normal over every shape and periodic image. That merge was compiled as an unrolled chain whose cost grew with the square of the piece count; it now runs as a compiled loop. The built permittivity and its derivatives are unchanged bit for bit. One εr 4 Sphere in a 57×48×48-cell domain with y and z periodic: a traced build takes 2.00 s instead of 8.20 s, compiles in 12.4 s instead of 25.8 s, and peaks at 1.61 GiB instead of 2.11 GiB; with four Spheres, 26 s instead of 142 s and 9.9 GiB instead of 17.2 GiB. With one periodic axis the same Sphere's traced build is slower, 0.62 s instead of 0.40 s, while it compiles in 3.5 s instead of 7.3 s; without periodic axes it is unchanged (0.10 s). Untraced builds are unchanged.

### Changed — port S record-end verdicts read the estimated relative change to S itself (#2668)

- Deep nulls that passed the channel-level check can now `fail`; a failing record-end witness means lengthen the record.
- An S entry with no field recorded at its receiving port over the whole record (a PEC short, an isolated port, or a record too short for the wave to arrive) now reads `undetermined`, with `settling_db` NaN, instead of `pass`.
- The energy-envelope warning stays only on runs that read no frequency: no NTFF box, no DFT plane and no same-run S.

### Changed — Multi-device runs take their probe and lumped/wire port samples from the measurement plan. (#2660)

`run(devices=...)` and `forward(distributed=True, ...)` on uniform and graded meshes now sample probes and lumped and
wire port voltage and current from the same measurement plan a one-device run uses; results are unchanged.

### Fixed — multi-device records join with less memory (#2636)

- Multi-device snapshot, plane, flux, far-field and current-moment records now
  join each device's owned data in bounded chunks, without first copying every
  device's carry onto every device. On two devices, this removes approximately
  1.25–3 returned-record sizes of join buffer memory per device.
  Each device still receives the complete returned record, so
  that record must fit on one device. Signed zeros and differentiation through
  the returned records are preserved.

### Fixed — surface-impedance sheets on multi-device runs (#2219)
`add_thin_conductor(..., surface_impedance_f0=...)` sheets now run with
`run(devices=...)` and `forward(distributed=True)` on uniform and graded meshes
instead of being refused; each slab applies the one-device sheet update, also on
a slab boundary. With a lumped port on three CPU devices fields, S-parameters and
probes equal one device bit for bit; point-source probe spectra are bit-identical
on x86 CPUs and within 1.3e-5 of the largest bin on arm64 CPUs. Still refused
before the first step: a sheet with TF/SF or `exchange_interval` != 1 (uniform),
with PMC faces (graded legacy step), with a graded `pec_occupancy_override`, or
with a Debye or Lorentz medium (also under PEC) on every entry, now including the
lumped/wire S scan and the uniform waveguide S, which silently stepped a different
model (the sheet update replaced the pole update).

### Fixed — Several GPUs in one process: preparing the slab material coefficients no longer holds repeated copies beside their whole-grid inputs, so on two GPUs the per-GPU peak falls below one GPU's (#2150)

- Before, `sim.run(devices=...)` copied a material array into each GPU's slab once for every place the model refers to it, and kept every input alive until all its copies were made. On two RTX A6000 GPUs, a 1024 x 64 x 192-cell box with a wire port peaked at 1.764 GB per GPU, above one GPU's 1.680 GB.
- Now each array is copied once per fill value (the value placed outside the grid), and its input is released once its copies exist. The whole-grid arrays are released right after they are cut into slabs.
- The same box now peaks at 0.832 GB per GPU on two GPUs, and the time loop sets that peak. Fields, probes and port records are bit-identical to before.
- GPU 0 still builds the whole-grid material arrays first (0.665 GB on this box); see the known limitations.

### Added — multi-device results carry an advisory when x is not the longest axis (#2093)

- Multi-device `run()` and uniform distributed `forward()` results now carry an advisory when x is shorter than y or z.
  It reports realized grid counts and the measured 1.51–1.69x slowdown on three RTX A6000 GPUs, suggesting rotation when the structure allows; the run is unchanged.

### Changed — the settling check identifies long windows with a partial SVD (#2044)

- After a run, the ring-down settling check identifies poles with a partial
  SVD, accepted only when its residual is within the rounding bound of the
  Hankel products; otherwise it uses the full SVD, or refuses as before.
- WR-90 waveguide port, 131,328 steps: the pencil on the 98,496-sample window
  takes 2.0 s instead of 30.1 s (median of 5), with the same rank and verdict,
  and the window is judged under the default 4 GiB bound, which refused it.
- `rfx.ringdown.identify`, `rfx.matrix_pencil` and every pre-run check keep
  the full SVD. Ring-down completion in `run(ringdown=)` and
  `forward(ringdown=)` still refuses those windows before the run.

### Deprecated — the coax-to-microstrip transition is not supported in rfx (#1479)

- `compute_coax_msl_transition(...)` emits `DeprecationWarning` on each call and will be removed after rfx 2.3.
- Results, experimental status, and existing refusals are unchanged, including the default passivity refusal.

### Added — uniform H-plane and far-field adjoint objectives (#1439)

- `forward(gradient="adjoint")` accepts H DFT planes and NTFF far-field objectives on uniform meshes, including NTFF-only measurements. It retains the settled-record requirement and identical interior monitor frequency bins.
- On an RTX A6000 in float32, the adjoint gradient took 1.7–1.9× less time and 2.3–4.1× less device memory than reverse mode on a 5.1e5-cell and a 3.7e7-cell antenna scene, and its memory does not grow with the record length.

## [2.2.0] - 2026-11-16

### Fixed — default lumped/wire S requests use the explicit admission checks (#2764)

- Mixed port declarations now refuse before stepping instead of publishing contaminated default S. On a synthetic microstrip line, the old wire reflection differed by up to 0.89 in |S11| and showed a false match of 0.027 where the isolated-drive value was 0.26.
- One-record and scan S checks account for microstrip, waveguide, Floquet, TFSF and coaxial drives. A drive outside the measured port family refuses even when it is the only drive. Use `compute_mixed_s_matrix()` for supported lumped/wire + microstrip S, or `run(compute_s_params=False)` for fields.

### Fixed — refuse folded RLC elements shorted by switched sheets (#2763)

- A folded lumped RLC element on an addressed edge of `pinned_sheet_layout`
  was silently shorted when the sheet was on. It is now refused by name before
  stepping, at every layout value. Move the element or the layout switch off
  that edge.

### Fixed — Direct S-matrix scans and uniform runs now refuse unsupported full-tensor smoothing by name (#2751)

- The lumped/wire S-matrix scan called directly, and `rfx.runners.run_uniform` called directly, with `boundary="upml"` and `subpixel_smoothing="full_tensor"` ran the full tensor's diagonal without its off-diagonal part (S moved up to 2.9e-3 on a synthetic eps_r 4 sphere); they now refuse by name, as `run()` and `forward()` do.
- A traced `eps_r` under `full_tensor` on the direct scan is refused by name too.
- `run()`, `forward()` and every other admitted case are unchanged.

### Fixed — An oblique Bloch plane wave with subpixel smoothing, conformal PEC or a Kottke PEC occupancy returned wrong fields without warning, and with a pole material it stopped with a raw error; both are now refused by name before any step (#2736)

The electric-field updates for these inputs do not apply the Bloch phase. On a 24 mm εr 4
slab at 30°, smoothing gave |T| 0.832 against the Airy value 0.749 (+0.91 dB); Debye and
Lorentz slabs stopped with a scan-carry `TypeError`. An oblique Bloch plane wave is now
refused with subpixel smoothing (`True`, `'full_tensor'`, `'kottke_pec'`), conformal PEC,
a PEC occupancy override with `pec_occupancy_model='kottke'`, Debye or Lorentz poles, or an
anisotropic permittivity tensor passed to the low-level `run`. The message names the input
and the routes that work: normal incidence, or that input turned off.

### Fixed — Waveguide ports on square and 2:1 apertures launch the requested mode (#2730)

Where the requested mode shares its discrete cutoff with another (TE10/TE01 on a square guide, TE01/TE20 on a guide twice as wide as high, in whole cells), the default discrete port profile was a mix chosen by the eigensolver, 0.707/0.707 on a square guide, and could differ between machines.
The port now launches and reads the requested mode itself: on a 10 x 10-cell square guide the TE10 port's max |Ey| / max |Ez| is 9.2e-15 on a uniform mesh and 7.3e-15 on a graded one, and on a 20 x 10-cell guide the second mode, TE01, has max |Ez| / max |Ey| of 3.6e-14.
On every other aperture the port profiles and S are unchanged, bit for bit.

### Fixed — refuse zero-amplitude waveguide calculator ports (#2727)

- A waveguide port declared with amplitude 0.0 could produce an all-zero S
  column. `compute_waveguide_s_matrix` now refuses the declaration before
  building fields, naming every zero-amplitude port. The calculator drives
  each port in turn, so every waveguide port needs a nonzero amplitude.

### Fixed — On the graded mesh, a plane wave at 0 < |angle_deg| <= 0.01° over a structure finite along the tilt axis is refused as at 0°, instead of running unchecked (#2720)

The source realizes |angle_deg| <= 0.01° as normal incidence. The graded-mesh admission
still treated these angles as oblique and skipped the invariance check along y (`ez`) or
z (`ey`), so a structure finite along that axis ran without the check that refuses it at
0° (a plane wave on the graded mesh holds only for a structure uniform along y and z).
It is now refused with the message and remedy given at 0°. On the uniform mesh these
angles now give the 0° refusal text and remedy. `compute_rcs` also treats them as normal
incidence; before, above 1e-6° it took its oblique route, which refuses `ey`, graded grids
and targets that vary along z. Scenes admitted before run unchanged.

### Fixed — An oblique plane wave over a structure that varies along the tilt axis is refused instead of being solved as an array of the padded period (#2705)

A structure finite along the tilt axis, with absorbing side faces, is now refused
under an oblique periodic (Bloch) plane wave, including with `skip_preflight=True`.
For one scatterer, use `add_tfsf_source(closed_box=True, theta_deg=…, phi_deg=…,
polarization='s' or 'p')` in 3-D with CPML on all six faces. For an array, declare
that axis periodic. In the 16 mm-period bar example at dx 1 mm, the previous
49 mm solved period changed transmission by 2.3–3.5 dB.
Invariant slabs remain admitted; Method B keeps its absorbing tilt-axis faces.

### Changed — a dielectric Sphere or Cylinder too small to hold a cell is refused at every position (#2703)

- A non-PEC Sphere (a dielectric, magnetic or lossy body) whose radius is below half the diagonal of the cell that contains its centre (0.866 of the cell on a uniform mesh), or such a Cylinder whose radius is below half the diagonal of that cell's cross-section (0.707 of the cell), is now refused wherever it is placed. Before, such a body ran at some positions and was refused as "ZERO cells" at others, so a position sweep or a position gradient could cross from a result to a refusal. Dielectric bodies in this size range shifted a cavity mode 1.15–6.4× as much as the converged body does.
- The rule applies wherever an empty material volume is refused, including CSG leaves (a small Sphere used as a hole in `difference()`) and both passes of a refinement region. A 2D grid, a body centred outside the grid, and a traced centre or mesh keep the empty-cell rule; a traced radius is checked inside compiled code.
- `preflight()` warns ("Small dielectric body:") for an admitted dielectric Sphere, or a Cylinder across its radius, whose diameter is under three cells. With subpixel smoothing a sphere two cells across shifted the mode 1.30× as much as converged (1.25× without), a rod two cells across 1.10× (1.13×), and a sphere four cells across 1.07×.

### Fixed — whole-node-plane waveguide ports report the required cell span (#2696)

- Low-level waveguide ports that include the node row beyond a high electric wall now raise `ValueError` when they are built against a uniform `Grid`, run or extracted, with the cell span to use.
- Built from a scalar `dx` or a graded grid, `init_waveguide_port` and `init_multimode_waveguide_port` now warn (`PreflightWarning`) when the aperture is wider than the declared guide by more than half a cell; a caller's own stepping loop does not check the walls.
- Such a whole-node-plane port on a graded grid, stepped in a caller's own loop, no longer has the weight of the row outside the guide set to zero: its TE10 |S11| moves by up to 0.013 and |S21| by up to 0.0014 (a 40 × 20 mm guide, 2 mm transverse cells, graded along the guide, 4-10 GHz). Use the cell span.
- Previously, their second-mode S-parameter entries could be wrong by more than their magnitude.

### Fixed — graded runs spent about 0.5 ms of setup per declared probe, source or port re-checking absorber placement (#2680)

- The absorber-placement check for declared points now returns at once for a point inside the interior faces and reads
  the grid bounds once per check, instead of once per point.
- Setup before the first step of a graded `forward()` falls by 0.50 ms per declared point (6.4 s at 12,680 probes:
  113.6 s to 107.2 s on one 8-CPU node).
- The same points are refused with the same messages, and the recorded fields are bit-identical.

### Fixed — Wire-port radius advice distinguishes series inductance from electric storage (#2678)

- The no-radius advisory now explains that a declared radius adds electric
  storage on four E edges around each port cell, so S changes even at the lattice
  radius; the declared port is closer to the parallel-plate closed form.

### Fixed — waveguide S parameters below cutoff (#2676)

Waveguide modes at or below cutoff now report NaN for every affected S entry,
with one warning identifying the ports, modes and frequency bins that have no
power wave. Previously these bins could report |S| up to 7.5e25 or 3.82 in an
empty matched guide. Entries above both ports' cutoffs are unchanged.

### Fixed — A dielectric slab or disc thinner than a cell read the wrong permittivity under subpixel smoothing (#2659)

Under `subpixel_smoothing=True` (uniform and graded mesh) and `"kottke_pec"`, a `Box`, or a `Cylinder` cut cap to cap, with both faces inside one cell's averaging length was smoothed as if it had one face: its fill and the medium outside it were taken from the nearer face only. On a uniform mesh an εr 4 slab 0.3 of a cell thick read Ez 1.429 where the series average is 1.290, and Ex 2.2 where the parallel average is 1.9; on a graded mesh Ez read 1.538. Such a body now reads its own thickness and the medium on both sides: Ez 1.290 on both meshes and Ex 1.9 on the uniform one, for host and traced builds. The derivative of that Ez with respect to a face moves from 3.06 to 2.50 per mm (uniform) and from 2.96 to 2.08 per mm (graded). Every other cell is unchanged bit for bit; a thin `Sphere` and a `Cylinder` crossed through its radius keep the earlier rule (see known limitations). `"full_tensor"` keeps its own rule inside the domain, but its absorber-pad cells read the diagonal smoother, so a thin slab reaching into the pad now reads there the values above (Ez 1.290 and Ex 1.9 instead of 1.429 and 2.2).

The permittivity build takes longer: on a 57×48×48 periodic scene a traced build went from 5.1 s to 6.6 s and a host build from 0.08 s to 0.12 s.

### Added — Spatial Drude and Lorentz pole maps: one pole whose strength and damping vary from cell to cell (#2658)

Declare one spatial Drude or Lorentz pole with `LorentzPoleMap`, `drude_pole_map` or `lorentz_pole_map`: its
strength and damping are functions of the physical cell-centre coordinates, on uniform and graded meshes, and the map
shares one polarization state across its occupied cells. A map with one value everywhere gives the scalar pole's
fields bit for bit. A reverse-mode gradient through a map whose damping is one value over its cells uses the scalar
pole's memory (measured ratio 1.00002 at 9000 steps); a map whose damping varies uses about 3x the scalar pole's
memory per step. Under `jax.grad` a callable must stay finite, with a finite derivative, at cell centres outside the
material. distributed_v2, distributed_nu, subgridded runs, design export, scalar material fitting, grid-less
realization and prebuilt tuple a/b coefficients refuse maps by name.

### Changed — rfx source comments and docstrings no longer name who ordered a rule or where a private record lives; the rules, facts and numbers are unchanged (#2648)

### Fixed — Coax-MSL transitions refuse unsupported MSL port modes before assembly (#2646)

`compute_coax_msl_transition` fed every microstrip port with the static-Laplace profile, so a port declared
`mode="uniform"` or `mode="eigenmode"` ran a different port model without a warning (same cause as #2619).
MSL modes other than `laplace` now raise `RfxUnsupported`, naming the port, its mode and the remedy:
`mode="laplace"` (the default).

### Changed — the coax plane V/I extraction, line reflection and two-port wave solve are built in rfx.measurement.coax_records (#2642)

rfx.sources.coaxial_port re-exports the same objects.

### Fixed — A microstrip port declared with `mode="uniform"` on a graded grid was fed and terminated with the static-Laplace profile; it now gets the uniform feed, as on a uniform grid (#2641)

On identical cells the uniform and graded runners now give bitwise-equal port records and S for the same
declaration. On the contract line the graded |S11| moves from 0.1827 to 0.1975 at 2 GHz, from 0.3736 to 0.3600 at
6 GHz and from 0.2827 to 0.3067 at 10 GHz; the complex change |ΔS21| is 0.021, 0.0095 and 0.0097 at the same frequencies.
`mode="laplace"`, the default, and the graded refusal of `mode="eigenmode"` are unchanged.

### Fixed — Directivity and gain read low when the φ grid repeats the 0/2π seam or is uneven (#2639)

`directivity()`, and `antenna_gain()` / `antenna_gain_dB()` without `input_power`, read low and `antenna_efficiency()` read high when the φ grid repeated the 0/2π seam sample (`np.linspace(0, 2*np.pi, N)`) or was unevenly spaced: the seam was counted twice and uneven weights summed to more than 2π. They now use periodic trapezoid weights that sum to 2π. With the seam repeated on N even samples, directivity and gain rise by 10·log10(N/(N−1)) dB: 0.35 dB at 13 samples, 0.09 dB at 49 (the patch tutorial's grid), 0.012 dB at 361. On φ = [0, 1, 2, 5] rad a Hertzian dipole reads 1.7609 dBi instead of 1.2917 dBi. Evenly spaced grids without the seam repeat, a single φ sample and realized gain with `input_power` change by rounding only.

A θ grid may leave at most 0.02 rad uncovered beyond each end sample's own cell; a fine grid stopping 0.01 rad short of a pole is now accepted. `maximize_directivity` reads the same φ weights; on its default grid its radiated power moves by one float32 step.

### Added — Compare pole gradients across longer records with per-record selection diagnostics (#2634)
`gradient_witness(..., against="longer_record", pole_target=f,
ringdown=(res, res_longer))` now checks each record's main-window pole selection.
Its note reports both selected frequencies and 1/Q values, record lengths and ratio.
A failed or nonunique selection names the affected record and returns
`judged=False`, `ok=False`, and a NaN value. Selections separated by more than
the finer record's resolution also cannot be judged.
A pair without `pole_target` checks each record's completion status.
Pass concrete, unbatched results, returned as aux alongside each gradient.

### Fixed — float64 runs with UPML or an oblique Bloch TF/SF source refuse instead of computing in float32 (#2630)

A `precision="float64"` simulation with `boundary="upml"` stepped its UPML update in float32 arithmetic, and one with an oblique Bloch TF/SF source stepped complex64 fields, so its results carried float32 rounding (about 1e-7 relative) under a float64 declaration. Both now raise `RfxUnsupported` before the first step, from `run()` and `forward()`; declare `precision="float32"`, use `boundary="cpml"`, or use normal incidence. float32 runs are unchanged.
Other float64 runs still build some model arrays (permittivity, conductivity, pole edge weights, CPML profiles, graded metrics, conformal operands, TF/SF coefficients) at float32 precision, up to about 1e-7 relative; a contract test names each one, and the list may only shrink.

### Fixed — Subpixel smoothing now sees a dielectric gap thinner than half a cell (#2623)

Two εr 4 Boxes with a 0.1 mm air gap on 0.5 mm cells: the Ez sample across the gap read 4.0, as if the volumes touched. It now reads the cell's content, 2.5, and its derivative with respect to the gap's face position is −9.375 per mm instead of 0. Smoothing reads the declared content along each sample's normal beyond its face, in declaration order and with periodic images, for Box, Sphere and Cylinder neighbours, on uniform and graded meshes, with `subpixel_smoothing=True`, the dielectric stage of `"kottke_pec"` and the `"full_tensor"` node tensor.

A run with nothing traced costs the same (1000 smoothed steps at 131 k cells: 1.24 s before, 1.27 s after). A gradient with respect to a shape coordinate pays a traced build: with two periodic axes 0.69 s at 19 k cells, 5.4 s at 131 k and 45 s at 1 M (about 900 to 7,000 time steps per build), plus 22–62 s of first-call compile; without periodic axes 0.061 s at 137 k cells (#2622). A permittivity gradient pays 0.085 s per build at 131 k cells.

### Changed — the field probes, DFT and flux monitors and the port V/I and S decompositions are built in rfx.measurement.probes (#2617)

rfx.probes.probes re-exports the same objects.

### Fixed — `add_wall_loss` on a uniform mesh lost slightly too much power on each lossy high domain face (#2615)

- The uniform mesh now holds the magnetic row half a cell outside every non-periodic high domain face at zero, as the graded
  mesh does. In a 30 x 12 x 24 mm cavity with 5.8e5 S/m walls at 8 GHz on 1 mm cells, Q rises by 2.4e-4 (x pair), 1.8e-4 (y)
  and 1.5e-4 (z) and matches the graded mesh. A uniform-mesh `Simulation` without wall loss moves too: four of the 20
  shipped examples, all with a CPML, move. Three gradient examples move at rounding level (losses by 5e-7 to 3e-6
  relative), and the far-field example's printed ring-down settling level moves from -66.8 to -80.2 dB, a change of
  the pole fit behind that level and not of the field, while its directivity stays 1.761 dBi: the probe's field moves
  by at most 1.1e-5 of its peak, the fit over the main window no longer returns a slow non-oscillating pole (the
  tail's share of the 8 GHz transform falls from 4.6e-4 to 9.8e-5), and the fit over the check window returns it
  before and after (5.1046e-4 against 5.1053e-4; #1687).
- Low-level runs whose `pec_axes` withholds a face's PEC: behind a CPML, S, port V/I and probe records of `run`,
  `run_until_decay` and the five `rfx.measurement.waveguide_s` extractors move by at most 1.6e-6 relative; a face with no
  wall and no absorber now ends as a magnetic wall half a cell outside on both sides (a 24 mm cube: 5.09 to 8.48 GHz with
  `pec_axes=""`, 9.31 to 10.68 GHz with `pec_axes="xy"`).
- A low-level `WaveguidePort` given the whole node plane (`y_slice=(0, grid.ny)`) drives and reads the row outside the high
  wall: its second-mode S entries move by 11 % of the largest flux-extracted entry in a two-mode test, fields inside the guide
  by about 3e-7, and they already differed from the cell-span port's by more than their size. `Simulation` ports do not move.

### Fixed — Occupancy of a watertight imported mesh is counted per grid line, not per grid point (#2612)

Before the first time step, rfx decides which cells lie inside an imported mesh (`MeshShape`). For a watertight
mesh it now counts surface crossings once per grid line instead of casting a ray from every cell centre, so the
cost no longer grows as (cells) x (triangles). On eleven spheres and grids it marks exactly the same cells as before.
A 20,480-triangle sphere at 2 mm cells took 9 min and 34 GiB before; its occupancy now takes 0.06 s and adds
0.08 GiB. A 5,120-triangle sphere at 1.4 mm cells went from 5.6 min and 25 GiB to 0.07 s. A mesh that is not
watertight is handled as before: refused by default, and the old test under `validate=False`.

### Changed — the S-parameter helpers (power-wave assembly, MSL wave split, passivity and setup advisories) are built in rfx.measurement.sparam_assembly and rfx.measurement.sparam_advisories (#2606)

rfx.sparams._common and rfx.api._sparams re-export the same objects.

### Changed — Ring-down runs keep the model's probe list unchanged during the call. (#2605)

Ring-down probes now reach measurement plans without changing the model's probe list; results are unchanged.

### Fixed — Image selection for periodic seam geometry (#2600)

Conformal PEC near the HIGH seam now uses the nearest image: the recorded
sphere's free edge is 0.70 instead of 0.97 (reflected-power error up to 2.4e-3
at λ/21). Dielectric smoothing and full-tensor operands beside periodic seams
also change where a far image was read: review cases differed by up to 0.628
in node operands, 0.148 in Kottke permittivity, and 0.166 beside a Box.

### Changed — the Debye poles' update coefficients and initial state are built in `rfx.model.dispersive_poles` (#2597)

- `init_debye`, `debye_e_coeffs`, `debye_pole_coeffs`, `DebyeCoeffs`, `DebyeState`, `per_component`, `pole_edge_fractions` and `pole_reach` keep their import path `rfx.materials.debye`, which gives the same objects; `DebyePole` and `debye_e_component` stay defined there.
- No field, S-parameter or gradient changes.

### Added — Default conformal PEC in uniform forward scans (#2595)

Uniform `forward()` and lumped/wire S-matrix scans now carry
the default conformal PEC operands used by `run()`. Material and source
parameters may be differentiated; traced PEC geometry, `optimize()`, and
`topology_optimize()` remain refused.

### Changed — the lumped and wire ports' load stamping into the material arrays is defined in `rfx.model.lumped_stamp` (#2591)

- `setup_lumped_port`, `setup_wire_port`, `stamp_lumped_sigma`, `stamp_lumped_eps`, `port_sigma`, `port_dual_transverse`, `port_d_parallel` and `wire_port_edge_span` keep their old import paths (`rfx.sources.sources`, and `rfx.sources` or `rfx` where exported), which give the same objects.
- No field, S-parameter or gradient changes.

### Added — wire ports with a radius on multiple devices (#2590)

Wire ports declared with `add_port(..., extent=..., radius=...)` now run on
multiple devices on uniform and graded meshes, through `run(devices=...)`
and `forward(distributed=True)`, using the one-device radius model.
The existing local mesh, radius bound, solver and material restrictions remain.
Realized-model captures publish zero outside the domain for material increments.

### Fixed — Coax matched sheets preserve the line permittivity (#2589)

Coax matched sheets now add conductance while keeping the host dielectric.
The matched reflection reads the same physical end-capacitance floor at every
mesh: -31.9 dB at 0.4 mm, previously -40.2 dB because the sheet replaced the
line fill with vacuum. One-port, two-port and transition feeds share the fix;
the two-port S matrix is unchanged by construction.

### Changed — Prepare graded cell geometry tables (#2587)

No user-visible change; graded tables are formed but not yet admitted.

### Fixed — float32 Drude and Lorentz media no longer grow without bound or shift eps below f_p (#2582)
- In float32, a Drude pole's stored update coefficients summed to a value that is not exactly 1 (a + b ≠ 1). That left a false restoring force on the polarization: eps was wrong below the plasma frequency, and at some collision rates the field grew without bound after the source stopped (#2564).
- The polarization update now carries P and its per-step increment. Every solver path and the stability check form its coefficients with one function, `rfx.materials.lorentz.pole_update_coeffs`, and a Drude pole's restoring term is now exactly 0.
- A float32 Drude-filled PEC box at f_p = 1 GHz now resonates within 3.5e-7 (relative) of the closed form at three collision rates on the uniform path, and within 3.7e-7 at one collision rate on each of the graded, distributed, remat and until_decay paths. A Lorentz-filled box meets the same 3.5e-7 on the uniform path.
- It no longer grows after the source stops: on the uniform path its amplitude decays at a rate within 1 % of float64's. Debye media are bit-identical.
- Gradients through a Drude pole are unchanged: reverse-mode AD matches a central difference to 5e-7 in float64.
- The float64 workaround from #2564 is no longer needed.

### Added — A Lorentz or Drude strength can be declared as `rfx.RelativeStrength(reference, value)`, so its float32 reverse gradient no longer flushes to zero (#2581)

Declare a dimensionless Lorentz/Drude strength with `rfx.RelativeStrength(reference, value)`
to retain float32 reverse gradients when the SI strength's cotangent underflows.
`drude_pole(..., density=...)` accepts relative density; `lorentz_pole(..., relative=True)`
uses the permittivity contribution as the dimensionless value.
Opt into SI underflow warnings with `RFX_POLE_UNDERFLOW_CHECK=1` before the first call;
a cached compile keeps the old setting. The check is off by default.
The warning detects a nonzero incoming cotangent whose SI replay falls below the
smallest normal float32 value (1.2e-38), returning zero on backends that flush
subnormal values and losing precision on those that keep them.

### Fixed — conformal PEC uses one metal model in field and waveguide solves (#2580)

Waveguide S-matrix solves now use conformal PEC fractions without an extra volume staircase.
For the measured WR-90 PEC sphere, |S11| falls by 4.01–4.32 dB at 18 cells across the guide
and 1.85–1.98 dB at 36 cells; |S21| rises by 0.61–0.81 dB and 0.21–0.29 dB, respectively.
Both meshes reproduce the reference lane using run()'s conductor rule exactly.
Node-plane PEC boxes remain present even when only one cell thick: the measured run()
short's behind/front Ez energy falls from 1.0003 to exactly 0.0.
Strict waveguide admission now evaluates conformal open faces consistently with run().

### Changed — source modules import their grid and source-spec types from the modules that define them, and the coaxial line's stamping and TEM plane-source builder are defined in `rfx.model.coax_stamp` (#2578)

- `MagneticSourceSpec` is now defined in `rfx._internal._uniform_specs`; `rfx.simulation.MagneticSourceSpec` is the same class.
- `stamp_coaxial_line`, `stamp_coaxial_short_plane`, `stamp_coaxial_annular_resistor`, `build_coaxial_tem_plane_source_specs` and `CoaxialPlaneSourceSpec` keep their old import paths (`rfx.sources.coaxial_port`, `rfx.sources`, `rfx`), which give the same objects.
- No field, S-parameter or gradient changes.

### Changed — conformal PEC geometry is formed in a cell geometry table (#2575)

- Internal: conformal PEC geometry is formed once in a cell geometry table; results unchanged.

### Changed — Compile waveguide records from the measurement plan (#2572)

Waveguide V/I records may move by float32 rounding of the aperture sum; fields are unchanged.

### Fixed — Subpixel smoothing solved a later shape as an earlier material when its eps_r repeated one declared before (#2567)

- With `subpixel_smoothing=True`, `"kottke_pec"` or `"full_tensor"`, a later shape whose eps_r equals an earlier shape's eps_r is now painted in declared order, so a later entry wins as it does with smoothing off.
- Before, an εr 4 Box nested in an εr 10.2 Box read 10.2 inside when another εr 4 shape was declared first (about 155 % in that body's permittivity). Adding that small block moved a cavity resonance by −1.71 %; it now moves it by −0.0145 %.
- A same-eps entry joins its most recent group only when every entry in a later-painted group is farther than twice the maximum cell width; joined shapes still form one body with no interface between them.
- Traced mesh widths use declared `nominal_profiles` for that maximum; a reach-dependent join without them names the two entries and refuses.
- Uniform and graded meshes; scenes with no repeated eps_r are unchanged bit for bit.

### Added — add_wall_loss: conductor loss on PEC solid and domain faces (#2566)

- Declare frozen-frequency conductor loss with `Simulation.add_wall_loss(sigma_bulk=..., f0=..., shape=... or faces=...)` on closed PEC boxes and PEC solids; a 30 x 12 x 24 mm cavity's TE101 Q matches the closed form per wall pair within 1 % on a 1.5 mm mesh and 0.22 % on 0.75 mm.
- Uniform and graded `run()` / `forward()` keep the opaque PEC wall and port geometry.
- Behaviour change: lanes that do not carry the declaration refuse it by name, including a lossy face entering a CPML pad and the design, scene, geometry, report, dataset and SDF exports; the f0-film warning and the on-face f0 refusal now point to `add_wall_loss`.

### Fixed — geometry crossing multiple absorber axes names every crossed axis (#2553)

- A shape crossing the absorber on two axes now gets a finding for each axis.
  Previously only the first crossing in x, y, z order was named.
- Findings still aggregate geometry entries per axis and name the worst overshoot.

### Fixed — waveguide preflight side order and cutoff (#2552)

Waveguide preflight now uses the solver's side order and cutoff. An evanescent
launch with the larger side on the v axis is now warned, and a propagating mode
is no longer falsely warned because its transverse sides were sorted by size.
Multimode checks use the builder's spans to name the lowest-cutoff mode it drives.

### Changed — waveguide refusal and junction warning text (#2549)

- The multiport waveguide refusal now names both run() and forward(), including when raised from forward().
- The junction probe-clearance warning no longer quotes a residual from an unrecorded geometry.

### Added — Float64 on graded Yee meshes (#2538)

Single-device graded meshes now accept `precision="float64"` in `run()`, `forward()`, the waveguide S-matrix, and the wire/lumped S calculator. Preflight no longer reports the graded precision warning for float64; mixed precision remains unsupported there.
Uniform float64 CPML now forms E/H coefficients in float64; uniform ADE and source samples already used float64. Graded float64 CPML, ADE coefficients, and source samples now all use float64.
On the synthetic B1 box at 12/36 steps, the uniform float64 change measured at most 3.624e-8 relative in probe series and 5.377e-8 across probe, objective, and gradient records; graded and uniform float64 records agree exactly on that box (a box with Debye or Drude media differs by about one float64 rounding unit).
A synthetic PEC Drude box check compares graded float64, graded float32, and uniform float64. Its graded float64 criterion is at most two unmatched poles in each record window, with all 12 physical poles matched; a missed physical pole makes that window inconclusive. This criterion applies only to the synthetic box.

### Fixed — a YAML config's wire port accepts `radius` (#2536)

Preflight's wire-port advisory tells the user to declare a radius, but the
YAML config loader refused a `radius:` key on a port. The loader now passes it
to `add_port`, which keeps deciding (a radius above 0.20 x the transverse cell
is refused as before). `examples/config/microstrip_thru.yaml` declares 0.1 mm
on both ports: the wire-port advisory is gone, and S11 and S21 on its 0.5 mm
mesh move by at most 0.028 and 0.026 (complex, 2-10 GHz).

### Changed — S-parameter preflight imports (#2533)

The S-parameter calculators import preflight checks from `rfx.preflight` directly; no result changes.

### Changed — Single-device measurement steps read retained plan monitors; no user value moves (#2525)

Uniform and graded run, forward, and until-decay paths compile NTFF and current-moment monitors from the attached measurement plan, checking stencils, presence, frequencies, and carry shapes.

### Changed — a probe, point source or port inside the CPML pad is refused unless the object opts in (#2517)

- Points in the CPML pad (probes, point sources, lumped and wire ports), previously warned about, are now refused at preflight and before any step. Set `allow_in_absorber=True` on the individual add call to keep the pad position; the attenuation warning remains. Positions beyond the grid are always refused.
- On graded grids these pad points previously moved to the interior edge; the opt-in now uses the actual padded node index.
- The same rule covers batched material sweeps and differentiable material fits; the opt-in survives design export/load and automatic ringdown probes.
- Float32-rounded domain endpoints are admitted within the existing on-node band.

### Fixed — record every completed waveguide-port step (#2510)

An N-step run's waveguide-port V/I record now holds N samples, with no
unwritten zero last sample. S extraction sums the one added sample, the field
still in the guide at the last step. On a settled 40-period WR-90 record the
largest change |dS| is 1.9e-5. A record that ends while field is still in the
guide moves more: |dS| reaches 1.6e-2 on a 4-period WR-90 record, and at least
4.4e-3 on the 200-step S11 design example
(`examples/inverse_design/differentiable_s11_design.py`; its largest |S| went
from 0.1444 to 0.1489), whose objective rose 6 %.

### Fixed — wire reference-plane S uses one wave definition (#2509)

With `reference_plane_cells` on every wire port, `run()` returns S of the line between the planes in one wave definition: S = B·A^-1 over both drive passes.
On the 16 mm thru with N=10 planes, |S11| is 0.0005–0.0025 (was 0.026–0.075 from the per-cell diagonal at N=3; 0.036–0.297 without the option, including feed transitions).
S21 moves at second order in the far termination's reflection, by at most 3.8e-4 in complex value; a partial opt-in is refused.
`run()` now refuses `reference_plane_cells` when fewer than two wire ports are in the S solve; with one wire port it used to ignore the option.

### Fixed — Settling at voltage nulls (#2507)

Settling checks now exclude channels below the −40 dB amplitude bar relative
to records of the same quantity and drive, and report them in `dropped_per_bin`.
Settled lines no longer fail solely because a measurement plane lies at a voltage null.

### Added — Coax one-port settling witness (#2506)

Coax one-port reflection results now include `settling_db` and `settling_witness`
for short, open, and matched loads, with the same −40 dB check as the two-port.
Differentiable `eps_scale` runs return `nan` with an undetermined witness.

### Added — Preflight warns where an f0 sheet loses its conductor loss (#2504)

Preflight warns when an f0 surface-impedance sheet has conductors on both sides
or shares edges with PEC, using the realized uniform or graded mesh.
The warning identifies the sheet and missing loss and recommends a thick lossy
Box for a lossy wall until conductor-face wall loss is available.
An f0 sheet realized on a PEC domain face is now refused because its loss would be dropped.

### Changed — single-device uniform and graded runs read their DFT-plane and flux-monitor settings from the measurement plan (#2499)

- Plane position and region, frequencies, window and normal-H averaging now come from the plan attached to the run; no user value moves (bit-identical spectra, time records and S-parameters).

### Fixed — `subpixel_smoothing="full_tensor"` no longer jumps at a box edge on a grid node (#2497)

- The build gave each node one plane, the nearest face; at a box edge on a node, or on the bisector of
  one, rounding chose the face. A face moved by 1e-12 m changed a 20-step loss by up to 15 % (eps_r 10).
- Nodes within 1.25 times their support reach of an axis-aligned Box now take the exact content of the
  Boxes on each edge support. On overlapping Boxes these triplets carry the Boxes' content in declared
  order, as the assembled model paints them; the solved diagonal inside a nested Box still follows the
  grouping by permittivity value. Every other node keeps its values bit for bit.
- Next to a sphere, a cylinder or another non-Box shape the exact and the old values are blended over one
  cell; within reach of such a shape the old values stay.
- Capability change: with a Box in the scene, a traced shape coordinate or mesh profile is now refused by name (main admitted it); `subpixel_smoothing=True` still admits it (#2473).
- More than eight boxes meeting one edge support are refused by name.

### Added — Differentiable ringdown poles (#2494)

`forward(ringdown=...)` now returns poles and completion masks for both windows.
Select an isolated resonance with `pole(f_target)` to differentiate its frequency
and loss (`1/Q`); the pole-target gradient witness reports when it cannot judge.
A synthetic closed-box check compares summed conductivity and permittivity
sensitivities with closed forms at a relative-error bar of `1e-2`.

### Changed — far-field implementations live in rfx.measurement (#2493)

- Far-field, NTFF-surface and current-moment implementations now live in rfx.measurement; old import paths re-export every name; no result changes.

### Fixed — forward() refuses wire reference planes (#2492)

- `forward()` now refuses `reference_plane_cells`, which it accepted without using; its S21 phase differed from `run()` by 14–33 degrees on the issue's 16 mm thru.

### Fixed — the coax two-port and coax-to-microstrip transition refer their waves to the line the mesh builds, not the drawn radii (#2490)

- The 50-ohm S parameters now use the built coax line impedance, taken from the solved TEM profile on the stamped mask, when referring waves to the registered port impedance. `line_impedances` reports that value.
- On these meshes the built coax line is 40-44 ohm for a drawn 48.6 ohm. For the SMA line (pin 0.635 mm, shell 2.055 mm, eps_r 2.1) at 0.4 mm cells it is 40.55 ohm, and the 50-ohm |S11| envelope moves from -30.88 dB to -13.70 dB.
- A matched coax through-line now reads a 50-ohm |S11| of up to about 0.14. The cause is the staircased line, not the port: the port's own reflection stays below 1e-4.
- End resistor targets are unchanged.

### Fixed — refuse multiple waveguide ports in one record (#2488)

- Uniform `forward()` and graded `run()`/`forward()` now raise the same single-waveguide-port error as uniform `run()`, including when a port has amplitude zero. The message points to `compute_waveguide_s_matrix()` for multiport scattering.
- Previously, each port's S11 included the other port's drive: the issue's lossless eps_r 2.2 step returned |S11| 1.60 against the isolated 0.533.

### Fixed — topology_optimize and multiport run() S-parameters admit a CPML domain that forward() admits (#2483)

- Since the 1 % realization verdict, a domain whose length on a CPML axis is not a whole number of cells (15 mm at 2.998 mm cells is built as 6 cells, +19.9 %) was refused with `RfxRefusal` by `topology_optimize()` before its first iteration, by `run(compute_s_params=True)` with two or more lumped or wire ports (or with `s_param_n_steps` different from the run's steps), by `compute_lumped_wire_s_matrix_via_scan()` and by the mixed lumped/MSL S stage.
- `forward()` and `run()` without these S solves admitted it; every path now admits it the same way.

### Fixed — wire-port radius advice uses the finest mesh in a refinement ladder (#2479)

- The radius-less wire-port warning now tells users to choose a radius at most 0.20 x the finest transverse cell they will run, so one fixed radius is admitted on every mesh of the ladder. Previously it named the coarsest mesh, whose radius finer meshes refuse.

### Changed — resonance lists and ring-down use one matrix-pencil body (#2478)

- `rfx.matrix_pencil`, `Result.find_resonances` and `matrix_pencil_from_probe` now use the same matrix-pencil code as `rfx.ringdown`. On decaying modes, frequencies and Q are unchanged to float64 rounding: at most 6e-13 relative in frequency and 2.5e-7 in Q on the test records.
- On a lossless record the decay rate is only rounding, so its sign and the reported Q (already a windowing artefact) can change. The frequency is unchanged.
- Records with a peak below about 1e-27 now return their modes. Before, a fixed singular-value floor lost them.
- An all-NaN record returns an empty list instead of raising `LinAlgError`.

### Fixed — preflight judges waveguide pulses at the driven source centre (#2475)

- For a waveguide port with `f0` omitted, preflight's unresolved/undriven-pulse
  check now uses the measurement band centre that the run drives, instead of
  `freq_max/2`, on uniform and graded meshes.

### Added — Preflight finding targets (#2470)

Preflight findings now identify affected objects by their realization labels,
distinguish object, region and whole-model checks, and include grid bounds
when available. Applications can use these fields to select objects or
highlight cells while existing messages and locations remain unchanged.
The half-node placement check no longer reports library-internal witness probes.

### Fixed — omitted waveguide source centres agree across meshes (#2465)

- A waveguide port with `f0` omitted on a graded mesh is now driven at the centre
  of its measurement band, as on a uniform mesh. Previously it used `freq_max/2`:
  6.2 GHz at `freq_max=12.4 GHz`, below the WR-90 TE10 cutoff, with `|S11|` up to
  2.0 on a matched guide.

### Fixed — a gradient over a material's permittivity now passes through subpixel smoothing (#2462)

- `jax.grad`, `jax.jit` and `jax.vmap` over `eps_r` with `subpixel_smoothing` on stopped with
  `TypeError: unhashable type`: the smoother grouped shapes by the permittivity value. Shapes are now
  grouped by medium: equal concrete values as before (concrete runs unchanged bit for bit), a traced
  value by its tracer, so one traced material is one medium.
- A traced `eps_r` now runs with `True` (uniform and graded) and `"kottke_pec"` (uniform); `"full_tensor"`
  refuses it by name until #2441 (under a trace it solves a different model on a face on grid nodes).
- Two materials given different tracers are two media even when their values are equal: their shared
  face is smoothed as an interface, and where they overlap the one declared last wins.
- Under a trace the curved high-contrast advisory warns that it was not judged and names the material.
- `forward()` still needs `skip_preflight=True` with a traced `eps_r` (known limitations).

### Fixed — graded boundary cells respect profile precision (#2460)

- A float32 graded profile is admitted when its end cells equal the boundary width within float32 resolution.
- Traced profiles now check their end cells against the stored boundary width when values become available.

### Changed — one-device uniform and graded steps sample probes and lumped/wire ports from the attached measurement plan (#2459)

- No user value moves: records, fields and S-parameters are bit-identical; a uniform probe sample of -0.0 may now read +0.0.
- forward()'s default probes at port positions are now owners of the plan.

### Fixed — far-field gradient memory (#2448)

- Under `jax.grad`, `compute_far_field_jax` now forms one NTFF face's phase factor at a time and rebuilds it in the backward pass, instead of keeping the factors of every face and every direction chunk. On a 77³-cell test with six 40×40 faces, 3 frequencies and 48×72 directions, the far-field share of gradient memory fell from about 1.0 to 0.13 of the full phase array (CPU and GPU) when the directions are not split, and to under 0.1 % when `max_phase_bytes` splits them into 4 or 16 chunks.
- Split and unsplit calls now agree to float rounding (within 1e-4 of the field peak), not to the bit.
- Faces are padded to the largest face's cell count, so on a flat NTFF box the transform takes longer: on a 64×64×6-cell box with 3 frequencies and 48×72 directions (CPU), the far-field `value_and_grad` alone went from 0.7 s to 2.1 s, and a whole differentiated run (FDTD solve plus far field) took 1.22–1.24× as long at 200 steps and 1.07–1.09× at 800 steps. On the cubic test the whole run was unchanged within 3 %.

### Fixed — a soft point source is no longer listed as a lumped port (#2444)

- `Simulation.realized_geometry().ports` (and the run result's record) lists only `add_port` ports.
- A soft point source from `add_source` appears once, as a `soft_point` row in `.sources`;
  before, it also appeared as a `lumped` port on the same edge, under the same `port[i]` label.
- Field and S-parameter numbers are unchanged: the solver already treated it as a soft source.
- `add_port` and `add_msl_port` now refuse non-finite impedance (NaN and positive or negative infinity).

### Changed — off-grid metal whose solved size misses its drawing by more than 1 % is refused under strict snap (#2439)
Off-grid geometry is checked against the dimensions realized by the solver.
Metal dimensions missing their drawing by more than 1% refuse under strict snap and warn under declared snap;
material volumes warn in either mode, with extent and centroid differences in one message per volume.
Graded x/y profiles are checked against the declared domain length; periodic extents compare wrapped occupancy.
Points report node shifts without warnings; a point outside the interior behaves as before.
Conductors a port builds (wire-port wires, coax pin and shell) are judged by the port, not by this check.
Smoothed volumes and conformal open areas use integral comparisons; a missing analytic reference reports "not judged".
The conformal waveguide S-matrix reports "not evaluated: conformal" in its record; uniform run() is evaluated.
skip_preflight=True skips advisories only; an assembly error found while building the record is a preflight finding.
Wire spans include the full stepped edges, including a single-cell port.

### Fixed — a graded-mesh plane wave with `subpixel_smoothing="full_tensor"` is no longer refused for every geometry (#2433)

- A TF/SF plane wave on a graded mesh with `full_tensor` smoothing was refused even with no metal, because the domain walls were recorded as conductors and the smoothing's on/off mask was judged as a material.
- The admission now judges the conductors and the coupling the update applies. Runs admitted before are unchanged bit for bit.
- A dielectric slab under a normal-incidence plane wave now gives the same reflection and transmission on the graded mesh as on the uniform mesh, within 0.015 dB.
- Structures that vary across the plane wave, and oblique incidence on a graded mesh, are still refused.

### Added — Warn once on Linux hosts with a low memory mapping limit (#2432)

- rfx warns once per process when vm.max_map_count is below 262,144, with remedies for compiling many distinct grids. Numerical results are unchanged.

### Changed — multi-device graded runs no longer copy the whole Ez slab each step (#2428)

- Fields, probe samples and port records are bitwise unchanged; the step is about 3 % faster on two GPUs at 144³ and 236³.
- Gradients on the row the E exchange sends may differ by float32 rounding (at most 5 ULP measured).

### Changed — every run now carries one measurement plan built from its own grid, conductors and periodic flags (#2424)

- Results are unchanged on every path: fields, records and S-parameters are bit-identical.
- On the uniform, graded, multi-device and subgridded paths, run() and forward() attach the plan before the first step; nothing reads it yet.
- Traced frequencies, time step and DFT window are kept as traced values. A traced probe, plane, flux or NTFF position is refused before the first step with `TracedStructureRefusal`, so `optimize(jit=True)` still falls back to the eager route.

### Fixed — closed-box until_decay reads the after-drive energy on the uniform mesh (#2420)

- Uniform-mesh `until_decay` in a closed box (no `radiated_flux_box`) now stops on the
  after-drive field energy, as the graded mesh does. The former single-point rule stopped a
  lossy dielectric cube at step 400 with 98.4 % of its after-drive energy left; its spectrum
  differed by 1.04 of the band peak from a 20,000-step record.
- A lossless closed box now runs to `decay_max_steps` with a cap warning instead of stopping
  on a quiet sample.
- The energy cap message gives the after-drive reference as a fraction of the drive's peak energy.
- `decay_monitor_component` and `decay_monitor_position` no longer affect the stop; passing
  either raises a DeprecationWarning.

### Changed — closed-box TF/SF shares the uniform multi-device time step (#2413)

- Closed-box TF/SF on several devices now runs the same per-slab time step as every other multi-device uniform run.
- Results are unchanged bit for bit, with no new refusals.

### Fixed — gradients over a packed parameter array on the graded multi-device path (#2411, #2412)

- `jax.grad` over one array holding a material eps_r and a source amplitude, on a graded mesh with `forward(distributed=True)` on several devices, raised `Received incompatible devices`; it now returns the gradient, equal to the separate-argument gradient, on the caller's devices. Forward results are unchanged.

### Changed — subpixel_smoothing="kottke_pec" with a PEC volume now warns that it is experimental and not recommended for metal (#2403)

Uniform single-device `run()` and `forward()` now warn once per Simulation when this option is used with a PEC volume; see known limitations, "A metal face resting on a dielectric between grid nodes".
`True`, `False`, and models without a PEC volume do not emit this warning.

### Changed — Coax-MSL calculator private stages (#2399)

- compute_coax_msl_transition split into private stages; no change for users.

### Fixed — shared faces within one dielectric use its bulk permittivity (#2392)

- Touching εr=4 shapes read 4.0 at on- and off-node shared faces with Yee
  and node tensors on uniform and graded grids, including traced geometry.
- An εr=4 Box spanning one periodic unit cell reads 4.0 at its shared face.
- Splitting the εr=10.2 cavity layer at z=4.95 or 5.0 mm leaves all Yee
  operands unchanged. At 200 periods, split/unsplit TM and TE errors are
  -0.057075% and -0.137781% against the analytic cavity.
- Gaps of at least half a cell are seen: a 0.45 mm gap on 0.5 mm cells reads
  Ez=1.047120, its one-Box value; a sub-half-cell 0.1 mm gap reads 4.0 (series 2.5).
- The measured outer seam cell reads 4.0 versus 3.4 for one Box.

### Changed — private mixed S-matrix stages (#2389)

compute_mixed_s_matrix split into private stages; no change for users.

### Changed — private waveguide calculator stages (#2388)

compute_waveguide_s_matrix split into private stages; no change for users.

### Changed — MSL calculator private stages (#2387)

- compute_msl_s_matrix split into private stages; no change for users.

### Fixed — shared dielectric faces use both bulk permittivities (#2386)

- Subpixel smoothing uses both bulk media for touching dielectric volumes of
  different permittivity on uniform and graded meshes, including `"full_tensor"` and supported
  `"kottke_pec"` paths, independently of the two volumes' declaration order.
- In the 20 × 13 × 7 mm PEC cavity with touching εr 3.38 and 10.2 layers,
  the 0.5 mm mesh's TM resonance error changes from +1.5171% to −0.0571%
  against the closed form; the identification indicator passes in both runs.

### Changed — uniform multi-device runs step through the one-device time step on each slab (#2355)

- `run(devices=...)` and `forward(distributed=True)` on a uniform grid now call the same time step as a one-device run,
  wrapped per x slab, instead of a separate multi-device loop. Fields, probes, port waves, S-parameters, flux and far
  field are bit-identical to the previous multi-device results. Closed-box TF/SF keeps the previous loop for now.

### Added — One realized-geometry table (#2353)

Run and forward results now expose a realization table with declared and solved
spans, cell and percentage misses, placement shifts, and footprint lengths.
Reports share the solved table, including nominal traced-mesh references,
refined-grid spans, smoothed filled volume, and conformal open area. Diagnostic
arrays are prepared on demand from current declarations and checked against
the solved rows while declarations match; edited declarations get a fresh report.
Results retain no geometry-array snapshot. Forward rows stay on the result;
the simulation's reports keep their pre-run behaviour after forward.
Existing geometry refusals and warning thresholds are unchanged.

### Changed — private core modules moved into rfx._internal (#2333)

- Public imports are unchanged; the private paths rfx._realized and siblings are gone.

### Changed — rfx source comments and docstrings no longer carry tracker numbers or dates (#2310)

- Documentation shown by `help()` now states what the code does and why, without issue numbers or dated history; that
  history stays in git. No executable code changed. A contract test keeps it that way.

### Fixed — release cached inspection products for a solve (#1432, #2265)

- Preflight's assembly context and the geometry record are no longer kept while the solve runs.
- Repeated inspection calls still share these cached products.
- `Simulation.clear_inspection_cache()` frees them for a model you only inspect.
- After a coax calculator, `realized_geometry()` reports the audit assembly.

### Added — lumped RLC elements run on several devices (#2243)

- `add_lumped_rlc(...)` with `run(devices=...)` or `forward(distributed=True)` no longer raises on uniform or graded meshes; each element is solved by the one-device element update on the slab that owns its edge.
- A lone resistor or folded R/C matches one device within 9 float32 ULP per step. An element with an inductor or in series is compared with one device by the accumulated field law and the probe spectra (within 1e-4) in boxes with absorbing boundaries; in a closed box it has no one-device comparison.
- Graded multi-device `forward()` releases declared RLC edges from `pec_occupancy_override` with the same preparation and release warning as one device.
- `rlc_values_override`, elements with PMC faces, and uniform-mesh elements on a PEC face or realized PEC edge stay refused. Uniform multi-device whole-grid overrides stay refused.
- Closed-box TF/SF admission checks every realized RLC edge, including series RL elements without a material stamp, on both multi-device entries.

### Fixed — Ring-down completion and pinned sheets refuse traced inputs they mishandled silently (#1961)

- `forward(ringdown=...)`, `run(ringdown=...)` and `until_identified=True` skipped the source-off check for a drive
  whose waveform is traced (under `jax.grad`, `jax.jit` or `jax.vmap`), so a drive still at full strength inside the
  identification window completed with finite S. Such a drive is now refused by name: use concrete waveform values
  (S does not depend on the drive's amplitude), or pin `dt=` on a traced mesh.
- A gradient through the node indices of `add_pinned_sheet` (`plane_index`, `i_range`, `j_range`) was exactly zero
  with no warning. A traced index is now refused by name; to move a sheet continuously, trace the cell widths
  around a fixed index.
- The ring-down frequency refusal names the call's own entry and argument (`run(ringdown=...)` with `s_param_freqs`).
- Known limitations: a `forward(ringdown=...)` completion whose witnesses fail warns nothing; read its `report.ok`.

### Fixed — run(until_decay=) stops on an open plane wave with the default pulse (#1952)

The default TF/SF pulse (differentiated Gaussian) now uses GaussianPulse's continuous,
charge-free start instead of starting with a jump of 7.4e-4 of its amplitude. The jump
excited the incident line's band-edge mode, which kept an empty open plane-wave box from
decaying, so `run(until_decay=)` ran to the step cap; a 3-D empty box now stops after the pulse leaves (a 2-D vacuum slab reference stops at about half its former 50,000-step cap: see known limitations).
The pulse changes by at most 1.6e-3 of its amplitude. Results normalized by the measured
incident spectrum (RCS, scattering, flux) move by about 5e-5 relative. A comparison against
the bare differentiated-Gaussian formula moves where that pulse's spectrum is weak: for a
79.6 ps pulse at 10 GHz, 2.7 % as a complex difference (0.01 dB in magnitude, 1.6° in phase).

### Fixed — Multi-device declaration setup under JAX transformations (#1844)

Multi-device setup now shares the declaration setup boundary under a user JAX trace. Both wrapped slab advances and the graded PMC legacy advance leave through one staged call with opaque operands. Constant Lorentz materials under user jit are judged for stability and can run; unstable models and traced material values keep their stability refusals. Closed-box TF/SF and uniform port S-parameter requests retain their user-jit refusal messages.
Under a caller's `jax.jit`, a multi-device run now holds more whole-domain setup constants on every device: one per pole coefficient for Debye and Lorentz materials (13 instead of 2 arrays for a Debye box), and graded material arrays with their ghost cells (+20 % at two devices). Values are unchanged; see known limitations, #2486.

## [2.1.0] - 2026-11-03

### Changed — conductors continue into absorbers on traced meshes (#2372)

- Box volumes and axial Cylinders now use the declared nominal mesh to continue through absorbing faces when a mesh profile is differentiated or compiled. A run-time check refuses a changed outermost-layer occupancy or a pad beyond the continuation; re-declare `nominal_profiles` at the current design or keep the axis concrete. Missing nominal profiles and lattice-dependent continuations still refuse.

### Fixed — Floquet reflection uses E and H at the same position and time (#2354)

Floquet accumulation centres H on E and corrects the y-normal wave sign.
Across 1.5, 1.0 and 0.75 mm meshes, the worst empty-cell |S11| falls from 0.05963 to 0.00224,
and the maximum PEC |S11| from 1.04463 to 1.00323 (worst deviation from 1: 0.00475).
The slab's worst complex Airy error falls from 0.07885 to 0.00931; rotated ports agree within 0.0000062.
Record-length changes still exceed 0.001. Place reflection planes between the source and structure;
call accumulation after the E update, with port_index at least 1.

### Fixed — material Box faces follow the nearest-node rule (#2349)

A dielectric, magnetic, lossy or dispersive Box face between nodes now goes to the
nearest node, as PEC faces do; before, it moved up to one cell toward +. A patch whose
substrate top lay 0.3 cell above a node resonated 1.2-1.8 % low (two meshes).
A material volume holding no cell centre now refuses before stepping (the old rule
inflated a 0.3-cell film 3.3 times). There is no sub-cell dielectric film model:
refine until a cell centre lies inside the layer, or use `add_thin_conductor` for a
conducting sheet. A volume Box drawn to the declared domain's high face now fills the
last cell when the grid is one cell longer than the declared domain.
`interface_eps='dual_average'` now gives the same coefficients as the default.
Mixed Box and non-Box CSG now samples each operand as it would alone (it may now refuse).

### Changed — Reject mixed waveguide drives on every run and forward lane (#2348)

Uniform `forward()` and graded `run()`/`forward()` now refuse a waveguide port beside a lumped, wire or passive port, a point source (`add_source`) or a TFSF source before building fields, using the same message as uniform `run()`:
"Waveguide ports are not supported together with lumped ports or TFSF".

### Changed — Waveguide ports use their declared frequency bins on every path (#2347)

Uniform `forward()` and graded `run()`/`forward()` now honour each waveguide port's `n_freqs`.
A port declaring neither `freqs` nor `n_freqs` now gets 50 bins from `freq_max/10` to `freq_max`,
where those paths previously used 20 bins from `freq_max/2` to `freq_max`.
Ports whose resolved bins differ are refused on those paths, which share one frequency vector.
`run()` and `forward()` give the same bins for the same declaration within float32 rounding.
On a graded mesh, `compute_waveguide_s_matrix` previously computed S on 20 bins from `freq_max/2` to `freq_max` regardless of the ports' declarations and labelled S with the declared bins; S is now computed on the declared bins.

### Fixed — Warn on excessive returned waveguide reflection (#2345)

`run()` and `forward()` now warn when a waveguide port's returned `|s11|`
exceeds `1 + 1e-2`. `s21` is the lead-in propagation factor between the
reference and probe planes and is not judged. S and result fields are unchanged.

### Fixed — Waveguide `normalize=True` S put reflection and transmission on different reference planes, so on a reflecting two-port it was not one scattering matrix (largest singular value up to 1.41) (#2340)

- `compute_waveguide_s_matrix(normalize=True)` divided transmission by the empty guide's outgoing wave at the receiving
  port, removing the propagation phase between the planes from transmission only; magnitudes were right.
- Transmission now divides by the driven port's incident wave, like reflection and `normalize=False`, on uniform and
  graded meshes. On a lossless εr = 4 slab the largest singular value goes from up to 1.41 to at most 1.0011, S21
  rotates with the declared planes, and |S| moves by at most 0.21 %.
- S21 keeps the one-way Yee dispersion between the planes, as on `normalize=False`; `s21_phase_residual_deg_rms` is
  reported. For the old insertion ratio, divide S21 by S21 of the same guide without the device, at the same planes.
- An empty guide no longer reads |S21| = 1 by construction: an unsettled record or a band outside the source spectrum
  now shows in `normalize=True` S as it does in `normalize=False`.

### Fixed — diagnostics, artifacts and environment probes record the failure they fall back on, and no longer swallow a timeout (#2339)

- Diagnostic records (realized placement, realized geometry, ringdown witnesses, artifact bundle, `rfx diagnostics`,
  compiled-memory certificate) keep their fallback and now let a timeout stop the run.
- Artifact serialisation, the git probe and the package-version probe catch only the conversion or OS errors they
  expect; other errors propagate. Device-memory queries in `estimate_ad_memory` and a failed `to_dict`/`_asdict` in
  the artifact bundle now report the error text instead of a silent default.
- The NTFF inverse-design check uses `freq_max` for absent, traced or empty frequencies and raises on malformed ones.

### Removed — ADI solver and public solver helpers (#2331)

- Removed `solver="adi"`, its kernels and public solver helpers because its unmatched
  absorber, half-cell interface error and unstable interior PEC outweigh its step gain.
- Use `solver="yee"` with a graded mesh for thin layers, or supported local refinement.
- `adi_cfl_factor` remains for one release and refuses any supplied value.

### Fixed — The non-passive S warning now also covers the coaxial one-port reflection and the distributed, graded, subgridded and ring-down `run()`/`forward()` S (#2330)

- `compute_coaxial_line_reflection`, distributed `run()` and `forward()`, graded `forward()`, subgridded `run()` and the
  completed S of `run(ringdown=...)` / `forward(ringdown=...)` returned S with no singular-value check. They now warn,
  like the other port exits since #2314, when the largest singular value of the returned S exceeds 1 + 1e-2.
- A bin where no column is all-finite is judged by its largest finite |S_ij|, a lower bound of the largest singular
  value; a mixed result on the wave channel with a multi-cell wire port is now judged too. S and every result field
  are unchanged.

### Fixed — Unresolved ring-down poles receive a symmetric tail bound (#2327)

Poles whose decay or growth the identification cannot resolve no longer set the
settling horizon. Both signs receive the kept-growing tail bound through twice
the horizon, with the identification-band check and log-space arithmetic.
Their unbounded infinite-sum tails are omitted from completed spectra, including
run(ringdown=) and forward(ringdown=). The S-parameter in-window report is retained.

### Fixed — run() shares forward() setup under a user jit (#2322)

- Fixed-step single-device uniform, graded and ADI runs now evaluate declaration
  setup like `forward()` under `jax.jit`, avoiding setup-driven probe differences
  and graded-port tracing errors.
- Under `jax.jit`, the one-lumped and one-wire port S of uniform and multi-device
  `run()` is refused with a message naming `forward(port_s11_freqs=...)` or a plain
  call; a multi-device closed-box TF/SF call is refused with a message naming a plain call.
- Warnings raised during `run()` and `forward()` (preflight, decay stop, settling,
  mesh and assembly advisories) name the user's calling line, also inside `jax.jit`.

### Fixed — preflight checks no longer skip silently on an unexpected error (#2320)

- 13 preflight and setup checks (absorber seam and face, ADI interior PEC, port and wire-cell, settling probe, MSL
  auto-probe, structure plot) now skip only for the errors their input can legitimately raise; any
  other error propagates instead of the check reporting nothing. An unbuildable layout no longer reads as
  "homogeneous" in the ADI interior-PEC check.
- Nine checks whose fallback is already reported (AD-memory `grid_source`, MSL probe clearance status, waveguide
  setup audit, far-port absorber advisory, profiling `cells`, reflector `unevaluated`) keep it and now let a timeout through.

### Changed — private helper modules moved inside the `rfx.ringdown` package (#2317)

- The public import `rfx.ringdown` is unchanged.
- Private helper modules moved inside the `rfx.ringdown` package.

### Fixed — the MSL, mixed-port and waveguide S-matrix calculators no longer rewrite the caller's Simulation while they run (#2315)

- Each drive now runs on a private shallow copy of the Simulation with its own ports, probes and DFT planes, instead of
  swapping those lists on the caller's object and restoring them afterwards. A callback, another thread, or an
  exception during the calculation sees the Simulation the user declared. S-parameters are bit-identical to before.

### Fixed — S from coaxial, waveguide, mixed and lumped/wire ports came back non-passive without a warning; it now warns when its largest singular value exceeds 1.01 (#2314)

- `compute_coaxial_two_port`, `compute_coax_msl_transition`, `compute_waveguide_s_matrix`, `compute_mixed_s_matrix`
  and lumped/wire `run(compute_s_params=True)` / `forward(port_s11_freqs=...)` checked only column power above 1.10
  or |S| above 1.05–1.10, so an S whose largest singular value reached about 1.05 came back silently.
- They now emit one `AccuracyWarning` naming the bins where the largest singular value of the returned S exceeds
  1 + 1e-2 (about 0.086 dB), computed from S alone; bins with refused columns, as in mixed results, judge
  the finite columns as a lower bound. S and every result field are unchanged.
- Expect it on `compute_waveguide_s_matrix(normalize=True)` with a reflecting structure: that matrix puts reflection
  and transmission on different reference planes (#2308). The microstrip driver's warning is unchanged.
- With `normalize=False`, a strong reflector (a PEC short) reads |S11| about 3 % above 1 from the documented Yee
  impedance mismatch and now warns; `normalize="flux"` corrects that mismatch.

### Changed — Refuse a traced mesh that would cut a conductor at the absorber (#2312)

A conductor whose declared extent reaches or ends within one cell of an absorbing
face is now refused before stepping when a mesh axis is traced. Each face uses
its declared edge cell, including windowed nominal profiles. A traced axis with
an absorber needs `nominal_profiles` for any conductor with finite declared extent
on that axis, even one clear of every face. The message asks for the missing
nominal profile or a concrete NumPy profile for the run; a conductor within an
edge cell still requires the concrete profile.

### Fixed — subpixel smoothing on non-cubic and graded meshes used the cube root of the cell volume as the length across an interface (#2307)

- The fill fraction of a smoothed cell now uses the averaging cell's extent along the interface
  normal: the full cell width along each electric component's own axis and the half-cell widths
  across it. Uniform cubic meshes are bit-identical; `subpixel_smoothing="full_tensor"` takes the
  same correction.
- On a flat eps_r 4 slab, the interface permittivity was off the closed form by up to 9.2 % on
  constant non-cubic cells and 13.4 % on graded cells, varying by up to 26 % along one flat
  interface; it now matches the closed form. The effect on S-parameters of a microstrip board is
  being measured. Fixes #2293.

### Added — conformal PEC opt-in `conformal_pec="cut_cell_floor"`: true edge lengths with a face-area floor at a half or quarter time step (#2306)

Uniform Yee `run(conformal_pec="cut_cell_floor")` now accepts
`Simulation(dt=q * Grid.courant_dt(dx))`, q = 0.5 or 0.25 (2-D: ndim=2).
It retains true edge lengths and applies a q² cut-face area floor.
Uniform waveguide device/reference scans carry the same choice; unsupported paths refuse it.
At q = 0.5, the measured PEC sphere offset is about +0.02 cell, about 1/9
of the default at twice the steps; it remains first order and the order >= 1.5 target was not met.
At q = 0.25, it is about -0.002 cell at 0.5 and 0.375 mm, at the fit's
resolution, about 1/100 of the default at four times the steps.
The default conformal operands and step are unchanged; `n_steps` still counts steps.

### Fixed — MSL and mixed-port S-matrix runs kept a per-time-step copy of every user DFT plane; they now record only the port planes the settling check reads (#2304)

- `compute_msl_s_matrix` and `compute_mixed_s_matrix` allocated, for every plane added with
  `add_dft_plane_probe`, an array of n_steps × plane cells on the device. On a synthetic line with
  8 user planes of 5,329 cells, peak host memory grew by 2.8 GB from 2,000 to 8,000 steps; a large
  plane on a long run ran out of GPU memory.
- A user plane on these runs now costs only its frequency accumulator, as on a plain `run()`.
  S, the plane accumulators and `settling_db` are unchanged.
- `dft_time_records` of these runs holds only the port planes the settling check reads.

### Changed — public functions and `Simulation` methods carry type annotations (#2295)

- All 131 functions in `rfx.__all__` and all public `Simulation` methods now annotate their parameters and return value,
  apart from 8 listed parameters of `make_port_source`, `wire_port_voltage`, `wire_port_current` and
  `extract_s_matrix_wire`, so type checkers and IDEs see rfx's argument and result types. No signature, default or
  behaviour changed. A contract test keeps new public functions annotated.

### Changed — the oblique RCS level statement now reports four-mesh convergence (#2288)

- The 2.2-wavelength plate at 20° and 40° reads +0.08 to +0.16 dB from PO at 5 GHz over λ/30–λ/120, converged within 0.006 dB from λ/60 to λ/120.
- The gate-grid level lock is 0.03 dB around its predeclared pins and always-on.

### Changed — `topology_optimize` no longer needs optax (#2287)

- It uses rfx's own Adam step, the one the multistart optimiser and `differentiable_material_fit` use. Iterates
  differ from the optax version by float32 rounding only (relative loss difference ≤1.4e-6 after 5 iterations on a
  small case). The `[optimization]` extra still installs optax for user scripts that import it.

### Changed — the Kottke occupancy model is a `Simulation` option, and graded `forward()` refuses it instead of ignoring it (#2284)

- `Simulation(..., pec_occupancy_model="kottke")` replaces the `RFX_PEC_OCC_KOTTKE=1` environment variable
  (default `"edge_keep"`, today's model). Results on the uniform lane are bit-identical to the variable's.
- A graded `forward(pec_occupancy_override=...)` used to run the default model silently when the variable was set;
  with `"kottke"` it now raises `RfxUnsupported` naming the uniform single-device lane.
- Setting `RFX_PEC_OCC_KOTTKE` now raises at `Simulation` construction; `RFX_PEC_OCC_KOTTKE_DEBUG` is gone.
- Design documents (`design_to_json` / `simulation_from_design`) carry the option; a document without it loads
  `"edge_keep"`.

### Changed — warnings and errors that pointed at a removed tracker number name the measurement or document again (#2281)

- 22 preflight, port and S-parameter messages now say which structure and measurement a quoted number comes from, or
  which `docs/design_notes/` file holds the contract they cite.
- `measurement_plan()` notes for waveguide ports explain the one-sample-shorter record in words.
- The seven `rfx.materials` re-exports of moved names (`MaterialArrays`, `init_materials`, `DebyePole`, `DebyeCoeffs`,
  `DebyeState`, `init_debye`, `update_e_debye`) emit `DeprecationWarning` naming the new import path.

### Fixed — `register_msl_wave_probes` rejects a direction other than "+x"/"-x" with ValueError (#2279)

- The check was an `assert`, so under `python -O` a direction such as "-y" silently placed the probes with the "-x"
  sign. It now raises `ValueError` naming the allowed directions in every interpreter mode.

### Fixed — passivity and non-finite advisories no longer hide a defect, and the DC-floor census names a waveform it could not evaluate (#2277)

- The non-passive S-matrix, lumped-S11, flux-flush and non-finite-field advisories skip traced values explicitly;
  any other failure while reading S or the fields now raises instead of silently skipping the warning.
- The DC-floor census reports a port whose waveform raises as "not evaluated" with the error, instead of leaving it
  out of the census without a word; a timeout still stops the run.

### Fixed — preflight and the realized-geometry record no longer reuse a stale context after a mesh profile is edited in place (#2276)

- Their cache key is now built from one registry of every `Simulation` declaration (`rfx/api/_declarations.py`),
  holding declared objects by reference and mesh profiles by value. Before, editing a `dx_profile`/`dy_profile`/
  `dz_profile` array in place after a first preflight returned the previous context's grid and materials, and an
  equal copy of a profile or refinement forced a needless rebuild.
- Results of a run are unchanged; only which preflight checks see the current declarations.

### Fixed — x64 incident replay and multi-device runs (#2273)

Closed-box incident spectra, oblique open TF/SF sources, and uniform multi-device runs no longer crash from mismatched carry dtypes when JAX x64 is enabled.

### Changed — the multistart optimiser and `differentiable_material_fit` share one Adam step (#2267)

- Internal only: both loops call one update function with the same operation order, so iterates and fitted
  parameters are bit-identical to before. No public API change.

### Fixed — conformal PEC places a metal wall where it is drawn: cut-cell operands replace the eps/w skin that enlarged curved bodies (#2240)

- `conformal_pec=True` (and `Boundary(conformal=True)`) now gives each cut E edge eps/lbar (its PEC-free length) and
  each cut H face mu*sbar (its PEC-free area), with Zagorodnov's SC clamp keeping the ordinary time step.
- A flat PEC wall off a node line now sits at its drawn plane within 0.01 cell (was up to 2.7 cells off); a 9 mm PEC
  sphere at 0.75-0.375 mm solves 0.19 cell large in radius (staircase 0.7, previous model about 1.1), with backscatter
  errors 0.28-0.56 dB (previous 1.7-4.5 dB). The curved-body error still falls only first order (#1651 stays open).
- Refused under conformal PEC: `conformal_min_weight` other than 0.1, PEC shapes with no signed distance (polyhedra,
  extrusions, volume wires; they used to fall back silently to a staircase), a body holding no grid node, and a
  zero-thickness PEC sheet off the node lattice (it has no volume to cut). The cavity-spacing preflight judges a
  conformal Box face at its drawn plane.

### Changed — Uniform multi-device CPML runs form their material means once (#2234)

Uniform multi-device runs with CPML now form component material averages once before the time loop;
update coefficients remain inside the loop. PEC-only multi-device runs are unchanged.
CPU CPML and PEC fields remain bit-identical to their respective references at 200, 400 and 800 steps.

### Added — a waveguide S-matrix gradient with respect to cell widths along the guide (#2230)

- `compute_waveguide_s_matrix(normalize="flux")` on a graded mesh now differentiates S with respect to the widths of a
  declared window of x cells, for example a dielectric slab's length (its cells grow, the air cells after it shrink by
  the same total, both port planes stay fixed). Declare the window with
  `nominal_profiles={"x": NominalProfile(cells, traced_cells=(i0, i1))}`. On a WR-90 slab the derivative of |S21|
  agrees with a central difference of plain runs to within 1 % of its largest value over 8.4–11.6 GHz.
- Still refused by name: traced y or z widths, a traced scalar `dx`, a window touching a port's planes or the
  absorber, a window whose total width changes, and `run()`/`forward()` with a waveguide port on a traced mesh.

### Changed — an in-plane graded mesh (`dx_profile`, `dy_profile`) is validated up to an adjacent cell ratio of 1.4, as `dz_profile` is (#2229)

- The constructor's abrupt-grading warning and the preflight advisory `nu_grading_ratio_beyond_validated_cap` fire above
  1.4 on x and y (was 1.3); `smooth_grading` keeps its 1.3 default, so meshes it builds do not change.
- Evidence at 1.40 in plane: transition reflection on x and y inside the same window as z, and on a PEC cavity graded on
  x and y, resonances converging at second order (error at most 1.2 times that at 1.3) and energy bounded over 10^6 steps.
- Not covered on an in-plane graded mesh, at 1.3 or 1.4: E along the graded axis, materials across a transition, ports,
  plane waves and absorbers.

### Changed — loading a layer package no longer loads the large caller files (#2227)

`rfx.model`, `rfx.stepping`, `rfx.measurement` and `rfx.boundaries` no longer reach `rfx.simulation` or
`rfx.sources.waveguide_port` through their module-level imports. `rfx.sources` now resolves the waveguide-port
names on first use, and `rfx.rcs` no longer imports `rfx.simulation.run`, which it did not use. Every public import path is unchanged.
`rfx.stepping` imports its uniform and graded runners eagerly again. A CI check refuses any new import chain from a
layer package to one of the five large files.

### Changed — lossless design-box gradients without checkpointing keep half the per-step field tape (#2217)

- Lossless design-box gradients without checkpointing now use half the per-step field tape memory.
- AD memory estimates count the write window; the permittivity estimate still includes designed conductivity and
  bounds the lossless field term by twice its size.
- Box tape estimates also include streaming observation phase residuals, sized from the realized measurement carry,
  and the resident storage of a carried closed-box incident line.

### Changed — relocate subgridding internals into layer packages (#2211)

- Results do not change; every existing import path keeps the same object as its new home.
- Kernels and loops now live in `rfx.stepping.subgrid_*`, options in `rfx.model.subgrid_options`, and lumped DFT in `rfx.measurement.subgrid_lumped_dft`.
- The moved classes (`SubgridRunOptions`, `ZSlabCouplingPlan`, `DisjointSubgridState3D`) have new `__module__` values.

### Changed — ADI implementation homes (#2209)

ADI admission now lives in `rfx.model.adi_admission`; kernels and time loops live in `rfx.stepping.adi`.
Simulation results are unchanged, and every existing import path retains the same object through re-exports.
`ADICPMLState2D.__module__` and `ADICPMLParams2D.__module__` are now `rfx.stepping.adi`.

### Changed — thin PEC sheets keep a host plane mask instead of a whole-grid device array each (#1432)

Concrete thin PEC sheets keep a host plane mask instead of a whole-grid device
array per sheet. Host storage scales with the sheet plane; device edge masks
are shared across sheets. Graded runs with concrete sheets can be called under
`jax.jit`. Periodic sheet ends use wrapped neighbours when reporting free-edge
widths, so mirrored strips at opposite ends of the axis report equal widths.

## [2.0.0] - 2026-10-31

### Added — one base class for rfx errors and one for rfx warnings (#2255)

- `rfx.RfxError` is the base of every exception rfx defines. `rfx.RfxRefusal` (also a `ValueError`) is raised when rfx refuses a request it cannot compute correctly; `rfx.RfxUnsupported` (also a `NotImplementedError`) when a feature combination is not implemented on that path. Existing `except ValueError` / `except NotImplementedError` code keeps working.
- `rfx.RfxWarning` (a `UserWarning`) is the base of rfx warnings: `rfx.AccuracyWarning` when a result may miss its accuracy (unconverged, unsettled, unresolved), `rfx.ConfigurationWarning` when rfx adjusted, defaulted or ignored part of a request.
- Filter all rfx warnings with `warnings.filterwarnings("ignore", category=rfx.RfxWarning)`, or only one kind.

### Changed — error and warning messages state the reason instead of a tracker number (#2255)

- 233 message strings in 77 modules no longer cite issue numbers or dates; where the number stood for the reason, the reason is written out.
- Every warning rfx emits now has an rfx category (previously most were plain `UserWarning`); `DeprecationWarning` sites are unchanged.

### Added — Pareto selection is a documented feature (#2251)

- New page docs/public/design/pareto.mdx: the non-dominated front, weighted scalarization and epsilon-constraint selection over sweep or optimisation results, with runnable code.
- New example examples/inverse_design/pareto_front_sweep.py: a three-point material sweep, its front and one epsilon-constrained choice (about 5 s on CPU).

### Deprecated — old import paths of names that moved to another layer now warn (#2251)

- 40 names reachable from their pre-2.0 modules (for example `rfx.core.yee.update_e`, `rfx.farfield.compute_far_field`, `rfx.floquet.inject_floquet_source`) emit `DeprecationWarning` naming the module to import from. They are removed in rfx 3.0.
- `import rfx` itself raises no DeprecationWarning.
- The deprecation policy is written down: docs/public/project/deprecation-policy.mdx.

### Removed — `rfx.run_batch` and the legacy `rfx.visualize3d.save_field_animation` (#2247)

- `rfx.run_batch` / `rfx.batch.run_batch` are gone. Loop over `ParameterSweep.combinations()`
  (`[(p, factory(**p).run(**kw)) for p in sweep.combinations()]`), use `run_batch_with_manifest` for a resumable
  record, or `parametric_sweep` for one parameter.
- `rfx.visualize3d.save_field_animation` is gone; use `rfx.save_field_animation`.

### BREAKING — `rfx.harminv` is the `rfx.harminv` module again; the deprecated top-level aliases are gone (#2245)

- `rfx.harminv(...)`, `rfx.harminv_from_probe` and `rfx.HarminvMode` are removed from the package namespace.
  Use `rfx.matrix_pencil`, `rfx.matrix_pencil_from_probe` and `rfx.MatrixPencilMode`: same arguments, same result.
- The deprecated functions remain inside the module (`rfx.harminv.harminv`, ...) and their warnings name paths that resolve.

### Changed — `import rfx` warns above the tested JAX range and no longer loads plotting libraries (#2245)

- jax or jaxlib 0.11.2 or newer emits `UntestedJAXWarning` with the tested range and the install line; the floor error is unchanged except its text.
- matplotlib.pyplot, pyvista and plotly load only when a plot is drawn; a missing one raises ImportError naming `pip install "rfx-fdtd[visualization]"`.
- The `visualization` extra now includes plotly and pyvista.

### Removed — four modules no rfx path used: adaptive refinement, RIS unit cell, GPU benchmark, Holland thin wire (#2245)

- removed: auto_refine (it only added an add_refinement z-range from a final-step field gradient; use a graded mesh for local resolution), with `compute_error_indicator` and `suggest_refinement_regions`.
- removed: `RISUnitCell` and `RISSweepResult` (`rfx/ris.py`).
- removed: device_info and benchmark (use rfx-diagnose for the device report).
- removed: the Holland thin-wire correction `rfx/geometry/thin_wire.py`, which no `Simulation` declaration reached; wire ports with a finite radius are unchanged.
- `rfx.__all__` holds 212 names (was 219).

### Fixed — a failed eigenmode solve on a filled waveguide cross-section raises instead of returning a partial mode list (#2244)

- `solve_waveguide_modes(..., eps_cross=...)` (or `mu_cross=`) used to return only the TM modes, or no modes, when the
  sparse eigensolver failed on the TE or TM problem. It now raises `RuntimeError` naming the problem, the cross-section
  size and the solver's message.
- The realized-PEC predicate behind subpixel smoothing and preflight no longer turns material-resolution errors other
  than an unknown material name into "not PEC"; they propagate.

### Fixed — `kottke_pec` and the Kottke occupancy lane no longer short concave PEC corners magnetically (#2242)

At a concave PEC corner of one orientation (an empty cell with metal on its -y and -z faces, and the cyclic versions),
both lanes held a magnetic field that live electric edges still drive at zero. On a one-cell PEC staircase this moved
the port impedance by up to 1.5e-1 of its peak. Such a field is now left to evolve; an H component is held at zero only
when every electric edge in its curl is frozen. Results without such corners are unchanged bit for bit.

### Fixed — a `run()` wrapped in `jax.jit` forms the same source waveform as plain `run()` (#2241)

- Concrete waveform samples are now formed outside the user's trace, on every sampler (port drive, uniform, ADI, graded current, subgrid, coax, MSL).
- Before, the drive could differ by up to 4.25 float32 ULP, which a resonant graded board summed to about 6.7e3 ULP of the peak in its probe trace.
- Plain `run()` and `forward()` results do not change.

### Changed — the closed TF/SF box at an angle is documented and pinned against the analytic plane wave (#2222)

- `add_tfsf_source(closed_box=True, theta_deg=..., phi_deg=...)` on a uniform mesh launches the lattice plane
  wave along the realized direction; its docstring no longer says normal incidence only.
- On 1 mm cells over 8–12 GHz its wavenumber differs from the analytic wave by 9e-5 to 7.9e-4 (lattice
  dispersion, 4× smaller with half the cell), and its amplitude is 0.1–0.5 % below the normal-incidence box.
- No incident spectrum is formed for it: `measure_normal_incident_spectrum` refuses an oblique box.

### Fixed — the conformal-PEC warning and docstrings no longer call its weight the open fraction or the model Dey-Mittra (#2220)

- The warning a conformal run prints, and the `conformal_pec` / `conformal_min_weight` help of `run()`, now say what the
  model does: each cut E edge gets permittivity eps/w with w = 0.5 + (midpoint signed distance)/dx, clipped and raised
  to 0.1, which is not the edge's open fraction; it converges first order and enlarges a curved body (#1651).
- `run()`'s help no longer promises second-order accuracy and gives the real default (None reads `Boundary(conformal=True)`).
- Text only: no field, coefficient or result changes.

### Fixed — the HDF5 dataset writer works again for absorbing-boundary simulations (#2214)

- `rfx.io.save_simulation_dataset` and `rfx run <config>.yaml` raised `TypeError: No conversion path for dtype: dtype('<U4')` after the solve. This happened for every simulation with the default boundary, `boundary="cpml"` or `boundary="upml"`, and no file was written. They write the file again, as in 1.8.0.
- `Simulation._boundary` is a plain `str` again on every construction path. That includes a caller's own `str` subclass, such as a numpy string.

### Changed — uniform multi-device runs take port S from the main run's record (#2213)

- `run(devices=...)` on a uniform mesh now returns the main-record port spectra (`lumped_port_sparams`,
  `wire_port_sparams`), as one device does; its S-matrix route is unchanged.
- `forward(distributed=True, port_s11_freqs=...)` forms S from the main run's record: one run instead of two for one
  excited port. S, the V/I spectra and the port time records equal one device (records within 9 float32 steps).
- Port V/I is sampled per slab through the same projector as the graded multi-device path and summed once after
  the time loop. Port S under `jax.jit` on this path stays refused; the message now names the cause.

### Fixed — MSL S-parameters with `eps_override` move S to the feed plane along the line the fields were solved with (#2207)

- `compute_msl_s_matrix(eps_override=...)` referred S from the probes to the feed planes with the line of the declared
  substrate. Where the override changed the permittivity under a port line, the S21 phase was off and |S11| moved: on
  a 20 mm line of 0.8 mm substrate with 4 mm probe offsets, declared εr 2.20 and solved 2.42, by up to 0.10 rad and
  0.06. d(arg S21)/d(eps) came out 64–66 % of its value. The shift now uses the solved line's β and impedance, so the
  same override gives the same S whatever the declaration, and the gradient carries the plane term.
- An override that varies between a feed plane and its probe 0 is refused by name. A call under `jax.jit`, which
  failed before with a raw tracer error, is now refused by name. `jax.grad` and `jax.jacfwd` work.

### Changed — progress reporting, ringdown pole models and the adjoint plane slice live in the layer packages; `rfx.progress`, `rfx.ringdown` and `rfx.adjoint` re-export them (#2201)

- Internal routing only: results are unchanged, and every import path keeps working with the same object
  (`rfx.progress.ProgressReporter`, `rfx.ringdown.RingdownModel`, `rfx.ringdown.RingdownPole`, ...).
- New homes: `rfx.stepping.progress` (progress lines and chunk assembly), `rfx.measurement.ringdown_model`
  (`RingdownModel`, `RingdownPole`); their `__module__` now names these modules.
- A test that patches one of these names on `rfx.progress`, `rfx.ringdown` or `rfx.adjoint` to reach a layer module
  now patches the defining module, for example `rfx.stepping.adjoint_scan.design_adjoint_scan`.

### Fixed — CPU gradients through a CPML absorber take v1.8.0's time again (#2198)

- In the 2.0.0 release candidates the reverse pass of each time step on CPU wrote every CPML correction back across the whole domain several
  times, so one gradient took 2.6 times v1.8.0's time. The write-back now has its own derivative rule whose reverse touches
  only the absorber slab. On a 531,441-cell box (400 checkpointed steps, 8 cores) one gradient takes 9.8 s instead of
  26.8 s (v1.8.0: 10.2 s). Forward fields are unchanged bit for bit; gradients agree with the previous ones to 2e-6 of
  their peak; GPU gradients keep their write-back unchanged.

### Fixed — A waveguide port on a mesh whose cell widths are traced is refused by name (#2194)

Differentiating a waveguide S-parameter, `run()` or `forward()` with respect to cell widths (`dx`, `dx_profile`,
`dy_profile` or `dz_profile` as a JAX tracer) used to stop with a raw `TracerArrayConversionError` before the first
time step. It now raises `TracedStructureRefusal` naming the ports and the traced axis. The port reads its planes,
mode aperture and flux planes from host cell widths, so no cell-width derivative reaches its S; a permittivity
can still be differentiated through `eps_override`.

### Fixed — a waveguide short no longer reads as a finite conductor next to PEC faces (#2191)

The preflight warning that pec_faces sit beside finite PEC objects also fired on a PEC short that closes a guide whose walls are PEC faces, for example a short in `"copper"`. A body whose realized edges zero the whole cross-section between those faces is now treated as part of the PEC boundary. A short that stops one cell below a wall leaves a slot, so the warning still fires for it.

### Fixed — subpixel smoothing no longer averages a metal body into the dielectric around it (#2189)

- With `subpixel_smoothing` on (True, `"full_tensor"`, `"kottke_pec"`), a body that is assembled as PEC (resolved
  sigma at or above the PEC threshold, whatever its name) was averaged as a dielectric of its `eps_r` (1.0). The
  dielectric edges next to a via, coax pin, wire or post therefore read a lower permittivity than the board's.
- Measured on a shorted coax, a PEC pin in eps_r 4: the TEM resonances came out 1.7 % / 0.5 % / 0.4 % high at
  2 / 4 / 8 cells per pin radius, on uniform and graded meshes. After the fix, smoothing leaves the fill unchanged
  around the metal, and the resonances match the closed form to within the Yee dispersion (≤ 0.07 %).
- Uniform `run()` / `forward()`, the graded path and the uniform waveguide S driver all take the change.

### Fixed — a record is judged settled only after a plane wave's echo and the field's passage through NTFF boxes, DFT planes and flux monitors (#2180)

- A plane wave's source end for a record was the waveform end plus the box diagonal. It is now the transit from the
  plane-wave source line to each box corner plus that corner's distance to the record, so a target's echo is no longer
  read as free ringing (measured: echo peak 42 steps after the old end).
- NTFF boxes, field-DFT planes, flux monitors and current-moment monitors are records at their corners: when the
  record ends before the field leaves one, `settling_witness["coverage"]` names it, the status is "undetermined" and
  run() warns once. `forward()` and `compute_rcs` report the same.
- `vmap_material_sweep` returns each member's `settling_db`, `settling_witness` and `dt`.

### Fixed — a graded z axis solves the declared length: auto mesh, caller profiles and planner margins (#2178)

- Auto mesh (`Simulation` without `dx`, a thin layer present): the declared domain is now solved in full. Before, z
  became geometry top + margin (a declared 8 mm box ran 76.5 mm tall; a declared 200 mm column ran 246.5 mm). Never refuses.
- A `dz_profile` you pass that misses the declared z by more than 1 % is refused (`snap="strict"`), with both lengths
  in the message, or warned (`snap="declared"`); `make_nonuniform_grid(domain=)` follows the same rule. Before, a 4.1 mm
  profile under a 10 mm declaration solved 4.1 mm, so an NTFF box drawn up to 6 mm read outside it: its far field came
  out 2.97x below the same case with the column spanning 10 mm.
- `plan_mesh` / `auto_configure` now hold one z margin below the geometry too (before, the board lay on the z-lo
  absorber: +2 dB near field over 1.5–3.5 GHz on a 1.6 mm FR4 board); add every shape translated by the new `offset`.
- New advisory `body_flush_on_absorber`: a static board lying flush on an absorbing face, continued there as a half-space.

### Changed — ring-down checks no longer refuse a record because a rounding-size pole lands just outside the unit circle (#2174)

- `run(ringdown=)`'s growing-pole witness, the early stop (`until_identified=True`) and `run()`'s per-bin tail check refused, or warned that a completed S was unsupported, whenever the pole identification kept any pole growing by a hair. On decaying float32 records such poles are rounding (about 1e-8 of the channel peak), and whether one lands there changes with the platform. Each kept growing pole is now judged by the largest tail it can add at each read bin over twice the completion's decay horizon (bar 1e-2); their number is reported, not judged.
- A pole whose tail share exceeds 1e-2, or whose growth the identification cannot resolve within that horizon, is still refused. Completed S-parameters and spectra are unchanged.
- New: `rfx.ringdown.judge_growing_poles`, the one judge all three checks call.

### Changed — the admission table tells an open-slab TF/SF plane wave from a closed-box one (#2173)

- The per-path admission table now has two TF/SF rows (#2163). Multi-device runs (`sim.run(devices=...)`,
  `forward(distributed=True)`) admit the normal-incidence closed box and refuse the open slab, as
  they already did at run time; the table's multi-device entries are now read from that same refusal.
- No run, refusal message or result changes.

### Fixed — a lossy film is solved where it is drawn, not half a cell toward + (#2168)

- A lossy film (`add_thin_conductor` below 1e6 S/m) chose its cells by their low corner, so a curved film was solved
  half a cell toward + on both in-plane axes and a Box film edge between nodes moved to the next node up. Its cells are
  now chosen by their centres. In a metal cavity a 377 Ω/sq disc's absorption no longer depends on which side it sits on
  (it differed by 7.9 / 3.9 / 2.0 % at 1 / 0.5 / 0.25 mm).
- A Box film with node-aligned edges, a film spanning the whole plane, and every metal sheet and volume are unchanged.
- The strict area check sees the new footprint, so a curved or off-node film can now be admitted where it was refused,
  or the reverse.

### Changed — layer modules import names from the modules that define them, not through `rfx.simulation`, `rfx.nonuniform`, `rfx.sources.waveguide_port` or `rfx.api` (#2164)

- Internal routing only: results are unchanged, and every import path a user or script has keeps working (the four
  modules still export each name).
- A test or script that patches one of these names on `rfx.simulation`, `rfx.nonuniform`,
  `rfx.sources.waveguide_port` or `rfx.api` to reach a layer module now patches the defining module instead, for
  example `rfx.stepping.uniform_loop.run` for the waveguide S-matrix runs and `rfx.stepping.uniform_setup.make_core_step`.

### Fixed — a Drude/Lorentz medium spanning several device slabs under an outer `jax.jit` is judged, not refused (#2149)

`run(devices=...)` and `forward(distributed=True)` closed over concrete Drude or Lorentz materials inside an outer
`jax.jit` refused with "cannot judge Lorentz/Drude time-step stability" when the medium spanned more than one slab
(seen on three devices). The values were concrete: combining the slabs' cell counts staged them into the trace. They
are now combined on the host, so such a run is judged as it is when the medium lies in one slab.

### Fixed — two lossy films drawn with a gap narrower than a cell are no longer solved as one joined film (#2146)

- Two lossy films (`add_thin_conductor` below 1e6 S/m) on one plane whose cells abut were joined across the gap drawn
  between them. A drawn gap now stays open at any width, as for metal sheets: the film covering less of the boundary
  row gives it up, so the gap is solved at least one cell wide. In a periodic 377 Ω/sq split film the opened gap lowers
  the absorbed fraction by 0.017 / 0.012 / 0.0085 at 1 / 0.5 / 0.25 mm cells.
- One film, films whose drawn extents touch or overlap, and every metal sheet and volume are unchanged.
- On a traced mesh, two lossy films on one plane within one cell of each other are refused (`dc_film_traced_pair`).

### Fixed — until_decay's radiated-flux and closed-box stops no longer end the record while a source still injects (#2145)

- With `radiated_flux_box=` (uniform and graded meshes), and on a closed uniform box, the until_decay stop
  could fire before the applied drive ended. Example: on a 40 mm cube at 10 GHz with the default pulse, the
  drive ends at step 183, but the stop could fire at step 150 (flux) or step 100 (closed box). Both now wait
  for the drive's end, as the energy stop does: the earliest stops are now 250 (flux) and 200 (closed box).
- `radiated_flux_box=` without a positive `until_decay`, or on a closed boundary, now raises ValueError.
  Before, the box was silently ignored, or the closed-box point stop ran in its place.

### Added — `estimate_ad_memory(..., compiled=True)` predicts the GPU memory peak of a differentiated graded run (#2139)

The opt-in compiles (does not run) the differentiated program and returns the
device-memory peak it will need in `compiled_total_bytes`: 0.992–1.000 of the
measured peak on four graded rows on two GPU models. It costs one compile
(9–31 s). It refuses everywhere it was not measured: uniform, distributed and
subgridded paths, other backends, `XLA_PYTHON_CLIENT_PREALLOCATE` not "false",
occupancy or design boxes, float64, warmup, plans that do not segment the run,
and array outputs other than `time_series` and waveguide port records.

### Fixed — a Drude/Lorentz medium on two devices under an outer `jax.jit` is refused instead of running unchecked (#2135)

`run(devices=...)` and `forward(distributed=True)` with a Drude or Lorentz medium whose material values or cell sizes
are traced by an outer `jax.jit` (or a nested `jax.vmap`) now raise a `ValueError` naming the cause. Before, they ran
without the time-step stability check, so a medium above its limit could grow without bound. Calls without `jax.jit`
are checked: `jax.grad` and `jax.jvp` alone as before, and one `jax.vmap` alone now member by member (it ran unchecked).
One-device runs are unchanged.

### Added — Uniform multi-device port records (#2134)

Uniform `run(devices=...)` and `forward(distributed=True)`, with or without
`port_s11_freqs`, now return lumped and wire `sparam_time_records` from the
main run, with port ids and `V`, `I`, `V_ref`, and wire `V_port` channels
matching one-device runs. Without an S request, both also return them inside
`jax.jit`. Wire S-parameter requests on `run(devices=...)` also return
`wire_port_sparams`, including the pre-injection reference spectrum.

### Fixed — `import rfx` refused jax 0.12.0.1 as "too old": the version check now reads four-part version numbers (#2133)

- On Python 3.12 or later, `pip install --pre rfx-fdtd` (2.0.0rc1) resolves jax 0.12.0.1,
  the newest jax. `import rfx` then raised `ImportError` saying jax 0.10.2 or later was required.
- The import check read only three-part versions such as `0.11.2`. It now compares a version
  of any length numerically, so `0.12.0.1` and `0.10.2.1` are accepted and `0.10.1.9` is still
  refused. A pre-release (`rc`, `a`, `b`, `.dev`) still sorts below its release.
- The install-time cap (jax below 0.11.2) is unchanged and never refuses an import.

### BREAKING — graded current-source and port-metric helpers leave `rfx.nonuniform`; `_uniform_cell_volume` leaves `rfx.simulation` (#2131)

- Results are unchanged. Import each name from the module that defines it:
  - `rfx.model.source_coefficients`: `current_source_cb`, `current_source_volume`, `_uniform_cell_volume`;
    `current_source_samples` (already defined there) no longer re-exports from `rfx.nonuniform`.
  - `rfx.model.graded_ports`: `port_metric_axes`, `port_metric`.
  - `rfx.measurement.graded_port_meta`: `_build_wp_meta`.
- `make_current_source` (now in `rfx.model.source_coefficients`) still imports from `rfx` and `rfx.nonuniform`.
- `WirePortSParamSpec` and `LumpedPortSParamSpec` (now in `rfx._uniform_specs`) still import from `rfx.simulation`.

### Changed — `rfx.boundaries` and `rfx.measurement` export the entries `rfx.Simulation` calls (#2128)

- Internal routing only: `Simulation` now imports `normalize_boundary`, `resolve_kinds`, `Features`, `adi_uniform_faces` and
  `legacy_spec` from the `rfx.boundaries` package and `register_plane` from `rfx.measurement`. The defining modules and
  their names are unchanged, and results are unchanged.

### Changed — Uniform open TF/SF plane waves refuse explicitly declared non-periodic side faces (#2127)

- Explicit CPML, PMC or PEC on a wrapped side face now raises with the face names: y and z for the normal/Bloch source, z only for Method B (z is excluded in 2-D).
- Declare periodic on those axes, omit the boundary, or use `boundary="cpml"` for the default periodic sides and preflight warning. Use `closed_box=True` for a finite scatterer, or a graded mesh to keep declared side faces.
- Admitted declarations retain their results; the refusal prevents solving periodic faces in place of explicitly declared faces.

### Changed — `rfx.api`'s run and forward paths call layer entries through package tops; three non-assembly helpers leave `rfx.model.conductors` (#2122)

- Internal routing only; results are unchanged. `rfx.model` now exports `apply_material_overrides`, and `rfx.boundaries`
  exports `refuse_waveguide_pmc`.
- Moved verbatim out of `rfx.model.conductors` (they are not model assembly): `auto_preflight` to `rfx.preflight._impl`,
  `early_run_record` to `rfx.realized_geometry`, `bind_solve_call` to `rfx.runners.nonuniform`.

### Fixed — preflight treats every conductor the solver builds as PEC as PEC (#2121)

Preflight checks recognised a perfect conductor only by the name `"pec"`, while the solver builds any material at 10⁶ S/m or more (for example the library `"copper"`) as PEC. A lumped port whose end missed a `"copper"` trace therefore ran instead of being refused. That refusal and the PEC-related warnings (pec_faces with finite conductors, floating single-cell port, PEC gap, small NTFF ground plane, MSL reflector, conductor near a thin absorber) now use the solver's rule. The floating-port warning also reads library dielectrics and the shape the solver keeps at the port cell.

### Fixed — four docstrings described behaviour the code no longer has (#2119)

- `forward(distributed=True)`: a model the multi-device runners do not carry is refused by name, with no
  one-device fallback, and the call runs inside a user `jax.jit` (port S-parameters there are refused).
- `ThinConductor(eps_r=...)`: every sheet mode refuses a value other than 1.
- `compute_msl_s_matrix`: S is referred to each port's declared `impedance=`; the Hammerstad–Jensen Z0 is
  only the line impedance the waves are formed at.
- `ADMemoryPlan.checkpoint_every` may be a tuple of nested checkpoint levels on a graded single-device run.
- Text only; results are unchanged.

### Fixed — geometry inside a UPML absorbing pad is reported (#2118)

Preflight warned about a structure drawn into the absorbing pad only for CPML. The same `geometry_in_absorber` warning now appears for UPML, naming the absorber kind.

### Fixed — closed-box plane-wave run() on jax 0.11 (#2117)

With jax 0.11, an eager `run()` of a closed-box plane wave raised `AssertionError` before it started.
The check for an outer `jit`/`grad` now works on jax 0.10 and 0.11.

### Changed — new installs get jax 0.11.1 on Python 3.12+, because jaxlib 0.11.2 runs the CPU time step 2.3–3× slower (#2116)

- rfx now requires `jax>=0.10.2,<0.11.2`: pip picks jax 0.11.1 on Python 3.12 and newer, and 0.10.2 on Python 3.11.
- On CPU, jaxlib 0.11.2 and 0.12.0 run the time step 2.3–3× slower than 0.10.2 at 0.5–3 M cells; 0.11.0 and 0.11.1 run at 0.10.2's speed.
- A newer jax installed by hand still imports; the cap is lifted when an XLA release restores the step.

### Fixed — `estimate_ad_memory` raised `KeyError: 'num_consts'` on jax 0.11 (#2108)

On Python 3.12, rfx's dependency range installs jax 0.11, whose `scan` no longer
carries the `num_consts`/`num_carry` parameters. `estimate_ad_memory`,
`plan_ad_memory` and the mesh report then raised `ADMemoryUnavailable`
("AD memory carry could not be read: 'num_consts'"), and the AD-memory line was
missing from `run()`'s preflight. The estimate now reads the scan's carry from
either form; on jax 0.10 its numbers are unchanged.

### Fixed — PMC high-face ghost updates use zero factors and spacing (#2043, #2107)

- A PMC high face no longer rewrites its ghost row every step. Uniform runs with PEC or CPML elsewhere zero it through the H update factor; uniform UPML runs and graded runs hold it at its starting value, which is zero on every entry. The PMC plane and results are unchanged.

### Fixed — a TF/SF plane wave runs along a graded x at normal incidence (#2106)

- The incident line and the four boundary corrections now use the realized x cell widths, so the
  wave injected at the box faces is the one the graded grid carries.
- With no scatterer, the scattered-field region reads at most 7e-6 of the peak on three x gradings,
  as on uniform cells; before, 0.72 of the peak leaked (#2078).
- Uniform x meshes run the same arithmetic as before, bit for bit. Oblique incidence and a closed box
  on a graded x are still refused.

### BREAKING — kernels and helpers that `rfx.simulation` only re-exported now import from their own modules (#2104)

- Results are unchanged. Import each name from the module that defines it:
  - `rfx.core.yee`: `component_e_materials`, `curl_h`, `e_update_coeffs`, `init_state`, `lumped_total`, `map_lumped`,
    `precompute_coeffs`, `update_he_fast`.
  - `rfx.boundaries.pec`: `kottke_fenced_edge_masks`, `realized_pec_edge_masks`, `resolve_wall_faces`.
  - `rfx.boundaries.axes`: `drop_periodic_axes`, `resolve_cpml_axes`.
  - `rfx.model.source_coefficients`: `drive_table`.
- `apply_pec`, `apply_pec_edges` and `apply_pec_faces` still import from `rfx.simulation`, and now also from `rfx.boundaries`.
- Code that patched `rfx.simulation.update_he_fast` to observe the uniform fused H+E step patches
  `rfx.stepping.uniform.update_he_fast`.

### Changed — The source end every record check reads comes from one rule, on the tables the time step applies (#2103)

- The settling witness, the record checks of the S calculators, the until_decay energy stop and the
  ring-down's first check record now take the source end from one function
  (`rfx.measurement.record_end.injection_end`).
- A waveguide port's end is read from the E table it injects, not from the analytic pulse. On a WR-90 test
  scene that end is 142 steps earlier (uniform) and 157 steps earlier (graded).
- Floquet ends are read from the table the port injects. Lumped, wire, microstrip, coax and TF/SF ends are
  unchanged.

### Fixed — graded multi-device forward() refuses microstrip ports and lumped RLC with the same reason as run() (#2101)

- Graded multi-device `forward()` and `run()` now report the same unsupported-feature
  reason for microstrip ports and lumped RLC elements, with guidance for each call.

### Added — closed-box TF/SF runs on up to 4 devices on a uniform grid (#2098)

- Closed-box TF/SF now runs on up to 4 devices on a uniform grid through `run()` and
  `forward(distributed=True)`; 5 or more devices are refused by name.
  Probe, far-field and RCS results match one device: the measured probe difference is
  7.3e-7 of the record peak, and sphere RCS is 0.565 dB from the exact Mie series
  on both 1 and 4 devices.

### Changed — `run()` and `forward()` refuse a coaxial port from one check (#2097)

- A `Simulation` with `add_coaxial_port()` is refused by `run()` and `forward()` before mesh planning, with the same `NotImplementedError` and the same messages as before. Both entries now call one check in the lane-admission layer, so a change to it reaches both. No number changes.

### Fixed — traced full-tensor CPU builds avoid the measured hang (#2095)

On CPU with jaxlib < 0.11.1, traced geometry or permittivity in
`forward(subpixel_smoothing="full_tensor")` now issues linear-algebra pieces serially
when one call holds more than 2^20 matrices (grids above about 1 M nodes). At 1.48 M
nodes the measured runs no longer hung (0 of 8 against 6 of 11), at about 1.5× the
build time and about 1.24× host memory; smaller grids are unchanged. This stopgap has
an unproven concurrency bound.
If a build still hangs, set `PJRT_NPROC=1` before JAX starts; its cost is unmeasured.
jaxlib ≥ 0.11.1 keeps full speed. rfx's dependency range now installs jaxlib 0.11.1
on Python 3.12+; Python 3.11 installs jax 0.10.2.

### Fixed — `run()` and `forward()` refuse a waveguide port with several modes and name the calculator that measures them (#2091)

- A port declared with `add_waveguide_port(n_modes=2)` or more made `run()` and `forward()` stop with
  `AttributeError: 'list' object has no attribute 'v_probe_t'`, on the uniform and the graded mesh. They now raise
  `NotImplementedError` before the first time step. The message says that `run()` and `forward()` drive and record one
  mode per port, and that `compute_waveguide_s_matrix()` on a uniform mesh measures several modes per port.
- `topology_optimize` and `compute_lumped_wire_s_matrix_via_scan`, which stopped with the same AttributeError, now
  refuse the input before their first time step. `compute_waveguide_s_matrix()` is unchanged: on a uniform mesh two
  ports with two modes each still give a 4 × 4 S-matrix per frequency.

### BREAKING — graded-mesh helpers that `rfx.nonuniform` only re-exported now import from their own modules (#2090)

- Results are unchanged. Import each name from the module that defines it:
  - `rfx.model.graded_grid`: `interior_cells`, `e_node_dual_spacings`, `node_positions_from_profile`,
    `assert_cells_span_declared_profile`, `z_position_to_index`, `_append_bounding_node`, `_assert_declared_floor_at_runtime`,
    `_assert_traced_index_matches_realized`, `_axis_position_to_index`, `_nearest_on_line`, `_pad_profile`, `_pinned_dt`,
    `_profile_to_inv_arrays`.
  - `rfx.model.graded_profile`: `_Anchor`, `_BandSeg`, `_EDGE_TOL`, `_MAX_PROFILE_CELLS`, `_RATIO_FLOOR`, `_STEP_TOL`,
    `_band_realize_free`, `_band_realize_protected`, `_build_band_profile`, `_ramp_cells`, `_ramp_spec`, `_ramp_steps`, `_ramp_sum`.
  - `rfx.boundaries.axes`: `resolve_cpml_axes`.
  - `rfx.measurement.graded_wire`: `wire_port_current` (graded-mesh port current; `rfx.wire_port_current` is unchanged), `_bwd_neighbor`.
- `make_nonuniform_grid`, `position_to_index`, `make_z_profile` and `make_band_profile` still import from `rfx.nonuniform`.

### Fixed — estimate_ad_memory with several outputs pulled back at once counted one carry per extra output; it now counts the measured 7.5 (#2089)

Each extra simultaneous pullback now adds one boundary carry plus 6.5 carries of
backward working arrays in the estimate, explanation, and checkpoint planner.
Single-output memory estimates are unchanged.
On the measured graded scene (737,009 nodes, RTX A6000) the 16-output estimate goes
from 0.44 to 0.99 of the measured device peak (computed from the new count, not re-measured).
The coefficient is calibrated on one graded whole-grid scene, GPU, JAX 0.10.2.
Design boxes use the same whole-grid workspace estimate and remain unmeasured.

### Changed — TF/SF, Floquet, far-field, RCS, Fresnel and RIS step and measurement code moved into `rfx.stepping` and `rfx.measurement` (#2088)
Internal move only: the plane-wave auxiliary updates live in `rfx.stepping.tfsf*` and `rfx.stepping.floquet`, and the incident-spectrum, far-field, RCS, Fresnel, current-moment, Floquet-DFT and RIS extraction functions in `rfx.measurement.*`. Results are unchanged.
Names exported by `rfx` or used in the docs keep their old import paths and return the same objects (`rfx.rcs.compute_rcs`, `rfx.farfield.compute_far_field`, `rfx.sources.tfsf.measure_normal_incident_spectrum`, `rfx.sources.tfsf_oblique_open.measure_incident_spectrum`, the Floquet functions).
Internal helpers moved without an old-path alias: import `update_tfsf_1d`, `update_tfsf_2d`, the current-moment far-field helpers and the Fresnel extraction functions from their new modules.

### Changed — a uniform-mesh run with `conformal_pec=True` finds the edges inside a conductor once, before the time loop (#2087)

- The step used to compare three float32 weight grids with zero on every step to find the edges the conformal PEC zeroes. It now reads three boolean masks formed once before the loop; the zeroed edges are the same.
- On one RTX 3090 at 100 M cells a step on a `conformal_pec=True` board costs 18.89 ms instead of 19.72 ms. Boards without `conformal_pec` are unchanged.
- Fields, S-parameters and every-step peaks are bit-identical on CPU and on the GPU (a microstrip board with a PEC block, a sphere in an open domain and a short-circuited WR-90 guide; 1000, 2000 and 4000 steps). Gradients are bit-identical on CPU and move by at most two float32 units of their peak (1.3e-7 of it) on the GPU.
- `rfx.stepping.conductors.apply_conformal_pec` takes boolean masks and refuses float weights; `rfx.geometry.conformal.apply_conformal_pec` keeps the weight form.

### Fixed — a `port_reference_sims` reference is admitted on its own model, like a direct entry (#2084)

- A reference whose port section lies inside a PEC block is refused with the same reason as a direct
  entry; before, it ran, and a driven port there would launch its mode inside the conductor.
- A reference with a Debye or Lorentz material, or with a surface-impedance sheet, is refused; before,
  the reference run dropped the poles (a constant permittivity) or the sheet.
- On the compact T-junction the buried undriven ports changed nothing: S is identical with closed
  pockets (max |S| 3.68 either way). References that keep an undriven port inside metal now need a pocket.

### Fixed — material against a high-side PMC wall now solves like its low-side mirror, dispersive media included (#2081)

- A Debye slab against the high wall of a PMC cavity gave a different record than its mirror image against the
  low wall. Both records are now identical (0 difference over 3-7 GHz); static media were already fixed and are
  unchanged bit for bit.
- Every material average takes the high-wall flag from the grid, on the uniform, graded, subgridded and
  multi-device paths, and copies the last cell inside the wall instead of reading the stored cell beyond it.
- Low-level helpers that average materials (`edge_mean_components`, `component_h_materials`,
  `cell_component_e_materials`, `init_debye`, `init_lorentz` and the update fallbacks) take a required
  `high_wall=` keyword; get it from `unpadded_high_walls(grid)`.

### Changed — Multi-device UPML and ADI refusals come from one check (#2080)

- `boundary='upml'` or `solver='adi'` with more than one device is refused by one
  check that `run()` and `forward()` both call. On a graded mesh, `forward(distributed=True)`
  with UPML now raises the same `ValueError` text as `run()` ("does not support
  distributed execution") instead of its graded-lane text.
- `forward(distributed=True)` on a graded mesh with `boundary='upml', cpml_layers=0`
  (no absorber) is now refused, as `run()` with several devices already refused it.

### Fixed — AD memory estimates include port replay tables (#2077)

`estimate_ad_memory` now counts the post-scan waveguide replay tables retained
by the pullback, growing with padded record length × port frequency bins.
Plans with long records and many port bins previously under-predicted memory.

### Fixed — a traced check on a GPU process with no CPU device is refused before the solve (#2068)

A differentiated `forward()` whose admission checks run inside compiled code (traced `eps_override`, graded traced
profiles, ringdown) needs a CPU device for those checks. With `JAX_PLATFORMS=cuda` there is none, and the run used to
fail only after the whole time loop. It is now refused at trace time, in seconds, with the fix named
(`JAX_PLATFORMS=cuda,cpu`).

### Fixed — CPML no longer builds a no-op absorber layer on a face declared PEC or PMC; a PEC/CPML mixed axis keeps its absorbing face (#2066)

Results are unchanged: fields are bit-identical on the uniform, graded and both multi-device paths.

### Fixed — A PEC domain wall keeps exactly zero tangential E where a resistive sheet touches it, and a step with a PEC trace no longer splits into one kernel per face (#2065)

- The domain-face PEC write now runs after the conductor masks and the resistive-sheet update on every solver path, so a sheet ending on a PEC wall no longer overwrites the wall's zero. In a closed PEC box with a sheet touching two walls the strongest mode's Q changes by 2×10⁻⁵ of its value; resonance shifts stay below the estimator's resolution.
- On one RTX 3090 at 100 M cells a step costs 18.3 ms instead of 38.0 ms on a CPML board with a PEC trace, 15.3 ms instead of 47.0 ms in a closed PEC box with a PEC-sheet trace, and 19.3 ms instead of 35.3 ms with a resistive-sheet trace. Boards with `conformal_pec=True` or `subpixel_smoothing="kottke_pec"` are about twice as fast.
- Fields and S-parameters are otherwise bit-identical (uniform, graded and subgridded paths on CPU and GPU, multi-device paths on CPU); gradients are bit-identical or move by at most 1×10⁻⁶ of their peak.

### Changed — the Debye, Lorentz and Kerr E-field updates now live in `rfx.stepping` (#2060)

- Internal move only: `update_e_debye` and `update_e_lorentz` are defined in `rfx.stepping.poles`, `apply_kerr_ade` in
  `rfx.stepping.kerr`. The old import paths still work and return the same objects. Simulation results are unchanged bit
  for bit.

### BREAKING — waveguide apertures require realized conducting edges (#2057)

- Both meshes refuse a waveguide port with a bare aperture edge. Draw PEC walls
  on every edge, or match the domain cross-section to the aperture and declare
  its transverse faces PEC. A Dey-Mittra conformal wall within half a cell of
  the edge counts on the uniform mesh. Uniform partial-aperture guides now realize their
  declared transverse absorbers; the old open-ended WR-90 error reached 2.9 dB
  in |S11| (#1826). The undeclared full-aperture electric-wall default and warning remain. An
  omitted transverse range now ends at the high-side pad, not the low-side one.

### Changed — closed boxes on a GPU run on the standard update (#2055)

`run()` no longer selects the GPU fast H+E lane (PEC baked into the coefficients). Closed PEC boxes on a GPU now take
the standard update, which measured 1.25–1.90 × faster on an RTX 3090 and
1.17–2.61 × on an RTX A6000 at 4.6–100 M cells. CPU runs do not change.
Fields across the switch differ only by accumulated rounding (at most 6.4e-8 of the running sum of the peak field over
4500 steps).

### Fixed — a waveguide port refuses a thin element inside its section instead of ignoring it (#2054)

- A PEC sheet or wire, a sheet impedance, a thin conductive film, a lumped RLC element or a lumped port drawn inside a rectangular-waveguide port's section (from its H-correction cell through the source to the reference plane) now raises `ValueError` at setup naming the element; before, the port launched and de-embedded as if it were absent. Draw such an element beyond the reference plane.
- `sim.preflight()` and `compute_waveguide_s_matrix` no longer fail with an internal "no pec_sheets/pec_wires collector" error on a waveguide-port model that has a PEC sheet or wire anywhere.

### Fixed — closed-box TF/SF on two uniform-grid devices (#2053)

- Closed-box TF/SF plane waves now run split across 2 devices on uniform grids in `run()` and
`forward(distributed=True)`, so a scattering model needs half the memory per card. A PEC sphere's backscatter
stays within 0.56 dB of the Mie series on 1 and 2 devices. On 3 or more devices the closed box is refused
by name until its multi-seam validation is done.
Open-slab, oblique closed-box, Method B oblique, 2-D Bloch, face_record and graded TF/SF sources, and every multi-device
waveguide port, are refused by name instead of issuing a warning and running the whole domain on one device.

### Added — checkpoint levels on the graded path (#2051)

`checkpoint_every` accepts a tuple of lengths on graded single-device runs, for any record length.
The planner and `estimate_ad_memory` report checkpoint levels and forward passes without changing forward results.
`cotangents=` counts outputs pulled back at once in estimates and checkpoint plans (one carry each; device peaks
are higher, see known limitations).

### Changed — the probe spectrum of `differentiable_material_fit` now lives in `rfx.measurement.dft` (#2046)

- Internal move only: the probe DFT the material fit computes from its probe records is now
  `rfx.measurement.dft.probe_spectrum`, and the fit calls it. Fit losses, fitted poles and S-parameters are unchanged
  bit for bit.

### Fixed — graded multi-device material realization (#2045, #1373)

Graded multi-device runs with concrete, fully addressable materials realize coefficients once on the host for any device count.
On the tutorial board with mu_r = 1, GPU probe records are bit-equal to one device; magnetic materials can retain last-bit differences.
Previously, dielectric corner rounding moved probe records about 70 float32 ULP of the peak, far field and S unchanged within the cross-trace bar.
Traced inputs, calls under `jax.vmap` (and the Jacobians built on it), a missing CPU backend and multi-process meshes keep the per-slab producer.
The host holds the whole-grid material arrays while they are formed.

### BREAKING — MSL and coax port S is referenced to the declared impedance=, not the line's analytic Z0 (#2026)

`compute_msl_s_matrix`, `compute_mixed_s_matrix`, `compute_coax_msl_transition` and
`compute_coaxial_two_port` now return S referenced to each port's declared `impedance=`
(default 50 ohm), not the line's analytic Z0 (Hammerstad-Jensen for MSL, TEM for coax).
On a 52.9 ohm line a stub-matched dip moves 34 MHz and its depth from -117 to -31 dB;
away from it |S11| moves up to 0.4 dB. `line_impedances` reports the line Z0;
`reference_impedances` and `z0_ref` hold the declared values. A port whose `impedance=`
equals its line Z0 returns the same S as before. `compute_coaxial_line_reflection` is
unchanged (Gamma at the line). For line properties (beta from a two-line S21 phase, for
example) bring S back: `rfx.renormalize_power_waves(S, reference_impedances, line_impedances)`.

### Fixed — Waveguide ports whose source spectrum reaches the guide's cutoff no longer depend on the record length (#2022)

- The port's H source table was non-causal below cutoff and wrapped into the record, so S moved with record length. It is now built from the causal evanescent admittance on a length independent of the record.
- The hollow-guide tutorial (`ports_and_sparams_101.py`) moves by 0.014–0.015 in S. The WR-90 gallery case and the port battery move by at most 1e-5.
- Near cutoff an empty WR-90 on a long record had |S11|²+|S21|² off by about 2 %. It is now off by 0.1–0.2 %, falling with the mesh.
- The record check and `until_decay` now count a waveguide port's known drive beyond the record, sharing one 1e-2 budget per bin with the pole tail. A run over the budget reads fail and the warning names the remedy (a longer fixed record).
- A TM port source with spectrum at its cutoff now raises ValueError naming f0, bandwidth and f_c: move f0 up or narrow the bandwidth.

### Changed — acceleration time-step and measurement units moved into their layers (#2018)
Old public import paths continue to work.
Results are unchanged.

### Changed — the Yee step kernels and `recorded_scan` now live in `rfx.stepping` (#2017)

- Internal move only: `rfx.core.yee.update_e`/`update_h` and the other step kernels, and `rfx.core.jax_utils.recorded_scan`, are defined in `rfx.stepping`; the old import paths still work and return the same objects. Simulation results are unchanged.

### BREAKING — A traced permittivity that puts another medium at a waveguide port's S21 probe plane now raises (#2016)

`compute_waveguide_s_matrix` and `forward` with a traced `eps_override` (for example under `jax.grad`) whose medium at
a port's S21 probe plane differs from that port's section now raise. The check runs inside the trace, so under `jit`
the error surfaces as a runtime error carrying the ValueError text. Before, these calls returned S and its gradient
with the vacuum split of S21, which is wrong for a dielectric at that plane. A traced override over a port's section
itself is refused as well. Keep a traced design region between the two ports' probe planes and off their sections.

### Changed — A waveguide port whose section is filled wall to wall with one lossless dielectric now runs, using the fill's modal constants (#2016)

- The port's cutoff, propagation constant, modal impedance and source use the fill (εr, μr). Since #1994 such a port was refused. Before that it returned the empty-guide S: |S11| 0.33–0.53 and |S11|²+|S21|² up to 1.28 on an εr 2.2 guide.
- When two ports sit in different media (an empty port facing a filled one), S21 and S12 are power-wave ratios, S_ij·√(Z_j/Z_i).
- A single-port `run()` S21 whose probe plane sits in another medium than the port now raises instead of returning a wrong value.
- Ports in one medium give S unchanged.
- These stay refused: partial, lossy, dispersive or anisotropic fills; multimode ports in a fill; `normalize=True` or `"flux"` with ports in different media.

### Changed — the TF/SF injection-plane check reads one shared per-cell operand list, `rfx.model.operands`; every refusal and message is unchanged (#2012)

- New `rfx.model.operands`: `OperandKind` (permittivity, conductivity, permeability, pole media, Kerr, PEC volume/sheet/wire,
  impedance sheet, thin film, lumped RLC, port and source stamps), `realized_operands` and `operands_at`.
- Rules that ask what a set of cells holds read this list instead of picking arrays out of the setup; the TF/SF plane rule is
  the first. `rfx.boundaries.tfsf.INJECTION_OPERANDS`, `injection_material_rule` and `_INJECTION_COMPONENTS` stay importable.

### Changed — the lumped/wire extractor time loop and the port phase rotations now live in their layers (#2011)

- Internal move only: the per-drive loop of `extract_s_matrix`/`extract_s_matrix_wire` runs through `rfx.stepping.probe_loop.run_probe_loop`, and the port measurement phasors through `rfx.measurement.phasors.exp_j`; public names and import paths are unchanged. Simulation results are bitwise unchanged.

### Fixed — Waveguide port span check admits abutting same-material cylinders along the port axis (#2009)

- Axial cylinders use their circular cross-section and resolved material; transverse cylinders and other non-prisms remain conservatively refused.
- Vacuum boxes with empty dispersion pole tuples are admitted as vacuum.
- A PEC volume drawn under a later dielectric box keeps its faces counted, as the solver keeps it PEC.

### Fixed — the probe decay check no longer passes a weak co-located probe that is still ringing (#2008)

- A probe 52 dB or more below a same-kind probe in its cell used to be skipped as rounding only without reading its own
  end, so a weak ring still present at the end of the record was reported as settled.
- It is now skipped only when its level over the last 10 % of the record is also at most 2.9×10⁻⁴ (−71 dB) of the
  stronger probe's peak; otherwise it is scored, and its decay decides the verdict.
- Skipped records carry `tail_ratio` in `settling_witness["skipped_records"]`.

### Changed — Three time-step and rasterization units move to their layer packages, with no behaviour change (#2007)

`apply_conformal_pec` and `apply_sheet_impedance_e` now live in `rfx.stepping.conductors`, and the `PolylineWire` tube
mask in `rfx.model.wire_mask.polyline_tube_mask`. `rfx.geometry.apply_conformal_pec` and `PolylineWire.mask_on_coords`
keep working. `rfx.materials.thin_conductor.apply_sheet_impedance_e` was never public and is no longer importable from
that module; import it from `rfx.stepping.conductors`.

### Fixed — automatic spacing on a periodic cell with walls now finds a fitting spacing (#2006)

Automatic spacing now finds the spacing that divides the period and keeps every wall within 1 %, instead of refusing.

### Fixed — Static material and a DC film touching a high-side wall get their full weight on the wall edges, as at the low wall (#2005)

A dielectric, conductivity or magnetic material, or a resistive (DC) film, reaching the wall at the largest coordinate of
an axis used to count at half weight on the field edges in that face: a film lost 0.25 cell of conductance, and an εr 4
slab against a high PMC wall resonated 2.2 % higher than its low-wall mirror. Dispersive material keeps the old weight
(known limitations). Results with no material at a high-side wall are unchanged.

### Changed — the multi-device time step moved into `rfx.stepping` (#2003)

- Old import paths still work; results are unchanged.

### Fixed — `run(until_decay=...)` with several ports: the S-parameter port drives now run as long as the main record (#2002)

- On uniform and graded meshes, the per-port drives that build a multi-port S-matrix ran the `num_periods` step count
  instead of the decay stop, so S came from truncated drives (the settling warning fired). On a two-port CPML box with
  a dielectric block, |S| moved by 0.13 to 0.80 against a 6000-step reference with `num_periods=3`; the drives now
  match the main record, and a forced-length run (`until_decay=0`) drives `decay_max_steps`. Single-port runs and
  runs with an explicit `s_param_n_steps` are unchanged.

### Fixed — `sensitivity_truncation_error` gives a zero gradient, not NaN, at invalid traced inputs (#2001)

- Under `jax.jit` or `jax.vmap`, an element with non-positive or non-finite `t_over_tau`, or non-finite
  `detuning_halfwidths`, returned NaN as documented, but its gradient was NaN instead of 0 and could spread NaN
  through an optimisation. Values and gradients at valid elements are unchanged bit for bit.

### Fixed — uniform `forward(distributed=True)` runs inside `jax.jit` (#2000)

- Uniform `forward(distributed=True)` now runs inside a user `jax.jit` and returns the same probe records as
  `run(devices=...)`, within a few float32 ULP of a direct call, including the waveguide-port and TFSF fallbacks.
- Port S-parameters (`port_s11_freqs`) inside `jax.jit` are refused by name, in `forward()`'s own words.

### Fixed — uniform `run(devices=...)` runs inside `jax.jit`; port S-parameters there are refused by name (#1999, #1961)

- On a uniform mesh, `run(devices=...)` under a user `jax.jit` used to stop with a raw JAX tracer error. It now returns
  the same fields and probe records as a direct call, within a few float32 ULP of the peak, and `result.state.step`
  is a JAX integer, as on every other path.
- Port S-parameters on this path come from a second multi-device run outside the trace, so requesting them inside
  `jax.jit` is refused by name: call `run()` directly, or pass `compute_s_params=False` for fields and probe records.
- DFT-plane, flux and current-moment records of `run(devices=...)` now also run inside `jax.jit` (they stopped with
  a raw JAX tracer error); DFT-plane and flux frequencies computed inside the trace are refused by name.

### Fixed — a waveguide port inside a dielectric fill or a loaded section is refused instead of returning the empty-guide S (#1997, #1994)

- A rectangular-waveguide port models an empty guide. Inside a filled WR-90 it reported |S11| 0.53 (relative
  permittivity 2.2) and 0.74 (4) on a matched line, with |S11|² + |S21|² up to 1.54, and no warning. Every run now
  refuses at setup a port whose section, from the H-correction cell through the reference plane and on to a declared
  `reference_plane`, holds a non-vacuum medium, a PEC volume, a concrete override or a design box.
- Uniform and graded meshes; `run()`, `forward()`, `compute_waveguide_s_matrix()`. Material between the reference and
  probe planes is admitted (the S-matrix reads reference-plane waves only). A filled-port model is not available yet;
  start a fill beyond the port's reference plane. `validation/tmtt_paper/waveguide_dielectric_taper.py` now refuses.

### Fixed — `fidelity_report` gives an earlier PEC sheet's metal faces their own key, `overlap_faces` (#1981)

- In the `dielectric-after-conductor-no-op` finding, `overlap_cells` also counted those sheet faces; it now counts only
  cells shared with an earlier PEC volume. The finding's text is unchanged.

### Changed — refusal hints name the call the user made, and the API reference says what the code does (#1977, #1171)

- A lumped/wire S request with a plain source is refused with one message from `run()` and `forward()`, naming both
  ways out: `run(compute_s_params=False)` for the raw port waves or `forward()` without `port_s11_freqs` for the fields
  and probe records. The graded
  `forward(distributed=True)` refusals for lumped RLC elements and reference-plane wire ports say to omit
  `distributed=True` and `devices=`.
- `add_floquet_port(polarization="tm")` points to `add_tfsf_source(closed_box=True, polarization="p")`, the one plane
  wave that is TM at oblique incidence; the open plane wave is TE there.
- The preflight warning for a PEC face one cell short of a domain wall states that a wall-to-wall length is solved at
  the nearest whole number of cells. The subgridding refusal no longer cites an issue number.
- The API reference docstrings no longer cite tracker numbers; they say what each function does. Code is unchanged.

### Fixed — graded runs keep an all-passive port's V/I spectra with S off, as uniform runs do (#1972)

`run(compute_s_params=False)` with every lumped port passive returned the per-port V, I and V_ref spectra in
`lumped_port_sparams` on the uniform mesh (since #1929) but `None` on the graded mesh, single- and multi-device.
Both graded paths now return them on the same default bins. No S value changes.

### Fixed — Plane-wave sources now refuse non-vacuum updates on their injection planes (#1969)

TF/SF plane-wave runs and forward solves now reject dispersive or Kerr media,
PEC volumes, sheets and wires, surface-impedance sheets, lumped elements,
and design windows that alter an injection plane's vacuum update.
The error identifies the affected plane and operand, including on graded meshes.
The vacuum test on those planes is now exact: a near-vacuum override such as
eps_r = 1 + 1e-6 on a plane is refused, as the closed box already did.

### Fixed — the API reference no longer shows docstring fragments as page titles (#1968)

- Two wrapped issue references in the `jacobian_fwd` and `Simulation.compute_coax_msl_transition` docstrings began a
  line with "#" and rendered as extra top-level headings on the published `api/generated/rfx.html`. Both docstrings
  are rewritten for users (what the call computes, parameters, returns, raises, limits), and no docstring line in
  `rfx/` starts with "#" any more.
- `forward()`'s `distributed` and `port_s11_freqs` entries now say what the code does (a graded multi-device run
  returns S at `port_s11_freqs`; a uniform one forms S for one port and refuses override, checkpoint and `jax.jit`
  use), and the first-call warning of `forward(distributed=True)` no longer cites an issue number.
- A build now fails when an API module page has more than one title, a docstring line starts with "#" and text, or a
  page in the site's navigation is a skeleton or carries an unfinished marker or a tracker number.

### Fixed — full-tensor smoothing ran its matrix products at TF32 on Ampere and newer GPUs (#1964)

- `subpixel_smoothing="full_tensor"` built its permittivity tensors and their gradient with
  matrix products at JAX's default precision: TF32 (a 10-bit mantissa) on Ampere and newer
  NVIDIA GPUs. Every product in the build and its derivative now runs at full float32
  precision. CPU results are unchanged (bit-equal).

### Fixed — Thin metal sheets refuse an `eps_r` they cannot use instead of dropping it (#1961)

PEC and surface-impedance thin conductors (`add_thin_conductor`) and pinned sheets (`add_pinned_sheet`) now raise at
declaration when `eps_r` is not 1 or is traced. Before, the value was accepted and had no effect (a bitwise-equal result and
a zero gradient); the sheet uses the permittivity of the cells it lies in. Leave `eps_r` at 1 and declare the surrounding
dielectric with `add(..., material=...)`. A saved design document with such a sheet at `eps_r != 1` now fails to load
with that error instead of loading with the value dropped. Resistive DC films keep their existing refusal at assembly.

### Added — how long a simulation a resonance sensitivity needs: `rfx.ringdown.sensitivity_truncation_error`, `required_t_over_tau` (#1960)

- The gradient of a response with respect to a parameter that moves a resonance
  converges later than the response itself: its truncation error at resonance is
  (1 + T/τ) e^(−T/τ), against e^(−T/τ) for S (τ = 2Q/ω of the slowest mode;
  arXiv:2610.28496). `sensitivity_truncation_error(T/τ, detuning)` returns it;
  `required_t_over_tau(0.01)` = 6.64, about 1.44 times the 4.6 τ a 1 % S needs;
  10 half-widths off resonance it is 9.12.
- Closed form for a single dominant mode; check an actual run with
  `rfx.ringdown.gradient_witness`.

### Fixed — a lossy Box film and a surface-impedance sheet are checked against their drawn size, as PEC sheets already were (#1957)

- A lossy Box film whose sampled area differs from the drawn area by more than 1 % in
  equivalent length is refused (drawing clipped to the grid extent; in 2-D the length ratio).
- A surface-impedance sheet gets the PEC sheet's solved-size check (`sheet_effective_size`).
- Remedies: refine the mesh, `edge_aware_profiles` for sheet edges, or `snap="declared"`
  to accept the realized size (then a warning).

### Fixed — a waveguide port refuses `waveform="differentiated_gaussian"`: its incident table wrapped and read S21 off by up to 11 dB (#1954)

- The differentiated-Gaussian incident table is filtered with a zero-phase high-pass over the record; its precursor wrapped to the record end and the port re-injected there. An empty matched WR-90 guide read S21 off by up to 11 dB and S11 up to +1 dB, and `until_decay` never stopped.
- `add_waveguide_port(waveform="differentiated_gaussian")` is now refused on every entry, naming `modulated_gaussian` (the default, unchanged: S11 −44.7 dB, S21 within 0.01 dB on the same guide). The causal table is tracked in #1942.
- On a graded mesh an explicit `mode_profile` is now honoured; it was silently replaced by the default `"discrete"`.

### Added — preflight warns when a metal sheet's declared thickness is not in the model and would shift a microstrip's electrical length (#1953)

- Fires when the declared thickness exceeds 2 % of the nearest overlapping Box
  dielectric's height and the sheet has an edge over that dielectric (a strip or
  patch, not a ground plane covering it).
- Names the expected electrical-length shift measured in #1523 (about +0.45 % at
  t/h 4.5 %, +0.99 % at 17.5 %); the solved conductor stays zero-thickness.

### Fixed — a Floquet port refuses declared non-periodic side faces instead of silently solving a periodic cell (#1944)

- With a Floquet port, side faces declared PEC, PMC or absorbing (per face or per axis) were skipped without a word and the cell was solved as periodic; the probe trace was identical for every declaration.
- Such a declaration is now refused by name before any step, in either declaration order, as is a scalar `boundary="pec"`. The message names each face and its kind.
- The scalar absorber shorthand `boundary="cpml"` / `"upml"` and the default still give periodic side faces, as `add_floquet_port` documents; their results are unchanged.

### Added — Full-tensor subpixel smoothing on graded meshes (#1940)

`subpixel_smoothing="full_tensor"` (the full anisotropic permittivity average at curved dielectric interfaces) now runs on
graded single-device meshes as well as uniform ones, where it was refused. Each node's couplings are weighted by the local
cell sizes, so the update stays symmetric in the graded mesh's energy measure. A graded mesh with constant cells gives the
uniform result exactly. Uniform results and graded `True` are unchanged. Multi-device, ADI, subgrid and UPML still refuse
it. Forward model only: gradients with respect to shape dimensions remain refused.

### Fixed — The Drude/Lorentz time-step check now judges traced meshes, Debye poles and prebuilt coefficients (#1939)

A Drude or Lorentz medium above its own time-step limit diverges within a few hundred steps; model assembly refuses it with
the largest stable step. Three routes skipped that check and ran such a medium silently: a traced mesh or traced pole
masks, a medium that also carries Debye poles (the judged growth left the Debye terms out), and the low-level `run()`
functions handed prebuilt Lorentz coefficients. All three are judged now, with the same message; the Debye terms enter
the growth computation exactly as the combined update applies them. Media inside their limit run as before. Not judged:
multi-device runs whose material values are traced by an outer `jax.jit`/`jax.vmap` (a refusal cannot be raised inside a
multi-device program; these now compile instead of failing); see known limitations. Tracker #1934.

### Fixed — Named tracer refusals preserve optimizer fallback; duplicate probes warn once (#1938)

These used to stop with a raw JAX conversion error deep inside model assembly, or say nothing. They now refuse by name
before the time loop or warn:
- a wire port beside a conductor on a traced mesh under `jit`/`vmap` (`optimize(jit=True)` retains its eager fallback;
  eager differentiation still works);
- a flux monitor whose cells are traced;
- a `Box` of any material with a traced extent and a PEC `Sphere` with a traced radius under `jit`/`vmap`.
Ring-down identification probes that duplicate one cell and component warn once per run. `_nominal_profiles` is no longer
listed as exported by the design interop.

### Fixed — multi-device refusals and warnings name the call that was made (#1936)

- `forward(distributed=True)` on a uniform mesh words its refusals, remedies and
  warnings for `forward()` and "omit `distributed=True`", not `run()` and
  "omit `devices=`"; its refinement refusal points to `run()` on one device.
- Graded `run(devices=...)` with a duplicate or unavailable device names
  `run(devices=...)`, not `forward(distributed=True, devices=...)`.
- `n_steps=0` on either graded multi-device entry is refused as "requires
  n_steps >= 1", not "n_warmup (0) must be < n_steps (0)"; one-device graded
  `run(n_steps=0)` still runs.
- A single wire port's `s_param_n_steps` refusal says how S11 is formed on
  each mesh.

### Fixed — subpixel_smoothing="kottke_pec" with conformal PEC is refused instead of silently dropping the conformal weights (#1935)

Refuse `subpixel_smoothing='kottke_pec'` together with conformal PEC on
uniform runs and waveguide S-matrix scans, including conformal boundary faces.
This combination used to silently drop the conformal weights.
Choose `subpixel_smoothing='kottke_pec'` alone, or `conformal_pec=True`
with `subpixel_smoothing=False` or `True` on `run()`.

### Fixed — a gradient through a multi-device graded run returns on the design's own placement again (#1931)

- Since #1907 a design array held on one device came back from `jax.grad` through
  `forward(distributed=True)` on a graded mesh as a replicated multi-device array.
  The values were bitwise the same; only the placement changed. Unbatched designs are
  placed with `device_put` again, so the gradient lands where the design lives;
  `vmap`/`jacfwd` designs keep the placement that carries their batch axis.

### Fixed — lumped/wire S with every port passive is refused instead of returned as each load's own reflection (#1929)

- With every lumped or wire port passive (`excite=False`), `forward(port_s11_freqs=)` on either mesh and the single-wire `run()` path refuse S read from one record: a default request warns and returns `s_params=None`; an explicit request raises.
- Uniform and graded `run()` drive scans still drive each port in turn and form its S column. The per-port V, I and V_ref spectra stay in `lumped_port_sparams` / `wire_port_sparams` with `run(compute_s_params=False)`.
- Uniform `forward(port_s11_freqs=)` with a driven wire port and a passive lumped port now returns the driven wire's reflection (|S| near 1 on an open line) instead of the passive lumped port's load ratio (|S| about 0.02).

### Fixed — PEC occupancy gradients at binary bounds now use the full one-sided clip slope (#1926)

Gradients with respect to PEC occupancy at 0 and 1 previously received half
the one-sided derivative through clipping; they now receive the full slope.
Forward values are unchanged.

### Fixed — a waveguide port whose reflection plane lies behind an object is refused (#1923)

- A waveguide port measures its reflection `ref_offset` cells (3 by default) from its source. An object face
  between the two hid that object from the port: a PEC short 3 mm in front of a port read |S22| = 0.01, 1∠0° or
  0 depending on `normalize`, instead of a short's 1∠155°, with no warning.
- `run()`, `forward()` and `compute_waveguide_s_matrix` now refuse such a model before it runs, naming the port,
  the object, the face and the plane, with the remedy: move the port or the object, or use a smaller `ref_offset`
  (minimum 3). A guide filled with one material across both planes is not an obstacle and is admitted.
- Models whose objects lie beyond the reflection plane are unchanged.

### Fixed — Clear refusal for jit/vmap over a smoothed shape in an absorbing domain (#1920)

`jax.jit` or `jax.vmap` over a declared shape dimension (a sphere radius, a cylinder centre) with `subpixel_smoothing`
in a domain with an absorbing boundary now raises one `NotImplementedError`: whether the shape reaches the absorber
depends on the traced dimension. Before, it stopped with a raw JAX concretization error on every smoothing mode,
`run()` and `forward()`, uniform and graded. In a closed PEC domain jit over a smoothed shape still works, and the
message of the shape-gradient refusal now says so.

### Fixed — graded multi-device run() above 5:1 grading falls back like forward() (#1918)

- `run(devices=...)` on a graded mesh steeper than 5:1 with a waveguide port or TF/SF source
  now runs on one device with the fallback warning, as `forward(distributed=True)` does,
  instead of raising the multi-device grading-ratio `ValueError`.

### Changed — Graded run() forms every lumped/wire S column by driving each port in turn (#1915)

On one device, graded `run(compute_s_params=True)` with two or more lumped or wire ports (or one passive port) now
drives each port in turn through the same S driver uniform `run()` uses. It returns every column, passive ports and
all-passive sets included, where it returned NaN in a passive port's column or refused. The driven column equals
`forward(port_s11_freqs=run.freqs)` bit for bit. Two excited ports are no longer refused on one device. One excited
lumped port alone still reads the main record. On several devices a graded request for a passive port's column is
refused by name (a default run warns and returns no S). Passive ports lit by a plain source now refuse on graded
`run()` as on uniform `run()`; `forward()` keeps that diagnostic.
Uniform `run()` S now applies `subpixel_smoothing` in every drive (the drive scan silently dropped it).

### Fixed — a waveguide port no longer admits an object face lying exactly on its reflection measurement plane (#1913)

- A PEC short whose face sat exactly on the plane where a waveguide port measures its
  reflection (`ref_offset` cells in front of the source) was admitted with no finding
  and read |S11| 0.50 (−6 dB) for a full short, phase correct; so was a face drawn
  up to half a cell short of the plane, which is built on it. Such a face is now
  refused like any face between the source and that plane; a short one cell further
  away still reads |S11| 0.999.
- The same check now also sees a box thinner than 20 µm (a dielectric box, or a PEC
  box on a graded axis with local cells under 20 µm; a sub-cell PEC box on a uniform
  mesh was already refused at assembly).

### Fixed — a probe on a field null no longer decides the ring-down settling verdict (#1910)

- A probe at a symmetry null (for example Hz over a vertical source above a ground plane) holds only rounding.
  It used to score −33 to +2.5 dB, so `run()` and `forward()` warned that every DFT quantity integrates a cut
  transient while the physical probes read below −130 dB.
- A probe record is now skipped when its peak is below 2×10⁴ × eps of the largest record of the same kind (E or H)
  at the same grid cell. It is named in `settling_witness["skipped_records"]` with its ratio and reason.
- A probe with no other component recorded at its cell is scored as before. When it is the worst record, the
  warning says a probe on a field null cannot be judged alone and suggests recording the co-located components.
- Port voltage and current records are never skipped, so a weakly coupled port still ringing is still reported.
  S-parameters and fields are unchanged.

### Added — graded multi-device runs return DFT planes, flux monitors, field snapshots, current moments and the far field (#1907)

- `run(devices=...)` and `forward(distributed=True)` on a graded mesh used to refuse these records. They now return them, assembled from each device's own slab.
- With PEC walls they equal a one-device run bit for bit. With CPML they agree within float32 rounding of the compiled step (far field 2e-9, directivity 9e-10 relative on an asymmetric test box); with Debye/Lorentz media within the same rounding laws as the fields.
- `directivity()` and `radiation_pattern()` work on the assembled far field. `eps_override` gradients through flux and far-field objectives match one device.
- An x-normal flux plane at global x index 0 is refused on several devices, as on uniform meshes.
- With `freqs=` left out, DFT planes and flux monitors use one default frequency grid on every path. On one device, uniform `forward()` DFT planes now get the same default frequencies as `run()` (before, 20 of 50 bins were one float32 step, at most 1 kHz, off).
- `jax.vmap` and batched `jacobian_fwd` through graded `forward(distributed=True)` no longer fail with a sharding error (the device slab axis was being applied to the batch axis, records or not); results equal one device within the cross-trace bar.

### Fixed — forward(ringdown=) differentiates through a traced graded cell profile (#1906)

- `forward(..., ringdown=RingdownSpec())` with a traced `dx_profile` / `dy_profile` / `dz_profile` (the mesh as a design
  variable) stopped with a ConcretizationTypeError and then returned NaN. It now runs: on a traced-mesh patch board the
  traced S equals the concrete one to 3e-7 of its peak at a deformed profile, and gradients flow. Concrete meshes are
  unchanged.

### Fixed — Lumped/wire S from a record with no driven port is refused instead of returned as zeros (#1903)

`forward(port_s11_freqs=...)` (uniform and graded) and graded `run(compute_s_params=True)` returned S = 0 at every bin
when every lumped or wire port had `excite=False` and nothing else excited the structure. They now raise a `ValueError`
naming the fix (set `excite=True` on the port whose column you want); a default `run()` warns and returns no S. Passive
ports lit by a plain source keep the termination diagnostic, and uniform `run()` still drives each port in turn.
The |S11| > 1 warning from `run()` now names `run()` instead of `run(compute_s_params=True)`.

### Fixed — Graded multi-device runs with a waveguide port or a TFSF source fall back to one device on both run() and forward() (#1898)

- `forward(distributed=True)` on a graded mesh with a waveguide port or a TFSF source used to raise; `run(devices=...)` on a graded mesh with a TFSF source raised too. Both now run the one-device graded solve with every argument the caller gave: the same fields, S-parameters and gradients as a one-device call.
- The fallback warns once and records a `distributed.one_device_fallback` diagnostic with the requested device count and a memory note: the whole domain and its peak memory stay on one device.

### Changed — `compute_waveguide_s_matrix` and the lumped/wire S scan run the same preflight as `run()` (#1895)

- Both now run the shared preflight before their own grid build, so a blocking finding that `run()` refuses (e.g. a PEC sheet or wall solved more than 1 % off its drawn cavity spacing) is refused here too instead of being solved silently. Pass `skip_preflight=True` to bypass, as with `run()`.
- `run()`'s own S scan does not repeat the check (one preflight per run). Cost per direct call: about 14 ms on a WR-90 two-port model, 0.6 ms on one lumped port.

### Changed — a default `run()` with a plain source and a lumped/wire port returns fields instead of refusing (#1894, #1373)

- With `compute_s_params` left at its default, a model whose port S cannot be formed (a plain source from `add_source`/`add_polarized_source`, or a 0-ohm port, next to an impedance port) now runs and returns its fields with `s_params=None`, plus one `UserWarning` giving the reason and the fix (remove the plain source, or pass `compute_s_params=False` to silence it). The fields equal `run(compute_s_params=False)` bit for bit.
- This holds on uniform and graded meshes, one or two devices; on graded meshes a wire port with a plain source used to refuse as well.
- An explicit S request (`compute_s_params=True`, `s_param_freqs=` or `s_param_n_steps=`) still refuses with the same message.

### Changed — Graded run() returns lumped-port S, formed as forward() and the uniform mesh form it (#1892)

Graded `run(compute_s_params=True)` now returns S-parameters for lumped ports (one driven port per record) instead of
refusing, and graded `run()` with no S argument returns them on the default bins as a uniform `run()` does, through the same S path as `forward(port_s11_freqs=...)`; for an equal request the two give the same bits.
All-lumped graded records go through the uniform lumped decomposition; its values equal the previous graded ones (the
lumped decomposition is the one-cell wire decomposition), so no existing S moves. Records with a wire port keep the wire
decomposition; periodic `run()` S requests stay refused.

### Added — `ForwardResult.freqs_hz`, the same frequency accessor `run()`'s `Result` has (#1890, #1373)

- `forward(port_s11_freqs=...)` results now answer `freqs_hz` (and raise the same `ValueError` without frequencies), so code written for `run()` results reads `forward()` results unchanged.
- The `run()` docstring and the support matrix state the S default once: `run()` computes the port S-matrix by default where its path supports it; `forward()` only when `port_s11_freqs` is given.

### Added — `run(devices=...)` and `forward(distributed=True)` on a uniform mesh return DFT planes, flux monitors, field snapshots and current moments (#1889)

- These records used to be refused on more than one device. They now equal a one-device run bit for bit (DFT planes, flux spectra and power, snapshots, far field); current moments agree to rounding (about 1e-8 of the peak).
- Graded meshes on more than one device still refuse them.
- An x-normal flux monitor on the first grid plane (x index 0) is refused on more than one device.

### Fixed — forward() with solver='adi' refuses a flux monitor instead of returning none (#1888)

- A flux monitor declared on an ADI model came back from `forward()` as `flux_monitors=None`, with no warning, while
  `run()` refused the same model and named ADI `forward()` as a lane that carries the monitor. ADI computes no flux on
  either entry, so `forward()` now refuses it before the first time step, and `run()`'s message no longer names ADI.
  Yee `forward()` and `run()` are unchanged.

### BREAKING — explicit wall spacing more than 1 % off is refused; automatic wall spacing may change (#1887)

- An empty WR-90 guide at 2 mm on default boundaries was solved 24 mm wide (TE10 cutoff 6.25 GHz instead of 6.56 GHz),
  at 1.5 mm 4.75 % low, with no message. `snap="strict"` (default) now refuses a wall more than 1 % off, naming the
  nearest cell size that fits (WR-90: 1.27 mm); `snap="declared"` solves it with a `wall_axis_off_node` warning.
- Automatic spacing is never coarsened: walls and periods share a size down to 0.75 of the automatic one, else refused.

### Fixed — a domain closed by conductor walls is solved at the nearest whole number of cells (#1887)

- Wall axes (PEC, PMC, or faces with no absorber cells: a waveguide port's side faces, `cpml_layers=0` boxes) use the
  nearest whole-cell length on uniform and graded meshes; axes with absorber cells span the declaration on both.
- A waveguide port drawn across the whole cross-section inside absorbing side faces is refused on both meshes for any dx.
- Low-level `Grid()` and `make_nonuniform_grid` apply the count rule without the 1 % judgement; `Grid()` with
  automatic spacing also fits that spacing to its wall axes as above (e.g. 3.00 mm becomes 2.86 mm for a 20 mm wall).
  It refuses if no spacing at least 0.75 times the automatic one fits every wall within 1 %.

### Changed — `run()` and `forward()` judge settling with one builder, and a single excited lumped port's S comes from `run()`'s own record (#1885, #1373)

- `forward().settling_witness` now lists its judged record rows (`runs`), as `run()` does, and judges user probes from the end of the drive plus transit to the probes. Its `settling_db` can change where it judged the port record only: on a one-port lumped test model with a probe, at 900 steps, −150.8 dB (port row only) becomes −78.9 dB, now equal to `run()`.
- Uniform `run()` with exactly one port, lumped and excited, forms S from its own main record instead of a second simulation of the same model; S is bit-identical for fixed-length runs. With `until_decay`, S now comes from the record that was actually run (a change of 1.5×10⁻⁵ of the peak |S| on the measured case); an `s_param_n_steps` different from that record still gets its own drive scan, as before.

### Changed — Graded lumped ports publish lumped records, as on uniform meshes (#1884)

Graded lumped ports with spectra now appear in `lumped_port_sparams` as `(spec, (V, I, V_ref))`, no longer in `wire_port_sparams`. Graded `wire_port_sparams` lists wire ports only, so an index into it may shift. S-parameters are unchanged. This applies to `forward()` on one device and slabs; graded `run()` retains its existing absence of lumped spectra or its existing lumped-S refusal.

### Changed — Graded-mesh port records carry the pre-injection reference voltage (#1883)

Wire and lumped ports on graded meshes now record `V_ref` (per step and in the port spectrum), as uniform meshes do.
S-parameters, fields and the existing record channels are unchanged.

### Fixed — One current-drive product on every path: graded current sources equal the uniform path (#1882)

A current-moment soft source (`amplitude_kind="current"`) is now injected as `(1/dV)*(Cb*w)` on the uniform, graded
and multi-device paths, and a graded mesh with concrete cell sizes takes `dV` from its declared widths, as the uniform
mesh does. On a graded mesh with the uniform mesh's cells, the two paths are now bit-identical (they differed by about
1e-4 of the probe peak at 1 mm cells), and a graded `forward(eps_override=...)` gives the same bits eagerly and under
`jax.jit`, on one device and on two. Graded current-source results move by about 1e-7 relative; uniform results are
unchanged. A traced `dz_profile` keeps its float32 cell volume. Closes #1856, #1881.

### Changed — strict preflight refuses a cavity against the domain's PEC floor or lid solved more than 1 % off its drawn spacing (#1880)

- Under the default `snap="strict"`, a PEC sheet or PEC `Box` face facing an electric domain wall with nothing between is refused when the solved spacing differs from the drawn one by more than 1 % (for example a strip drawn 0.254 mm over the PEC floor on 0.1 mm cells is solved at 0.3 mm, +18 %; a lid declared at 9.1 mm on 1 mm cells stands at 10 mm). A face drawn onto the wall but solved one cell short of it is refused too.
- Absorbing, magnetic and conformal faces are not judged.
- To keep the old behaviour (a warning), pass `Simulation(..., snap="declared")`; to pass the check, put the planes on mesh nodes (a `dx` that divides the heights and the domain extent, or `rfx.mesh_edges.edge_aware_profiles`).

### Changed — `Simulation.auto` lives in `rfx/auto_config.py` (#1870)

The classmethod that builds a simulation from a frequency range moved beside
`auto_configure` as `simulation_auto`. It stays on `Simulation` as `Simulation.auto` with
the same signature, warnings and error messages, and builds the same simulation.
No result changes.

### Changed — the graded time step moved out of `rfx/nonuniform.py` into `rfx/stepping/` (#1866)

- No user-visible change: graded-mesh `run()` results are byte-identical, and refusals and warning texts are unchanged. `rfx.nonuniform.run_nonuniform`, `run_nonuniform_until_decay` and the other names still import from `rfx.nonuniform`. The graded time step now lives in `rfx/stepping/graded_setup.py` and `rfx/stepping/graded_loop.py`.

### Added — Full tensor dielectric smoothing for curved interfaces (#1862)

`subpixel_smoothing="full_tensor"` averages the full anisotropic inverse permittivity at dielectric interfaces
(off-diagonal terms included) on uniform single-device meshes; graded, multi-device, ADI, subgrid, UPML,
conformal PEC and the waveguide S driver refuse it. On a synthetic eps-4 sphere its extinction cross section
converges second order; `subpixel_smoothing=True` keeps the diagonal model, which is first order at curved
dielectric interfaces and can be worse than no smoothing at high contrast. Refs #1632.

### Changed — graded multi-device runs with Debye/Lorentz media in CPML use the one-device step (#1860)

- `forward(distributed=True)` and `run(devices=...)` on a graded mesh with CPML and Debye, Lorentz or mixed media now run the one-device graded step on each x slab, as PEC and plain-CPML models already do; the separate legacy multi-device step no longer carries them.
- Against one device, at 2 and 3 devices up to 1600 steps (a pole block running through both CPML layers): every E cell stays within the accumulated float32 rounding law, probe spectra agree to 6×10⁻⁷, and `eps_override` gradients to 3×10⁻⁶. A 0.01 % change of a Debye relaxation time is resolved (4.8×10⁻⁶).
- `jax.vmap` over `eps_override` with Debye/Lorentz media no longer fails on graded multi-device runs.
- Memory per device is at most 1.9 × the legacy step's.

### BREAKING — Strict preflight refuses PEC Box cavities solved more than 1% off their drawn spacing (#1858)

A thin PEC Box drawn off-node can now be refused under the default strict mode
when its cavity spacing to a sheet or another PEC Box changes by more than 1%.
Put both faces on mesh nodes with a cell size that divides their heights, or use
`edge_aware_profiles(..., sheets=[...], solids=[...], axes="xyz")` and pass its
profiles to `Simulation`; use a smaller `dx` if the gap cannot hold the ramps.
Use `snap="declared"` to accept the solved spacing with a warning.
Non-Box volumes and cavities bounded by the domain's own PEC wall are unchanged.
Faces drawn touching but a float round-off apart (sheets included) count as
touching, not as a collapsed cavity.

### BREAKING — The oblique Bloch plane wave's modulated Gaussian peaks at 5τ, as on every other path (#1852)

- Its delay was t0 = 3τ, with τ = 1/(π·f0·bandwidth). It is now 5τ: the pulse arrives 2τ later and switches on
  from exp(−25) instead of exp(−9) = 1.2×10⁻⁴ of its peak. This replaces the 3τ exception noted under #1837.
- On an oblique Bloch plane wave, a record length or time gate counted from t = 0 moves by 2τ: lengthen
  `n_steps` or shift the gate by 2τ. With the record shifted that way, the oblique Fresnel |Γ| moves by
  at most 1×10⁻⁵.

### Fixed — Clear refusal for declared shape gradients (#1849)

A gradient with respect to a declared shape size or position (a sphere radius, a box corner) now raises one
`NotImplementedError` on `run()` and `forward()` that names the supported routes (material overrides, design regions).
Before, `jax.grad` stopped with a raw JAX concretization error, and `jax.grad(jax.jit(...))` returned a zero gradient
without warning. `jit` and `vmap` over a sphere or cylinder dimension remain supported (#1806).

### Added — graded `forward()` takes a compile-once layout switch on pinned-sheet edges, `pinned_sheet_layout` (#1842)

- Per `add_pinned_sheet` call, None or two {0, 1} arrays over the sheet's edges (1 metal, 0 empty), passed as an
  operand of the compiled solve on the graded single-device lane: one compile serves many metal layouts, and each
  layout gives byte-identical probe records and S11 to the same metal drawn with `add_pinned_sheet`.
- It is a layout switch, not a sensitivity: values strictly between 0 and 1 are refused, and differentiating with
  respect to the layout raises a TypeError.
- Refused instead of approximated: the uniform, distributed, ADI and subgridded lanes; a port, source, solved
  lumped RLC element, surface-impedance sheet, MSL feed, current-moment monitor or TF/SF plane wave on a switched
  sheet; a switched sheet touching another sheet without a one-node overlap; a one-cell normal axis.
- `ForwardResult.sheet_reports_skipped` names the sheet reports not run on switched sheets.

### Fixed — graded multi-device drive under a user `jax.jit` (#1840)

- Wrapping `forward(distributed=True)` on a graded mesh in `jax.jit` moved the point source by 1-2 float32 ULP from the eager run (the Gaussian samples were compiled), on PEC and CPML boxes; one device was already bit-identical. The drive samples are now host constants as on one device, and the multi-device run gives the same bits eager and under a user jit (with ports and a jit-traced `eps_override`, 1-3 ULP remain from the traced port load, as on one device). Probe spectra moved by about 1e-7 before; S-parameters and resonances were not affected.

### BREAKING — Explicit differentiated Gaussian on oblique Bloch is refused (#1837)

Oblique Bloch carries one transverse wavenumber and supports only a modulated
Gaussian around f0. An explicit differentiated Gaussian now raises, including
when loading a saved interop document that records that waveform.
Migration: declare `waveform="modulated_gaussian"` or omit the Python argument;
for an open domain, `method="methodB"` supports the differentiated Gaussian.
Interop documents still require a waveform string: replace its value with
`"modulated_gaussian"`. New Bloch defaults serialize that resolved name.

### Fixed — Plane waves launch their declared pulse (#1837)

Method B now honours the declared Gaussian waveform and bandwidth instead of
using a fixed pulse whose width scaled with the time step.
The default `waveform=None` resolves to a differentiated Gaussian on normal,
closed-box and method-B paths, and a modulated Gaussian on oblique Bloch.
Bloch retains its 3τ delay; the timing exception is tracked in #1831.
With the default pulse, method B's `run(until_decay=...)` now runs to `decay_max_steps`
as normal incidence already does (the old pulse let it stop early);
declare `waveform="modulated_gaussian"` or a fixed `n_steps` for a shorter record.

### Fixed — Match forward subpixel smoothing to run (#1835)

`forward()` accepts subpixel smoothing on uniform and graded single-device meshes,
using the same permittivity tensor as `run()`.
Single-device `run()` supports grad/jit/vmap for source and material values.
On uniform meshes, `run()` and `forward()` refuse Kerr with smoothing.

### Fixed — mixed Debye+Lorentz media under `eps_override` on graded multi-device runs (#1834)

- `forward(distributed=True, eps_override=...)` on a graded mesh drove the point source in a material with both Debye and Lorentz poles at 0.478 of its strength: probe traces were off by 35-52 % of their peak and the `eps_override` gradient by 84-100 % against one device. Debye-only, Lorentz-only and runs without an override were not affected.
- Now within the accumulated rounding law on every E cell and 3×10⁻⁷ in the probe spectra; the gradient agrees to 1.5×10⁻⁶.

### Fixed — Apple-silicon GPUs run forward() and run() with dispersive media, periodic boundaries, graded meshes, TF/SF and conductor sheets (#1830)

- On Apple-silicon GPUs (jax-mps), `forward()` and `run()` now work with Debye/Lorentz media, periodic boundaries, graded meshes, TF/SF sources and conductor sheets. Before, these failed to compile there. Measured on an M5 Max: within 5 float32 ULP of the CPU result per step.
- Gradients through `eps_override` also work there. Two kinds of gradient are refused, with the feature named: one where the differentiated permittivity reaches a TF/SF source's vacuum check, and one through a graded-mesh deformation. `forward(ringdown=...)` is refused too.
- CPU and NVIDIA GPU behaviour is unchanged.

### Fixed — Complex wave solves work on Apple silicon (#1829)

The MSL S-matrix, coax two-port S-matrix and adjoint gradient no longer fail on the Apple-silicon `mps` backend. Results on CPU and CUDA are unchanged (bit-identical).

### Changed — MPS device reporting and AD memory limits use one backend classification (#1828)

Apple-silicon MPS devices are reported as accelerators by device information and environment diagnostics.
AD memory estimates read the device limit when MPS provides one; otherwise, one advisory says the limit cannot be read and asks for an explicit budget.
MPS keeps slab CPML write-back and its existing uniform stepping path, complex solves, and float64 admission.
Platforms outside the classification table (for example TPU and jax-metal) now take the CPU kernel; previously, every non-CPU backend took the GPU kernel.

### Added — lumped and wire ports on graded multi-device runs (#1827)

- `forward(distributed=True)` and `run(devices=...)` on a graded mesh now take
  lumped and wire ports, excited or passive receivers, with PEC or plain CPML
  boundaries. S (forward; run gives wire-port S and lumped-port records, as on
  one device), port records and gradients through `eps_override` match one
  device: bit for bit for a port inside one device's slab, within 2.4e-7 of the
  peak for a port crossing a slab boundary.
- Per device this adds only the port tables, accumulators and records.
- Still refused here: dispersive CPML, PMC faces, periodic x, reference-plane
  wire ports, microstrip, waveguide and coax ports.

### Fixed — float64 and JAX 64-bit mode are refused on the Apple-silicon `mps` JAX backend instead of running in float32 or returning wrong values (#1824)

- On the jax-mps plugin a `precision='float64'` request either failed deep inside JAX, ran silently in float32, or returned wrong complex128 values. Every run, forward, sweep and S-parameter entry now refuses it before allocating anything, naming the backend and the remedies: `precision='float32'` with 64-bit mode off, or `JAX_PLATFORMS=cpu` for float64.
- A `precision='float32'` run under JAX 64-bit mode forms complex128 spectra (DFT accumulators, S-parameters), which that backend returns wrong; it is refused there too. float32 with 64-bit mode off is unchanged.

### Fixed — Lumped RLC elements no longer add a whole-grid copy per element (#1823)

Each time step now writes all lumped RLC corrections of one field component
at once on uniform and graded meshes, instead of once per element. Results
are bit-identical. With 16 elements on a 160³-cell grid (16 CPU cores) a step
takes 50 ms instead of 61 ms; the cost added by the elements falls from
13.6 ms to 2.7 ms per step and no longer grows with their number.

### Fixed — retain closely spaced resonances (#1819)

- Resonance lists now keep distinct modes even when their frequencies differ
  by less than 1 %, including the 11.709 GHz mode beside 11.815 GHz in a
  recorded ring-down. Complex signals omit only matching conjugate images.
- The list can now include weak neighbouring poles; check each mode's `error` before trusting one.

### Changed — the uniform time step moved out of `rfx/simulation.py` into `rfx/stepping/` (#1818)

- No user-visible change: `run()` results are byte-identical, and refusals and warning texts are unchanged. `rfx.simulation.run`, `SimResult` and the other public names still import from `rfx.simulation`. The time-step code now lives in `rfx/stepping/uniform_setup.py` and `rfx/stepping/uniform_loop.py`, and the shared records in `rfx/_uniform_specs.py`.

### BREAKING — a cavity between two parallel PEC sheets solved more than 1% off its drawn spacing is refused (#1817)

- A PEC sheet is solved on the mesh node plane nearest its drawn plane, so the cavity between two parallel
  sheets (a patch over its ground) could be solved thinner, thicker or collapsed onto one plane with only a
  warning. Preflight now reports `sheet_cavity_spacing` when the solved spacing is more than 1 % off the
  drawn one; under the default `snap="strict"`, `run()` and `forward()` refuse.
- The message names both planes, the drawn and solved spacing and two ways forward: both planes on mesh
  nodes (a cell that divides the heights, or `rfx.mesh_edges.edge_aware_profiles(..., axes="xyz")`), or
  `Simulation(..., snap="declared")`, which keeps it a warning.
- Copper drawn with thickness centred on (or inside) a substrate face counts its thickness into the spacing
  and is refused; draw it as a zero-thickness sheet on the interface.
- PEC Box cavities and cavities against the domain's PEC walls are also judged; see #1858 and #1880.

### Fixed — Open plane waves use the same invariance admission on both meshes (#1816)

An open TF/SF plane wave now refuses finite transverse structures on graded
meshes in both `run()` and `forward()`, as it already does on uniform meshes,
including a finite block given to `forward()` as a PEC mask, a PEC occupancy
or a design box.
The graded refusal directs finite scatterers and arrays to the uniform mesh.
Laterally invariant structures remain supported on both entries and meshes;
the graded solver retains transverse CPML.

### Changed — `run()`'s post-run settling checks moved to `rfx.measurement.settling` (#1804)

- No user-visible change: results, refusals and warning texts are unchanged; warnings raised inside the ring-down truncation check are now attributed to `rfx/measurement/settling.py`.

### Fixed — a sheet end lying on a perpendicular conductor is no longer read as a free edge (#1799)

A shorted patch or PIFA (a PEC wall between patch and ground) was refused by the
default `snap='strict'`: the wall's ends and the patch's shorted edge were each
given the 0.35-cell free-edge offset (a 0.8 mm wall on 0.2 mm cells read 1.5 mm).
The size check, the off-lattice census and `fidelity_report` now treat an end that
lies on other metal over its whole width as joined; the solved model is unchanged.
`edge_aware_profiles` had the same fault and moved the ground and patch planes
0.15 mm off their nodes when the wall was listed; they now stay on nodes.

### Fixed — one step-count rule on every path: graded run() and forward() no longer differ by one step (#1797)

At a whole-number boundary, graded `run()` and `forward()` took step counts one apart.
Preflight, ADI, waveguide S-parameters and the openEMS export each had their own copy of the rule.
All paths now use `rfx.stepping.steps_for_periods`; uniform `run()`/`forward()` counts are unchanged.
Graded `run()`, ADI, graded waveguide S-parameters and the openEMS export can move by one step only
when num_periods/(freq_max·dt) is a whole number. It replaces `NonUniformGrid.steps_for_periods` (#1774, unreleased).

### Changed — `Simulation.validate_subgrid` lives in `rfx/subgridding/validation.py` (#1793)

The method that reports the subgridding validation envelope moved beside
`validate_subgrid_setup`. It stays on `Simulation` with the same name,
signature and error messages, and returns the same report. No result changes.

### Fixed — segments save reverse-mode memory with checkpoint=False too (#1789)

- `forward(checkpoint_segments=K, checkpoint=False)` on a uniform mesh kept the whole per-step tape plus one segment, more than no segments. Each segment is now rematerialised whatever `checkpoint` is. On an 800-step test model: design box at K=4 23.44 MB → 16.24 MB, whole grid at K=8 566.96 MB → 80.06 MB, the same as `checkpoint=True`.
- Values and forward-mode results are unchanged; the `checkpoint=False` segmented gradient can move by about 1 float32 ULP (it now equals the `checkpoint=True` one).
- AD memory estimates count one carry per segment boundary for both flags; the warning that segments without `checkpoint=True` do not reduce memory is removed.

### Fixed — AD memory estimates and plans count the tape the solve really keeps (#1786)

- `estimate_ad_memory` / `plan_ad_memory` read the per-step state of the requested `forward()` instead of a formula, per design form (box or whole grid), `checkpoint` flag and segments. A 49³ design box over 4000 steps: 11.30 GB before, 0.583 GB now (compiled requirement 0.489 GB).
- Plans promise XLA's compiled requirement × 1.15 (was 1.30); allocator overhead is covered by the 0.85 budget fraction.
- `precision="float64"` and `"mixed"` are refused by the estimate and the plan until calibrated; a request that cannot be traced raises a `ValueError` (in `preflight(strict=False)` it becomes an `ad_memory` error issue).
- Segmented plans recommend `checkpoint=True`; segments without it keep the whole tape (#1789).

### Changed — `forward()`'s uniform-mesh assembly and the ADI run live in `rfx/runners/` (#1783)

The uniform-mesh lane behind `forward()` (and the S-matrix calculators that share it) now lives in
`rfx/runners/uniform_forward.py`, and the ADI run in `rfx/runners/adi.py`; the trace-time set-up
helpers moved to `rfx/api/_dispatch.py`. The code is moved unchanged, the methods stay on
`Simulation` with the same names and error messages, and results are bit-identical. No result
changes.

### Changed — export-only package `__init__.py` files list one name per line, sorted (#1782)

- Source layout only; nothing changes for a user. The exported names of `rfx.boundaries`, `rfx.config`, `rfx.interop`,
  `rfx.interop.emitters`, `rfx.measurement`, `rfx.model`, `rfx.runners` and `rfx.stepping` are unchanged.

### Changed — multi-device graded PEC models run the one-device time step per slab (#1776)

`run(devices=...)` and `forward(distributed=True)` on a graded mesh with PEC boundaries, with or
without Debye/Lorentz media, now run the same time step as one device on each x slab, with
materials and pole coefficients realized per slab. Results equal one device bit for bit on PEC and
Lorentz models; with Debye media they differ from one device by up to about 100 float32 units of
the probe peak, as the previous multi-device step did. Models with a CPML absorber keep the
previous multi-device step. A whole-grid `eps_override` that makes a Lorentz model unstable is now
refused on the multi-device path as on one device.

### Changed — the graded step count and the abrupt-grading warning live in the graded-mesh model (#1774)

`NonUniformGrid.steps_for_periods(freq_max, num_periods)` gives the graded step count that
`run()` uses (same formula, same counts). The warning for adjacent cells whose size ratio exceeds
the axis cap is raised by `rfx.model.admit_graded_profiles` (which `Simulation` calls) with the
same text, class and source line. No result changes.

### Changed — optimisation loops compile the solve once by default (#1772)

- `optimize`, `progressive_optimize`, and `topology_optimize` compile the solve
  once instead of every iteration (once per stage for progressive optimisation).
- An objective that cannot be traced because it reads a traced value on the
  host runs as before with one warning naming the reason.
- Pass `jit=False` to keep the eager loop without a fallback warning.
- `forward()` on a graded mesh with wire ports now works inside `jax.jit` when
  `port_s11_freqs` is a JAX array built in the traced function (it raised
  `TracerArrayConversionError`; the uniform mesh already worked).
- `forward(ringdown=...)` under `jax.jit` with `port_s11_freqs` built inside the
  traced function now says to pass a numpy array (numpy bins work under jit).

### Changed — `Simulation.add_thin_conductor` checks are made by `rfx.model.admit_thin_conductor` (#1767)

- The four argument refusals and the PEC / Leontovich model warnings of
  `add_thin_conductor` now live in one model-layer function,
  `rfx.model.admit_thin_conductor`. Messages, order, exception types and the
  warning's reported call site (the user's line) are unchanged.

### Changed — the rectangular-waveguide port's definitions moved out of `rfx/sources/waveguide_port.py` into the model and measurement packages; results and the public API are unchanged (#1765)
- Mode profiles, port geometry and the modal V/I and S extraction now live in `rfx.model` and `rfx.measurement`; `rfx.sources.waveguide_port` re-exports every public name it had (private helpers are imported from their new modules).

### Fixed — a PMC face runs with devices= and gives the single-device fields (#1761)
`run(devices=...)` and `forward(distributed=True)` used to refuse a PMC (magnetic wall) face. Both multi-device
runners now read the same odd magnetic image as one device, so the wall sits on the declared plane and the fields
match a single-device run within the cross-trace bar.

### Changed — three graded-mesh functions live in their layer modules (#1758)

`current_source_samples` is in `rfx.model`, the graded run's result assembly is
`rfx.measurement.assemble_graded_result`, and `Simulation.mesh_intelligence_report` calls
`rfx.mesh_planner.mesh_intelligence_report(sim, ...)`. Old import paths keep working; no result changes.

### Fixed — find_resonances no longer reports resonances its window steps put into the record (#1757)
- `find_resonances`, `matrix_pencil_from_probe` and `harminv_from_probe` no longer subsample long
  windows without a filter (an out-of-band component was reported as an in-band mode) and no
  longer fall back to an FFT band-pass that made undamped modes at k/(N·dt) on short windows.
- A window whose direct fit finds no mode returns `[]`. On windows of at most 10,000 raw samples
  `find_resonances` returns the same modes as before (the two probe helpers lose their band-pass); longer windows are fitted whole (anti-aliased) or cut in time.
- `bandpass=True` and `max_samples` are ignored and emit deprecation warnings.

### Changed — add_ntff_box takes its default frequency grid from rfx.measurement.default_frequency_grid (#1755)
The default band is unchanged: n_freqs points from freq_max/10 to freq_max.

### Changed — forward(distributed=True) runs on a uniform mesh, as run(devices=) does (#1753)

- `forward(distributed=True)` on a uniform mesh no longer raises `NotImplementedError`: it runs the same multi-device solve as `run(devices=...)` and returns the same probe records, bit for bit.
- It takes none of forward()'s override or design arguments there: `eps_override`, `sigma_override`, `mu_r_override`, the PEC overrides, `design_box`, `rlc_values_override`, the checkpoint arguments, `n_warmup` and `emit_time_series=False` are refused, each with what runs that request today (one device, or a graded mesh for the material and PEC overrides). It also refuses to run inside `jax.jit`.
- The lumped/wire port S-matrix is computed only when `port_s11_freqs` is passed.
- With `port_s11_freqs`, `s_params` and `freqs` match one-device `forward()`; the raw port records (`lumped_port_sparams`, `wire_port_sparams`, `sparam_time_records`) and a gradient through the port S are refused with what to do instead (run on one device).

### Changed — the graded multi-device drive table is built per slab (#1751)

A multi-device graded run builds each device's soft-source drive columns from its own slab
instead of reading the owning device's edge values across devices. The drive values and the
fields are unchanged.

### Added — a traced graded axis can declare several moving-cell windows (#1750)

`NominalProfile(cells, traced_cells=((i0, i1), (j0, j1)))` lets the cells on both sides of a
centred feed move while the feed's own cells keep their nominal width (CPW slots −L..+L, a patch's
two opposite edges around an interior probe). The admission mask is the union of the windows, and a
run refuses a cell that moved outside every window. One window `(i0, i1)` works as before.

### Changed — a wire port with a radius runs on a graded mesh whose cell widths are a design variable, when the declared moving cells keep off the pin (#1749)
- Declare the moving cells with `nominal_profiles={axis: NominalProfile(cells, traced_cells=(i0, i1))}`.
- The radius correction reads the declared widths around the pin. It is refused when the moving range reaches the pin's stencil or the cell next to it, and when no moving range is declared.

### Changed — graded-mesh lumped and wire ports are built into the model by one function (#1746, #1402)

- No result changes: on a graded mesh, `run()` and `forward()` give bit-identical fields, port records,
  S-parameters and gradients.
- The port's load, its drive and its record cell now come from `rfx.model.graded_ports.assemble_graded_ports`
  instead of code inside the one-device graded runner, so the multi-device graded path can build the same port.

### Changed — multi-device runs apply the CPML absorber through the single-device kernel (#1745)

- `run(devices=...)` and `forward(distributed=True)` now update the CPML absorber with the same
  kernel as a one-device run; each device applies only the absorber faces it owns.
- On a uniform grid, two-device fields in a CPML box with a Debye-only or Lorentz-only block now
  match one device bit for bit over 800 steps with equal absorber depths on both x faces; before,
  the Lorentz block differed by up to 25 float32 ULP (macOS measurement).
- A block carrying both a Debye and a Lorentz pole still differs, by up to 7.25 ULP over 800 steps
  on Linux (inside the 9-ULP per-step bar); it starts in the two-pole update, not the absorber (#1535).

### Changed — run(until_decay=) stops on the field energy left after the source has ended, and says what ended the run (#1742)

- The stop reads the stored field energy inside the box after the source has ended, against the largest value it had after that. The source's own near field no longer sets the reference.
- Before this change a run could stop early, while a resonance still held up to a quarter of its energy, because the source's near field set the reference: spectra and S-parameters read from it were truncated. Resonant structures now run as long as the threshold asks.
- Each run adds one `until_decay.stop` entry to `Result.diagnostics`: the threshold was met, the run reached `decay_max_steps`, or the float32 floor ended it.
- When the energy stops falling below about 1e-12 of the source's peak energy (single-precision rounding), the run stops there and says so, with a warning.
- Driven waveguide ports work with `until_decay` on uniform and graded meshes. On the uniform mesh, drive tables, DFT planes and flux monitors are sized for `decay_max_steps`: a pulse longer than `n_steps` was cut there.
- A flux monitor with a Hann or Tukey window is refused with `until_decay` on the uniform mesh too (it ran rectangular). The soft-source DC warning now fires from relative DC 1e-6.
- `decay_energy_consecutive` below 2 is refused with the energy stop. On the uniform mesh the flux and closed-box stops are checked one step earlier.

### Fixed — a current source on a graded mesh gives the same fields with and without jax.jit (#1741)

Current sources now use the same coefficient calculation in plain and jitted runs.
This removes field differences that could grow over longer runs on a graded mesh.

### BREAKING — `forward(port_s11_freqs=...)` returns the lumped/wire port S-matrix as `(N, N, F)` on every mesh; columns that were not driven are NaN (#1738)

- Uniform `forward()`, one device or `distributed=True`: `s_params` is `S[receive, drive, frequency]`, shape `(1, 1, F)` for one port (was `(F,)`) and `(N, N, F)` for N ports (was `(N, F)`). S11 is `s_params[0, 0]`, S21 is `s_params[1, 0]`.
- The old row of a passive port, `(V + Z0 I)/(V - Z0 I)`, is removed: it was neither S22 nor S21.
- 1-port code that read `s_params[0]` as the first frequency bin now gets the whole port row; use `s_params[0, 0, 0]`.
- Graded `run()` and `forward()`: the column of a port that was not driven is NaN where it was 0. Driven columns move by at most 6×10⁻⁸ relative.
- A record with two or more driven ports is refused instead of returning mixed columns.
- `minimize_s11`, `maximize_s21`, `target_impedance` and `maximize_bandwidth` now run on a `forward()` result (they raised IndexError); an S they cannot read (S21 of a 1-port) is refused with a ValueError naming the shape.

### Fixed — a Box declared in metres no longer moves a whole cell when the cell widths are float32 values (#1735)

- Cell widths given as float32 values (`np.float32(h)` in a `dx_profile`, or `dx=float(np.float32(h))`) used to move a
  Box by one cell on every axis with no warning; a substrate at 0.381 mm cells sat one cell off.
- Faces, conductor sheets, port and probe positions and the domain cell count now treat a coordinate within float32
  resolution of a node as on that node, on uniform and graded meshes.
- A graded mesh whose float32-valued widths put very fine cells far from the origin, beyond what this tolerance covers,
  warns (`Float32WidthResolutionWarning`) instead of moving a face silently.

### Fixed — Avoid smaller time steps when fitting faces near sheet edges. (#1731)

Edge-aware meshes now compare face-partner choices with the previous mesh
and use a new placement only when its smallest cell is larger. Nearby faces
can avoid sliver cells without reducing the previous smallest cell; equal
minima retain the previous profile.

### Fixed — graded `forward()` no longer returns a wire-port S you did not request (#1728)

- On a graded mesh, plain `forward()` with a wire port computed S11 by default, and with a plain source present that S was contaminated by the source (`run()` refuses that case). `forward()` now computes port S only with `port_s11_freqs=...`, as on a uniform mesh; with a plain source that request is refused with `run()`'s message.
- Code that read the old default gets `s_params=None`: pass `port_s11_freqs=np.linspace(freq_max/10, freq_max, 50)` for the same bins.
- Graded `forward(ringdown=...)` now needs `port_s11_freqs=` as on a uniform mesh, and refuses without it.

### Changed — `forward()` returns the flux monitors and waveguide-port results you declared (#1726)

- `ForwardResult` now carries `flux_monitors`, `waveguide_ports` and `waveguide_sparams`, the same as `Result`, on uniform and graded meshes. A declared flux monitor is now accumulated inside `forward()` as well (it adds to the autodiff tape).
- On a graded mesh, `forward()` with a waveguide port whose source-to-reference planes cross a grading-zone boundary now raises the same error as `run()`; use `calibration_preset='measured'` or a reference/probe plane inside one uniform zone.
- `run()` results are unchanged; on a graded mesh `waveguide_sparams` values are now NumPy arrays.

### Added — a design deformation on a traced graded mesh declares which cells it may move (#1724)

- `nominal_profiles={'x': NominalProfile(cells, traced_cells=(i0, i1))}` declares a half-open range of interior cells.
- Cells outside the range are checked against their nominal widths at run time; a moved one stops the run.
- `rfx.model.traced_cell_mask` reports which interior and padded cells may move.

### Fixed — `forward()` builds lumped RLC coefficients like `run()` (#1723)

- `run()` and `forward()` share one lumped RLC builder. Without tracing, `forward()` now gives `run()`'s float64 coefficients (before: float32, a probe signal 173 float32 units apart on a 50 Ω / 1 nH / 1 pF element). `run()` results are unchanged; gradients still flow through traced materials and `rlc_values_override`.

### Added — oblique plane waves in the closed TF/SF box (#1721)

- `add_tfsf_source(closed_box=True, theta_deg=..., phi_deg=..., polarization="s"|"p")`
  launches an oblique plane wave on the uniform 3-D grid. The direction is the nearest
  rational lattice direction within `direction_tol_deg`; `sim.tfsf_incidence()` reports
  the realized direction, polarization vectors and angle error.
- Normal incidence runs through the same engine. Its fields agree with the previous
  closed box within float32 rounding.
- Refused: graded mesh, multi-device, subgridding, ADI, 2-D, 4th order, non-CPML faces,
  angles outside [0°, 90°), a run with no step bound, and differentiating with respect to
  the incident source. Oblique incident-spectrum normalization is not available yet.

### Fixed — the multi-device graded lumped-port refusal names both entries (#1720)

- A lumped/wire port on a graded mesh split over several devices is still refused; the message now names `run(devices=...)` and `forward(distributed=True)` and says to run on one device (`distributed=False` for `forward`), instead of naming only the `forward()` flag.

### Changed — The design-box admission and coefficient code moved to `rfx.model.design_box` (#1712)

- `resolve_design_box`, `design_box_bounds`, `design_box_window`, `held_edge_masks` and `DesignBoxCoeffs` are now public in `rfx.model` (they were private helpers in `rfx.simulation`). Results are unchanged.
- `rfx.model.conductors.PreparedSolve` replaces the private `_PreparedSolve`.

### Changed — `add_waveguide_port` checks its snapped planes through the measurement layer (#1710)

- Internal structure only: the same refusal, at the same time, with the same message.

### Changed — `Simulation.boundary_model()` calls the boundary layer directly (#1708)

- Internal structure only: same arguments and return value. The work now lives in `rfx.boundaries.model.refresh_boundary_model`.

### Changed — `rfx.model` declares the conductor layer's interface (#1707)

- Internal structure only: the solver's large modules call conductor assembly through `rfx.model`; no result changes.

### Changed — `Simulation.realized_geometry()` and `fidelity_report()` call their modules directly (#1705)

- Internal structure only: same functions, arguments and return values.

### Added — `realized_geometry()` reports where sources and probes land, the time step and cells per wavelength (#1703)

- `record.sources`: one row per soft point source (the E edge it injects at)
  and per TFSF source (its total-field index box).
- `record.probes`: one row per point probe (its Yee index), DFT plane, flux
  monitor and NTFF box (inclusive index boxes on the padded grid).
- `record.dt`: the run's time step. `record.cells_per_wavelength`: interior
  cells per wavelength at `freq_max`, in vacuum and in the densest medium.
- Indices come from the same placement functions the run uses. `run()`'s
  `Result.realized_geometry` carries these rows too.

### Fixed — `edge_aware_profile` no longer meshes coplanar strips and gaps side by side with micrometre cells (#1695)

- Strips and gaps that share edges now get one edge cell for the whole run, so
  every strip and gap holds a whole number of cells.
- Before, a shared edge kept the last strip's or gap's cell size. Two 16.35 mm
  strips with a 1.15 mm gap at a 2 mm or 3 mm target cell meshed at 8.6 µm with
  about 3,980 cells, a time step about 100 times smaller. They now mesh at
  0.874 mm with 75 or 66 cells.
- A single strip, or strips separated by faces, keep their profiles unchanged.

### Changed — microstrip S-parameters are referred to the declared feed plane (#1694)

- `compute_msl_s_matrix` and the microstrip ports of `compute_mixed_s_matrix` now report S at the
  feed plane you declared with `add_msl_port`, not at the first voltage probe further in.
- Only the phase moves: S11 by 2·β·L and S21 by β·(L1 + L2), L being the realized distance from
  the feed to the first probe. On a 600 µm line on 300 µm of εr 3.66 with L = 1.8 mm that is
  0.13 rad at 1 GHz and 0.90 rad at 7 GHz. Magnitudes do not move.
- β is the closed form (Hammerstad-Jensen with Kirschning-Jansen dispersion) from the port's
  width, height and substrate εr; the fitted β stays a reported diagnostic and does not enter S.
- Measured against the simulated line: β within 0.76 % (phase error ≤ 5.5e-3 rad) on resolved
  boards; within 1.23 % (≤ 1.9e-2 rad over 2–18 GHz) on a 4-cell substrate.
- New result fields: `reference_plane_offsets_m` and `shift_beta`.

### Added — preflight reports a wire port declared without `radius=`, whose S does not converge with the mesh (#1691)

- `add_port(..., extent=l)` with `radius=None` is a filament about 0.20·d thick
  (d the transverse cell), so each mesh halving adds ω(μ0·l/2π)·ln2 of series
  reactance: about 5 Ω at 5.8 GHz for a 1 mm port.
- `run()`, `forward()` and `sim.preflight()` now report this once per run
  (code `wire_port_no_radius`, an advisory; nothing is refused), naming each such
  port with its length, transverse cell, centre frequency and the reactance per halving.
- Remedy: pass `add_port(..., radius=a)` with a ≤ 0.20·d at the coarsest mesh compared.

### Fixed — `run()` and `forward()` give a point source in a closed box the same drive (#1689)

- A soft point source with `amplitude_kind='current'` (the `add_source` default) adds Cb·w/dV to its edge each step.
  On a PEC or other non-absorbing boundary `run()` formed it as (Cb/dV)·w and `forward()` as (1/dV)·(Cb·w): the
  same number rounded differently, one float32 unit in the last place on about a third of the samples. In a lossless
  cavity that difference accumulates: probe fields of the two entries drifted 20–50 float32 units apart in 200 steps.
- On the uniform mesh both entries now build it as (1/dV)·(Cb·w) on every boundary; this also rounds the same under
  `jax.jit` and `jax.vmap` with a traced permittivity. `forward()`, `run()` on CPML/UPML and graded meshes are
  unchanged; `run()` on a closed uniform boundary moves by float32 rounding only (≤ 1 unit per drive sample).

### Fixed — ports, probes and sources given in metres can sit anywhere on a graded mesh that is a design variable (#1686)

- When the cell widths of an axis are a JAX tracer, a position on that axis used to be resolved on a uniform mesh of
  the boundary cell. On a graded axis every position past the first graded cell then named a different node than the
  mesh the run built, and the run was refused.
- New `Simulation(nominal_profiles={"x": widths, ...})`: the concrete cell widths of each traced axis at the point
  being differentiated. Positions on that axis resolve on this profile. The run still refuses a position whose node
  differs on the mesh it builds, and the refusal without the keyword now names it.
- Nothing changes for a concrete mesh, or for a traced axis without the keyword.

### Fixed — graded-mesh `forward(checkpoint_every=K)` with K not dividing the record no longer runs extra zero-source steps into the result (#1685)

- The record was rounded up to a multiple of K and padded with zero-source steps that advanced the fields and every
  accumulated measurement (port V/I, DFT planes, flux, NTFF), while the time series was cut back; |S11| reached 1.016
  on a passive box (#1683). Now exactly the requested steps run, and S-parameters, monitors and fields equal the run
  without remat bitwise. Single-device and multi-device graded runs both.

### BREAKING — a pulse that samples to zero at every time step is refused, not run (#1684)

- `preflight()`, `run()`, `forward()` and the S-parameter calculators (coaxial, coax-MSL,
  waveguide, MSL, mixed, lumped/wire) refuse any excited drive whose pulse, sampled at the time
  step, has no value above 1e-6 of its amplitude: a `GaussianPulse` or `ModulatedGaussian`
  source or port, a coaxial port, and a TF/SF source, waveguide or Floquet port by their own
  `f0` and `bandwidth`. This happens when `bandwidth` is given in Hz instead of as a fraction:
  the pulse is then about 1e-20 s long and the run drove nothing.
- What to do: pass a fractional `bandwidth`, e.g. `GaussianPulse(f0=5e9, bandwidth=0.8)`.

Upgrading to 2.0: a drive whose `bandwidth` was given in Hz now raises instead of running.

### Changed — the default pulse starts at zero and leaves no static charge (#1684)

- `GaussianPulse`, the default waveform of `add_source` and of lumped, wire, microstrip and
  coaxial ports, now starts from zero without a jump and its time integral is exactly zero, with the same
  peak time `t0`. A soft source driven by it no longer leaves a static field behind.
- Time records change before the pulse peak `t0`, by at most 1.63e-3 of
  the pulse amplitude at the default `cutoff=3` (1.84e-2 at `cutoff=2.5`); spectra change
  by the same small amount, at low frequency. A `cutoff` below 2.5 is refused.

Upgrading to 2.0: the default pulse no longer leaves a static field, time records change at the 1.6e-3 level before the pulse peak, and `GaussianPulse(cutoff=...)` below 2.5 raises.

### Changed — Named time records for every single-device port (#1681)

`sparam_time_records` entries are now named records read by channel name
(for example, `record["V"]`), with port ids and channel labels. Positional
indexing and implicit array conversion raise errors; use `.samples` for the
complete time-by-channel array. Every lumped and wire port records on the
uniform and graded single-device paths, in `run()` and `forward()`, whether
or not S is requested; a graded lumped record no longer carries `V_port`,
which duplicated `V`. Settling scores only records whose same-run
accumulators formed the returned S, and reports scored and skipped ids.

### Fixed — `forward()` takes a normal-incidence plane wave on a graded mesh, and an oblique plane wave's probe traces are real fields (#1677)

- On a graded mesh `forward()` refused the normal-incidence plane wave (`add_tfsf_source`) that `run()` accepts. It now runs
  the same source and returns the same probe traces as `run()` byte for byte, with gradients.
- With an oblique plane wave on the uniform mesh `forward()` returned complex Bloch envelopes at the probes where `run()`
  returns the real field. Both now return the real field.
- Uniform `forward()` and graded `run()`/`forward()` now refuse a dielectric or a design region on or next to the plane
  wave's injection planes, as uniform `run()` already did; they used to return a wrong scattered field.

### Fixed — gradients of a finite body's scattered field now work (#1675)

- `forward()` with a closed-box plane wave (`add_tfsf_source(closed_box=True)`) or a CustomWaveform accepts
  `jax.grad`, `value_and_grad`, `jvp`, `jit`, `checkpoint`, `vmap` and `lax.scan`.
  Traced and plain results agree to better than 1e-4 and the gradient matches finite differences.
  `run()` still refuses external transforms with these sources.

### Fixed — NTFF far field refused on a model with a symmetry or ground plane (#1673)

`run()`, `forward()` and `compute_rcs` now refuse an NTFF box when a face of the realized model is PEC, PMC or a
zero-depth absorber (a symmetry plane, an infinite ground plane, a waveguide port's guide walls). The transform
reconstructs no image, so such a far field was wrong in pattern, not only in scale (a half model cut by a magnetic
symmetry plane: 6 dB pattern error). Draw a finite ground plane as geometry and keep every face absorbing.
- The subgridded lane no longer accepts an NTFF box (its x and y faces are always PEC).
- `compute_rcs(boundary="periodic")` at normal incidence solved PEC walls; it is now refused the same way.
- Periodic faces, `compute_rcs`'s default and oblique calculators, and `compute_waveguide_s_matrix` are unchanged.

### BREAKING — waveguide ports on a graded mesh may now raise by default, and the default S phase moved to the port plane (#1669, #1726)

- On a graded mesh, `run()` (#1669) and `forward()` (#1726) raise when a waveguide port's source-to-reference
  span (3 cells by default) crosses a change of cell size; in rc1 such a model ran. Keep the span inside one
  uniform zone, or pass `calibration_preset='measured'` for the previous plane.
- `run()` now references a waveguide port's S11 to the port's own plane and S21 from that plane to the probe.
  Magnitudes above cutoff do not change; the S11 phase moves by 2·β·ref_offset·dx and the S21 phase by
  β·ref_offset·dx. `calibration_preset='measured'` restores the previous plane.

### Changed — `run()` reports a waveguide port's S at the port's own plane, the plane `compute_waveguide_s_matrix()` uses (#1669)

- Every waveguide port in `run()` now references S11 to the port's plane and S21 from that plane to the probe;
  before, S11 sat ref_offset cells inside the port. Magnitudes above cutoff are unchanged; the S11 phase changes by
  2·β·ref_offset·dx and the S21 phase by β·ref_offset·dx.
- Pass `calibration_preset='measured'` to get the previous `run()` plane; `compute_waveguide_s_matrix()` now honours
  that preset too (it used to treat it as the port plane).
- On a graded mesh, a default shift that crosses a change of cell size raises, naming the port and the remedy.
- An explicit `probe_plane` without `reference_plane` now reports S11 at the port plane.
- Below cutoff the mode is evanescent: its |S11| at the port plane can exceed 1, as `compute_waveguide_s_matrix()` already reported.

### Changed — a multi-device run() that falls back to one device records it in Result.diagnostics (#1666)

TFSF and waveguide-port fallbacks record the reason and requested and used device counts in `Result.diagnostics`. Direct runner calls refuse arguments the one-device fallback cannot honour.

### Fixed — Finite flux boxes close on both meshes (#1664)

- Finite flux boxes now return the same net flux as their position and extent change around a source, with one rule on
  uniform and graded meshes. On 1 mm cells an asymmetric box was 0.8 % off and a box closed by a magnetic face 1.8–4.7 %
  low; centred boxes were unaffected.
- A plane on a magnetic face now reads zero.
- A full plane between walls integrates the cells between its end nodes, with half weights at those nodes; absolute
  values move where the end rows carry field.
- TF/SF full planes cover the whole transverse period.

### Changed — the matrix pencil functions are named for the method they implement (#1661)
- `matrix_pencil` ← `harminv`; `matrix_pencil_from_probe` ← `harminv_from_probe`;
  `rfx.harminv.matrix_pencil_record_duration` ← `harminv_record_duration`;
  `MatrixPencilMode` ← `HarminvMode` (plain alias). Same arguments, same results.
- The old function names still work for 2.x but warn with `DeprecationWarning`,
  and the old names are no longer listed in `rfx.__all__`.

### Fixed — S-parameters from one run with several excited ports are refused where they mixed the drives (#1660)

- Requesting S with two or more excited lumped or wire ports now raises before stepping on graded `run()`/`forward()`
  and uniform `forward()`, ring-down requests included: each entry was a sum over all driven ports
  (a matched through line read |S11| = 0 dB at every frequency).
- Graded `forward()` without frequency bins or ring-down returns no S-parameters in this case and warns once.
- Run once per driven port with the other ports passive (`excite=False`), or use the uniform `run(compute_s_params=True)`,
  which drives one port per run. Fields-only graded runs: `run(compute_s_params=False)`.

### Fixed — `compute_mixed_s_matrix` refuses the entries it formed from a refuted per-cell wave (#1659)

- Every entry of a lumped- or wire-driven column (diagonal and off-diagonals, both magnitude
  channels) and its power witness is now NaN: the driven reflection read |S| above 1 on a lossless
  line and the off-diagonals about 4 times too large.
- With `magnitude_channel='wave'`, a wire port spanning n cells received 1/n of the power: its
  receive entries in MSL-driven columns are NaN too; the flux channel keeps them.
- MSL-driven entries are unchanged and unprojected; the joint passivity projection is not formed
  while entries are refused. One warning names the refused entries.
- For a lumped or wire feed, use the uniform `run(compute_s_params=True)` on a model without MSL ports.

### Changed — lumped elements and f0 sheets stay free of design metal; sources under it are reported (#1658)

- Under a whole-domain design occupancy, the edge of an `add_lumped_rlc` element and every tangential edge of a
  `surface_impedance_f0` sheet are kept free of design metal, as port edges are, with one warning. Designs that
  put metal there give different results: the element is no longer shorted, the sheet no longer buried.
- A design box that reaches such an element or sheet is refused before the first step, naming it.
- A plain source reached by a design box, or under a whole-domain occupancy, gets an advisory record; its result
  is unchanged.
- A design box now reaches an edge only through its own cells; a port one cell plane clear of the box is no
  longer refused.

### Fixed — the mixed calculator's flux channel refuses a lumped or wire port on a magnetic face (#1657)

- `compute_mixed_s_matrix` with the default flux magnitudes now raises, naming the port and the face;
  it used to fail with an out-of-domain flux-monitor error.
- A port on a magnetic (PMC) face stands for the full symmetric object: a half model with the port on
  its symmetry plane gives the full model's S, while the flux box sees only the physical half.
  Use `magnitude_channel='wave'` or move the port off the face.

### Added — a run that smooths a curved high-contrast dielectric warns that its resonance converges slowly (#1656)

- With `subpixel_smoothing` on, a Sphere or Cylinder whose eps_r differs by 10x or more from vacuum or another declared dielectric raises
  `CurvedSmoothingWarning`: the smoothed permittivity keeps only its diagonal, so such a resonance converges first
  order and was measured further off than without smoothing (#1632). Check a mesh series against the unsmoothed run.

### Changed — conformal PEC warns that it enlarges a curved metal body (#1653)

- `conformal_pec=True` (and `Boundary(conformal=True)`) realizes each cut cell as a high-permittivity skin
  (eps/w), which makes a metal body electrically larger; on a PEC sphere it was further from the Mie answer
  than the staircase at every mesh measured.
- A run that forms conformal weights now emits one `UserWarning` pointing at the new `known_limitations.md`
  entry. No result changes. Use the staircase until the Dey–Mittra update lands (#1651).

### Fixed — settling identification checks memory before allocating (#1650)

- Settling checks whose identification would need more than 4 GiB now return
  `undetermined`, naming the stage and GiB needed, before allocating that stage
  (and possibly being killed). Main ring-down completion refuses with the same text.
  A refused WE witness fails its check while preserving the main completed S.
  Below the bound nothing changes. Users can raise the bound by assigning
  `rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES`.

### Fixed — A PEC sheet spanning the cross-section under a default plane wave is opaque in run() (#1649)

Under a normal-incidence plane wave (TF/SF, default boundary) the transverse faces wrap periodically. `run()`
built a sheet's metal edges before applying that wrap, so the row of edges crossing the periodic seam was
missing: a one-cell slot across a full-span sheet, about −13 to −21 dB of transmission over 5–13 GHz where
`forward()` gave a closed sheet. `run()` now builds the edges with the flags its time step uses, as `forward()`
does; the same sheet transmits below −50 dB on both.

### Fixed — multi-device runs no longer import JAX's deprecated `jax.experimental.shard_map` (#1648)

- The distributed time step and the per-slab conductor occupancy call
  `jax.shard_map(check_vma=)`, the function the deprecated wrapper called;
  results are unchanged. The import no longer emits a `DeprecationWarning`.

### Changed — realized materials carry uniform tensor operands (#1646)

- Uniform time steps read tensor operands from the realized material model. No result changes.

### Changed — the graded-mesh time step reads its x-direction inputs once, before the time loop (#1645)

- Internal restructuring; nothing changes for a user. On one device every field, probe record and gradient is
  byte-identical; the multi-device graded runner kept its own step and was not touched by this change.

### Fixed — A waveguide port on a graded mesh with absorbing side walls is refused, as on the uniform mesh (#1644)

On a graded (non-uniform) mesh, a full-aperture rectangular waveguide port whose side faces were declared as
absorbers (`boundary='cpml'`, or CPML or PMC on a transverse axis) ran with absorbers beside the port instead
of guide walls, which can give |S21| above 0 dB. It is now refused with the uniform mesh's message: declare
PEC side walls, e.g. `boundary={'x': 'cpml', 'y': 'pec', 'z': 'pec'}` for an x-directed port. A periodic flag
on such a face is refused as on the uniform mesh. Leaving the boundary undeclared on a graded mesh is still
refused with its own message.

### Changed — graded-grid construction moved from `rfx/nonuniform.py` to `rfx/model/graded_grid.py` and `rfx/model/graded_profile.py` (#1643)

- Every moved name is still importable from `rfx.nonuniform`. No result changes.

### Fixed — `export_geometry_sdf` no longer drops shapes it does not recognize (#1641)

- Every declared shape (OrientedBox, PolylineWire, Via, CurvedPatch, CAD meshes, ...) is now sampled by its own
  rule, the one the solver uses; before, any shape other than Box/Sphere/Cylinder was missing from the export and a
  CurvedPatch was exported as a sphere.
- A shape that realizes no sample, `add_pinned_sheet` sheets and coaxial ports now raise instead of vanishing.
- Distances use the actual sample spacing (they read up to a few percent low before); boxes follow the solver's
  half-open face rule.

### Fixed — a sheet end driven by a port is no longer reported as a free edge by the sheet-size check (#1636)

- A trace end whose whole end row is fed by a declared port (microstrip feed plane, lumped or wire edge)
  is solved where it is drawn; preflight's sheet-size error no longer adds the 0.35-cell free-edge offset
  there. A two-port microstrip drawn at its solved width now passes; before, a +2.92 % length error
  still refused it.
- Free side edges keep the offset; a port driving only part of an end leaves that end free.

### Deprecated — compute_s_matrix(lane=...) is now method=... (#1635)

- `compute_s_matrix(method=...)` selects the S-parameter calculator; `s_matrix_lane()` also accepts `method=`.
- `lane=` remains accepted through 2.x with one `DeprecationWarning` naming `method=`; passing both raises `TypeError`.
- The selector values are unchanged, and calculator-choice messages now say "method".

### Fixed — a gap drawn between two sheets on one plane stays open at any width (#1624)

Two PEC or surface-impedance sheets on one plane were joined wherever no node line lay
inside the gap drawn between them (a gap of one cell or less), so a narrow feed gap,
coupling gap or slot was solved as metal or as a resistive bridge. Sheets are now joined
only where their drawn extents touch or overlap, on uniform and graded meshes, through a
periodic seam and on multi-device runs. Results change for models with such a gap: the gap
is open. Sheets declared by node index join as before; non-box shapes are judged by their
bounding boxes. The preflight error `sheet_gap_bridged` (#1613) is removed.

### Fixed — `preflight()` reports a model that `run()` refuses during assembly as an error, never "All checks passed" (#1620)

- Standalone `preflight()` now attempts the model assembly once, also for models without conductors, and reports
  its refusal with the refusal's own message (code `assembly_refusal`; an internal fault: `assembly_fault`).
  `preflight(strict=True)` raises for it. A refusal already reported on a geometry entry is not repeated.

### Fixed — Reject float64 requests without JAX 64-bit mode (#1619, #1567)

A float64 request without JAX 64-bit mode now refuses instead of silently computing in float32.
Build and run the Simulation inside a scoped `with jax.enable_x64():` block; strict preflight reports the missing mode as an error.
With 64-bit mode enabled, returned lumped/wire S retains complex128 and waveguide profiles/source tables follow the field dtype.

### Changed — lumped and wire port V and I are sampled by one shared table on every single-device path (#1618)

- The uniform and graded time steps, the eager probe extractors and the ring-down completion now evaluate a
  lumped or wire port's voltage, current and whole-gap voltage from one table of realized field nodes and
  metric weights. S-parameters are unchanged within float32 rounding (largest relative change 5e-7).
- `run(ringdown=...)` now completes for a wire port on a magnetic (PMC) wall; before, the low wall failed the
  completion's own consistency check and the high wall could not be probed.

### Changed — the subpixel, PEC-smoothing and conformal permittivity operands are formed in one module (#1616)

- No result changes. The uniform run and the waveguide S-matrix (device and reference runs) now form these
  operands through `rfx/model/tensor_operands.py` instead of two copies of the same sequence.

### Changed — the graded-mesh time step is composed from the same step sequence as the uniform one (#1615)

The graded lane's step moved, unchanged in arithmetic and order, from `rfx/nonuniform.py` to `rfx/stepping/graded.py`. No result changes.

### Changed — preflight stops a model whose drawn gap between two PEC sheets is solved as metal (#1613)

PEC sheets on one plane, declared by `add_thin_conductor` or zero-thickness PEC boxes
passed to `add()`, are joined when no node line lies inside the gap drawn between them
(possible only for a gap of one cell or less): a feed gap, coupling gap or slot is then a short.
Preflight reports `sheet_gap_bridged`, naming both declarations, the drawn gap and the number
of edges not already made metal by any single sheet. `run()` and `forward()` stop at the
preflight gate (`skip_preflight=True` runs as before). Touching or overlapping bounds are not
reported; non-box shapes are judged by their bounding boxes. The realization is unchanged;
the fix (join only where drawn extents touch or overlap) follows. Draw the gap wider than
one cell or refine the mesh there. See `docs/guides/known_limitations.md`.

### Fixed — repeated run(until_decay=...) calls no longer leave grid-sized arrays alive (#1612)

Each `run(until_decay=...)` call on a uniform mesh kept the per-cell arrays whose elements are all equal (a vacuum permittivity, an empty mask): 24 lattice arrays per call on a vacuum box with CPML, 0.1–13 MB per call on an 85 k-cell lattice.
The decay runner's compiled step now forms such a constant from its one value and holds no array of the lattice's size. Results are bit-identical.

### Fixed — a later shape replaces an earlier one on its cells, dispersion included (#1611)

- Drawing a block into a Debye, Lorentz or Drude body replaced the body's permittivity on the
  block's cells but left the body's poles there, so a drawn "hole" still dispersed like the body
  (field in the hole off by 48 % to 98 % of its peak). The later shape now replaces the poles too,
  on the uniform, graded and multi-device paths. The Kerr coefficient `chi3` follows the same rule.
  A PEC shape writes no cell material and removes nothing.
- To stack poles, list them in ONE material (`lorentz_poles=[a, b]`, `debye_poles=[...]`).
  Two overlapping materials no longer add their poles on the shared cells: the later one wins.

### Fixed — repeated forward() and fixed-length run() calls no longer leave grid-sized arrays alive (#1608)

Every `forward()`/`run()` call in one process kept grid-sized arrays after its result was dropped: 3 per call with CPML, 6 on a graded mesh, 9 on a graded mesh with CPML (0.65 GiB per call at 19 M cells), and 12–19 per iteration of a hand-written eager gradient loop, so a sweep, a timing loop or an optimisation loop filled the GPU.
A coefficient helper built a function per call that kept its argument arrays, and JAX keeps such functions in its caches. It no longer keeps them; values and gradients are bit-identical.

### Changed — multi-device runs build each source's drive series on the slab that owns it (#1605)
- `run(devices=...)` and `forward(distributed=True)` keep a source's drive series only on the device whose slab holds
  the source; forward results are unchanged bit for bit. A gradient with respect to ε on three or more devices can
  differ from before by rounding (at most 9e-8 of its peak measured).
- A user's outer `jax.jit` around `forward(distributed=True)` no longer fails on CPU for a field-kind source, or for a
  current-kind source in a Debye material with an ε override. On GPUs the outer jit stays refused (tracker 1598).

### BREAKING — a lossy thin film acts on its declared node plane: results of every lossy-film model change (#1603)

- `add_thin_conductor` below the PEC threshold is now one resistive sheet on the tangential E edges of its declared plane
  (before: two half-sheets a cell apart plus conduction across the film). Against the ideal sheet, normal incidence,
  lambda/20 cells: within 0.11 dB from 1000 to 1 ohm/sq (before: -10 dB transmitted at 10 ohm/sq).
- A film in front of a conductor resonates where declared on either side (before: up to 15 % low); a film no longer
  replaces the permittivity of a cell; UPML and CPML models solve the same film.
- Refused: `eps_r != 1` on a lossy film; a film on a PMC face or normal to a 2-D model's invariant axis; an f0 sheet
  sharing edges with a lossy film; a film edge inside a design box.
- A `sigma_override` or a global sigma sweep replaces the volume conductivity and leaves a declared film in place.
- The preflight finding `dc_film_half_sheet_error` (#1575) is removed with its cause.
- Overlapping lossy films add their conductances (before: the later declaration replaced the earlier); abutting films equal one spanning film.

### Changed — single-device runs multiply by the model's published conductor edge weight (#1602)

With a partial-conductor occupancy input, the uniform and graded single-device steps multiply E by one array formed once before the time loop, instead of re-forming the weight inside the compiled loop.
Float32 results change by rounding only (at most 3.5e-8 of the largest field in the record on the measured scenes); `precision="mixed"` results change at the size of half precision's own rounding.
GPU memory with an occupancy input rises by the three float32 weight arrays held for the run: 12 bytes per cell (0.22 GiB at 19 M cells, about +10 % of a forward run with CPML at that size). A gradient with respect to the occupancy peaks 0.6–1.1 % higher.
An occupancy with complex fields (oblique-incidence envelope) is refused by name; it did not run before.
Runs without an occupancy input are unchanged.

### Changed — a multi-device GPU run inside `jax.jit` is refused with instructions (#1600)

- On two or more GPUs, `jax.jit` around `forward(distributed=True)` or `run(devices=...)`, or around
  `jax.grad` of it, used to fail with a CUDA graph error. It now raises `NotImplementedError`
  before compiling and names the two ways that work: call it without `jax.jit`, or start the
  process with `XLA_FLAGS=--xla_gpu_enable_command_buffer=`.
- No result changes. Plain calls, un-jitted gradients and CPU multi-device runs are untouched.

### Fixed — a Drude or Lorentz medium above its own time-step limit is refused instead of diverging (#1597)

A dispersive medium is stable only below a step of its own (Drude: `omega_p*dt <= 2*sqrt(eps_inf - s^2)`, about
23.5 GHz of plasma frequency on 1 mm cells for `eps_inf = 1`). Above it every run returned non-finite fields with a
message naming CFL. The model is now refused when it is assembled, on every `Simulation` path, with the largest stable
step, its cost and the remedies. Models below the limit are unchanged.

### Changed — A source on a partly occupied edge is weighted on single-device forward runs (#1596)

A source on an edge with conductor-occupancy weight w now drives w times as much on single-device uniform and graded `forward()`, as multi-device runs do
(probe peak on the reference scene at w = 1/2, 1/4, 1/16 goes from 0.0087, 0.0070, 0.0071 to 0.0044, 0.0018, 0.00044, the multi-device values).
A source on an edge whose incident cells are fully occupied (weight 0) is now silent, where it used to radiate.
Nothing changes without an occupancy input, at occupancy 0, or away from such an edge.

### Changed — forward() reports a record when a conductivity design is supplied (#1595)

`result.diagnostics` carries an advisory `conductivity_gradient_record_length` naming `gradient_record_length_witness` and the ratio of record time to charge relaxation time. No numerical results change.

### Changed — graded-mesh runs on several devices use the model's published occupancy weight (#1594)

- With a partial-PEC occupancy input, the multi-device graded step multiplies E by the edge weight
  the model layer publishes once before the loop, right after the E update, and each source
  series carries its own edge's weight. The weight is one fixed float32 number instead of a
  value that depended on how the loop was compiled.
- Results change by rounding only: at most 1.6e-5 of the largest field in the record and
  1.7e-5 in probe spectra on the measured scenes (closed and open box, 2 and 3 devices).
- Runs without an occupancy input, single-device runs and uniform-mesh runs are unchanged.

### Changed — graded-mesh edge permittivity and conductivity have one float value on every path (#1593)

On a graded mesh the edge mean of permittivity, conductivity and pole fraction could differ by one last bit between
an eager call, a jitted call and a multi-device run. It is now formed from exact part products, so every path reads
the same array. Graded-mesh edge values move by at most 2.4e-7 relative; uniform meshes are unchanged, except that a
source or port now reads bitwise the coefficient the time step uses.

### Fixed — a conductor, lossy dielectric or Debye medium running into a CPML face no longer makes the run grow (#1589)

- The absorber's correction to the E update now uses the E update's own curl coefficient (conductivity loss; Debye and
  mixed Debye+Lorentz pole terms). Before, it used `dt/eps`: a conductor through a CPML face grew from about 108 ohm/sq
  as a sheet, and a water-like Debye slab diverged.
- Applies to uniform, graded and multi-device runs, `forward()` and its gradients.
- Results with a lossy or Debye medium (or a lumped port) inside an absorber layer change; layers with no loss and
  no pole keep their bits, except Debye models with a dielectric in the layers, which move at rounding level.

### Fixed — a zero-width thin conductor on a periodic seam no longer dies with an internal error (#1588)

`add_thin_conductor` with a Box of zero in-plane width lying exactly on y = 0 or y = L of a periodic axis raised a
`TypeError`. It is now the same line of nodes the sheet gives anywhere else in the period.

### Changed — the model's partial-occupancy edge factor has one float32 value on every path (#1585)

The factor a partly filled metal cell applies to its E edges is now published by the model as a product of
`(1 - occupancy)` over the edge's four cells, with no multiply feeding an add. It is bit-identical eager, under
`jax.jit`, inside a scan and per device, and within one float32 unit in the last place of the factor the time step
forms today. No run reads it yet, so no result changes.

### Changed — a waveguide port's reference and probe planes are checked against the mesh that is solved, when the model is used, not when the port is added (#1584)

- `add_waveguide_port` no longer builds the grid. The check that the snapped planes stay inside the domain runs at the first `preflight()`, `run()`, `forward()`, waveguide S-matrix or measurement plan, with the same message, on uniform and graded meshes. A dielectric block or other declaration added after the port can no longer make declaration order decide whether the port is accepted.
- Code that expected `add_waveguide_port` itself to raise for planes outside the domain now sees the error at the first use instead.

### Fixed — a microstrip port declared before its substrate gets the same probe planes as one declared after it (#1584, #1433)

- The automatic probe offset and spacing are taken from the whole declaration when the port is used, on uniform and graded meshes, so a dielectric added later under the port now counts. On a 10 mm line (εr 3.66) port-first placed the planes 56 cells in instead of 29, reading the S21 phase at 5 GHz as −5.2° instead of −52.1°.
- A port extending sideways past its conductor reports the width axis and overhang instead of a height mismatch.
- Microstrip preflight reports geometry assembly refusals; unrelated failures such as MemoryError propagate to the caller.

### Changed — a waveguide port's planes are kept free of design metal on uniform and graded forward (#1582)

With `pec_occupancy_override`, cells sharing the transverse E entries of a
waveguide port's source, reference and measurement planes are set to occupancy
0 on uniform and graded `forward`, including the uniform `topology_optimize`
chain. One warning names the port, plane indices and released-cell count.
A design covering these planes no longer shorts or rescales the port.
Occupancy gradients are zero at released cells; an occupancy design box
reaching them is refused with the port named (#1183).

### Changed — AD-memory planning methods live in their own module (#1578)

Nothing changes for users.

### Fixed — `subpixel_smoothing="kottke_pec"` is no longer dropped on a GPU in a PEC-walled box without an absorber (#1577)

On a GPU, a run with PEC walls, no absorbing boundary, no periodic axis and no PEC shape took a fast update path
that ignored the `kottke_pec` permittivity tensor: the result was the unsmoothed one, bit for bit (a dielectric
sphere: 11 % of the probe peak). The same path dropped the conductor of `forward(pec_occupancy_override=...)`
under `RFX_PEC_OCC_KOTTKE=1`. Both now take the general path. CPU runs and `subpixel_smoothing=True` were not affected.

### Fixed — `compute_waveguide_s_matrix(eps_override=..., subpixel_smoothing=...)` no longer ignores the override (#1576)

With subpixel smoothing on, a permittivity given through `eps_override` never reached the solve: the S-matrix and
its gradient were those of the declared materials. The combination is now refused with the reason; use declared
materials with smoothing, or `eps_override` without it. `sigma_override` with smoothing is unaffected.

### Fixed — a PEC sheet or PEC block declared much wider than a periodic cell no longer takes minutes to assemble (#1574)

On periodic axes a `Box` sheet (`add_thin_conductor`, zero-thickness PEC `Box`) or PEC volume spanning many periods
was sampled once per pair of periodic images: 2 m of sheet on two 0.75 mm periodic axes took 1602 s before the first
time step. It now takes well under a second. The realized conductor is unchanged.

### Fixed — A source, probe or lumped element declared on a high PEC or PMC wall acts half a cell inside it, as at the low wall (#1573)

A field component declared on a high non-absorbing wall, or within half a cell of it
along the axis the component is displaced on, was placed on an array entry outside
the domain: a source normal to the wall radiated nothing, a probe read exactly 0
(also a probe of a magnetic component tangential to the wall), and a lumped port
reported the voltage of an uncoupled edge, on every solver path, while preflight
passed. Such declarations now resolve to the entry half a cell inside the wall, the
mirror of what the low wall always did. Declarations elsewhere are unchanged.

### Changed — Adjoint settling indicator (#1571)

`adjoint_settling` now reads the maximum over the last period of the lowest
monitor bin, capped at the record length, instead of one instant. It is a
one-sided indicator: a large value means the primal record is unsettled;
a small value proves nothing. Use `gradient_record_length_witness` to witness
an adjoint gradient. The conductivity-design refusal now explains that on
lossless cells a static sensitivity remains although the field decays, so the
conductivity gradient has no settled value in a finite record.

### Added — preflight findings as records: `rfx.Diagnostic` (#1569)

- Every preflight finding now also exists as a record, `rfx.Diagnostic(code, severity,
  subject, message, values)`: read it from `issue.diagnostic`, `report.diagnostics`,
  `result.diagnostics` of `run()`, `forward()` and the microstrip / mixed S-matrix
  calculators, and from `.diagnostics` on the exception when a run is refused.
- Microstrip (MSL) port findings have one code per check (`msl.reflector_clearance`,
  `msl.line_stub_behind_port`, ...; 22 codes) and carry every number of the message in SI
  under a name in `values`. Other findings carry their existing code and no values yet.
- `severity` is `refusal` when the finding blocks the run, `advisory` or `info` otherwise.
- Nothing printed or warned changes: messages, warning categories, `PreflightIssue.code`
  and `.severity` are as before, and no simulation result moves.

### Changed — one definition of the partial-PEC-occupancy edge factor in the model layer; `topology_optimize` writes its cells through the model stage (#1568)

No result changes: `pec_occupancy_override`, design-occupancy boxes and `topology_optimize` give the same fields
and gradients as before on every path.

### Fixed — the traced far-field transform honours `precision='float64'` (#1567)

- With `precision='float64'` and JAX 64-bit mode on, the far field computed under a JAX trace (`run`/`forward` NTFF, RCS, directivity objectives) now uses float64: it agrees with the NumPy float64 transform to 1.7×10⁻¹⁶ (`run`) and 4.6×10⁻¹⁶ (`forward`) relative, where it differed by about 2×10⁻⁷.
- A float64 gradient check of a far-field quantity is no longer limited at about 2×10⁻⁶ of the peak.
- A requested frequency is carried float32-rounded (relative at most 6×10⁻⁸, under 1 kHz at 10 GHz); results are consistent at that frequency.
- Graded mesh, x64 on, `precision='float32'`: the far field is now complex64 as requested, a change of about 2×10⁻⁸ absolute.

### Changed — A port's driven edge is kept free of design metal on uniform and graded `forward` (#1564)

With `pec_occupancy_override`, the four cells sharing each driven edge of a lumped,
wire or microstrip port are set to occupancy 0 before the run, and one warning per
call names the ports and cells. Before, the graded path cleared nothing (a design
covering the port shorted it) and the uniform path missed the diagonal cell.
The uniform path no longer clears the port cell's other face neighbours, so results
for a design that covers a port change on both paths. Gradients at the cleared
cells are zero. A design box reaching those cells is still refused; a waveguide
port is not covered. Uniform `forward` now refuses an occupancy array whose shape
is not the grid's, as the graded path does.

### Changed — on a CUDA GPU the absorber correction is written back in a form the compiler fuses with the field update (#1563)

- One step is 1.5–4.2x faster at 13 M cells with absorbing boundaries (seven card
  classes, e.g. RTX 3080 10.2 → 2.7 ms, RTX 4090 3.6 → 1.8 ms). Results on GPU
  are bitwise equal to before; CPU runs are unchanged.
- The form is chosen from the process's default backend. A solve placed on the
  CPU device of a GPU process uses the GPU form; see known limitations.

### BREAKING — a source or port lying in a PEC wall is refused (#1560)

- A soft source or a single-cell lumped port whose E edge lies in a declared
  PEC wall face, tangential to it, now raises before the first step; so does
  a wire port lying entirely in a wall. Such an edge is shorted by the wall:
  one device used to return a field from it, several devices returned zero.
- `preflight()` reports it as a `source_decoupled` error (was an advisory).
- Remedy: move it at least one cell inside the domain, off the wall.
- A component normal to the wall, and absorbing, PMC or periodic faces, are
  not affected.

### Changed — material overrides and design-box cell values enter the model through one stage (#1559)

No result changes: `eps_override`, `sigma_override`, `mu_r_override` and design boxes give the same fields,
S-parameters and gradients as before on every path.

### Fixed — `jax.vmap` over a multi-device graded `forward()` with a traced permittivity works for any batch size (#1558)

- A batch that was not a multiple of the device count (2 on 3 devices, 3 on 2) failed with `IndivisibleError`. `jax.jacfwd` of the same call still fails.
- Debye and Lorentz pole arrays are packed into slabs by `rfx/stepping/slab.py`; multi-device results are otherwise bit-identical.

### Changed — one declared uniform-mesh step sequence (#1556)

The uniform-mesh step, material sweep and probe-driven loop are assembled from
one declared sequence in `rfx.stepping`. The order of operations is unchanged.
CPU comparisons are bitwise unchanged except for the eager extractor fix below.

### Fixed — grid-level eager S-matrix extraction with a dielectric running through the absorber (#1556)

`extract_s_matrix` and `extract_s_matrix_wire` returned |S11| far above 1 when a
dielectric interface ran through the absorber (51 at 2 GHz for an eps_r 4
half-space, 400 steps); now 1.000. Their absorber correction used the cell
permittivity where the E update uses the edge permittivity; both now use the
one uniform step. `Simulation.run()` and `forward()` were not affected.

### Changed — multi-device runs cut every whole-domain array into slabs through one function with one fill table; no result changes (#1552)

- `rfx/stepping/slab.py` holds the slab layout, the fill value of each quantity outside the domain, and the one `cut`.
- Results of `run(devices=...)` and `forward(distributed=True)` are bit-identical to before.

### BREAKING — non-Box lossy films are checked before they run, on every mesh (#1551)

- A lossy `add_thin_conductor` film with a non-Box shape (a disc) must occupy
  one cell layer and realize its drawn area: the default `snap="strict"` refuses
  it when the staircase footprint is off by more than 1 % in equivalent length,
  when it spans several layers, or when the shape cannot state its area.
  Before, a uniform mesh accepted any shape unchecked (a tall or spherical shape
  got several times the sheet conductance; an off-node disc vanished).
- `snap="declared"` runs an off-area film and reports realized and drawn area.
- New: such films now run on graded meshes, by the same rule.

### Fixed — every entry now backs each absorbing face with a conducting plane: `forward()`, multi-device runs, waveguide-port runs and oblique RCS no longer leave faces unterminated (#1549)

- Behind each absorbing (CPML or UPML) face a plain `run()` sets tangential E to zero on the outermost node plane.
  `forward()`, `run(devices=...)`, `run()` with waveguide ports, the waveguide S-matrix calculator and the oblique
  `compute_rcs` run left it out on some faces, so they solved a different boundary. A conductor crossing an absorber
  in such a run could grow without bound (the issue's coax model reached about 3,800 times its pulse peak);
  `forward()` and `run()` now give the same record.
- Open-domain results without such a conductor move little: about 1e-5 of the field peak in a small open box, at most
  2e-6 in waveguide |S|, nothing measurable in the oblique RCS. Faces a feature wraps (TF/SF, Floquet) and PMC faces get
  no plane.

### Fixed — a 'field' source injects exactly its declared waveform, and every solver path builds a source's per-step table the same way (#1548)
- A source declared with `amplitude_kind='field'` no longer goes through a multiply-and-divide by the edge coefficient: its table is the waveform bit for bit and has zero derivative with respect to permittivity. On a graded mesh, `forward(eps_override=...)` gradients with a 'field' source now agree between one and several devices (they differed by a few 1e-3 of the gradient's peak on a closed lossless box). Values move by rounding only (about 1e-7 of the peak).
- `vmap_material_sweep`: a current source on a periodic material seam was injected 1.5× too strong; sweep rows now equal the single runs.
- Experimental subgrid lane: a current source or driven port declared before a later load on the same edge was injected up to 2.08× too strong; declaration order no longer matters.
- Research-only disjoint subgrid (`validation='off'`): a default-kind or 'current' source was injected as a raw field of 1; it now follows the 'current' definition, so absolute levels there change by about 3.9e8×. 'field' sources are unchanged.
- Default-kind and 'current' sources on the uniform, non-uniform and distributed paths are bit-identical.

### Fixed — a material interface on a mesh line between unequal cells now converges at second order; a lossy DC thin conductor on a graded mesh realizes σ·t (#1546)
On a non-uniform mesh, the permittivity, conductivity and dispersive-pole occupancy of an E-field edge were the plain mean of the four cells around it. They are now the cell-area weighted mean, on every solver path (single-device and distributed, `run()` and `forward()`).
- A slab face between cells of 0.9h and 1.1h: the S error against the closed form fell as h^1.2–1.3 and now falls as h^2 (εr 4, lossy, Debye and Lorentz slabs; a slab-loaded cavity's resonance likewise).
- A lossy DC `add_thin_conductor` sheet between unequal cells realized 2.5 % more sheet conductance than σ·t; it now realizes σ·t (plane-wave |S21| within 2e-4 of the closed form).
- Results on meshes with equal cells are bit-identical. Results on graded meshes with a material interface on an unequal-cell line change, toward the converged value.
- Surface-impedance (`surface_impedance_f0`) and PEC sheets are unchanged.
- The low-level graded kernels `update_e_nu` / `update_e_nu_aniso` now need the cell widths (or realized materials) and raise without them.

### Added — PEC sheets and thin wires on multi-device runs (#1544)

- A zero-thickness PEC sheet or a thin PEC wire now runs on `run(devices=...)`
  for uniform and graded meshes, and on graded multi-device `forward()`.
  Fields equal the single-device result (identical on PEC walls).
- A wire port touching a PEC sheet counts its live cells from the same
  conductor edges the solver uses.
- Surface-impedance (f0) sheets, MSL ports and waveguide ports are still
  refused on multiple devices.

### Fixed — lumped port on a PEC edge gave a zero field on multiple devices (#1544)

- A single-cell lumped port placed on a PEC conductor edge was shorted on
  `run(devices=...)` (uniform mesh): all fields zero, S11 = -1. It now drives
  the same field and S11 as the single-device run.

### Added — realized geometry reports coaxial calculator conductors (#1541)

- After a coaxial reflection, two-port, or coax-to-microstrip calculation,
  `realized_geometry()` lists the coax shell, pin, and dielectric.
  S-parameter results are unchanged.

### Changed — direct `rfx.apply_thin_conductor` calls with a graded grid now use local dual spacing, matching graded assembly, instead of uniform `dx`. (#1539)

### Fixed — Periodic surface-impedance sheets retain periodic flags during PEC edge overrides (#1537)

A PEC edge override on a periodic f0 sheet now preserves its periodic sheet
footprint instead of raising a footprint/grid mismatch error.

### Fixed — a `surface_impedance_f0` thin conductor with axis-aligned drawn edges on grid nodes is solved at its drawn width, no longer one cell wider (#1529)

- A resistive strip drawn 8 cells wide was solved 9 cells wide by the f0 (Leontovich) sheet and 8 cells wide by the
  DC sheet. Both are now 8: for R_s = 377 ohm/sq filling 0.8 of a line, |S21| moves from 0.690 to 0.714 (0.30 dB),
  the quasi-static value 1/(1 + f/2). The difference falls as 1/width (0.15 dB at 16 cells, 0.10 dB at 24).
- The edge rows on a drawn free edge now carry half of the sheet conductance; the set of loaded edges is unchanged.
  It applies to a shape's outer axis-aligned faces, on uniform meshes and on graded meshes where the cells on both
  sides of the edge are equal. Wall-to-wall sheets, edges between nodes, slot or L-shape inner edges: unchanged.
- Two f0 sheets that abut on one node row: that row now carries half of each sheet's conductance (it carried the sum
  of both, twice a continuous sheet's).
- A traced mesh lost or kept the node row on a drawn face by float32 rounding; it now takes the concrete mesh's rows.
- `sim.realized_geometry()` reports an f0 conductor by its node footprint and solved extent (was one cell too long).

### Changed — one DFT and one time stamp for port, plane, flux and far-field spectra (#1527)

- On one shared kernel now: port V and I (lumped, wire, microstrip, waveguide), DFT planes, flux monitors,
  NTFF and current-moment sums, on the uniform, graded and vmap-sweep paths. E is stamped (n+1)·dt, H (n+½)·dt.
- Absolute phase moves: −ω·dt for lumped/wire port V and I and for graded-mesh E planes and flux; H planes
  by +ω·dt/2 (uniform, vmap sweep) or −ω·dt/2 (graded). Magnitudes and S, Z, gain: unchanged at the 1e-4 level.
- S between a wire/lumped port and a microstrip port: phase of S12/S21 corrected by ∓ω·dt (about 4e-3 rad
  at 4 GHz for dt = 0.16 ps); magnitudes unchanged.
- A `precision="float64"` run weights the port DFT in complex128: S moves by at most 5.6e-5 of peak at
  weakly driven bins and 1.4e-6 at strong bins.
- API: `update_flux_monitor` stamps H at (n+½)·dt; `extract_waveguide_sparams` expects a caller-supplied
  current spectrum stamped at H's time; `UNIFORM_/NONUNIFORM_PLANE_STAMP_STEPS` are 0.5.

### Fixed — a source's injected field uses the field update's own coefficient on its edge (#1526)
A current source or port drive read its injection coefficient at declaration, apart from the E update's coefficient on the same edge. Sources now read it from the assembled model after the last material stamp, on uniform and non-uniform runs and `forward()`, single-device and distributed.
- Lumped port on a Debye edge: drive was 1.4 % high. Current source on a periodic ε 1 | 4 seam: 2.5× high.
- Current source declared before a port on the same edge: 1.86× high (3.15× on a two-device uniform run). Declaration order no longer matters.
- Material interface inside a UPML run: 1.32× high.
- A current drive inside a UPML absorber pad with a perpendicular pad conductivity now raises (it was injected 6–15 % high); move the source into the interior. Field-prescribed sources and load-only ports are unaffected.
- Absolute field and probe amplitudes change in these cases; results on plain edges are bit-identical.
- Not fixed yet (#1524, `known_limitations.md`): sources on `subpixel_smoothing`/conformal edges, dispersive edges in `vmap` sweeps, the subgrid lane.

### Fixed — MSL reflector clearance excludes finite ground planes (#1525)

- Identify ground conductors by the port's ground reference plane, independent of domain width, in clearance checks and automatic probe placement.
- Report the actual propagation axis in deepest-probe warnings for all four in-plane port directions.
- Automatic probe offsets can change for finite-ground models because the real reflector now determines the available interval.

### Fixed — A port's drive and an RLC element read the same edge material as the field update (#1522)

- Two ports on one edge: each drive now includes the edge's whole load. The first port used to
  over-drive the edge (50 Ω and 75 Ω: 18.5 % at the first step). One device and several devices agree.
- A port on a periodic material seam uses the wrapped edge permittivity, as the field update does
  (ε 1 | 4: the drive was 47.6 % too large).
- On a graded mesh an RLC element on a microstrip feed edge includes the feed's load in its update
  (its denominator was 27.6 % too small).

### Fixed — a microstrip or coax strip drawn behind its port no longer resonates silently; the port refuses it (#1519, #1512)

- A signal strip continuing behind a line port, toward the absorber, is an open stub that shorts the port at its
  quarter-wave frequencies: a 2 mm overhang on a 50 Ω line gave |S11| −2.8 dB and |S21| −4.6 dB near 20 GHz.
- Line ports now raise when any odd quarter-wave resonance of the stub's effective length (realized length plus
  the open-end extension) lies within a factor of 1.5 of the band the call reads, also with `skip_preflight=True`;
  outside it, preflight reports the stub.
- The message prints the port's grid-node coordinate: start the strip there, so it covers the port node and nothing
  behind it.

### Changed — Each field component's material is realized once per run (#1516)

The permittivity and conductivity on each E edge, the permeability on each H face and the
dispersive-pole fraction per component are computed once per run and read by the uniform and
graded solvers, CPML, UPML, the Debye/Lorentz updates and the vmap sweep. Fields are unchanged;
gradients differ from 2.0.0rc1 by float32 rounding. Peak host memory rises by about 15 %
(nine grid-sized arrays) until a follow-up releases the cell arrays the run no longer needs.

### Fixed — graded meshes check a dielectric drawn to a padded face, as uniform ones do (#1511)

- On graded meshes (single and multi-device), a dielectric drawn out to a
  domain face whose rasterized mask stops short of it now raises
  `PadFillShortfall`, as on uniform meshes, instead of the absorber pad
  being filled with vacuum. Preflight, `realized_geometry()` and
  fidelity reports list the shortfall without raising.

### Changed — every reader takes each face's absorber depth from one record (#1510)

- The multi-device builder, preflight, the coax lanes, the far-port warning and the openEMS export read the per-face depth record.
- Waveguide and Floquet preflight report realized pads; the uniform two-device runner now gives zero-layer absorbers their electric backing, matching one device.

### Changed — Uniform and graded meshes build their cell materials in one function (#1509)

The cell materials of a run (permittivity, conductivity, permeability, Kerr, dispersive-pole
occupancy, PEC cells and sheets, the absorber-pad continuation and the thin-conductor fold) are
built by one function, `rfx.model.materials.assemble_cells`, for both uniform and graded meshes.
Results are unchanged.

### BREAKING — a soft source on a realized PEC edge is refused (#1508)

- A soft source whose edge the grid realizes as PEC (inside a PEC volume,
  on a sheet or wire, or an H source whose whole curl loop is PEC) now
  raises before the first step on uniform, graded and multi-device runs,
  even with `skip_preflight=True`. Move the source off the conductor or
  use a port. Ports and probes are unchanged.

### Fixed — On a graded mesh the microstrip auto probe offset recognises its own strip by the local cells (#1507)

The microstrip S-parameter calculator decides which nearby conductor is the port's own strip
with a one-cell width tolerance. On a graded mesh that cell was the boundary cell; it is now the
smaller local cell at the strip edges, as in preflight. Where the cells across the strip are finer
than the boundary cell, a real width step is no longer taken for the strip, so the voltage and
current probes move away from it (one test case: 26 → 20 cells) and the S-parameters change with
them. Uniform meshes are unchanged. The waveguide absorber advisory now measures the propagation
axis's own pad cells (it used the x cell on every axis).

### Fixed — discrete waveguide modes support a one-cell transverse axis (#1503)

- Discrete waveguide profiles now average the two boundary derivatives on a one-cell axis without indexing a missing neighbour. Scalar eigenmode profile conversion also handles singleton axes.

### Changed — The microstrip reflector scan lives in its own preflight module (#1500)

`rfx.preflight.msl.msl_nearest_downstream_reflector` moved to `rfx.preflight.msl_reflector`
and is re-exported from its old place; imports and results are unchanged.

### Fixed — Graded-mesh preflight tolerances follow the smaller neighbouring local cell (#1498)

MSL reflector screening uses the local cell at the feed and at both strip
edges; waveguide mirror auditing uses the finer resolution at its two
reference planes. Local resolution is the smaller primal cell adjacent to
the nearest node. Compared with the old boundary-cell tolerance, this can
add or remove a finding on a graded mesh. Traced axes retain the boundary
tolerance. Uniform preflight output is unchanged.

### Added — `rfx.measurement.measurement_plan(sim, n_steps=...)`: a read-only view of where and when a run measures (#1497)

- Returns the frozen measurement nodes, weights and physical-clock offsets on the realized grid, including NTFF and
  current-moment monitors, so a user can see what a run will sample before running it. No result changes.

### Changed — the low-level runners absorb only on the axes the grid declares (#1494)

- `rfx.run`, `run_until_decay`, `run_nonuniform` and the probe, coax and waveguide extractors take their absorbing axes from the grid when `cpml_axes` is omitted.
- Naming an axis the grid does not declare as absorbing now raises. Before, `rfx.run` on a grid built with `cpml_axes="z"` silently turned the outer eight x/y cells of the domain into absorber.
- The low-level waveguide extractors' default was `"x"`; it now follows the grid. Pass `cpml_axes="x"` to keep the old behaviour on a grid that also pads y/z.
- `Simulation` results do not change.

### Changed — the realized-geometry record shows the PEC edges the solver used (#1492)

- `Simulation.realized_geometry()` and preflight read the same conductor
  object the solver steps; the record's `edge_masks` are now taken after
  ports clear the edges they drive. No field or S-parameter changes.
- A preflight report no longer depends on whether the model ran before.
- `Result.realized_geometry` stays compact; use
  `Simulation.realized_geometry()` for dense masks.

### Changed — one place decides each face's absorber depth (#1491)

- The uniform and graded grids and the CPML builder read one per-face depth record; computed results do not change.
- A direct `Grid(..., face_layers=...)` call now refuses a fractional or negative depth (it used to truncate 1.5 to 1 and accept −1), as the graded grid already did.

### Fixed — The absorber is calibrated by the cells under each face, so a boundary-cell gradient includes it (#1490)

CPML takes each face's cell width from the grid instead of the scalar `dx`. On a mesh whose x/y
cell widths are design variables, the gradient with respect to a boundary cell now includes the
absorber's own term (it was missing: about 2 % of the gradient in the test case). Concrete results
are unchanged, except on graded meshes whose cell width is not exact in float32, where results
move at float32 rounding level (z faces now read the float64 cell).

### Changed — sources and ports are injected with one scatter per field component, not one full-field copy per cell (#1489)

A source or port that covers many cells (a wire port, an MSL port) used to cost one whole-field copy per cell per time step.
They are now added in one grouped update per field component on the uniform, graded, multi-device, vmap and subgridded
paths. Results are unchanged. On a graded 8.5 M-cell MSL board a step drops from 83.5 to 6.9 ms (RTX A6000); on a graded
wire-port patch board at 24 M cells, from 11.1 to 4.3 ms.

### Fixed — a refused PEC sheet or wire model names the sheet (#1488)

- On the multi-device, ADI and subgridded solvers, a model with a
  zero-thickness PEC sheet or a sub-cell PEC wire now gets the refusal that
  names the sheet or wire and the solvers that carry it, instead of an
  internal `ValueError` from the material assembler.

### Fixed — multi-device run() states what each runner carries (#1485, #1486)

- Graded multi-device `run(devices=...)` now lists only what its runner carries
  (the same as `forward(distributed=True)`); ports, NTFF and CPML kappa are refused
  before the first step, as before, instead of being listed as supported.
- A 2-D model passed to multi-device `run(devices=...)` is refused with a message
  naming the 2-D mode, instead of crashing inside the absorber update.

### Fixed — A magnetic interface sits where it is drawn (#1483)

Each H component now takes the harmonic mean of the two cells' permeability across its face
(weighted by their lengths on a graded mesh); before, it took the cell on one side, which put a
μr interface half a cell off for the field normal to it. The reflection and transmission of a
μr slab now converge second order with the mesh (were first order): a μr 4 slab in a waveguide
at 1 mm cells is 0.03 from the closed form instead of 0.06. Models without magnetic material,
and regions of uniform μ, are unchanged bit for bit. The waveguide S-matrix on a graded mesh no
longer reports zero reflection for a purely magnetic device (its empty-guide reference kept μ).

### BREAKING — ADI is experimental and refuses absorbing boundaries (#1480)

- ADI run and forward calls emit `ExperimentalADIWarning`; ADI is outside
  the 2.0 supported scope.
- `solver="adi"` with `boundary="cpml"` (including per-face absorbers) now
  raises: the old boundary was an unmatched conductivity sponge
  (−10.4 dB reflection at 10 GHz). The default boundary is `cpml`, so an
  ADI simulation now has to pass `boundary="pec"` explicitly.
- Use `solver="yee", boundary="cpml"` for open structures, or
  `solver="adi", boundary="pec"` for experimental closed cavities.

### Fixed — an oblique Bloch plane wave warns when its pulse carries content at the cutoff f0·sinθ (#1475)

- `add_tfsf_source(angle_deg=θ, method="bloch")` warns when the pulse level at
  f_c = f0·sinθ is above −60 dB of its level at f0. That content does not leave
  the source plane, so a rectangular-window DFT of the probe time series picks it
  up and a value at f0 changes with the record length (1.4 % at 43.6° with
  bandwidth 0.3 in an empty box).
- The warning names the angle, bandwidth, f_c and level. Narrow the bandwidth, or
  taper the tail of the time series before the DFT.

### Changed — the coax-to-microstrip transition refuses an off-size trace (#1474, #1138)

- `compute_coax_msl_transition` now runs the sheet-size verdict before
  stepping: a trace solved more than 1 % off its drawn width is refused
  under `snap="strict"` and warned under `snap="declared"`, as in `run()`.
  `skip_preflight=True` skips it. The rest of preflight stays off here.

### Changed — preflight says when it cannot judge conductor geometry on a traced mesh (#1470, #1138)

- With a traced (differentiable) `dx/dy/dz_profile`, preflight cannot read
  node positions, so the sheet-size verdict and the other conductor
  checks cannot run. It now emits `campaign_statics_traced_mesh` instead
  of passing silently. Check such a geometry once with concrete profiles,
  or build them with `rfx.mesh_edges.edge_aware_profiles`.

### BREAKING — A subgridded run is refused by default (#1468)

`Simulation.add_refinement(...)` on a uniform mesh ran the SBP-SAT subgridded lane, which is
unstable and unverified: an empty lossless PEC cavity's first resonance came out 8 % high at a
1.5 mm coarse mesh and its field grew exponentially, while `validate_subgrid()` reported the
setup as supported. With the default `validation="production"` such a run is now refused before
the first step, and `validate_subgrid()` reports it unsupported. Use a graded mesh
(`dx/dy/dz_profile`) for local resolution, or pass `validation="research"` to run it anyway
with a warning.

### Fixed — On a graded mesh, a dielectric without a signed-distance shape lands on the mesh's own cells (#1467)

An imported CAD mesh (`MeshShape`), `CurvedPatch`, `Via` or `PolylineWire` on a graded
(`dx/dy/dz_profile`) mesh was rasterized on the nodes a uniform mesh of the boundary cell
would have, so the material sat in the wrong place (a slab at z = 11–12 mm filled the plane at
10.25 mm). It now fills the cells inside its declared extent. Uniform meshes are unchanged.

### BREAKING — A port's waveform is its open-circuit source voltage on every mesh (#1463)

`add_port(waveform=w, impedance=R)` (lumped, wire) and `add_msl_port` (default and
`mode='laplace'`) drive the port as a voltage source w behind R: the open-circuit voltage
across it is w on any mesh (MSL: 0.979–1.009 w measured when the feed cross-section is
graded; `mode='eigenmode'` unchanged). S-parameters do not change; absolute fields, flux power and far
fields of port-driven models do. Field ratio new/old (power: squared), A⊥ the port edge's
transverse cell area, n the wire edge count: uniform mesh n·d/(R·A⊥) — ×20 at 1 mm, ×40 at
0.5 mm for a 50 Ω lumped port; graded mesh n·d/R — ×2e-5 at 1 mm, ×1e-5 at 0.5 mm; MSL by its
own load conductance. To keep earlier absolute values, divide the waveform by the ratio.

### Added — multi-device run() on graded meshes with CPML and dispersive materials (#1461)

- `run(devices=...)` on a graded mesh now accepts CPML boundaries and Debye,
  Lorentz or Drude materials, using the same runner as `forward(distributed=True)`.
  Results agree with a one-device run to float32 rounding.
- Ports, NTFF and other frequency-domain outputs on graded meshes, and devices
  from more than one process, are still refused.

### Added — `fidelity_report()`'s "NOT AUDITED" finding lists the unaudited port families as structured entities (#1460)

- The out-of-scope finding now carries `entities=[{"count": n, "class": "<port family>"}]` beside its
  existing text, so a program can read how many ports of which family the report did not walk.

### Changed — clarify forward conformal refusal (#1457)

- The forward conformal refusal states the staircase remedy once and points
  to `run()` on a uniform mesh to keep conformal PEC for a forward-only result.

### Changed — source and solver documentation (#1456)

Clarify current source defaults, MSL probe recounting and advisory text,
coaxial PEC geometry, distributed ghost-state limits, refinement refusals,
and current-moment and passive-port diagnostic scope. Correct RCS caveats
and stale test references without changing numerical behavior.

### BREAKING — the API decisions before 2.0: three deprecated paths removed, Touchstone files in standard order, a wrong-gradient option refused, ADI CFL 2 (#1452)
- Replace `Simulation.set_periodic_axes` with `BoundarySpec` per-face periodic declarations.
- Replace `Simulation(pec_faces=...)` with `boundary=BoundarySpec(...)` PEC faces.
- Replace time-gated `minimize_s11_at_freq` with `minimize_s11_at_freq_wave_decomp` and `forward(port_s11_freqs=...)`.
- Touchstone writes standard order with a new layout marker; old rfx files are detected and read correctly by default.
- `maximize_directivity(log_ratio=False)` now raises for wrong-sign power-changing gradients; use the default `log_ratio=True`.
- ADI defaults to CFL factor 2.0; the default record now honours `num_periods`; with an explicit `n_steps`, multiply by 2.5 to keep the physical record length of the old factor 5.

### Changed — `ForwardResult` is exported from `rfx`; run/forward docstrings and the missing-dt guidance are corrected (#1452)
- Export `ForwardResult` from `rfx` and `__all__`.
- Correct missing-dt guidance: `Simulation.run()` supplies dt; manually constructed results need dt.
- Document run controls and forward's removed-keyword rejection shim.
- Deprecate the `maximize_directivity_logratio` wrapper in its docstring; use `maximize_directivity` with its existing default.
- Correct the required-CI JAX version statement to 0.10.2.
- The far-field component unit in `compute_far_field` is V·s (the accumulator weights each sample by dt), not V·m.

### Fixed — a magnetic (PMC) face is solved on the declared plane, not half a cell inside (#1221, #1443)

- A 24 mm cavity with magnetic walls solved as 23 mm at dx = 1 mm (a mode +1.8 % high); it now solves as
  24.02 / 24.005 / 24.001 mm at dx = 1 / 0.5 / 0.25 mm, so a symmetry half-model matches the full model.
  Applies to single-device run() and forward(), uniform and graded meshes; a port or source on the face sees it.
- Refused with a magnetic face: multi-device runs, the 4th-order stencil, waveguide ports touching the face
  (it was solved as an electric wall), and subpixel smoothing within half a cell of the face.
- Flux monitors on graded meshes now integrate with the trapezoid rule on the real node positions:
  a graded waveguide's power reads 3.2 % (0.14 dB) lower and matches the exact TE10 integral to 0.3 %.

### BREAKING — `add_source(amplitude_kind=None)` is a current moment on every solver path (#1442)

`None` (the default) now means `'current'` on every path, as the deprecation warning
announced for 2.0: E += Cb·I/dV, with I a current moment in A·m. The absolute field
of such a source changes; S-parameters and ratios of probes do not. To keep earlier
numbers pass the kind: uniform `run()` with PEC: `amplitude_kind='field'`;
uniform `run()` with CPML/UPML and uniform `forward()`: `amplitude_kind='current'`
with the waveform amplitude multiplied by the cell volume dV; graded meshes:
unchanged. ADI implements only `'field'`, so it now refuses a source declared
without `amplitude_kind`; declare `'field'` (its earlier behaviour). A float16 run
whose source would overflow is refused before the first step (it returned NaN).

### Fixed — multi-GPU CPML runs work with CUDA graphs enabled (#1441)

- CPML `run(devices=...)` and `forward(distributed=True)` no longer crash
  on real GPUs with CUDA graphs enabled, including NTFF and dispersive models.

### Added — the geometry the grid actually built is one public record (#1440, #1138)

- `Simulation.realized_geometry()` and `Result.realized_geometry` give, per entity, the realized node and cell ranges, extents
  and per-face residual against the drawing (a PEC sheet at its solved edge), wall planes, port drive edges and apertures, and the
  domain's realized cell count and padding. The `Result` copy is a compact summary of the run's own assembly.
- `fidelity_report()`, preflight and the tutorials read this record instead of re-deriving geometry. A trace that ends inside
  the domain is no longer reported as reaching into the absorber, and a substrate resting on a ground sheet is no longer
  flagged as a dielectric that cannot carve the metal.

### Fixed — A graded-mesh board with a lumped RLC element can be differentiated through `eps_override` (#1437)

`jax.grad` through `eps_override` (or `sigma_override`) on a graded-mesh model
with `add_lumped_rlc()` stopped before the first step with
`ConcretizationTypeError`. It now returns the value and the gradient; the
element's edge denominator reads the traced permittivity. Runs on concrete
materials are unchanged.

### Changed — 2.0 was first published as a release candidate (#1436)

- Before this release, 2.0 was available only as the pre-release `2.0.0rc1` (`pip install --pre rfx-fdtd`); plain `pip install rfx-fdtd` resolved to the latest stable 1.x release.
- The README states what 2.0 changes for a user: unimplemented inputs are refused, results are judged by the stated accuracy bar, Python 3.11 or newer is required, and multi-device execution is planned for 2.1.

### Added — `forward(gradient="adjoint")`: a design-permittivity gradient by a second forward run (#1430)

- Opt-in on the uniform lane. The gradient takes about 1.8 forward runs instead of 2.5-2.8, and its memory
  no longer grows with the record or the checkpoint carries (A6000, 3.7e7 cells: 4.6 GB instead of 25.8 GB).
- It is the gradient of the settled spectrum: equal to `jax.grad` on a settled record, different on an
  unsettled one. `ForwardResult.adjoint_settling` reports the design box's final |E| over its peak; above
  about 1e-2 the record has not settled (a value below that is not an accuracy bound).
- Objectives from E DFT planes and point DFTs. Design conductivity, graded meshes, ports, NTFF, ring-down,
  dispersive materials and distributed runs are refused.

### BREAKING — rfx 2.0 requires Python 3.11 and JAX 0.10.2 or newer (#1429)

- Python >= 3.11 and JAX/jaxlib >= 0.10.2 are now required.
- Python 3.10 users must stay on rfx 1.8.x or move to Python 3.11.

### Changed — A coordinate exactly midway between two nodes goes to the lower node for every declared feature on every lane (#1427, #1342)

- Ports, sources, probes, lumped elements, wire vertices, sheets, aperture and interval ends, DFT/flux planes, current-moment windows and subgrid bounds now share one tie rule (within 1e-9 of a cell: the lower node). On the uniform mesh a point used to round half-to-even while conductors rounded down, so a feed drawn on a wire at a half node drove the edge beside the gap (a half-node gap-fed dipole lost 23 dB at the gap); it now lands on its conductor, as on the graded mesh.
- Results change only for features declared exactly on a half node; a periodic seam half point maps to the last node from either spelling.
- A lumped or wire port at a trace's far end, which no single rule can put on the trace's footprint, is refused before the first step.

### Changed — The settling witness judges each frequency bin a result reads (#1426)

Every S-parameter path (wire/lumped, waveguide, MSL, mixed, coax) and `run()`'s probe witness now check, for each bin read,
how much the part of the response beyond the record would add to that bin. The tail is computed from poles identified after
the source ends; it must add at most 1e-2 in amplitude (−40 dB). When the poles cannot be trusted the witness reads
"undetermined", which is not a pass. A weakly coupled resonance still ringing at the record end is now flagged at its bin. A
static field or a numerical residual left after the source no longer fails a settled run. `run()` that computes S-parameters
only now warns too. The witness covers values only; sensitivities are judged by a separate witness.
A waveguide port's time record no longer puts the next step's sample in its last slot.

### Fixed — A strong static field no longer hides a resonance still ringing at the record end (#1426)

The per-bin settling witness passed a run whose record carried a large static (DC) field and an in-band resonance that was
still ringing: the static term took the whole dynamic range of the pole identification and the ringing mode was dropped.
Each identification window's static part is now removed before fitting; such a run is flagged at the resonance bin. A run
whose recorded field is exactly zero after the source ends now passes instead of reading "undetermined".

### BREAKING — A lumped/wire S-matrix request on a model that also has a plain source is refused before the first step, on every route (#1425, #1420)

- With `add_source` (or a 0-ohm port) in the model, the plain source fired in every port drive, so the returned array mixed in a field the port did not cause and was not the structure's S-matrix. `run(compute_s_params=...)` (explicit or default), `compute_lumped_wire_s_matrix_via_scan` and `run(devices=...)` now raise, as the mixed-port S-matrix already did.
- Remedy: remove the plain source, or call `run(compute_s_params=False)` to get the raw port waves with the source included.

### Fixed — weak-port ring-down gradient identification (#1419)

- `RingdownSpec(identification_probes=...)` adds read-only field channels to
  pole identification in `run()`, `forward()`, and early stopping; port
  residues and S assembly retain their channel order. Unsupported placements
  and lanes refuse the request. Reports expose per-pole channel amplitude shares.
- `gradient_witness` normalizes each parameter leaf independently; `bin_axis`
  judges frequency bins separately, skipping and counting zero-reference bins.
  Its bar remains 1e-2. A weak-port PEC cavity pins the gradient failure and
  its recovery with one interior identification probe.

### Fixed — `forward(ringdown=...)` no longer runs out of GPU memory on a long identification window (#1414)

- The traced ring-down completion reserved one pole slot per unit of the pencil's capacity, which grows with the
  window, so its memory grew with the square of the window: 10 GB at a 40,000-step window, out of memory at 70,000 even
  on a 48 GB card, for the value as well as the gradient. It now reserves at most 512 slots (identification keeps a few
  tens on a cavity), so memory grows linearly with the window. Completed S and its gradient are unchanged.
- A record that keeps more than 512 poles returns NaN with a reason naming the kept count and the budget.

### Added — `sim.run(devices=[...])` drives and loads wire (multi-cell) lumped ports on a uniform mesh and returns their S-matrix, equal to one device's (#1413, #1402)

- A port declared with `extent=` gets its per-cell load and drive on every device, including cells on both sides of a device seam; the fields and S-matrix match one device within float32 rounding.
- A single wire port's S11 costs one extra multi-device run, as the multi-cell drive is re-run with all sources on.
- Still refused on multiple devices: wire ports with reference planes or a radius, mixed single-cell and wire port sets (refused on one device too), passive ports, graded meshes and declared magnetic (PMC) faces; `return_vi_dump=True` is refused for wire ports.

### BREAKING — Calculators refuse a declared input they do not solve, before the first step (#1412, #1362)

- The lumped/wire S-matrix, mixed-port S-matrix, topology optimization, waveguide S-matrix, the three coax calculators, the batched material sweep and the material fit now check every declared physics input and solver setting before stepping, as `run()`/`forward()` do. Before, an unsupported one (e.g. a Kerr material, `interface_eps="dual_average"`, dispersive poles on the coax-to-MSL transition, a second coax port) was left out and a result for a different model came back without a word.
- `run(compute_s_params=...)` checks the lumped/wire S-matrix inputs before time stepping, not after the run.
- The waveguide S-matrix's `solver="adi"` refusal and the material fit's fixture refusals keep their meaning; the waveguide's existing `ValueError` checks are unchanged.
- Observers keep their behaviour: an NTFF box on an S-matrix call still warns once; the coax calculators still refuse probes and monitors.

### Fixed — graded forward accepts requested port S-parameter frequencies (#1410)

- `forward(port_s11_freqs=...)` now returns graded single-device wire and lumped port S-parameters and V/I accumulators at the requested bins.
- Omitting the argument preserves the 50-bin wire-port default; distributed forward still refuses explicit port frequencies.

### Added — `sim.run(devices=[...])` carries an NTFF box on a uniform mesh: the far-field record, pattern and gain equal one device's (#1409, #1402)

- `Result.ntff_data` and `ntff_box` come back from a multi-device run, so `compute_far_field` and `antenna_gain` work on models split across devices: bit-identical to one device inside PEC walls, within ~1e-6 of the far field under CPML (the lanes' own field difference).
- Each device accumulates only the face cells it owns, so the record's memory splits across devices; no extra communication per step.
- NTFF on a graded mesh and on `forward(distributed=True)` is still refused.

### Added — `sim.run(devices=[...])` returns the lumped-port S-matrix on a uniform mesh and refuses magnetic walls (#1402)

- A model whose impedance ports are all single-cell, excited lumped ports now gets its full S-matrix from a multi-device run, for the default request and for explicit `s_param_freqs` / `s_param_n_steps`, with the one-device conventions and extractor.
- Cost: one run per excited port, as on one device, plus `n_steps × 5 × 4` bytes per port on each device.
- Wire (extended) and passive ports and MSL/coax/waveguide ports are still refused on a uniform mesh; graded-mesh ports: #1827.
- Lumped S requests on a declared magnetic (PMC) face refuse and name the face and one-device remedy; drive scans share the main run’s wall rule and step order.
- Drive scans assemble impedance-0 sources with the one-device S driver’s current-source helper, including the legacy omitted `amplitude_kind` on PEC boundaries. Main-run source assembly is unchanged.

### Changed — graded multi-device models with plain CPML run the one-device time step per slab (#1402)

- CPML without Debye or Lorentz poles now uses the same per-slab one-device step
  as PEC models. Results are unchanged: probes and fields equal one device bit
  for bit (2 and 3 devices, up to 1600 steps).
- Per-device memory in the first step is 0.51 (2 devices) and 0.37 (3 devices)
  of one device, 1.38 and 1.36 times the previous multi-device step.
- Dispersive CPML keeps the previous step.

### BREAKING — a probe's pin radius can be declared, and a PEC wire's sub-cell radius is refused instead of dropped (#1398)

- `add_port(..., extent=h, radius=a)` gives a coax probe a physical pin radius: its inductance no longer changes with
  the cell size (+0.21 nH per halving before, for a 1.5 mm probe). Allowed for `a <= 0.2 * cell`; larger pins
  refuse and need a coax feed or a resolved wire. Without `radius=` every result is bit-identical.
- A PEC `PolylineWire` with `0 < radius < 0.5 * cell` now raises before the first step. It used to run as a wire of
  radius 0.2 × cell and ignore the declared value. Write `radius=0` for the old result (bit-identical), or refine the
  mesh so the wire is a volume.

### Fixed — `run(until_decay=...)` no longer compiles the per-cell arrays into its time loop, which took tens of GiB of host memory on a large graded board (#1389)

- The jitted time loop of `run(until_decay=...)` (also `run(report_every=...)` on a
  graded mesh, and the uniform `run_until_decay`, 3-D and 2-D) compiled the material,
  mask, CPML, dispersion, anisotropic, sheet and design-box arrays into the program.
  On a ~1e8-cell graded board the first compile took +27.8 GiB of host memory and
  67.6 s; now +0.16 GiB and 5.1 s.
- Results are unchanged except for float32 rounding on anisotropic-permittivity models
  (uniform mesh) and Lorentz materials (graded mesh): at most 3e-5 of the probe peak.

### Fixed — nonuniform patch demo solves its drawn in-plane dimensions (#1383)

- Register the x/y mesh to the sheet edges and feed: the design-mode patch
  length is solved at 29.5 mm instead of 28.7 mm, and the ground at 60 x 55 mm
  instead of 60.7 x 55.7 mm. Build-time checks refuse a misplaced board.
- Keep the graded z profile and six-cell substrate lesson.
- Widen the x/y air margin from 10 mm to 12 mm so the eight cells beside each
  absorber face stay uniform.

### Added — `run(ringdown=RingdownSpec(), until_identified=True)` ends the run once the ring-down completion of the wire-port S-parameters is witnessed (#1254, #1379)

- `n_steps` becomes the longest record allowed. The run stops at the first check (records 1.25x apart) where every source
  is off over [T/4, T], the error witness WE is within `witness_tol` there and at the check before, the record is at
  least half the decay time Q/(pi f) of the slowest mode whose tail can move S by the bar, and the completion is passive.
- The result is exactly what `run(n_steps=T, ringdown=...)` returns for the stopping record T; `Result.ringdown.stop`
  holds every check and says why the run ended where it did.
- On the openEMS simple patch it stops at 9.1 ns with S11 within 1e-4 dB of the completed 62.5 ns answer. Each check
  costs 0.1-3 s on the host, as much as a small model's steps save. A weak unresolved high-Q pair can stop it early
  (docs/guides/known_limitations.md).
- Wire ports on the uniform (one port) and graded lanes; refused with `until_decay`, `snapshot=`, DFT planes, flux
  monitors, NTFF boxes and current-moment monitors.

### Fixed — the patch-antenna tutorial solves the 32 × 40 mm patch it draws (#1375)

- `examples/tutorials/patch_antenna_demo.py` meshed x and y uniformly at 2 mm with every patch and ground edge mid-cell, so it solved a 31.4 × 39.4 mm patch with the feed 1 mm off its drawn point.
- It now grades x and y with `rfx.mesh_edges.edge_aware_profiles` (a node 0.35 cell inside each sheet edge) and checks at build time that the patch and ground are solved at their drawn size and the feed sits at its drawn point.
- The printed design-mode resonance is 2.4460 GHz, +1.0 % against openEMS's 2.4221 GHz (main printed 2.4904 GHz, +2.8 %); directivity 6.60 dBi (was 6.70 dBi, openEMS 6.79 dBi).
- The feed now sits on the patch's centre line, as in openEMS, and the 40 mm cross mode no longer appears in the printed mode list.
- `fidelity_report()` and the `off_lattice_design_edges` preflight census now measure a PEC sheet's in-plane faces where they are solved (0.35 of the outside cell beyond the last node at a free edge), not at the nearest node: a sheet registered with `edge_aware_profiles` now reads 0, a sheet with a node on each edge 0.35 cell per edge, and a correctly sized but shifted sheet its shift.

### Added — opt-in inspection of material operands and source drive scales (#1373)

- Inside the private context manager `rfx._realized.capture()`, each run
  records the relative permittivity and permeability, the conductivity (S/m)
  and the source drive scales its solver kernel consumes, on all nine solver
  paths (`Capture.records`: one dict per path and consumption site).
- It is a serial test diagnostic, not a supported or differentiable API.
  Runs outside it are unchanged.

### BREAKING — `solver='adi'` refuses a dielectric or conductivity interface (#1373)

- ADI gave each E component its own cell's eps_r and sigma where the Yee lanes take the four-cell edge mean, so a material face sat half a cell off: a slab-loaded PEC cavity's first resonance came out 2.2 % high at 12 cells per loaded wavelength.
- `run()`, `forward()` and every calculator that reaches the ADI lane now raise `NotImplementedError` before the first step when the realized eps_r or sigma varies over the grid. A homogeneous fill still runs. `run_adi_2d` / `run_adi_3d` refuse a concrete eps_r that varies.
- A traced eps_r / sigma array (an `eps_override` / `sigma_override` array, or `add_material` with a traced value, under `jax.grad`, `jax.jit` or `optimize()`) is refused on ADI because it cannot be inspected; a scalar (0-d) override is a homogeneous fill and runs.
- What to do: use `solver='yee'` for models with a material interface.

### Changed — `run()` returns its main record's port spectra on the uniform mesh, as `forward()` does (#1373)

- `Result.lumped_port_sparams` is new: the lumped ports' raw `(spec, (V, I, V_ref))` spectra at the S bins, the same structure and values `forward(port_s11_freqs=...)` returns for an equal request. `Result.wire_port_sparams` is now filled by default (it was `None`), also after a ring-down run.
- Every other `run()` output is unchanged (bit-identical on the run/forward census declarations).

### Fixed — a coax resistive load or matched feed is one resistive sheet again, not two half-strength sheets a cell apart (#1373)

- Since the four-cell edge mean (#1213) the coax annular resistor, written as cell conductivity, was solved as two half-strength sheets one cell apart. A 25 Ω load at 3.8 annulus cells read its reflection phase 14° off at 12 GHz and a line impedance 2.3 % low. It is now a conductance on the radial E edges of one plane, like every other lumped element; the same load reads within 1.4° of its earlier value and 0.55 % of the declared impedance.
- Coax resistive loads move by up to 0.24 dB (25 Ω) and 0.49 dB (100 Ω) in |S11|; thru, bead, short and open cases move by less than 0.001 dB.

### Fixed — far-field phase is referenced to the domain origin, and exported gain is absolute dBi (#1369)

- Far-field phase over a PEC/PMC face or an absorber thinner than `cpml_layers` was referenced
  to an origin shifted by the absorber budget (91.8° at 10 GHz, θ = 0.3 rad, over a PEC ground
  with 8 × 1 mm layers). Magnitude, gain and pattern shape were never affected. Results with
  equal absorbers on every face are unchanged bit for bit.
- `export_radiation_pattern`'s `gain_dBi` column now holds absolute IEEE gain (it was 0 dB at
  the peak); pass `input_power=` for realized gain.
- Gain without `input_power`, `directivity` and `antenna_efficiency` refuse a pattern that does
  not cover the sphere (for example only the E- and H-plane cuts, which read 3 dB high). A single
  φ cut is still accepted as an axisymmetric pattern.

### Added — the current-moment monitor takes a microstrip-fed board: `add_msl_port()` with its default electric-only launch (#1368)

- `add_current_moment_monitor()` no longer refuses a model with `add_msl_port()` in
  `mode="laplace"` (the default) or `mode="uniform"`, driven or passive. On two edge-fed test
  patches its pattern matched the Huygens box of the same run to 0.05–0.14 dB in any direction
  within 20 dB of the peak and to 0.01 dB in directivity and radiated power, on uniform and
  z-graded meshes.
- Every edge the port's source and matched load sit on, including the fringe one substrate
  height beyond the trace, has to lie inside the slab; otherwise the run is refused with the
  port's name and where its first edge outside runs.
- Still refused: `mode="eigenmode"` microstrip ports and waveguide, coaxial and Floquet ports.
  The in-plane mesh over the slab must still be uniform with dx == dy.

### Fixed — `jax.jit` of `forward()` no longer fails on MSL-fed boards, on far-field losses of the forward's NTFF box, or with no traced input (#1367, #1354, #1364)

- `jax.jit(jax.grad(loss))` compiles once on a board with `add_msl_port()`, or
  when the loss calls `compute_far_field` on the NTFF box (numpy `freqs`); both
  raised `TracerArrayConversionError`. `compute_far_field_jax` takes traced freqs.
- `jax.jit` with no traced input compiles the solve (JAX 0.6.2 raised
  `Evaluation rule for 'empty'`), and its probe record now equals the plain
  call's; on an open board it drifted by 60-130 float32 ULP over 200 steps.
- Cost under `jax.jit` (RTX A6000): a gradient iteration is about 1 % slower at
  4.5M cells, the first compile up to 5x longer at 37M cells, and the jit cache
  keeps about 70 B/cell of set-up arrays on the device until `jax.clear_caches()`.
- Plain (un-jitted) results are unchanged.

### Fixed — float32 matrix products no longer run at TF32 on Ampere-class GPUs (#1364)

- On RTX 30/40-series, A-series and newer NVIDIA cards, JAX computes a float32
  matrix product in TF32 by default (a 10-bit mantissa). rfx's ring-down
  completion, NTFF and block-moment far fields, the waveguide-port DFT, the
  coax S solve, the MSL two-wave fit, the material-fit DFT, the derivative of
  the completion's QR, and the topology density filter's convolutions used them.
  On an RTX 3090 the completed S moved by up to 4e-4; it now agrees with the CPU
  result to about 1e-6. All of them now request full float32 precision.
- CPU results and results on older GPUs do not change.

### BREAKING — `run(devices=...)` refuses the default S-parameter request of a lumped- or wire-port model instead of returning `s_params=None` without a word, and returns the settling witness (#1362)

- A lumped-port model run on several devices with default arguments gave no S-parameters and no error; one device gives them. It now raises the same error as `compute_s_params=True`: run on one device for S, or pass `compute_s_params=False` for the fields alone.
- Multi-device results now carry `settling_db` and `settling_witness`, equal to one device's for the same model.

### Fixed — a permittivity gradient stays finite at any objective scale (#1357)

- `jax.grad` with respect to `eps_override` returned NaN or ±inf at the cells that matter most
  once the objective was large: the #1357 fixture (a graded-mesh objective of about 2e17) had 16
  non-finite cells; 2-D ADI was non-finite at any scale, 3-D ADI from an objective of about 1.
- The uniform lane (CPML, UPML, PEC and PMC faces), the graded-mesh lane, `forward(distributed=True)`
  and both ADI lanes now return a finite gradient that scales exactly with the objective, including
  subpixel smoothing, resistive sheets, lumped elements and Debye/Lorentz materials. Forward results
  are bit-identical.
- The 2-D ADI refusal of ε/σ gradients (#1450) is lifted: both gradients are finite in every
  derivative mode (grad, jacfwd, jvp, vjp) and match central differences.

### Fixed — a lossless coax two-port no longer reads a spurious loss: the coax drive launches the TEM mode of the line the grid actually built (#1356)

- The coax drive plane injected the analytic 1/r TEM field on the staircased cross-section, which also launched an evanescent TE11-like field. The port's own probes read it as loss: a matched lossless thru showed |S21| 0.03–0.05 dB low and |S11| near −50 to −70 dB. The drive now uses the electrostatic potential of the realized conductors (the solver the microstrip `mode="laplace"` port uses); the thru reads |S21| within 2e-4 dB of 0 dB and |S11| below −100 dB.
- Coax S-parameters with a discontinuity move by up to about 0.06 dB in |S21| and 0.11 dB in |S11| near resonances (bead two-port), the removed spurious loss.
- The fitted attenuation no longer goes negative on ordinary lines, so the conjugate-root choice no longer changes S.

### BREAKING — a declared input that the lane running the model does not solve is now refused before the first time step, instead of solved as if absent (#1355)

- Each time-stepping lane (`run()` on a uniform, graded, subgridded, ADI or multi-device model; `forward()` on a uniform, graded, distributed graded or ADI model) now lists the inputs it carries. Any other declared input raises `NotImplementedError` naming the input and the lanes that carry every other input of the model (apart from the solver, mesh profile or refinement that chooses the lane).
- Declarations that ran before and now raise: under ADI, μr ≠ 1, Kerr χ³, `amplitude_kind='current'`, a PMC face, `cpml_kappa_max`, `interface_eps='dual_average'`, `precision` other than float32, a flux monitor and a microstrip port; on a graded mesh, Kerr χ³ (`run()`), a periodic axis, `cpml_kappa_max`, a Floquet port and `mode='2d_tmz'` (including a one-cell box between PEC walls; declare it as `mode='3d'`); on the subgridded lane, a lossy thin conductor, a PMC face, a periodic axis, a microstrip port, a flux monitor and `interface_eps='dual_average'`, and with `validation='research'`/`'off'` also dispersive poles, χ³ and lumped RLC; on the uniform lane, a Floquet port scanned off normal, `interface_eps='dual_average'`, and `Boundary(conformal=True)` together with a lumped-port S-matrix; on `forward(distributed=True)`, a microstrip port and an NTFF box.
- Each of these returned a result computed without the input. A model whose inputs are all carried runs exactly as before.
- Subgridded runs with `validation='research'` or `'off'` now accept an absorber only where production validation does. The guarded lid (a CPML z face opposite the PEC z face the refined slab touches, closed PEC x/y faces, the slab clear of the absorber) runs in every mode. An absorber on every face, on the touched z face or on an x/y face, and a slab that reaches the lid, are refused in every mode, and so is a UPML lid, which this lane ran as CPML.
- The graded `compute_waveguide_s_matrix` runs the graded `run()` kernel and now refuses what the graded `run()` refuses.

### Fixed — a mesh split across devices refuses the cases it solved wrongly or crashed on, and runs a thin plate (#1350, #1351)

- `forward(distributed=True)` on a non-uniform mesh accepted a periodic axis and laid absorbers inside the domain, so its fields were
  1.3 to 2.3 times their peak off the one-device run. A periodic axis is now refused there, as it already was on `run(devices=N)`.
- A boundary device that owned fewer cells along the split axis than its face's absorber layers lost the innermost layer or crashed.
  A face now needs L owned cells for L absorber layers (and one exchanged cell beyond them), one for a PEC wall and two for a PMC wall.
  A split short of that is refused, with the face, the cell counts and the device count in the message. The non-uniform path no
  longer refuses a split with walls on x that meets these counts, and a plate between two walls thinner than the absorber depth no
  longer crashes.

### Fixed — the non-uniform mesh builds the absorber depth each face asks for (#1346)

- A non-uniform-mesh run that set a different absorber depth per face (`lo_thickness` / `hi_thickness`) got the scalar depth on every
  absorbing face, on one device and on `forward(distributed=True)`: a 4/8-layer request was built as 8/8, a larger domain than declared.
  It now builds the requested depths, as the uniform mesh does; on constant spacing the two meshes agree to 6e-5 of the probe peak.
- Such runs move: in a 25 × 24 × 24 mm test box the probe field moved by 4.4 % of its peak. A thinner face also reflects more: 4 layers
  reflect about −20 dB where 8 reflect −60 dB (1 mm cells, 2–10 GHz). Runs without per-face depths are unchanged, bit for bit.
- A CPML face given thickness 0 runs as a plain reflecting edge on both meshes; the uniform mesh used to crash on it.

### Added — explicit oriented box volume geometry (#1343)

- Added `OrientedBox` with immutable body axes, node occupancy and explicit
  cell-centre volume materials on uniform, graded and fine grids. Unsupported
  smoothing, conformal weighting and sheet conversion fail explicitly.

### Added — finite normal-incidence TFSF sources (#1336)

- `add_tfsf_source` accepts a real `CustomWaveform` on the uniform 3D
  `run` and `forward` paths. `closed_box=True` injects through a finite
  six-face box with CPML on all axes; `tfsf_box_indices()` reports its
  realized node bounds. Existing source defaults are unchanged.

### Fixed — curved material cell placement (#1329)

- Sample sphere and cylinder material volumes at physical cell centres so their
  permittivity and conductivity are no longer displaced by half a cell.
  Applies to low-level rasterization and uniform/nonuniform material assembly;
  named material sweeps use the same occupancy. Existing fine-subgrid centres
  and the true PEC classifier are preserved. Nonuniform `dual_average` now
  explicitly marks its pre-centred samples, including for PEC exclusion.

### Added — export complex NTFF surface fields and equivalent currents (#1328)

- `export_ntff_surface` exports collocated E/H DFTs with physical positions,
  outward normals, local areas, frequencies and explicit run-clock metadata.
- `NTFFSurface` exposes electric/magnetic equivalent currents, compatible
  complex reference subtraction and versioned NPZ persistence. Raw DFT units
  and phase are retained; this does not normalize to an incident wave.
- Uniform and graded grids are supported; legacy node-layout records are refused.
- Subgrid results without a global-origin contract are refused rather than shifted.

### Added — phase-referenced complex normal-incidence scattering (#1327)

- `compute_rcs(..., phase_reference=(x, y, z), subtract_incident_reference=True)`
  returns `ScatteringResponse` with complex `F_theta`/`F_phi` in metres,
  the incident spectrum and an explicit physical phase reference.
- Initially supports uniform 3-D grids with symmetric CPML and normal +x
  incidence, for either transverse polarization. Unsupported layouts refuse.
- Existing calls continue returning `RCSResult`; complex-field accuracy still
  requires source-bandwidth, record-length and mesh convergence checks.

### Fixed — `sim.run(devices=...)` and `forward(distributed=True)` put a dielectric's or a conductor's faces where they are drawn: each E component takes the mean permittivity and conductivity of the four cells around its edge, as on one device since #1213 (#1303) (#1326)

- A dielectric block, a conductivity fill or a thin resistive sheet now gives
  the multi-device lanes the single-device result; before, their faces sat
  up to a cell away and the field differed by percents to tens of percent.
- The CPML absorber takes the same per-component permittivity, and the
  permittivity gradient of `forward(distributed=True)` matches `forward()`.
- Unchanged: vacuum and uniformly filled models, and Debye/Lorentz models,
  whose update stays one coefficient per cell on every lane.

### Fixed — `run(until_decay=...)` with probes on the uniform mesh no longer spends minutes per run (#1322)

- The uniform decay-terminated run stepped the solver one step at a time from
  Python and joined one probe row per step: 16,000 steps took 392 s where a
  fixed-length `run()` takes about 1 s. It now steps in compiled chunks, as
  `run()` and the graded mesh already did: about 3 s for the same record.
- The run stops at exactly the same step as before on every stop rule. Probe
  series, spectra and S differ from before only in float32 rounding, within the
  bounds that already separated the old loop from `run()`.

### Added — a design box may contain its own feed port: `forward(design_box_holds_ports=True)` (#1319)

- A permittivity `design_box` may hold a lumped or wire port (passive ones too), on the
  uniform and the graded mesh. Each E edge the port drives or loads keeps the update and
  drive coefficients of the drawn materials, 50 ohm load included: the design values do
  not reach it, its gradient is exactly zero, and the feed gap stays the drawn material.
  The port cells' other edges stay design variables. `ForwardResult.design_box_held_edges`
  lists the held edges as `(axis, i, j, k)`.
- Without the option a box holding a lumped or wire port still raises, naming it.
- Over a passive load (an `excite=False` MSL port): a cell-array design conductivity is
  now the cell's volume material with the load kept (main diverged: NaN in float32); a per-edge one,
  which silently removed the load on main, now raises.

### Added — `forward(..., ringdown=RingdownSpec())`: the completed wire-port S-parameters inside the differentiable program, so `jax.grad` sees the ringing a short record has not reached (#1254, #1318)

- `ForwardResult.ringdown.s_params` is `run(ringdown=...)`'s completion of the
  same record, traced; `jax.grad` differentiates it (poles by an implicit
  derivative, residues refitted). On a 12 × 11 × 5 mm cavity (loaded Q ≈ 230)
  a 2.86 ns record's permittivity gradient is 0.15 % from the settled one; the
  plain record gives −2.2 against −90.4.
- `rfx.ringdown.gradient_witness` compares the gradients through the [T/2, T]
  and [T/4, T] completions (bar 1e-2). A failure makes value and gradient NaN.
  Refused as in `run()`, plus `distributed=True` and `stencil_order=4`; under
  `jax.jit` the extra cost grows with the record.

### Changed — ring-down W0 judges the summed port accumulators at 1e-4 of each array's peak instead of 9 ULP, so a jitted `forward()` is not reported uncompleted (#1254, #1318)

- A `forward()` compiled inside `jax.jit` rounds the sum over the record
  differently from an eager call (up to 1.4e-5 of the peak at 30,000 steps);
  the defects W0 exists for read 0.07-0.6. The ULP counts stay in the report.
- `run(ringdown=...)`'s completed S can change in its last bits: its complex
  products are now rounded the same way wherever numpy places them.

### Fixed — on the distributed graded forward, a current source standing in material supplied by `eps_override` / `sigma_override` was driven through the permittivity as drawn (3.02× too hard for εr 3.38 → 10.2), and its permittivity gradient missed the drive's own derivative (#1279) (#1317)

- `forward(distributed=True)` now builds each current source's drive from the
  materials the field is stepped with, as the single-device lane does since
  #1280, for local, x-sharded (also across processes) and traced overrides.
- A gradient of a large objective (such as the raw sum of squared fields of a
  1 A source) is finite again on both graded lanes; it was NaN at the cells
  the source's drive reads.
- Unchanged: runs without an override, and `'field'` sources.

### Fixed — `run(conformal_pec=True)` with a dielectric uses the same edge permittivity as a plain run away from the conformal walls (#1306, #1373)

- With conformal PEC on, every E edge of the domain took the permittivity of one cell instead of the mean over the four cells around the edge — at every dielectric interface in the domain, not only at the walls. A probe field moved by 0.5 % of its peak with grid-aligned walls, and by 48 % with a dielectric touching a periodic seam.
- A grid-aligned conformal run now reproduces the plain run's permittivity exactly and its probe trace to float32 rounding; a cut edge gets the four-cell mean divided by its open fraction. `compute_waveguide_s_matrix()` with `Boundary(conformal=True)` gets the same correction.

### Fixed — `run(devices=...)` on a model with a TFSF source or waveguide port runs on one device with every argument you gave, not `n_steps` alone (#1305)

- Before, an explicit `conformal_pec=False` on a model that declares conformal walls came back as
  the conformal answer (28.7 % of the probe peak off the staircase run on a WR-90 section with a
  PEC sphere); `conformal_min_weight` and `compute_s_params=False` were dropped the same way.
- Now the record equals the one-device run with the same arguments.

### Added — the far field from block current moments accumulated in the time loop: `Simulation.add_current_moment_monitor()` and `rfx.current_moment_far_field()` (#1301)

- Reads the current the Yee update carries at every E edge (`curl H - eps0 dE/dt`, zero in vacuum) in
  a slab around a planar board, reduces it in the loop to 30 numbers per block and DFTs only those.
- `current_moment_far_field(result, theta, phi)` returns a `FarFieldResult`, so `directivity`,
  `radiation_pattern` and `axial_ratio` take it unchanged; differentiable under `jax.grad`/`jax.jit`.
- Refused before the run instead of returning a wrong pattern: k*|delta| > 0.5 at the top frequency
  (|delta| = farthest edge from a block centre, slab thickness included); mu_r != 1, PMC faces,
  `kottke_pec`; any conductor, dielectric, port, source or design region outside the slab; PEC domain
  faces, plane ports, periodic axes, TFSF, a traced mesh or whole-grid override; ADI, subgridded,
  multi-device and vmap lanes.

### Fixed — waveguide S-matrices honour solver and field-precision settings (#1300, #1360)

- This fixes solver selection and field storage in `compute_waveguide_s_matrix()`.
  `solver="adi"` now raises before field initialization, naming `solver="yee"` as the remedy.
  Waveguide S-parameter preflight reports the same refusal.
- On a uniform mesh, `precision="float64"` uses float64 fields when JAX x64 is enabled;
  `precision="mixed"` uses float16 fields, as on `run()`. Every reference and device run
  receives the setting, including multimode extraction. The default remains float32.
- Uniform S-matrices, spectra, and modal waves are never narrower than main: at least complex128 with JAX x64 on (including float32/mixed fields and explicit float32 frequencies), unchanged with x64 off; modal records also preserve the default float precision.
- A non-uniform mesh still refuses precision settings other than float32.

### BREAKING — Conformal walls and permeability requests are checked before stepping (#1299, #1362)

- `forward()`, the lumped/wire S-matrix driver, mixed-port S-matrices, topology
  optimization and batched material sweeps refuse a conformal wall they would
  staircase; pass `conformal_pec=False` to ask for staircase walls.
- `run(conformal_pec=True)` with a lumped/wire S-matrix is refused; a port used
  only as an excitation needs `compute_s_params=False`.
- ADI `forward()` refuses `mu_r_override`; UPML refuses `cpml_kappa_max != 1`.
- A direct `run_uniform()` reads the conformal declaration by default.

### BREAKING — `Simulation.run()` refuses an argument its lane does not implement, instead of warning and running without it (#1297)

- The distributed (`devices=`), non-uniform-mesh, subgridded and ADI lanes used to warn "... is silently ignored ..." (ADI said nothing for three of them) and run anyway: a staircase PEC for `conformal_pec`, scalar eps at interfaces for `subpixel_smoothing`, a fixed `n_steps` for `until_decay`, no snapshot, a full AD tape for `checkpoint`.
- Each of these now raises `NotImplementedError` before the first time step, naming the argument, the lane, why, and what to do instead. `conformal_pec` counts as asked when `Boundary(conformal=True)` turns it on. ADI's `until_decay` and `snapshot` refusals change from `ValueError` to `NotImplementedError`.
- `Boundary(conformal=True)` now raises in `forward()` (so in `optimize()`) on every lane, and in `compute_waveguide_s_matrix()` on a non-uniform mesh: neither has a Dey-Mittra update, and both returned the staircase result bit for bit.
- `until_decay` on a closed-boundary (PEC) non-uniform mesh now raises; cpml/upml non-uniform runs keep the decay stop.
- `subpixel_smoothing` or `conformal_pec` together with a Debye/Lorentz material now raises on the uniform and non-uniform lanes, and so do `subpixel_smoothing` and `Boundary(conformal=True)` in `compute_waveguide_s_matrix()`: the dispersive E update never read the smoothed or corrected permittivity.
- `subpixel_smoothing="kottke_pec"` with `boundary='upml'` now raises: the UPML E update never read the Stage-2 tensor. `subpixel_smoothing=True` still works there.
- `s_param_n_steps` different from `n_steps` now raises where the S-parameters come from the main run's own record: the non-uniform lane, and one wire port on the uniform lane.
- On the non-uniform lane, a lossy `add_thin_conductor` with a non-Box shape, and a subpixel-smoothed shape whose mask cannot be built, now raise instead of being left out of the solve.
- `report_every` still only warns: it prints progress and changes no result.

### Removed — the `jax.pmap` distributed runner `rfx.runners.distributed.run_distributed` (#1296)

- Calling it raises `RuntimeError`. Use `Simulation.run(n_steps=..., devices=[...])`
  or `rfx.runners.distributed_v2.run_distributed` with the same arguments.
  `Simulation.run(devices=...)` never used the pmap runner; its results do not change.
- A direct `distributed_v2.run_distributed` call with one device ran the pmap
  runner and refused a declared PEC volume. It now runs the shard_map runner on
  one device and realizes the volume; models that ran before give the old
  runner's probe traces to within 2.3e-6 of the peak (bit for bit with PEC walls).
- Its slab-splitting, local-update and CPML helpers moved to
  `rfx.runners._distributed_common` and still import from the old module for one
  release; its private ghost-exchange and face helpers are gone.

### Fixed — on a non-uniform mesh, a source, probe or port declared midway between two nodes lands on the node a sheet or wire at the same coordinate takes (#1295)

- Point features on the non-uniform lane now use one lookup with the tie rule
  the conductors use: the lower node. A port drawn to end on a sheet at a half
  node, or a feed drawn on a wire, lands on it. The old lookup ran in float32,
  so on a 1 mm axis every half node above about 33 mm went up; those features
  move down one node. A coordinate within that float32 error of a half node
  (at most 8.8e-5 of a cell) can move either way; no other coordinate moves.
- The uniform lane still puts a point's tie on the even node (#1342). A port,
  source or probe that would land one cell off a wire or sheet declared at
  the same coordinate is refused, by preflight (`half_node_split`) and by
  `run()`/`forward()`, on both lanes.

### Fixed — material fitting refuses unsupported fixture inputs (#1290)

- This input-validation change makes `differentiable_material_fit()` raise before
  FDTD for wire, passive, MSL, waveguide, coaxial or Floquet ports; plain or TFSF
  sources; lumped RLC elements; periodic overrides; Kerr materials; conformal
  walls; point ports on PEC edges; and unsupported solver, precision, stencil
  or interface settings.
- Each new error names the input, issue #1290 and a remedy. The checks also run
  when the factory rebuilds the fixture with traced material parameters.

### Fixed — on a graded mesh with a Debye or Lorentz material anywhere, a lumped, wire or MSL port now terminates; it was an open circuit whatever impedance was declared (#1257, #1283)

- A 50 ohm port in such a model left a closed cavity ringing like a 5000 ohm
  one: late-time field ratio 50/5000 ohm 0.57 (lumped), 0.25 (wire), 0.79
  (MSL). The port now absorbs: 0.0074, 0.0064 and 0.17. S-parameters and
  fields of these runs change; runs with no port, no dispersive material, or
  on the uniform lane do not.

### Fixed — `add_refinement` is refused where it used to be ignored (#1240, #1282)

- On a non-uniform mesh (an axis profile, or one auto-meshing produced), `add_refinement`
  is now refused with a message, and `preflight()` reports it as an error. Before, it was
  ignored without a word and the result was that of the unrefined mesh.
- On a uniform mesh, `forward()`, `optimize()`, `topology_optimize()`,
  `compute_waveguide_s_matrix()`, `differentiable_material_fit()`,
  `compute_lumped_wire_s_matrix_via_scan()` and the batched path of
  `vmap_material_sweep()` now refuse it too; they ignored it the same way. A refinement
  takes effect in `run()`, which `vmap_material_sweep()`'s sequential path calls. That
  path now runs the requested `num_periods` instead of 1/ratio of it.

### Fixed — a microstrip port's automatic probe ladder is the right length on a graded runway (#1278, #810)

- The automatic `n_probe_offset` and `n_probe_spacing` of `add_msl_port` were
  counted in the `dx` known when the port was added, not in the cells under the
  port. On a 127 µm runway under a 254 µm `dx` (graded, or a uniform `dy_profile`),
  probe 0 sat 635 µm from the source, inside the 1.270 mm the source fringing
  needs; it now sits at 1.270 mm. An auto mesh whose cell shrinks after the port
  is added moves the same way (0.90 mm → 2.40 mm on a 750 → 300 µm board). A
  ladder that would cross a grading ramp keeps the old counts, with a warning.
- `sim.preflight()` quotes what leaving the offset `None` would give with the same
  floor as `add_msl_port`, including the λ_eff/(4π) term. Explicit offsets are
  unchanged.

### Added — preflight warns when an absorbing face is too thin (#1272)

- Every face declared `cpml` or `upml` is now checked at its realized depth,
  on uniform and graded meshes, with or without nearby conductors. A face
  with fewer than 8 layers gets one `thin_absorber` warning that names the
  face, its layer count and the measured CPML reflection for that depth
  (at 1 mm cells: 4 layers −20 dB at 2 GHz, 6 layers −38 dB). A face given
  0 layers is reported as a reflecting edge. Solver, defaults and the CFS α
  are unchanged. Use at least 8 layers; 16 is the default.

### Fixed — on a graded mesh, a port's drive sees `eps_override` / `sigma_override`, so a board declared by override is driven like the same board declared as materials, and a permittivity gradient taken through the override is the board's gradient (#1267)

- On the graded-mesh lane a port or soft current source in overridden material was driven by the drawn permittivity:
  a wire port under a layered substrate read S11 0.027 away from the same board declared as materials, and a current
  source in an override of 10.2 over a drawn 3.38 was driven 3.018 times too hard. The two declarations now agree.
- `forward(eps_override=...)` gradients on the graded lane now agree with finite differences of built boards to 3e-4
  (a probe's d ln|E|² / d ln eps_r read 1.521 against 0.834).
- A microstrip feed's launch profile still reads the drawn substrate eps_r (0.12–0.34 % in probe field when the
  override changes the substrate under the feed); stating `eps_r_sub` on the port makes the two exact.
- Unchanged: runs without an override, the uniform lane, waveguide ports. Not fixed: `forward(distributed=True)` on a
  graded mesh (#1279).

### Fixed — folded capacitors stay on their own E edges with smoothing and conformal PEC (#1263)

- Uniform and non-uniform subpixel smoothing now include each folded
  capacitor once, on its declared E component. Uniform `"kottke_pec"`
  uses the same rule before inversion.
- Uniform conformal PEC, with or without smoothing, applies its geometric
  correction to the volume permittivity before adding the capacitor.
  It no longer copies the capacitor onto transverse edges or scales it
  by a conformal weight. Unsupported dual-average combinations still raise.
- Forward Kottke occupancy also keeps each capacitor on its own edge.
  Uniform waveguide S-matrix calls now refuse unsupported lumped RLC
  elements in the device or its reference simulations (#1263).

### BREAKING — the Debye and Lorentz update coefficients are per E component: `DebyeCoeffs` / `LorentzCoeffs` fields became `(x, y, z)` tuples (#1260)

- `init_debye` returns `DebyeCoeffs` whose `ca`, `cb`, `cc` and `beta` are 3-tuples, one grid array per E component (`cc`, `beta` each `(n_poles, nx, ny, nz)`); `alpha` stays one `(n_poles, nx, ny, nz)` array. `init_lorentz` likewise: `ca`, `cb`, `cc`, `c` are 3-tuples, `a`, `b` stay one array.
- Code that reads them indexes the component first: `coeffs.ca[0]` is the Ex coefficient (`coeffs.ca[i, j, k]` no longer works). In a homogeneous region the three components hold the old value bit for bit.
- Code that builds `DebyeCoeffs` / `LorentzCoeffs` by hand must pass the tuples; the update functions refuse a bare grid array with a `TypeError` naming #1260.
- `init_debye` / `init_lorentz` take `periodic=` (the run's per-axis flags) for the edge average.

### Fixed — a Debye or Lorentz material anywhere in a model no longer puts the whole grid back on the one-coefficient-per-cell E update (#1260)

- The dispersive E update now takes ε∞, σ and each pole's Δε per E component as the mean over the edge's four cells, like the plain update since #1210. A half-filled 24 mm PEC cube read its TE(1,0)-to-z mode +1.7 % high at dx = 1 mm once any pole was present (a 1 mm, Δε = 1e-6 Debye cube in a far corner was enough); it now reads the no-pole 5.2162 GHz, and a Debye or Lorentz filling converges at second order to the complex-ε transverse resonance (−2.9e-4 at 1 mm on the TE line alone).
- A lumped port's load or a folded R/C in a dispersive model loads only its own E edge (#1236 on the dispersive lanes); the `UserWarning` that said otherwise is gone.
- On the distributed lanes the combined Debye + Lorentz update uses the single-device coefficients (its Lorentz term was scaled by 1/γ_Lorentz instead of 1/(γ_Lorentz + Σβ)).
- `sim.run(devices=...)` with a Debye, Lorentz or Drude material in a CPML box no longer grows to NaN (it did within ~400 steps); the two-device field now equals one device (#1302).
- Memory: a dispersive model's E coefficients are stored per component on one device, about 2–2.6× the previous coefficient memory (one Debye pole 5 → 13 grid arrays).
- `differentiable_material_fit` on a Debye slab can now stop at τ ≈ 150–163 ps against a 50 ps truth; the gradient is correct and the cause is the loss weighting (#1324).

### Fixed — `SnapshotSpec(interval=m)` records every m-th step, and every recorded sample has a public position and time (#1258, #1259)

- `snapshot=SnapshotSpec(interval=m)` recorded every step whatever `m` said. It now records `n_steps // m` frames, frame
  `k` after step `(k + 1) * m`; the default is still 10, so a script that relied on per-step frames must pass
  `interval=1`. `interval` must be an integer ≥ 1, and with `run(..., checkpoint_segments=K)` it must divide
  `n_steps / K`; other values are refused. No other output moves.
- `Result.snapshot_axes[comp]` (`rfx.SnapshotAxes`) gives each sample's position in metres and each frame's step and time
  (E at `steps * dt`, H at `(steps - 1/2) * dt`); `rfx.snapshot_axes(...)` and `rfx.field_sample_coords(...)` give them
  before a run. `run(until_decay=...)` now records snapshots, and `save_snapshots` / `load_snapshots` carry the axes.
- `stencil_order=4`: `Result.dt` is now the step the solver took (0.857 × `grid.dt`). Every frequency read through it was
  0.857 of the true one (a 10.599 GHz TM110 came out at 9.085 GHz). `ForwardResult.dt` is added.
- At this change only the uniform grid recorded snapshots: the other lanes warned and returned none, and ADI refused one.

### Fixed — on a graded mesh, a port's drive no longer ignores the port's own 50 ohm load, so the absolute field per unit drive no longer changes with the time step (#1256)

- On the graded-mesh lane a wire, lumped or microstrip port drove its edges `1 + sigma_port*dt/(2*eps)` times its
  declared current (2.91 for a 50 ohm port on a 0.5 mm mesh), so absolute fields scaled with the time step. A lumped R
  or C across a driven edge was missed the same way (|S11| = +0.143 dB on a passive board). The drive now includes the
  port's own load, as on the uniform lane.
- Changes: absolute fields, currents and near- and far-field levels per unit drive on the graded lane. S moves by at
  most |ΔS11| 0.025 (0.19 dB, 0.9°), and only where a port's cells differ in material or cell size; an MSL thru moves
  by at most 1.2e-5.

### Added — `run(..., ringdown=RingdownSpec())`: a wire port's S-parameters from a record cut while the structure still rings (#1254)

- A DFT of a record cut while a resonator still rings misses the unrecorded tail, and every S-parameter built from it is
  wrong by that part. `Simulation.run(..., ringdown=rfx.ringdown.RingdownSpec())` identifies the damped oscillations on
  the second half of the record and adds each spectrum's tail in closed form: `Result.ringdown.s_params` has the shape
  and bins of `Result.s_params`, and `Result.ringdown.report` holds the poles and the witness checks; a failed check warns
  and returns no completed S. Every other output is byte-identical to the same run without `ringdown=`.
- On a 12 × 11 × 5 mm cavity filled with εr 2.2 (TM110 at 12.42 GHz, loaded Q about 230), a 2.86 ns record's plain S11
  is 0.94 dB and 15.8° off the 30.5 ns answer; completed, 2.4e-4 dB and 1.5e-3° off.
- First scope: wire ports (`add_port(..., extent=...)`) and a fixed-length record. Other port kinds, TFSF, Kerr media,
  `devices=`, `until_decay=` and a source still on inside the window were refused with the reason.

### Changed — `run(ringdown=...)`: the completed S-matrix is checked against a completion from a window that starts twice as early, so some short records that read ok before now read not ok (#1254)

- `report.ok` is now decided by `WE`: the completion from [T/2, T] against the one from [T/4, T], bar `witness_tol`
  (1e-3 of |S|). The old witness `W2` ([T/2, T] against [T/2, 0.9 T]) is still reported with `RingdownWitness.judged`
  False: on two Q 400 modes 0.1 % apart, `W2` read 0.0024 of the completion error and `WE` 1.01 of it. `WE` is not a strict bound.
  When a source is still on in [T/4, T], `W2` is judged instead and the report says so.
- The completed S is unchanged bit for bit. Some short records that read ok before now read not ok, and the added
  identification costs seconds on records of a few thousand steps and minutes on a 40,000-step record.

### Changed — `forward(distributed=True)` exchanges only the four boundary faces the Yee update reads, and sums the probes once after the time loop (#1252)

- The differentiable multi-device forward now exchanges what `sim.run(devices=...)` does since #1222: Hy and Hz one cell
  to the right, Ey and Ez one cell to the left, one packed transfer each way, and one probe sum after the loop. For two
  devices that is 2 collectives per step in the forward loop and 2 in the reverse loop, instead of 13 each.
- Probe traces are bit-identical to the full exchange; permittivity, conductivity and occupancy gradients agree with it
  within 3.5 float32 ULP of each gradient's peak.

### Added — `forward(distributed=True)` runs across several processes (nodes) and takes its design variables as x-sharded arrays, so a gradient needs no whole-domain copy of them (#1247)

- The differentiable multi-device forward now runs on a device mesh that spans processes (one process per GPU on
  several nodes); it ran in one process only.
- `eps_override`, `sigma_override` and `pec_occupancy_override` may be jax.Arrays sharded along x with the layout from
  `Simulation.distributed_override_layout(devices)`, and `jax.grad` returns the gradient in that layout.
  `Simulation.shard_distributed_override(...)` places a local array in it. A local override is still accepted in one
  process and refused, with the layout named, across processes.
- Two processes give the same probe trace and gradients as one process, bit for bit; the local-override path is unchanged.

### Fixed — a lumped inductor no longer carries a spurious series resistance ω²LΔt: a 2 nH on 1 mm cells read 9.5 Ω at 8 GHz (Q ≈ 10) and now reads lossless (#1245)

- A parallel-topology inductance, and a pure L under either topology, was applied half a step late, adding a series
  resistance of about ω²LΔt (0.61 Ω at 2 GHz, 9.5 Ω at 8 GHz for 2 nH on 1 mm cells). Tanks and matching networks
  built from lumped L came out damped.
- The inductor is now solved with its edge field in one time-centred step: lossless, reactance +0.08 % at 8 GHz on
  1 mm cells. Parallel R and C and series elements are unchanged, bit for bit.
- Two elements that each carry their own solve (a parallel element with L, or a series element with two or more
  components) on the same edge are now refused, naming both; such a pair gained energy. Combine them into one element
  or place them on different edges.

### Fixed — a multi-device run dropped lumped RLC elements, MSL ports and subgrid refinements without a word; it now refuses them (#1239, #1241)

- `sim.run(devices=[...])` and both distributed runners solved the structure as if every
  `add_lumped_rlc(...)` element, `add_msl_port(...)` and `add_refinement(...)` were absent.
  On a 12 mm PEC box, a 10 Ω element that lowers the probe peak by 43 % on one device left
  the multi-device peak 76 % above it; a microstrip fed only by its MSL port read zero.
- They now raise `NotImplementedError` naming the feature; remove it or run on one device.
- A direct call to either distributed runner also refuses DFT plane probes, as
  `sim.run(devices=...)` already did.

### Fixed — a lumped port's load or a folded R / C loaded all three E edges at its node; it now loads its own edge only (#1236)

- A port load or folded R/C on one Yee edge was also added to the other two edges at its node. A centre-fed half-wave
  dipole read its resonance +0.34 % high at λ/43 and Zin 12–28 % off at 3.5–4 GHz; a lone 50 Ω port in free space read
  Re Zin ≈ 15–17 Ω instead of the 0.3–1.6 Ω it radiates. Both now follow the element on its own edge.
- Nothing moves where the node carries no transverse field (a patch fed across its substrate). An MSL line moves a
  little through its edge fringing: the tutorial thru line by up to |ΔS| = 2.8e-3.
- `stamp_lumped_sigma` / `stamp_lumped_eps` take the element's component as a fourth argument, and
  `MaterialArrays.sigma_lumped` / `eps_r_lumped` are per-component. With a Debye/Lorentz material in the model the old
  rule still applies, with a warning (`docs/guides/known_limitations.md`).
- A lossless cavity fed by a port now rings longer, so a record that settled before may not.

### Fixed — a PEC or PMC wall beside the absorber is honoured on a mesh split across devices (#1235)

- On `run(devices=N)` (uniform mesh) the absorber was built on all six faces whatever the boundary declared. A PEC or PMC wall,
  such as a ground plane or a half-model symmetry plane, then had an absorber in front of it, and next to the wall the field
  differed from the one-device run by about its own peak. On `forward(distributed=True)` (non-uniform mesh) a PMC wall had the same
  defect. Both multi-device paths now take every face's absorber from the one-device builder. Each PEC or PMC face then agrees
  with one device to within 1e-4 of the peak, and to 1e-5 or better over the test's 240 steps.
- The uniform multi-device path also builds the requested per-face absorber depth. The non-uniform lane still builds one depth on
  every face (#1346).

### Fixed — the plane-wave source's own absorbers sample H at the Yee half cell (#1234)

- A TF/SF plane wave is built on an auxiliary 1-D line (normal incidence) or 2-D grid (oblique incidence), each ended by its own absorber.
  Those absorbers still read the magnetic profile at the electric nodes, the defect #1012 fixed in the main absorber, so part of the
  outgoing auxiliary wave came back into the domain as a spurious second incident wave. They now sample H at the half cell.
- Normal incidence: the 1-D line goes back from 200 to 20 cells, and its measured return falls from −84 dB at 2 GHz to a worst of −112 dB
  over 2–30 GHz. Oblique incidence at 30°: the defect had returned about −32 dB; the half-cell absorbers now pass a −79 dB bound.
  The auxiliary-return readings at 70–82° improve by 8–17 dB, but at grazing angles that instrument is not yet understood (#1371).
- How much a user's S-parameter or RCS moves depends on the model: a recorded 20° oblique RCS moved from 0.40 to 0.07 dB off its
  physical-optics reference. The public ADI solver is unchanged.

### Fixed — a thin-conductor sheet that reaches an absorbing face continues into it whatever shape it was drawn with (#1231)

- Since #1178 a conductor that reaches an absorbing face continues through the absorber, so a guide or a ground plane does not
  end in an open stub inside the CPML. A sheet drawn as a Box was continued; the same sheet drawn as another shape on the same
  cells stopped at the face, and a Leontovich parallel-plate guide read α = 0.680 Np/m instead of 0.750 depending only on how its
  plates were drawn. A PEC or surface-impedance sheet that runs into an absorbing face now continues along its own plane however it
  was drawn, and on the default lanes both drawings give identical fields. A sheet that only touches the face, and a volumetric
  shape that cannot be continued, still stop there with the warning.
- The Leontovich oracle's pins move to the plates that #1178 already continued and to #1012's absorber: α 0.698 → 0.750 Np/m,
  guide-fit √σ ratio 0.609 → 0.597. The free-standing sheet still gives 0.50, so that guide's √σ gate stays marked (non-strict).

### Fixed — `forward(distributed=True)` kept its whole-domain setup arrays on the first device for the whole run, so that device filled up about 3× before the others (#1227)

- The multi-device forward kept whole-domain setup arrays on the first device during the time loop: on two devices it
  held 232 B per global cell against 68 on the second (284 against 68 under `jax.grad`). Inputs are now placed slab by
  slab and released: 73 B against 69 (118 against 114 under `jax.grad`). The caller's own `eps_override` stays whole.
- Probe values and permittivity gradients are bit-identical to before.

### Fixed — a gradient step on a board fed by a wire port, or by any loaded port on a graded mesh, can be compiled once: `jax.jit(jax.value_and_grad(...))` over `forward()` now traces, and `rfx.optimize(jit=True)` compiles once per call instead of on every iteration (#1225)

- A jitted `jax.value_and_grad` over `forward()` failed while tracing on a model with a wire port and a conductor, and on
  a graded-mesh model with a wire or lumped port. It now traces; every other model traces as before.
- `rfx.optimize(..., jit=True)` compiles the step once per call. The default stays eager, because an objective that
  reads a traced value on the host (a model with an MSL port) cannot run under `jax.jit`.
- A plain `forward()` or `run()` is unchanged bit for bit; a jitted step agrees with it to float32 rounding.

### Added — each face's declared kind and plane, and a contract measuring where every entry point actually solves it (#1223)

- `Simulation.boundary_model()` reports, per face, the declared kind (electric wall, magnetic wall, absorber, periodic), where it came from, and the plane where its wall or absorber backing should sit. No kernel reads it yet, so nothing a simulation returns changes.
- A CPU contract records, for every entry point, where each declared face is solved. Each present departure is a strict expected failure naming the campaign step that removes it (#1221): the magnetic wall half a cell inside its face, the periodic axis one cell long, `forward()` with no electric wall behind its absorbers, the distributed and ADI lanes putting an electric operation on a magnetic face.

### Changed — `sim.run(devices=...)` exchanges only the four boundary faces the Yee update reads, and sums the probes once after the time loop (#1222)

- The E update reads only Hy and Hz from the left neighbour and the H update only Ey and Ez from the right one, so each
  step now sends those two pairs, one packed transfer each way: for two devices 4 face transfers and 2 collectives per
  step instead of 24 and 13. Probe samples stay on their device and are summed once after the loop.
- Time loop per step: 3.4–4.0× faster at 10.8 M cells and 2.7–3.4× at 324 M cells on two RTX 4090 nodes; 6 % faster
  inside one node (three A6000).
- Forward values are bit-identical to the full exchange on JAX 0.10.2 and 0.6.2, and on GPU for the two models measured.
  On JAX 0.4.33 (CPU) some models move by 1–2 float32 ULP; gradients through a traced source amplitude move by 1–2 float32 steps.
- `forward(distributed=True)` gets the same exchange in #1252.

### Added — a periodic axis on the graded mesh, in run() and forward() on one device (#1221)

- `BoundarySpec(x="periodic", ...)` on a graded mesh now runs instead of being
  refused: N cells span exactly the declared period and the fields wrap across
  it as on the uniform mesh. A 24 mm ring at 1 mm cells resonates at
  12.466451 GHz against the Yee value 12.466452 GHz, as on the uniform mesh.
- A periodic axis keeps a constant cell size. Refused with a message: a graded
  profile along it or one that does not span the period, a plane wave or
  `interface_eps='dual_average'` with a periodic axis on the graded mesh, Bloch
  phases there, and `extract_s_matrix`/`extract_s_matrix_wire` on a periodic
  grid (they solved six PEC walls). Multi-device, subgridded and ADI runs refuse.

### BREAKING — a waveguide port or a plane wave no longer changes the boundary you declared without saying so (#1221)

- Rectangular guide filled by a waveguide port, uniform mesh: `boundary` not passed → the side
  faces are conducting walls, with one warning (results unchanged). `boundary='cpml'` on the
  side faces now raises: declare e.g. `boundary={'x': 'cpml', 'y': 'pec', 'z': 'pec'}`.
- Same guide on a graded mesh: `boundary` not passed now raises (it solved a structure with
  absorbing side faces: |S21| above 0 dB). Declare the side walls as above; a declared
  absorber keeps the open cross-section.
- Plane wave (`add_tfsf_source`, uniform mesh): the side faces are solved periodic, pads
  included, and preflight now says so. A structure that is not uniform across those faces
  (a finite scatterer, a lumped element) now raises, also with `skip_preflight=True`:
  declare `periodic` side faces for an array, or use `closed_box=True` for one object.

### Changed — one boundary-aware E-update curl (#1221)

- No result changes: every field, S-parameter and gradient is bit-identical.
  Every single-device E update on uniform and graded meshes now reads H
  through one boundary-aware curl, so the coming magnetic-wall fix (a PMC
  face solved on its declared plane, not half a cell inside) reaches every path.

### Fixed — a periodic axis the user declares repeats every L, not L + dx (#1221 B2)

- A declared periodic axis kept the extra fence-post node meant for walls, so it repeated every L + dx. A 24 mm periodic ring resonated
  4.2 % low at dx = 1 mm, and a 10 mm `RISUnitCell` was a 10.5 mm cell. It now has L/dx cells: the ring is within 0.19 % of c/L at 1 mm
  and converges at second order, and the RIS cell is 10 mm. Applies to `BoundarySpec` periodic faces, Floquet at 0°, `RISUnitCell`, 2-D in-plane axes.
- A point at L maps to 0; a sheet or plane at L is the plane at 0. A material body or sheet drawn past L or across it fills every periodic
  image, including with subpixel smoothing and conformal PEC. A port, wire or monitor extent may end at L but not cross it.
- An explicit dx that does not divide L is refused with the nearest dividing dx. An automatic dx is snapped to divide L, and also the
  PEC/PMC-closed axes when that refines dx by at most 25 %; otherwise the warning names every wall that moves and its realized length.
- Unchanged: the transverse wrap a TF/SF source imposes without a declared periodic axis, and every non-periodic model.

### Fixed — magnetic-plane source advisory describes solver and mesh differences (#1219)

- Correct the tangential-E source advisory for the single-device Yee half-cell
  magnetic wall: a line drawn entirely in the plane can carry a wave, while nothing
  launched there reaches the volume, including a half-line cut along its centre.
  Explain that ADI solves the face as an electric wall, and that distributed
  lanes short the plane without absorbing faces or absorb next to it with
  absorbing faces (a source one cell off reaches the volume 65–75 dB low).
  Document these limits and advise a single-device Yee run for a magnetic wall.
  Use the face-adjacent cell on every graded axis for
  the placement tolerance and source offset in physical units. No effect on
  simulation results.

### BREAKING — the coaxial line lanes absorb on all three axes, so an open end is passive and every coaxial S moves slightly (#1218)

- `compute_coaxial_line_reflection` and `compute_coaxial_two_port` hand the runner
  `cpml_axes="xyz"`, the new default and the only value accepted; `cpml_axes="z"`
  raises `ValueError`. With absorbers on z only the line sat in a closed metal can,
  and an open end read |S11| above 1 that grew with the record (1.0185 at 12 line
  traversals, 1.0461 at 24, 9 annulus cells); it now reads at most 1.0000 at both.
- A face with no CPML thickness, or a line whose realized outer wall comes within
  one whole cell of a lateral absorber, is refused rather than run.
- Migration: drop `cpml_axes="z"`. Results computed before this change came from
  the closed can and do not reproduce.

### Changed — `forward(distributed=True)` passes the material arrays to its time loop as arguments, so no device keeps whole-domain compiled copies of them (#1217)

- On the non-uniform mesh, the multi-device forward kept every material, PEC, occupancy, Debye/Lorentz and CPML array as a
  whole-domain compiled constant on every device (10 to 14 copies for a model with all of them). They are now passed in,
  as `sim.run(devices=...)` does since #1211.
- Values of a model whose permittivity varies are bit-identical on a plain call; a uniform vacuum box, and calls under
  `jax.jvp` or `vmap` on JAX 0.6.2 and 0.4.33, can move by 1–4 float32 ULP. Permittivity gradients are bit-identical on
  JAX 0.10.2 and 0.4.33 and move by at most 2.2e-7 of their peak on 0.6.2.

### Added — a design box can carry one conductivity per E component, so a design sheet is a sheet and not a one-cell slab (#1216)

- `DesignBoxSpec.sigma` and `forward(design_sigma_override=)` also take a 3-tuple `(sigma_x, sigma_y, sigma_z)` of
  box-shaped arrays. A sheet declared as one design conductivity came out a lossy slab one cell thick; with in-plane
  conductivity only, a 6 × 5 mm patch drawn as a 1e5 S/m sheet matches the same patch drawn as PEC within 0.0025 % in
  resonance and 0.019 dB in |S11| over 10–13 GHz. `(s, s, s)` reproduces the single-array run bit for bit.
- `Result.wire_port_sparams` is filled on the graded-mesh lane too (the per-port `(v, i, v_inc, v_port)` accumulators),
  so absorbed power can be computed there; `forward()` returns it as well.
- `forward(design_box=...)` no longer refuses a design box on the plane of a wire port's far terminal, so the patch
  metal of a via-fed patch can be a design region.

### Fixed — a dispersive model split across devices no longer builds the whole domain's Debye/Lorentz arrays on the first device; Kerr materials are refused on that lane instead of running linear (#1214)

- `sim.run(devices=...)` computed the Debye/Lorentz coefficient and polarization-state arrays
  for the whole domain on the first device of every process, then cut and shipped them. With
  one Debye and one Lorentz pole that is about twenty per-cell arrays, so on three A6000 a
  96 M-cell model peaked at 21 GB on the first GPU against 6.9 GB on the others. Each device
  now computes its own slab's coefficients from its slab of the material and mask arrays and
  allocates its own zero state; physical-boundary ghost values are unchanged. Measured on the
  same three A6000: 8.3 / 7.0 / 7.8 GB. Results are bit-identical.
- The multi-device lane dropped a material's Kerr `chi3` without a warning and ran it as
  linear: a χ³ = 1e-2 block gave the same probe trace as χ³ = 0, about 17 % away from the
  single-device run. `sim.run(devices=...)` and both distributed runners now refuse Kerr
  materials with `NotImplementedError`.

### BREAKING — the single-plane coaxial S-matrix lane is removed, with the geometry helper and termination builders only it used (#1212)

- Removed: `Simulation.compute_coaxial_s_matrix(...)` and `CoaxialSMatrixResult` (deprecated, removal announced for
  v2.0; it read |S11| > 1 on a lossless short), `Simulation.add_coaxial_matched_load`,
  `add_coaxial_open_termination`, `add_coaxial_pec_end_cap`, and from `rfx.sources`: `setup_coaxial_port`,
  `add_coaxial_matched_termination`, `add_coaxial_open_termination`, `add_coaxial_pec_end_cap`,
  `make_coaxial_port_source`.
- Use instead: `compute_coaxial_line_reflection(termination="short" | "open" | "matched", dut_impedance=...)` for a
  one-port reflection, `compute_coaxial_two_port(...)` for a through line, or `compute_s_matrix(lane=...)`; each takes
  exactly one `add_coaxial_port(...)`.
- `preflight_sparameters(calculator="coaxial")` now refuses everything the remaining lanes refuse and lists each failed
  requirement. A design document with a coaxial termination entry is refused with `UnsupportedDesignFeature`.

### Changed — one-process multi-device runs pass the material arrays to the time loop as arguments, so no GPU keeps whole-domain compiled copies of them (#1211)

- With one process driving several GPUs, the compiler kept every non-uniform material,
  PEC-mask, dispersion and CPML array as a whole-domain constant on every GPU. A model with a
  lossy substrate, a PEC block and Debye/Lorentz blocks crashed on three A6000 GPUs before the
  time loop started; it now runs.
- Models whose permittivity varies anywhere give results unchanged bit for bit. A model with a
  uniform permittivity (an empty box) can move by float32 rounding, at most 4.4e-7 of the
  probe-trace peak, and may use more compiled scratch memory.
- The single-device path (`sim.run()` without `devices=`) is unchanged.

### Fixed — a Yee E component takes the mean of its four incident cells' ε and σ, so a volume conductor's plus faces sit where they were drawn (#1210)

- Each E component now uses the mean of ε_r and σ over the four cells that share its edge (`rfx.core.yee.edge_averaged_materials`;
  `precompute_coeffs` gains `periodic=`). A volume conductivity (`add_material(sigma=…)` below the PEC threshold,
  `sigma_override`, `design_sigma_override`) was one cell thin on its plus faces: a 6 mm σ = 1e5 S/m slab in a 24 mm PEC cube
  read 10.0585 GHz (3.3 % low), now 10.4051 GHz (analytic 10.4095). Homogeneous regions are bit-identical. A dielectric
  interface is now second order: a half-filled ε_r = 4 cavity mode (5.2177 GHz) reads 5.2162 / 5.2174 GHz at 1 / 0.5 mm (5.3069 / 5.2631 before).
- Lumped loads stay at their own cell (`MaterialArrays.sigma_lumped` / `eps_r_lumped`). Source and port drives use the
  per-component coefficient, so an absolute field, power or gain from a source on a dielectric step changes (0.556× the
  declared current was injected on an ε 1 / 9 step); |S11| does not. The design box works in per-edge values and refuses a
  box flush against the absorber, a source, a sheet or a periodic face. The multi-device lane got the rule in #1326; ADI,
  dispersive updates, UPML and the sheet operator were left out of this change.

### Fixed — preflight checks read the cell at their own site, not the boundary cell (#1209)

- On a graded mesh, preflight checks judged the wrong place because they read the boundary cell: the port-on-reflector
  tolerance, the CPML thickness advisories, the absorber proximity band, the MSL standoff checks and the compliant
  `n_probe_offset` interval. They now read the cells where they look; on a uniform mesh the report is byte-unchanged.
- The probe distance quoted for an explicit MSL offset was wrong on a graded runway: on a 254 µm board whose runway ramps
  to 127 µm, offset 4 read 812.8 µm where the grid realizes 622.8 µm. A standoff that crosses a grading ramp is refused.
- On a runway finer than the boundary cell, the automatic `n_probe_offset` falls short of the 5·h_sub standoff (635 µm
  against 1.270 mm on a 127 µm runway); the advisory now names an explicit offset. The automatic choice is unchanged.
- A mesh graded only along x or y now gets the non-uniform checks (they ran only when a z profile was given), and
  `nonuniform_tfsf` warns whenever the TFSF axis is graded: a +x line graded 1 / 0.5 / 1 mm with no scatterer put 0.6 of
  the total-field peak outside the box. The runner is unchanged.

### Fixed — a multi-device run no longer keeps the whole domain on the first device of every process through time stepping (#1208)

- `sim.run(devices=...)` kept the whole domain staged on the first device of every process
  for the whole run. On two RTX 4090 nodes that cost 169–173 bytes per cell on each GPU,
  against 98 on one 4090, so a split model ran out of memory before a single GPU did.
- During time stepping each device now holds only its own slab. Setup still rasterizes the
  whole domain once per process.
- On two RTX 4090 nodes a 324 M-cell PEC box now runs at 11.7 GB per GPU (36 bytes per cell).
  Before, it ran out of memory there and on one 4090.
- Results are unchanged bit for bit.

### Added — a 50 ohm wire port runs on a mesh that is a JAX tracer, so `jax.grad` of S11 reaches a patch edge (#1207)

- A wire port and a single-cell lumped port on a traced `dx_profile` raised `TracerArrayConversionError`; they now follow
  the traced mesh, so the resonance read from S11 can be differentiated with respect to a node-pinned conductor (#1199).
  Concrete meshes give the same numbers as before, bit for bit.
- `Simulation(dt=..., dt_min_cell=...)` (and `make_nonuniform_grid` / `build_nonuniform_grid`) pin one time step across a
  family of deformed meshes, so a sweep does not change its step as the smallest cell changes. A pin above the Courant
  limit of the realized cells is refused, never clipped.
- A coordinate that names one node on the nominal mesh and another on the traced mesh is refused by name instead of
  placing a source, probe or port elsewhere than the concrete run does.

### Fixed — uniform-grid distributed runs return full results across JAX processes (#1202)

- A uniform-grid `sim.run(devices=...)` whose devices span more than one JAX process
  crashed with "Closing over jax.Array that spans non-addressable devices". It now runs and
  returns the final fields and probe traces on every process.
- Those results are host arrays, so a multi-process result is not differentiable through them.
- A job that meshes only its own local devices keeps the single-process path; its results
  are unchanged bit for bit.
- Non-uniform grids are refused with `NotImplementedError` when the mesh spans processes.

### Added — `Simulation.add_pinned_sheet`: a conductor named by node lines, so a moving mesh can be a design variable (#1199)

- `sim.add_pinned_sheet(plane_index=k, i_range=(i_lo, i_hi), j_range=(j_lo, j_hi))` declares a thin PEC sheet by interior
  node index instead of in metres. The conductor stays on the same node lines on every mesh, so a patch's length can be
  moved by stretching the cells between its edges, and `jax.grad` of a probe observable with respect to a `dx_profile` /
  `dy_profile` / `dz_profile` deformation runs end to end (it matches a central difference with an error falling as h²).
- A range spanning a single node line is refused. A sheet declared in metres on a traced mesh is still refused.
- New public names: `Simulation.add_pinned_sheet`, `rfx.materials.thin_conductor.PinnedSheet`, `pinned_sheet_spec`,
  `pinned_sheet_realized` (the realized plane and edges in metres) and `rfx.boundaries.pec.SheetSpec.from_node_ranges`.

### Fixed — the occupancy-to-tensor builder of the Kottke PEC lane put the conductor one cell past the occupancy; a binary PEC slab now leaves a cavity's TM110 where it is (#1197)

- On the `RFX_PEC_OCC_KOTTKE=1` lane behind `pec_occupancy_override`, the first air cell beyond a conductor was made
  conductor too. A 24 mm PEC cube with a binary PEC slab read TM110 at 8.5266 GHz (−3.5 %; analytic 8.833); with the slab
  edge at a cell centre 8.3228 GHz (−5.8 %). It now reads 8.8305 GHz, the same as `apply_pec_occupancy`.
- Fractional occupancy on this lane is a lossless interpolation, exact at 0 and 1; it still shifts a mode (−3.6 % with the
  edge at a cell centre).

### Fixed — `forward()` on a closed PEC box applies the walls; it had been solving an open box while `run()` solved the cavity (#1193)

- With `boundary="pec"` and no absorber, `forward()` applied no PEC walls and solved an open box: a 24 mm cube
  resonated at 5.091 GHz through `forward()`, against 8.831 GHz (TM110) analytically and through `run()`. The walls
  are now every non-periodic axis, as `run()` defaults, and both entry points give the cavity's resonance.
- A gradient taken through `forward()` on a closed cavity before this fix was the gradient of an open box.
  Comparisons between two `forward()` formulations were unaffected; comparisons against `run()` or an analytic
  cavity were not.
- Absorber-free `BoundarySpec` boxes already carried their walls and are unchanged.

### Fixed — a non-uniform run can be traced as a whole; `init_cpml` no longer concretizes a jnp cell size under the trace (#1188)

- `jax.jit`, `jax.make_jaxpr` and the saved-residual inspector on a graded-mesh
  `forward()` raised `ConcretizationTypeError` at `_get_axis_cell_sizes`: it did
  `float(dz_arr[0])` on a concrete jnp array, and indexing a jnp array under a
  trace yields a tracer. Eager `jax.grad` never wrapped the setup, so it worked
  and nobody saw the gap. The concrete array is now read on the host first
  (`np.asarray`); the traced-`dz` design path is unchanged. Pinned by
  `tests/unit/nonuniform/test_nu_lane_traceable.py`: the lane traces and the
  jitted gradient equals the eager one elementwise to 3e-7 (the test's
  `rtol=1e-6`, 25×23×27 graded box).

### Added — a record-length witness for gradients, the companion to the −40 dB settling witness for values (#1186, #1181)

- `rfx.gradient_record_length_witness(objective, params, n_steps, *, tol, factor=2.0)` differentiates the objective at
  `n_steps` and at `ceil(factor * n_steps)` and reports, per frequency bin, the relative change of the gradient and the
  cosine between the two, with both records' settling levels. A resonance still ringing at the record's end enters a
  derivative magnified by the record length: on a grounded-slab patch a record that passes the −40 dB settling rule gives
  |S11|² within 0.99 % and `d ln|S11|²/d ln εr` out by 9.7–23 %.
- Complex observables are compared as complex sensitivities; parameters must be real. `tol` is required: the bar depends
  on the structure's Q and the gradient's use (the docstring carries a measured sweep).

### Changed — distributed entries require integer exchange_interval=1 (#1185)

- Public `run()` and both distributed runners raise `ValueError` for other exchange intervals; use `exchange_interval=1`.

### Added — the design-box gradient tape now reaches the graded mesh and a traced PEC occupancy (#1183)

- `forward(design_box=..., design_eps_override=...)` runs on a graded mesh with the same box-sized reverse-mode tape as
  on a uniform one: on 25×25×25 cells over 200 steps with a 4×4×4 box, saved residuals 124.44 MB → 1.06 MB and
  `value_and_grad` 178 ms → 104 ms.
- `forward(design_box=..., design_occupancy_override=...)` differentiates a relaxed-conductor occupancy in one box, for
  metal-shape design: 23.22 MB → 0.70 MB on 23×21×19 cells over 200 steps. It composes with a static `pec_occupancy_override`.
- Both give the whole-grid gradient (float64 agreement 1.3e-15 and 5.3e-16). New: `design_occupancy` on
  `rfx.simulation.run`; `design_box` on `run_nonuniform_path`, `run_nonuniform` and `run_nonuniform_until_decay`.
- Refused rather than dropped: on the graded mesh a waveguide port, an MSL port and `until_decay`; for the occupancy box a
  graded mesh, multi-device runs, a periodic axis, a design permittivity in the same call, a box over a port cell or its neighbours,
  and the Kottke occupancy lane (`RFX_PEC_OCC_KOTTKE=1`).

### Fixed — the paper's microstrip stub-notch example roots its stub at the edge the trace sheet realizes, so the stub is connected to the line again (#1182)

- `validation/tmtt_paper/msl_stub_notch_tuning.py` rooted its stub at the drawn trace edge, one cell beyond the edge
  the trace realizes, so a 127 µm slot cut the stub off and there was no notch. The root now follows the realized
  trace, and build-time checks refuse a slot or an overlap.
- With the fix the example tunes to a notch again: about −50 dB at a stub length near 7.5 mm, and −37 dB at 6.03 GHz
  from the production extractor.

### Added — a design region's permittivity is differentiable without putting the whole grid on the AD tape (#1179)

- `Simulation.forward(design_box=..., design_eps_override=...)` takes the permittivity of one static box (in metres)
  instead of a whole-grid `eps_override`, so reverse-mode AD stores box-sized arrays per step: 3.2 MB against 745.1 MB on
  a 37×37×29 grid over 400 steps, with no recomputation. Pass `checkpoint=False` with it; the default remat hides most of it.
- The gradient equals the `eps_override` gradient (8e-16 relative in float64). `design_sigma_override=` does the same
  for conductivity.
- What the box does not carry raises instead of returning a zero gradient: non-uniform mesh, `distributed=True`,
  `solver='adi'`, `boundary='upml'`, dispersion, Kerr, subpixel or anisotropic permittivity, `pec_occupancy_override`,
  `stencil_order=4`, the Bloch path, other overrides, and a box in the CPML or holding a source, port, RLC or sheet cell.

### Fixed — a far-field box that does not enclose the plane-wave injection region is refused instead of returning a wrong cross-section (#1176)

- A Huygens box with a face on or inside a total-field/scattered-field injection region ran with no warning and returned
  a wrong cross-section: on an 18 mm εr = 4 cube at 9–11 GHz, +20.8 dB with a face on the injection plane, +6.1 dB with a
  face one cell inside, and 1.94e-3 m² of backscatter from an empty domain for a box wholly inside.
- Both runners and `compute_rcs` now refuse such a box before the time loop, naming the face, its index and where to move
  it. `compute_rcs(ntff_offset=0)` and oblique runs with `ntff_offset >= tfsf_margin - 1` are refused; their earlier
  results were wrong. The normal-incidence source's y and z faces are not checked (its slab is infinite there).

### Removed — the MSL thru-line phase cross-validation case (#1175)

- `validation/crossval/20_msl_phase_referee.py` (the microstrip thru line's `angle(S21)` against openEMS) and its run
  records are removed. Nothing loads it any more, and no reported number changes.

### Changed — the public documentation moves to the 2.0 workflow layout (#1171)

- Guide pages now live under start/, model/, check/, run/, measure/, evidence/, design/, support/ and
  project/; an error message that pointed at the old memory guide path names the new one.

### Fixed — docstrings that described removed scripts or older behaviour now describe the current code (#1171)

- `rfx.optimize(jit=True)`: a wire port with a conductor and a traced
  `dz_profile` does not trace under jit (stated; behaviour unchanged).
- `add_current_moment_monitor`, `export_geometry_sdf`, the oblique Fresnel
  helpers, `run_distributed` and the waveguide S-matrix's graded checkpoint
  option now state what the code refuses or returns. No computed result changes.

### Removed — the coax thru-line cross-validation case (#1170)

- `validation/crossval/21_coax_two_port_referee.py`, its records and its header
  test are gone: a coax line has closed-form Z0 and β, and the coax lane is
  deferred. The frozen openEMS coax data under `tests/fixtures/coax_broad_e4/`
  and the tests that read it stay.
- The default coax two-port fixture's realized mesh (grid (55, 55, 194),
  dx = λ_min/20, 16 CPML cells) is now pinned in
  `tests/unit/sparams/test_coax_two_port_smatrix.py`.
- `validation/crossval/_issue812_phase_identity/regate_evidence.json` stays for the
  MSL thru-line phase case but has no producer any more; a dated line inside it
  says so. One docstring in `rfx/api/_spec.py` changes. Everything removed is at
  commit `3883a836`.

### BREAKING — the coaxial lanes realize the pin and the outer conductor as PEC edges, and the wall sits at the declared outer radius (#1169)

- **Every coaxial S-parameter a user has seen moves.** `stamp_coaxial_line` no longer writes `sigma = PEC_SIGMA` into the pin and the outer conductor; it returns those cells and each lane realizes them through `realized_pec_edge_masks`. `rfx/core/yee.py` applies `sigma` to the three E components co-indexed with a node, so a stamped conductor cell damped only its three plus-side edges while the edges entering it from the minus side stayed live on the neighbouring dielectric node. That one-sided wall carried extra inductance and its rasterized ring leaked at the corner contacts. Measured on the 60 mm two-port board at 4 annulus cells: the fitted phase constant sat 18.7 % above `omega sqrt(eps_r)/c` and 12 % of the column power was missing.
- **The wall's inner face is now the declared outer radius `b`**, with the wall growing outward from there. It was `b - min(dz, (b-a)/2)`, so the dielectric annulus — and with it the line's own characteristic impedance — moved with the mesh: `Z_TEM` on the realized radii ran 40.7 to 45.3 ohm across a 4-to-9-annulus-cell ladder against a declared 48.59. A cell-size ladder over that geometry refined the LINE as well as the grid. `stamp_coaxial_line` now raises rather than silently opening when the wall rasterizes to no cell.
- **The wall is kept out of the absorber.** Its thickness is the smaller of 1 mm and the clearance from the line to the nearest absorbing pad less one cell, and a line with less than one cell of room now raises a `ValueError` naming the pad, the clearance and how many cells are left. A conductor standing inside a CPML pad is unstable and the run ends in NaN; neither preflight check for metal in an absorber can see this wall, because both walk the registered geometry and this one is stamped. An explicitly passed `shell_thickness_m` is clamped the same way — the argument asks for a thickness, it does not override the board. On the coaxial lanes' own boards the clamp never binds and the realized conductor edges are unchanged.
- **The TEM source injects over the annulus the stamper built.** `build_coaxial_tem_plane_source_specs` takes `shell_inner_radius`, defaulting to `port.outer_radius`; it used to recompute the wall formula itself. The stamper's dielectric annulus, the source's injection annulus and the V/I extractor's radial line integral are now the same `[a, b]` — before this change the extractor already integrated to `b` while the other two stopped one cell short.
- **API shape.** `stamp_coaxial_line` returns `(materials, shell_inner_radius, pec_cell_mask)` and `stamp_coaxial_short_plane` returns `(materials, pec_cell_mask)`; `stamp_coaxial_annular_resistor` takes `pec_cell_mask=` instead of testing `sigma >= PEC_SIGMA/2` for which cells to skip. A caller that inspected `materials.sigma` to find a coaxial conductor will no longer find it there.
- **Not changed:** finite conductivity everywhere it was already used — the annular feed resistors, the resistive loads and the dielectric fill. The deprecated `compute_coaxial_s_matrix` and its `add_coaxial_*` termination helpers still stamp `sigma` and still use the old wall radius, so that lane's numbers do not move.

### Changed — the WR-90 inductive iris is an analytic test now, not a cross-validation case (#1168)

- `tests/oracle/test_wr90_inductive_iris_mode_matching.py` compares rfx's |S11| of a
  thick symmetric inductive iris (aperture 12.192 mm, 1.524 mm thick) with a TE_n0
  mode-matching reference on every PR: at dx = a/30 rfx reads 0.015–0.025 above the
  reference over 8.2–12.4 GHz (0.15–0.38 dB), gate 0.04. The lattice's iris is checked
  against the drawn one before the solve.
- `validation/crossval/18_wr90_iris_modematch.py`, its records and its gate test are
  removed. Not kept from it: the fine-mesh (a/60) and Richardson gates — the analytic
  test is a single-mesh regression check, not an accuracy verdict.
- Two docstrings in `rfx/geometry/csg.py` change; no behaviour does. Everything
  removed is at commit `e367e7bf`.

### Removed — two cross-validation cases: the WR-90 waveguide port and the five-iris band-pass filter (#1165)

- `validation/crossval/11_waveguide_port_wr90.py` (empty guide, PEC short, dielectric slab)
  and `19_wr90_iris_filter_aghanim.py` are gone with their records and the
  diagnostics that ran them. The waveguide port stays compared with its closed
  forms by `tests/oracle/test_waveguide_port_validation_battery.py` and
  `tests/unit/sparams/test_waveguide_twoport_contract_v1.py`; the frozen Meep /
  openEMS / Palace records under `tests/fixtures/waveguide_broad_e5/` stay.
- A multi-iris waveguide filter is no longer compared with anything. The single
  inductive iris still is (`validation/crossval/18_wr90_iris_modematch.py`).
- The repository no longer ships a job that runs an external solver
  (`scripts/vessl_crossval_external.yaml` is removed).
- Under `rfx/` one comment changes. Everything removed is at commit `df7ea62c`.

### Fixed — a magnetic-wall face is no longer shorted by an axis-wide PEC wall on the uniform and graded-mesh lanes (#1164, #1194)

- A port on the node plane of a PMC face read |S11| = 1.000 for every load: the axis-wide PEC wall zeroed its
  tangential field, and the open end became a short. `run()` and `forward()` now read the load's reflection (0.334
  against the closed form 1/3 at 1 GHz on a one-cell parallel-plate line with magnetic side walls).
- Walls are decided per face from the grid's boundary declaration: a periodic face is no wall, a magnetic face is
  never an electric one, a declared PEC face is one, and any other face is PEC-backed unless the `pec_axes` string
  withholds that default for its axis.
- A closed 2-D TMz box spelled as an all-PEC `BoundarySpec` no longer returns a zero field; it runs as
  `boundary="pec"` does.
- Not covered: `vmap_material_sweep`, the ADI solver, the subgridded runner and the graded multi-device lane refuse a
  magnetic face.

### Fixed — a series R+C, R+L or R+L+C lumped element realized about 215 ohm less resistance than declared, and below that it drove the run to NaN (#1163)

- `add_lumped_rlc(..., topology="series")` with two or more of R, L, C subtracted the edge's own impedance (about
  215 ohm in a vacuum cell) from R: a series 300 ohm + 1 pF read 84.7 ohm + 1/(jωC), and below about 215 ohm the
  element was a negative resistance that could grow to non-finite fields.
- The element and its edge field are now solved together in one trapezoidal step. Series R+C, R+L and R+L+C read
  their closed-form impedance within ±5 % from 1 to 10 GHz, and runs with R from 0.1 to 300 ohm decay.
- A parallel inductor on an edge between two materials realized the wrong inductance (2 nH read 3.2 nH); it now reads
  its declared reactance within 0.8 % over 1–8 GHz.
- `rfx.lumped.update_rlc_element` takes the edge field at the start of the step (`e_prev`); a series element raises
  without it. The preflight advisory `tfsf_lumped_rlc_unstable` is removed: that divergence was this coupling.

### BREAKING — a driven lumped port reads its S11 from the terminal V/I pair, so every lumped `|S11|` changes (#1162)

- A driven `add_port(..., extent=None)` returned the reciprocal of the physical reflection: on a parallel-plate line ended
  in a known resistor it read `|S11|` 0.714 / 1.248 / 4.757 where the closed form is 0.333 / 0 / 0.333. It now reads the
  V/I pair after injection with the Yee half-step current phase, and equals the same cell declared as a one-cell wire port.
- Every lumped-port S-parameter moves, on `forward(port_s11_freqs=...)`, `run(compute_s_params=True)`,
  `compute_lumped_wire_s_matrix_via_scan(...)` and `extract_s_matrix(...)`: on a two-port line matched at both ends,
  `|S11|` 1.248 → 0.042 and `|S21|` 2.248 → 1.000 (closed form 0 and 1); a passive port's diagonal moves by up to 0.026.
- A lumped port in a closed lossless PEC cavity reads `|S11|` 0.979–0.9996 over 1.5–4.5 GHz, where it read 0.93 (closed form 1).
- V/I dumps written before this change replay unchanged. The subgridded runner's diagnostic lumped S-matrix and a mixed
  lumped and MSL port set with a lumped feed keep the old convention and warn with `PreDecisionLumpedDiagonalWarning`.

### Removed — six closed-form cross-validation cases and the weekly external-solver CI job (#1160)

- Removed: `04_multilayer_fresnel`, `22_dispersive_slab_fresnel`, `23_lossy_slab_fresnel`, `26_oblique_slab_fresnel`,
  `24_nu_rect_cavity_pozar`, `17_dielectric_sphere_mie`. Slab reflection (lossless, Debye, Lorentz, Drude, lossy; oblique
  TE at 30° and 45°) and the graded-mesh cavity stay checked against their closed forms under `tests/oracle/`.
- No longer checked against a closed form: oblique incidence beyond 45° and the monostatic RCS of a dielectric sphere.
  The removed sphere case was unconverged (its RCS moved 11.7 dB at ka 1.75 when only the clearance to the walls
  changed): treat a monostatic RCS from `compute_rcs` as sensitive to where the domain walls sit.
- CI no longer runs an external solver (the weekly Meep job is removed). No behaviour changes.

### BREAKING — a Huygens (NTFF) box must sit at least one cell inside the grid on every axis; two set-ups that ran before now raise (#1159)

- The second-order far-field fix in this PR reads one index beyond each face, so `1 <= lo < hi <= n-1` must hold on every axis.
- A box that spans the whole domain with `cpml_layers=0` now raises `ValueError` when it is built: move each face at
  least one cell inside the domain. With an absorber (`cpml_layers > 0`) nothing changes.
- An NTFF box in a 2-D run (`mode="2d_tmz"`) now raises; it used to return an all-zero far field.
- The message names the axis in cells and in metres and the range a face can take on it.

### Fixed — the near-to-far-field transform is second order in the cell size, and its E field is stamped at the right time (#1159)

- Each tangential component now enters the Huygens-box integral at the centre of its face cell. On a closed-form dipole
  the complex relative error falls 4× per halving of the mesh: 1.5e-2 / 3.7e-3 / 9.2e-4 at λ/10, λ/20, λ/40, against
  0.32 / 0.16 / 0.080 before. E was stamped half a step behind H; each field now carries its own sample time.
- Far-field results move: Hertzian dipole directivity 1.8000 → 1.7614 dBi (theory 1.7609), half-wave dipole 2.380 →
  2.156 dBi (2.15); the PEC-sphere Mie fixture's monostatic RCS −25.21 → −25.49 dBsm (exact −25.39).
- Every path that builds a box for a new run uses the face-centre layout. `NTFFBox` gains `face_centre` (default `False`,
  the old layout) and a read-only `collocation` property, so accumulators dumped by an earlier run are read back as made.

### Fixed — `rfx.material_fit.eval_lorentz` returned a constant ε∞ for a Drude pole (#1158)

- For a pole built with `drude_pole(omega_p, gamma)`, `eval_lorentz` returned a dispersionless `eps_inf` (off by up to
  2.3 for ε∞ 2.7, plasma 10 GHz, collision rate 4 GHz over 6–14 GHz). It now returns
  `eps_inf - omega_p**2 / (w**2 - 1j*gamma*w)`; Lorentz poles with `omega_0 > 0` are unchanged.
- No simulated result changes: the FDTD update reads the pole directly. Only the permittivity you evaluate or plot with
  `eval_lorentz` was wrong.

### Removed — four closed-form cross-validation cases: `03_straight_waveguide_flux`, `09_half_symmetric_waveguide`, `14_rect_cavity_pozar`, `16_pec_sphere_mie_ka_sweep` (#1157)

- A structure with a closed form is checked against it by the analytic tests under `tests/oracle/`, not by another
  solver. Still checked there: the PEC–PMC quarter-wave ladder, the TM110 cavity and the PEC sphere against the Mie series.
- No longer checked against a closed form: the effective index of a dielectric slab guide, cavity modes beyond TM110,
  and the sphere's ka sweep. No behaviour changes.

### Removed — four cross-validation cases: `01_waveguide_bend`, `02_ring_resonator`, `05_patch_antenna`, `10_pmc_cpml_half_symmetric` (#1156)

- The scripts, their committed records and the tests that read only them are
  gone. Two of them had one reference each, another FDTD solver (Meep); the patch
  case was already a diagnostic reporter whose rfx and openEMS legs were not the
  same antenna; the fourth compared rfx with itself. Nothing under `rfx/` changes.
- What to use instead: for a patch antenna, `tests/crossval/rt5880_patch/`
  (the earlier script went in #1315, its far-field fixture in #1388); for
  UPML and PMC boundaries, the analytic tests under `tests/oracle/`.
- `docs/design_notes/20260921_crossval_role_redesign.md` records what
  cross-validation is for from here on and which cases follow. Everything removed
  is at commit `66ed61c2`.

### BREAKING — `compute_msl_s_matrix` returns the raw extracted S; the passivity projection is opt-in (#1154)

- `enforce_passivity` now defaults to `False`. The microstrip `S` a caller reads is the raw extracted matrix on every channel — the measured call, `eps_override`, and under tracing — so it is the same function a gradient differentiates. The projection could never run on the other two channels (clipping singular values zeroes the objective gradient where it bites, and an eager finite-difference cross-check would then compare a projected function against a raw one), which is why it stopped being the definition of `S`.
- What to do if you relied on the old behaviour: pass `enforce_passivity=True`. It does exactly what the default did — projects the concrete measurement channel onto the passive set, keeps the unprojected matrix in `S_raw` and the per-bin clip in `passivity_correction`, and warns — and it is still skipped on the `eps_override` channel.
- On a fixture whose raw `sigma_max` is above 1, `S` now carries that excess instead of having it clipped away. Measured on the committed end-to-end golden coupon, where the projection was active at 9 of 10 bins: the raw and projected matrices differ by at most `6.969e-05`, against that lock's `atol` of `2e-3`.
- New result field `MSLSMatrixResult.sigma_max_excess`: `max(sigma_max(S(f)) - 1, 0)` per frequency, filled on every concrete call (`None` only while tracing) and independent of `enforce_passivity`. A new warning names the bin count and the worst `sigma_max` whenever the returned `S` is not passive, and says what the usual causes are — a record that ended before the structure rang down, or a mesh too coarse for the geometry.
- `S_raw` and `passivity_correction` are unchanged in meaning and are still populated only when `enforce_passivity=True` actually clipped something; on the default path they are `None` and `sigma_max_excess` is the field to read.
- `compute_mixed_s_matrix` is untouched: its `enforce_passivity` still defaults to `True`.
- `validation/crossval/06b_msl_notch_filter_uniform.py`, `validation/crossval/07_sheen_lpf.py` and `scripts/diagnostics/build_msl_thru_phase_dx50um_reference.py` now pass `enforce_passivity=True` explicitly, so their committed records stay reproducible bit for bit.

### BREAKING — rfx Studio, the experiment service, the agent control plane and their CLI leave this package (#1150)

- What to do if you used them: stay on the last release that ships them, or take the code from this repository's history at commit `f078385e`. Studio is being rebuilt as a separate add-on; it is not published yet, so there is nothing to install in its place today.
- Packages `rfx.studio`, `rfx.experiments`, `rfx.agents` and modules `rfx.operations`, `rfx.telemetry` removed.
- CLI subcommands `rfx experiment`, `rfx studio`, `rfx workspace` removed; `rfx run`, `rfx plot`, `rfx export-geometry` are unchanged.
- Console scripts `rfx-studio`, `rfx-agent-mcp` removed.
- Extras `studio` and `agent` removed: `pip install "rfx-fdtd[studio]"` no longer resolves, and `rfx-fdtd[all]` no longer pulls FastAPI, uvicorn, mcp or openai.
- Workflow `studio-packaging` and `scripts/studio_clean_install_smoke.py` removed. Nothing in the simulator's numerics changes.

### Fixed — a 2-D `mode` on a non-uniform mesh returned zero TEz fields (#1148)

- Any axis profile (passed in, made by auto-meshing, or carried by a design
  document) sends a model to the non-uniform lane, which is 3-D only and
  ignored `mode`: `mode="2d_tez"` came back with every field zero.
- On a non-uniform mesh both 2-D modes are now refused. The message names the
  remedies: a thin 3-D box (`mode="3d"`, one z cell between PEC walls for TMz,
  between PMC walls for TEz), or a uniform `dx=` so the 2-D lane runs.

### Fixed — material assembly no longer asks a fresh simulation to plan its mesh (#1140, follow-up to #1070)

- `differentiable_material_fit` refused on its first step: material assembly read the mesh of a fresh simulation that
  carried traced materials, which ran the automatic mesh planner on a tracer. Assembly now takes the declared domain, so
  the fit runs.

### Added — mesh lines that follow conductor sheet edges: `rfx.mesh_edges.edge_aware_profile` (#1138)

- A PEC sheet is solved as if it ended about 0.35 cell beyond its last PEC node. `edge_aware_profile` and
  `edge_aware_profiles(domain, dx, sheets=[...], solids=[...])` build `dx_profile` / `dy_profile` with a node 0.35 cell
  inside every sheet edge and a node on every face, so the sheet is solved at its drawn size; `edge_offset=` overrides
  the 0.35 (it ranges 0.27–0.60 for a free-standing sheet with strongly non-square cells).
- On a 2-D fin the frequency error over 17 drawn lengths goes from rms 1.14 % on a uniform 1 mm grid to rms 0.08 %; a
  uniform 0.5 mm grid still reads rms 0.54 %. On a microstrip patch the resonance moves 1.39 % down to where the sheet's
  drawn size puts it.
- New preflight advisory `sheet_effective_size`: a conductor sheet solved more than 1 % off its drawn size is reported in
  input units, including a sheet drawn exactly on the lattice, which is solved 0.7 cell long. A declared face on a sheet
  edge warns. `fidelity_report()` now names this function as the remedy for sheets.

### BREAKING — PEC sheets solved more than 1% off their drawing are refused (#1138)

- Preflight reports an error; `run()` and `forward()` refuse the sheet,
  including sheets whose drawn edges lie exactly on mesh nodes. Drawn
  extents are clipped at domain faces before judging non-free ends.
- Build in-plane profiles with `rfx.mesh_edges.edge_aware_profiles` to
  align solved edges with the drawing.
- Use `Simulation(..., snap="declared")` to knowingly accept the difference
  as a warning. The realized-geometry record stores this choice; it changes
  no mesh or solved geometry.

### Changed — a coax line ends where it is declared: every coax termination had a one-cell open stub behind it (#1138)

- The coax line stamp ran one cell past its declared end, so a coax DUT termination sat in front of a short PTFE-filled open stub. A resistive load read as R in parallel with about 40 fF: a matched load returned |S11| ≈ −25.5 dB at 8 GHz and a 100 Ω load's reflection phase was 24° off at 12 GHz (6 annulus cells). The line now fills exactly its declared range: the matched load reads −32.2 dB, the 100 Ω phase error is 11°, and an open end's reflection phase moves by one cell of line (+9.9° at 12 GHz). Shorts are unchanged.
- In the coax-to-microstrip transition the pin and shell no longer reach one cell into the laminate above the junction.
- Coax resistive loads move by up to 0.13 dB (25 Ω) and 0.47 dB (100 Ω) in |S11|; thru, bead and short cases move by less than 0.003 dB.

### Fixed — Box faces drawn on grid nodes (#1138)

A Box face drawn on a grid node through floating-point arithmetic now realizes
on that node. The shared on-lattice band preserves half-open volume cell counts
for material Boxes and PEC volumes on uniform and graded meshes.

### Fixed — the `port_aperture_snap` preflight advisory now names what the port's cutoff is actually built from (#1101)

- On the default `mode_profile="discrete"` the advisory said the cutoff comes from the snapped width. It comes from the
  discrete eigenvalue of the realized aperture. The advisory now quotes the built cutoff, the mode and profile it came
  from, and both analytic values (declared and realized aperture), so it can be checked without rebuilding the port.
- Above 2000 transverse cells (`WAVEGUIDE_PREFLIGHT_DISCRETE_CELL_BUDGET`) the check builds no mode and quotes the
  realized aperture's analytic cutoff, labelled as such; a fine WR-90 two-port preflight no longer costs minutes and
  gigabytes.

### Fixed — the WR-90 dielectric-taper example's SMOKE lane now solves WR-90 (#1100)

- `validation/tmtt_paper/waveguide_dielectric_taper.py` meshed the 22.86 × 10.16 mm guide at dx = 1.0 mm, so its smoke
  lane solved a 23.0 × 11.0 mm guide. It now meshes at dx = 1.27 mm (18 × 8 cells, the declared aperture) and refuses to
  build if the walls are not realized as declared.
- Its absorber goes from 16 to 22 CPML cells (0.51 guide wavelengths at the lowest frequency, above the documented
  half-wavelength floor).
- The paper lane keeps its 0.5 mm mesh, which realizes 23.0 × 10.5 mm; its analytic references now come from the
  realized walls, and `docs/guides/known_limitations.md` lists it.

### Fixed — a domain length one rounding unit above a whole number of cells no longer adds an empty cell at an absorber face (#1070)

- `Grid` sized each axis with `ceil(domain / dx)`. A domain written as an arithmetic expression can land one
  rounding unit above a whole number of cells; the extra cell, filled by no structure, was copied through the
  absorber, so the structure ended in a vacuum layer inside its own absorber. Sizing now takes a ratio within a few
  rounding units of an integer as that integer (`rfx.grid.cells_spanning`).
- Assembly raises `PadFillShortfall` when a structure declared out to an absorber face is rasterized more than one
  node short of it. A structure that stops short of the face (an air gap before the absorber) is unaffected.

### Fixed — the waveguide S-parameter lane continues a boundary-touching dielectric into its absorber pad (#1066)

- With `subpixel_smoothing=True`, `compute_waveguide_s_matrix` solved a dielectric that reaches a CPML/UPML face with
  `eps_r = 1` inside the absorber, unlike `run()`. It now continues the material through the pad, as the runners do.
- On a WR-90 guide with an `eps_r = 4` slab running into the x-hi face, the 8 absorber cells now read 4.0, not 1.0.
- Only runs with `subpixel_smoothing=True` (default False) and a dielectric touching an absorber face change.

### Fixed — Refuse four unsupported inputs on the distributed multi-device lane (#1039)

- Raise `NotImplementedError` for periodic axes or a Bloch phase, extended
  lumped ports with positive impedance, passive ports (`excite=False`, including
  the `waveform=None` default), and flux monitors or an NTFF box.
- Each message names the feature, describes the lane's behavior, and directs
  callers to remove the feature or use a single-device run: omit `devices=...`
  at the public entry, or call `sim.run(...)` without `devices=` instead of
  calling either distributed runner.
- Keep the TFSF and waveguide single-device fallbacks before these checks.

### Fixed — the absorbing boundary reflects far less: its magnetic half reads the loss profile at the magnetic field's own position (#1012)

- The CPML applied the loss profile sampled at the E nodes to the H update, half a cell from where H lives, and so it
  reflected. At normal incidence the worst reflection over 0.5–15 GHz was −14.5 dB with 8 layers and −22.5 dB with the
  default 16. It is now −33 dB and −78 dB. Every result that depends on an absorber moves: an empty waveguide ending
  in 10 layers reflects |S11| 0.0135 instead of 0.119, and a dipole's far-field-to-flux power ratio stays within
  0.0023 of 1/2 as the cells shrink, instead of drifting to 0.52.
- The uniform, non-uniform and both distributed lanes all get the corrected profile. A distributed non-uniform run with
  a PEC wall on a high x or y face now matches the single-device run. The E absorber there had used the mirrored
  low-face profile.
- A thin absorber (4–6 layers) inside a source's reactive near field now holds low-frequency field longer than it did
  before. Use 8 or more layers there (#1272).

### Changed — the CPML absorber updates each face's layers only, so open-boundary steps are faster (#952)

- Results are unchanged: fields are bitwise equal to the previous update on GPU,
  and the same arithmetic on CPU (bitwise with jit disabled).
- Step time on an RTX 4090, single device: 6.2 → 3.5 ms (uniform mesh) and
  5.3 → 3.6 ms (graded mesh) at 13 M cells; 1.2–1.4x at 3 M cells.
- `apply_cpml_e` / `apply_cpml_h` take an explicit `faces` argument (default: all
  six) naming the faces a call applies.
- The absorber's auxiliary arrays (`CPMLState`) are now stored in field axis
  order. Code that indexed them by layer axis first must be updated.

### Changed — changelog entries are written as `changelog.d/` fragments instead of being appended to `CHANGELOG.md` (#934)

- Contributor workflow only; nothing changes for a user of rfx. Each PR adds `changelog.d/<number>.<type>.md`, and
  `scripts/changelog/assemble.py` moves the fragments into `CHANGELOG.md` at a release.

### BREAKING — `compute_coax_msl_transition` refuses a non-passive S by default (#838)

- `strict_passivity` now defaults to `True` on this cross-family lane, so an
  extracted S that the shared passivity guard rejects raises `ValueError`
  instead of being returned with a `UserWarning`.
- Migration: pass `strict_passivity=False` to get the diagnostic matrix back
  with the warning, as before.
- The single-family coax lanes, `compute_coaxial_s_matrix` and
  `compute_coaxial_two_port`, keep the `False` default and are unchanged.

### Fixed — the microstrip N-probe `beta` estimate no longer wobbles with its own scan grid (#830)

- `_estimate_beta` refined its best scan node with a 3-point parabola through the
  L2 norm of the two-wave fit residual. The norm is V-shaped at its minimum, so the
  vertex landed off by up to −0.165 % … +0.143 % of `beta`, repeating with the scan
  node (1.75 % of the anchor). The parabola now runs through the squared residual:
  0.016 % on the same synthetic sweep, and on FDTD probe data the gap to a float64
  refit goes from +0.10 to −0.01 percentage points.
- `beta` and the fitted `Z0` are diagnostics; S-parameters do not use them and do
  not change. Reported `beta` values move by up to 0.17 %, and the fitted `|Z0|`
  that is derived from the same fit by up to about 0.08 %.

### Fixed — normal-incidence `compute_rcs` reported every σ about 1.1 dB low; it now divides by the incident field the grid actually carries (#820)

- At normal incidence `compute_rcs` took the incident field from the source waveform, but the plane-wave line launches
  only part of it: 0.877 in amplitude (−1.14 dB in σ) at 40 cells per wavelength and the default Courant number, 0.92
  (−0.72 dB) at 10. Every normal-incidence σ, monostatic and bistatic, was low by that many dB.
- σ is now normalized by the incident field the line carries, as on the oblique path. A PEC sphere at ka = 1, λ/40, moves
  from 0.40 dB below the Mie value to 0.73 dB above it; ratios between σ values and pattern shapes are unchanged.
- `compute_rcs_jax` callers pass `measure_normal_incident_spectrum(cfg, state, n_steps, freqs, dt)` on the same
  `init_tfsf` config as the incident amplitude, not the waveform spectrum.

### Added — both grid classes answer for the cell at a site, not one scalar (#810)

- On a graded mesh the cell under a port, an absorber or a probe is usually not the boundary cell that `grid.dx` returns.
  `Grid` and `NonUniformGrid` now both answer `cells(axis)`, `duals(axis)`, `index_of(axis, x)`, `node_of(axis, i)`,
  `boundary_cell(axis, side)`, `is_constant(axis)` and `is_traced(axis)` with the same meaning.
- No result changes: no solver path reads the new methods yet.
- `make_nonuniform_grid` now refuses a mesh whose realized interior cells do not sum to the declared profile to 1e-12 m.
- `index_of` refuses a traced axis instead of answering from a nominal uniform mesh; `position_to_index` keeps that
  fallback for now.

### Fixed — a waveguide port inside a refined band injects at its own cell, not at the boundary cell (#810)

- A waveguide port's one-sided TFSF corrections divided by the grid's boundary cell. A port placed inside a refined band
  therefore injected at the wrong scale: on a WR-90 guide meshed 1.5 mm at the walls and 0.75 mm through the middle,
  both corrections ran at 0.5 of what the local cell asks for. Each correction now reads the cell of the plane it acts on.
- Nothing moves on a uniform mesh, or where a port sits in a boundary-sized cell.

### Fixed — a conductor that reaches an absorbing boundary now continues through the absorber, as dielectrics already did (#801)

- A grounded board drawn to the domain boundary became an ungrounded slab inside the absorber, and a lossless
  patch on it gained energy with six absorber layers or fewer. With the ground continued, such boards ring down
  (to -43 to -46 dB after 150 periods) instead of growing.
- What continues: a conducting Box, sheet or thin conductor, and a cylinder along its own axis, when drawn to the
  domain face or filling the last cell layer before the absorber.
- A port ends only the conductor named with `terminates=`; an MSL port ends the strip under its own aperture by
  default, and `terminates=()` ends nothing. Preflight names a conductor that will run into the absorber.
- Spheres, cross-axis cylinders, meshes and wires that reach an absorbing face are not continued; preflight says so.

### Fixed — the MSL `Z0` guard and preflight now say the same measured thing about probe clearance (#726)

- The `compute_msl_s_matrix` guard and preflight contradicted each other about a probe placed too close to a
  reflector. Measured: the fitted `Z0` and `beta` are what such a probe corrupts (the beta scan rails); raw `S` is not
  shown to move. Both messages, and the auto-offset resolver's warning, now carry one shared text.
- `preflight_sparameters(calculator="msl")` now reports the condition; it used to return no finding.
- What to gate on: `probe_clearance` for the geometry, `beta_railed` for the fitted-value symptom, never `reliable`.
  The guard adds the "lengthen the feed" advice only when that port's `probe_clearance` is not satisfied.

### Fixed — `until_decay` measured the residual against itself on a domain that empties early (#1078)

- The interior-energy stop of `run_until_decay` (uniform `rfx/simulation.py` and non-uniform
  `rfx/nonuniform.py`) tracked its reference `peak_U` only from `decay_min_steps` onward, on the
  assumption — stated in the code beside the flux-stop branch, which does NOT make it — that the
  interior energy peaks after the source ends. On a domain that has already emptied by
  `decay_min_steps` the reference IS the residual, nothing falls another `until_decay` below
  itself, and the run reaches `decay_max_steps` without the criterion ever firing. The peak is now
  tracked from the first check on both lanes; only the stop still waits for `decay_min_steps`.
  `until_decay=0.0` (the forced-N escape) computes nothing extra and its recorded check trace is
  unchanged.
- Measured on the committed cv03-class guided fixture
  (`tests/unit/runners/test_decay_flux_convergence.py`, eps=12 slab spanning the domain,
  `until_decay=1e-5`, `decay_min_steps=2000`): the interior energy peaks at 6.28e-10 near step 701
  and reads 6.13e-17 at step 2001 — 9.8e-8 of the peak — while the post-`min_steps` maximum reads
  6.13e-17, a reference 1.0e7 times too small. The run went to the 8149-step cap; it now stops at
  step 2051 with a flux-DFT transmission of 0.9074101 against the fixed-duration truth 0.9073967
  (1.5e-5 relative, gate 2%).
- This is what turned the GPU lane red after #1057. That change (a dielectric touching the domain
  boundary is solved WITH its absorber pad) is correct and stays: it removed the vacuum facet that
  used to reflect the guided mode back into the domain, which is precisely what had been keeping
  enough energy inside for the broken reference to look like a working one. The acceptance test's
  retired `stop_step > 3000` witness was a measurement of that facet-reflecting structure, not of
  the criterion; it is replaced by a prompt-fire envelope and the transmission assertion it always
  carried.

### Fixed — Kottke subpixel smoothing is x64-invariant: concrete shapes are smoothed in host float64 (#833)

- `compute_smoothed_eps`, `compute_inv_eps_tensor_diag` and `compute_smoothed_eps_nonuniform`
  ran the SDF → fill-fraction → analytic-normal → Kottke chain through `jax.numpy`, so with
  `jax_enable_x64` off every step rounded in float32 and each interface voxel landed up to
  15 f32 ulps away from the x64=1 value (PR #1088's drift pin: max rel 1.131e-06 / 6.467e-07 /
  1.025e-06 for ex/ey/ez on the boundary-voxel Box fixture, dx = 2.54e-4 m, ε 4). Coordinate
  routing alone could not close that — the coordinates were already the correctly rounded
  float32 of the exact spine. Option (a), decided 2026-09-16: when every input is concrete
  (host node/centre spine, Python-float shape parameters and permittivities) the whole chain now
  runs in numpy float64 and is cast to the active JAX dtype ONCE at the end. The formulas
  (Kottke averaging, SDFs, `f = clip(0.5 − sdf/ℓ)`, nearest-face normals) and the output
  dtypes/shapes are unchanged; a traced input (a Sphere radius under `jax.grad`, a traced mesh
  axis) takes the same body through `jax.numpy` as before (witnessed bit-identical under
  `jax.jit` at both flags). Design AD through `kottke_inv_eps_from_occupancy` is untouched.
- **Acceptance**: `eps(x64=0) == float32(eps(x64=1))` bitwise on every voxel — measured on the
  Box fixture, a Sphere and a Cylinder (all three SDF families), `compute_inv_eps_tensor_diag`
  with the dielectric Box alone and with PEC Sphere + Cylinder (the PEC-limit branch), and the
  NU sibling on the graded WR-90 fixture (47×37×67) with Box / Sphere / Cylinder. The drift pin
  in `tests/unit/geometry/test_smoothing_coordinate_contract.py` is replaced by that lock
  (`assert_array_equal`, no tolerance), plus a traced-radius test for the `jax.numpy` fallback.
- **x64=1 is reproduced for float32-representable permittivities** (ε 1, 4, …): uniform lane
  bit-identical or ≤ 4 f64 ulps (numpy vs XLA reassociation; Box ex/ey identical, ez 143 voxels
  at 1 ulp). Two qualified exceptions, both precision corrections of the old path: (i) the old
  accumulators were `float32` even at x64=1, so a background or shape ε that is not
  float32-representable was rounded — with `background_eps=2.2` on the Box fixture every
  non-interface voxel now moves by 2.167e-08 rel (4.768e-08 abs, 13 425 / 13 375 / 13 245 of
  14 025 voxels for ex/ey/ez: 2.2 vs float32(2.2) = 2.200000047683716); (ii) NU lane ≤ 2.2e-07
  rel on the interface voxels (1094 of 116 513 for the Box) because the geometric-mean cell
  length that normalises the fill fraction is now formed in float64 from the exact spine; the
  old path formed it in float32 from the float32 store (2.6e-07 rel off on every cell).
- **x64=0 operator delta on the opt-in lane** (the default precision; stated plainly): the
  smoothed ε at x64=0 is now the float32 image of the float64 result. On the Box fixture
  ex max|Δ| 1.907e-06 (15 ulps, 511 voxels), ey 1.192e-06 (5 ulps, 603), ez 1.311e-06 (11 ulps,
  538); inverse-ε 12 / 11 / 13 ulps. Sphere up to 80 ulps (1.9e-05 abs), Cylinder up to 53.
  NU Box: ey/ez 16 ulps on 1094 voxels, and 12 voxels exactly 0.2 D inside BOTH the x-lo and
  z-hi faces (rx == rz == −0.2 D in exact arithmetic) change by |Δε| 0.99. `_normal_box`
  selects x on `rx >= rz`, which the exact tie would satisfy (x-normal, ε 2.105); in float64
  the two distances round differently, rz − rx = 64 f64 ulps, so z wins (ε 3.100) — a
  deterministic rounding result, not a convention, and base x64=1 already gave 3.100. Only
  the x64=0 float32 evaluation gave 2.105 there; the traced (`jax.numpy`) path at x64=0 still
  does. **Recorded limitation**: on such exact ties the concrete and traced paths now disagree
  by 0.99 at x64=0 (3.100 vs 2.105), where before both gave 2.105. An explicit tie rule in
  `_normal_box` would move x64=1 values on tie voxels and is a separate formula change, not
  made here.
  Everything under `subpixel_smoothing=False`, the staircase fallback (shapes without an SDF),
  and `compute_conformal_weights_sdf` are bit-identical at both flags.
- End-to-end (100 steps, 4 cm CPML cube, off-node ε 4 Box 11.3–28.7 mm, dx 2 mm, one TE10
  port; preflight advisories identical before/after): at x64=1 all six field arrays are
  bit-identical for `subpixel_smoothing=True`, `"kottke_pec"` and `False`; at x64=0 `False` is
  bit-identical and the two smoothed lanes move by ≤ 8.5e-07 of the field maximum
  (ex 3.2e-08 abs on 10 115 of 12 789 cells).
- Build cost (reviewer-measured, 165³ grid, `compute_smoothed_eps` peak RSS delta): 943 MB
  after vs 1327 MB before at x64=0, 943 MB vs 837 MB at x64=1, about 4× faster on the host path.
- Mask-only shapes (no SDF) have their staircase mask evaluated before the backend is chosen,
  so a mask that is a tracer under `jax.jit` routes the build through `jax.numpy` as before
  (pinned at both flags in the contract file).
- No committed gate moved. Pre-existing x64=1 red `test_compute_inv_eps_tensor_diag_returns_float32`
  (the PEC-limit branch promotes to float64 at x64=1) is left to that test; the lock asserts
  values only for that case and pins no x64=1 dtype there.

### Added — the MSL Z0 length-invariance envelope drift is attributed to two commits (#796)

- The `|Z0|` length-invariance spread on the pre-#931 MSL thru board moved 0.4607 % → 0.4676 %
  somewhere in `90c79d1d..7f68f9fb`, and the test docstring plus
  `tests/fixtures/msl_z0_length_invariance/platform_datums.json` recorded it as unattributed.
  It is now bisected at full float32 precision on that exact recipe (one `git archive` tree per
  sha, each driving its own `_run_msl_thru`; the recipe file is byte-identical, md5
  `9faeeba500da9ced30baca8c6d939a04`, from `69a6956a` through `1f005d0d`, so the drift is `rfx/`
  code). **TWO** commits carry it, not one: `fce10916` (#638, the CPML hi-face pad sources its
  material one column further in) moves the legs by −0.00453 / −0.00531 / −0.00403 Ω and the
  spread to 0.4616 %; `c9c1864f` (#659, the boundary node dropped by the half-open volume
  rasterization gets that same material) moves them a further −0.00404 / −0.00058 / −0.00005 Ω
  and the spread to 0.4686 %. Both are intended absorber-matching corrections with their own
  measured witnesses, so the shift is a better-terminated board, not a regression.
- Everything else in the window is bit-identical on this fixture — leg-8 mean|Z0[+x]|
  `90c79d1d = ae7919a9 = 57.33811569213867`, `fce10916 = 5f23ccae = fd37c62f = 57.33358383178711`,
  `c9c1864f = 7f68f9fb = 1f005d0d = 57.32954406738281` — which **excludes #666** (`7f68f9fb`),
  the commit the 2026-09-13 triage had named on the reasoning that it was the window's only
  direct MSL-extractor change.
- **No gate, tolerance or constant moved.** `MEASURED_SPREAD_ENVELOPE` stays `0.004607` and the
  enforced spread gate stays `gate_from_envelope(0.004607, quantum=1000) = 0.007`.
  `gate_from_envelope(0.004686, quantum=1000)` would derive `0.008` — a one-quantum widening that
  #610's no-silent-loosening rule forbids applying as routine maintenance even now that the drift
  is attributed and benign; re-deriving the envelope is left as an explicit decision, and on
  current `main` it would have to be measured on the #931 board anyway. No solver operator, no
  observable and no user-visible behaviour changed: this release note covers a docstring, a new
  `attribution` block plus four `role="bisect"` datum rows in the ledger, and the raw per-sha dump
  `tests/fixtures/msl_z0_length_invariance/bisect_796.json`.
### Fixed — the beam-steering TMTT fixture's settling witness now measures the superstrate, and its run length clears it (#918)

- `validation/tmtt_paper/beam_steering_superstrate.py` carried one witness probe, at the
  source cell (#999). That record's peak is the drive pulse, so its end/peak ratio reads
  the source turn-off, not the structure: **-79.42 / -79.39 / -79.39 dB at 20, 40 and 80
  periods** at the paper mesh (93×93×84), while an Ex record at the superstrate edge read
  **-23.6 / -45.3 / -77.9 dB** and the far-field pattern moved by **max|ΔP|/max P = 4.0e-2**
  (D(30°) +3.8102 → +3.8898 dBi) between 20 and 40 periods. `Result.settling_witness`
  passed the -40 dB bar on a run whose NTFF output was still changing with run length.
- The fixture keeps the source record (provenance) and adds three design-region Ex probes:
  superstrate centre, superstrate edge (x = cx + 0.8·half — the slowest record on this
  geometry) and air λ/4 above the slab. `NUM_PERIODS` is re-sized so the worst of them
  clears -40 dB with margin: **paper mesh 20 → 60** (edge -23.6 → -63.2 dB; D(30°)
  +3.8102 → +3.8781 dBi; the 60-period pattern is within 3.3e-4 of peak of a 120-period
  run), **SMOKE 12 → 40** (edge -13.3 → -53.5 dB at the init ramp; on an 8-step Adam design
  produced at the OLD 12-period length the edge reads -54.5 dB and the worst record,
  probe1 at the slab centre, -53.3 dB; the shipped fixture optimizes at 40 periods and
  returns a different design — its SMOKE run prints `settling witness PASS: worst
  probe1(ex) -55.1 dB`, edge -58.8 dB, next to its `[done]` number). The
  eager forwards in `main()` (bare, init, final) print their witness line so a slow design
  shows up next to the number it would contaminate. Geometry, mesh, loss, optimizer and
  the differentiated path are unchanged: with the new probes at the OLD run length the 12
  NTFF leaves, the 73×73 pattern, the loss and dL/dψ are **bit-identical** to the previous
  fixture at both meshes (CPU, JAX 0.10.2).
- Not covered: a laterally uniform ε_r = 10 slab (the design bound) is a high-Q dielectric
  resonator and reads **-34.1 dB at 120 periods** at the paper mesh (-30.5 dB at 80 periods
  in SMOKE); the optimizer does not return it, and the printed witness is what guards the
  paper's optimized design at `SMOKE=0`, which was not re-run here (GPU lane). The fidelity
  snapshot digests geometry and preflight only, so re-capturing it left
  `tests/data/example_fidelity_snapshot.json` byte-identical (51 variants).
### Fixed — NU Kottke smoothing samples cell centres from the float64 spine (#833)

- `compute_smoothed_eps_nonuniform` built its Yee cell centres as `node + f32(store)/2`
  from the float32 solver store (`dx_arr` / `dy_arr` / `dz`), not from the exact float64
  cell-size spine (`dx_arr_f64` / `dy_arr_f64` / `dz_f64`) the #802/#807 fix added. On the
  graded WR-90 fixture (dz 20×D | 10×D/2 | 20×D, D = 0.3048 mm, `cpml_layers=8`, 47×37×67)
  the sampled centres sat **3.704e-12 m** off `node + d_exact/2` at x64=1 on every axis, and
  5.18e-10 / 4.44e-10 / 1.10e-09 m (x/y/z) at x64=0 — not the float32 rounding of the exact
  centre either. The centres are now formed in host float64 from
  `cell_sizes_from_nonuniform_grid` and cast once to the active JAX dtype (private helper
  `_nu_yee_centres`; traced axes keep traced arithmetic): **0.0 m** at x64=1, and exactly the
  f32 rounding of the exact centre at x64=0. The fill-fraction normalisation (geometric-mean
  cell size) still reads the float32 store — a scale, not a sample coordinate.
- **Who is affected**: `subpixel_smoothing=True` on the non-uniform lane only
  (`rfx/runners/nonuniform.py`, `compute_smoothed_eps_nonuniform`). Measured forward-operator
  delta on that fixture (after vs before): a Box on nodes (ε 2.2) — `ex`/`ey` 0 voxels differ
  at both flags, `ez` max|Δ| 3.576e-06 on 171 voxels at x64=0 and 1.354e-08 (7.5e-09 rel) on
  342 voxels at x64=1; an off-node Box (ε 4.0) — `ex` 7.868e-06 / 63 voxels at x64=0 and
  6.041e-08 / 126 voxels at x64=1, `ey` 0, `ez` 4.292e-06 / 171 voxels at x64=0 and
  1.720e-08 / 342 voxels at x64=1. On the committed reduces-to-uniform fixture the NU-vs-
  uniform gap is unchanged for `ex`/`ey`, and for `ez` moves 2.022e-07 → 1.232e-07 at x64=1
  and 2.384e-07 → 1.431e-06 at x64=0 (the uniform lane adds the half cell in float32
  arithmetic, the NU lane now rounds the exact centre once; gate 1e-5 untouched). No
  committed NU test or golden moved; the uniform lane and the binary rasterizer are untouched.
- Correction to the #833 entry below (ab280a38, PR #998): that change made the uniform
  smoothing coordinates the **correctly rounded float32 of the shared spine** at x64=0 — it
  did not make them flag-independent, and smoothed-ε x64-invariance (the issue's acceptance)
  was not achieved: on the boundary-voxel fixture (dx = 2.54e-4 m, Box 1.3–4.7 × 1.1–3.9 ×
  0.7–2.3 mm, ε 4) `eps(x64=0)` still differs from `eps(x64=1)` on every interface voxel, max
  rel 1.131e-06 / 6.467e-07 / 1.025e-06 for `ex`/`ey`/`ez` (15 / 5 / 11 f32 ulps; pre-fix
  1.019e-06 / 5.661e-06 / 5.661e-06). That PR also changed the x64=0 forward operator on the
  opt-in uniform smoothing lane (`ex` max|Δ| 3.457e-06 on 478 voxels, `ey`/`ez` 5.484e-06,
  inverse-ε `iy`/`iz` 5.364e-06) although its body said it changed no solver operator; x64=1
  was bit-identical, and its third consumer `compute_conformal_weights_sdf` (conformal-PEC
  lane) was bit-identical at both flags. A measured cross-flag **drift pin** now records this
  envelope in `tests/unit/geometry/test_smoothing_coordinate_contract.py`; it is not the
  acceptance. Whether to compute Kottke fill fractions in host float64 for concrete shapes
  (option a) or ratify the envelope (option b) is left open on #833.
### Fixed — the example-fidelity gate described coverage it no longer has, and cv21's port span was asserted against its own literal (#737, #739)

- Tests and docs only: no library code, no gate threshold and no snapshot value changed.
  The build-only example gate (`tests/contracts/test_example_fidelity_contract.py`) still
  runs green with the same pinned data — measured 2026-09-16 at 6d721a56: `211 passed,
  13 warnings in 83.84s` before the change and `211 passed, 13 warnings in 90.01s` after
  (`-o addopts=""`, `JAX_ENABLE_X64=0`, optax installed).
- The gate's own header was stale. Measured today: 137 scripts discovered = 137
  classified (audited 34 / builder_fused_with_solve 12 / module_level_solve 7 /
  no_solve 4 / no_simulation 80), snapshot 51 variants over 34 scripts, and on the 47
  scripts that existed when #737 was filed the split is 25 audited / 8 fused / 6
  module-level / 8 no-simulation. The header claimed 23/10, listed cv07 and cv15 as out
  of scope (both are audited — `07_sheen_lpf.py::build_rfx_sim`,
  `15_patch_antenna_rt5880.py::build_rfx_sim`) and said the gate reaches two of #722's
  eight scripts; it reaches four (cv06b, cv11, cv07, cv15).
- The header now says in one place what the gate is: an EMISSION-drift pin. Nothing in it
  time-steps, so a green run is never evidence about an example's output numbers. It
  cross-references what does verify outputs — `tests/contracts/test_tutorial_examples.py`
  (six tutorials run end-to-end with physics asserts), `tests/unit/api/test_diagnostics.py`
  (`hello_world` via `runpy`), and the weekly `crossval-external` job (eight scheduled
  crossval cases) — and names the scripts with no build or run coverage anywhere
  (`boundary_spec_demo`, `cad_mesh_import_demo`, `nonuniform_patch_demo`,
  `nu_cavity_gate_scan`).
- `scripts/capture_example_fidelity_snapshot.py` and the snapshot's `_comment` carried the
  same stale counts and a "do not quote a domain extent from this file" warning that PR
  #734 (a5a72280) made obsolete — cv11 reads 23000/11000 um there now, which is what #722
  measures. Both corrected; the script's generated `_comment` and the committed one still
  match byte-for-byte, so a re-capture is a no-op.
- #739 item 3: `tests/crossval/test_coax_two_port_referee_header.py` asserted
  `abs(B_L12_MM - 58.4595293) < 1e-4` — a committed rfx-derived constant checked against a
  transcription of itself. `B_L12_MM` and the four `B_Z_*_REL_MM` offsets are now derived
  from a freshly rebuilt `Grid` using the index arithmetic `compute_coaxial_two_port` runs
  (`rfx/sparams/coax.py`): shape (55, 55, 194), pad 16, dz = 0.3747405725 mm gives feed
  nodes 19 and 175, i.e. L12 = 156 cells = 58.459529310 mm, and offsets of 2 / 160 / 3 /
  159 cells. Witness: perturbing `B_L12_MM`, `B_Z_FEED_TOP_REL_MM` or
  `B_Z_LO_COAX_BOT_REL_MM` by 1e-6 mm now fails the test; the old literal assertion passed
  under the same perturbation.

### Fixed — a source on a `boundary="pec"` wall now raises the P1.6 advisory (#1075)

- `_validate_cfg_source_on_reflector_plane` (code `source_decoupled`) took its reflector
  faces from `Simulation._pec_faces`, which only an explicit `pec_faces=` kwarg or a
  per-face `BoundarySpec` fills in. The scalar `boundary="pec"` — a PEC box on all six
  faces — left that set empty, so the check was **skipped entirely** on the commonest way
  of asking for a PEC wall. The face set now comes from the canonical
  `Simulation._boundary_spec`, which covers all three spellings and carries `periodic`
  (not `pec`) on periodic axes, so those are excluded by construction.
- **Who is affected**: a model with a source or port whose position lies on a whole-boundary
  PEC face, driving a tangential E, now gets a WARNING-severity advisory (`run()`/`forward()`
  print it through the preflight banner) and `sim.preflight(strict=True)` **raises** where it
  previously passed. The remedy is unchanged: drive normal E at that face, or offset the
  source one cell off the plane. Nothing about a source off the face changed, no step
  ordering on any lane changed, and PMC needed no counterpart change (there is no
  whole-boundary PMC mode, and the PMC face set was already read off the same spec).
- The advisory's text said the source is "silently discarded". That is true on the
  distributed lanes and false on the single-device one, so it now names both. Measured
  (`scripts/diagnostics/issue1075_source_on_face.py`, 20×15×15 cells at dx = 1 mm, `ez` on
  the x_lo wall, 400 steps): the distributed lanes — which apply the PEC face after
  injection since #1041/#1055 — return a probe peak of **exactly 0**; the single-device
  lane, which applies it before injection, returns **8.92558e5** against **4.00560e6** for
  the same source one cell inside. On that lane the source is not discarded at all; it
  drives a component the mirror is supposed to hold at zero, which makes the result
  numerically inconsistent rather than silent. No retention percentage is quoted in the
  message: it is a cavity-mode amplitude, not a constant — swept over probe distance the
  same fixture gives peak ratios from 0.074 (4 mm) to 2.026 (12 mm).
- Frozen emission-site totals are unchanged (113 / 74); no new `code=` site. Extending the
  face set left all 66 existing snapshots byte-identical, which is the measurement saying
  no committed fixture stood on a whole-boundary PEC face; a 67th fixture now witnesses
  that placement. One snapshot, `source_decoupled.json`, is re-blessed for the message
  rewrite alone.

### Fixed — the waveguide reference-plane device-overlap advisory could never fire (#1024)

- `_validate_cfg_waveguide_reference_plane`'s third emission site read `g.bounds` off
  the `_GeometryEntry` wrapper, which has no such attribute, under a bare
  `except Exception: continue`; the `waveguide_reference_plane` advisory therefore never
  emitted. It now reads `g.shape.bounding_box()` like every other geometry walk and
  catches only the shape API's own `(NotImplementedError, TypeError)`.
- **Who is affected**: a model whose geometry crosses a waveguide port's reference plane
  now gets a WARNING-severity advisory (`run()`/`forward()` print it through the preflight
  banner, and `sim.preflight(strict=True)` raises where it previously passed). The other two
  emission sites of that check are documented as shadowed / unreachable, not deleted; the
  frozen emission-site totals are unchanged (113 / 74). A new snapshot-lock fixture
  witnesses the code; the 65 existing snapshots are byte-identical. cv11 (weekly
  crossval-external lane) stays silent in all three configurations.

The #931 artifact-to-carrier sweep, complete field ledger, and named unresolved
fixture findings are recorded in the [docs-truth audit](docs/design_notes/20260908_docs_truth_audit.md).

### BREAKING — `rfx.runners.run_distributed` is no longer exported (#1038)

- The `rfx.runners` package no longer re-exports `run_distributed`, and the
  name is gone from its `__all__`. The module it came from,
  `rfx.runners.distributed`, is **unchanged and still supported**; only the
  package-level shortcut is retired.
- Why: two modules define `run_distributed`, and the package exported the wrong
  one. `Simulation.run(devices=[...])` dispatches to
  `rfx.runners.distributed_v2.run_distributed` (the `shard_map` runner) for
  uniform and non-uniform grids alike, and reaches the v1 `jax.pmap` runner
  only as v2's `n_devices == 1` fast path. So the public name resolved to a
  runner the public API does not use. The two are not interchangeable: they are
  not bit-identical (max |Δ| 2.794e-09 on a 9.4145e-03 peak) and they disagree
  on odd `nx` — v1 refuses it, v2 pads. Exporting neither was chosen over
  quietly repointing the name at v2, which would have changed numbers under
  existing callers without a diff to read.
- Migration, in order of preference: use `Simulation.run(devices=[...])`, which
  gets you the production runner; or, if you specifically want the legacy pmap
  runner, import it by full path —
  `from rfx.runners.distributed import run_distributed`.
- Side effect worth knowing about if you inspect import state: `import
  rfx.runners` no longer loads `rfx.runners.distributed`, nor
  `rfx.runners._distributed_common` (which only `distributed.py` imported
  eagerly). Both still import on demand by full path.

### Fixed — both distributed runners inject sources BEFORE the E ghost exchange (#1041, #1055)

- A soft source in rank *d*'s **first real cell** was up to **18.6 %** of peak
  off the same model run on one device. Both distributed step bodies exchanged
  the E ghost rows before injecting, so the neighbour's right ghost held a
  pre-injection E plane for one step and rank *d−1*'s H update at its last real
  cell consumed it. `distributed_nu` had fixed this in `ac782d4f` (#931 T3);
  #1041 measured it on `distributed_v2` and #1055 on `rfx.runners.distributed`,
  the legacy `jax.pmap` lane, which reproduced v2's error **to four digits**.
  All three lanes now exchange the E ghosts as the LAST stage of the E
  half-step, so a ghost row is always a copy of the owner's finished real row.
- Measured against the SAME model on one device (uniform 31×15×15 cells at
  dx = 1 mm, nx = 32, 2 ranks, seam at global node 16, 300 steps,
  `max|multi − single| / peak(|single|)`, probe 4 cells into the neighbouring
  rank; `scripts/diagnostics/issue1041_v2_step_order.py` and its #1055 sibling
  `issue1055_v1_step_order.py`):

  | lane | boundary | before | after | lane floor (interior source) |
  |---|---|---|---|---|
  | v2 (`shard_map`) | pec | 1.859e-01 | 4.858e-06 | 5.100e-06 |
  | v2 | cpml | 1.653e-01 | 1.894e-06 | 1.629e-06 |
  | v1 (`pmap`) | pec | 1.859e-01 | **0.000e+00** | 0.000e+00 |
  | v1 | cpml | 1.653e-01 | 1.579e-06 | 2.417e-06 |

  The corrected seam sits at each lane's own floor; on v1's PEC body that floor
  is exactly zero, i.e. bit-identical to the single-device lane.
- **Who is affected.** On v2 this is the production path — any
  `sim.run(devices=[...])` with a source within one cell of a rank boundary.
  v1 is reachable only by full-path import (#1049) and as v2's `n_devices == 1`
  fast path, where there is no seam and the defect cannot fire, so no
  production result changes on that lane.
- The defect is **one-sided**: only the right E ghost is live, so a source in a
  rank's *last* real cell was never wrong. Every distributed fixture of the
  #1038 bit-identity lock puts its source there, so the lock stays green
  through both changes with no re-bless. Gate:
  `tests/unit/runners/test_distributed_v2_seam_source_order.py` (1e-3,
  parametrised over both runners, proven red on each pre-fix body).
- **Who is affected, one more case**: with the PEC face now applied AFTER source
  injection (as `distributed_v2` and `distributed_nu` do), a source placed ON a domain
  PEC face is zeroed in the step it is injected on this lane too — measured: v1 probe
  peaks `[0.01101839 0.00094625]` before (bit-identical to the single-device lane),
  `[0. 0.]` after, and `distributed_v2` gives `[0. 0.]` on the same fixture. This is
  lane parity, not a new divergence; the single-device lane still keeps such a source
  (tracked separately). No repo test, example or doc places a source on a PEC face.

### Added — `sim.run(devices=...)` realizes declared PEC volumes (#1053)

- The `shard_map` distributed lane (`rfx.runners.distributed_v2`) now realizes a
  declared PEC **volume**. `pec_mask` is sharded alongside the material arrays
  and applied in both step bodies through the shared
  `_distributed_common.apply_pec_mask_shmap`, after source injection and the
  domain faces and immediately **before** the E ghost exchange — the same stage
  and the same position `distributed_nu` uses, at the #1041 ordering.
- Before this, the lane assembled `pec_mask` and dropped it: its step bodies
  applied the domain-face PEC alone. Rather than solve a board without its
  metal it refused every kind of declared PEC, so a PEC `Box` could not run on
  `devices=` at all.
- Gate, `tests/unit/runners/test_distributed_v2_pec_body_seam.py`: three bodies
  on a 31×15×15-cell domain at dx = 1 mm split across 2 ranks, each compared to
  the same model on one device, `max|multi − single| / peak(|single|)`. Seam-face
  body (metal face on rank 1's first real cell) **3.074e-05**, straddling body
  **3.483e-05**, interior control **4.148e-05** with `boundary="pec"`; 1.954e-05
  / 1.385e-05 / 3.826e-05 with CPML. The gate is **1e-3**, eleven times the
  8.889e-05 no-body lane floor. With the stage removed the same three read
  1.375e+00 / 1.435e+00 / 1.062e+00 (pec), and with it moved one step later, to
  after the ghost exchange, the seam-face body reads 3.203e-01 — the placement
  is load-bearing, and only a body whose face lands on rank 1's first real cell
  witnesses it.
- On the lane parity contract (`tests/contracts/test_pec_lane_parity_numeric.py`)
  the distributed lane reads 5.48792118e-03 where the uniform lane reads
  5.48786437e-03 for the same declared volume, 1.035e-05 relative over a
  1.472e-06 empty-domain floor.
- **Still refused on this lane**: declared PEC **sheets** and sub-cell **wires**.
  Each owns no cell, the cell mask is the lane's only carrier, and nothing else
  there realizes them. The refusal message now names those two kinds, says that
  a volume does run, and warns that a volume is not the same conductor as a
  sheet (it shorts the normal E edge between its two faces, #690). Use `sim.run()`
  without `devices=`, which realizes all three.
- The `jax.pmap` runner `rfx.runners.distributed` is unchanged: it still drops
  the mask, so it still refuses all three kinds (#1055). One consequence is
  visible only to direct callers of `rfx.runners.distributed_v2.run_distributed`:
  its `n_devices == 1` fast path delegates to that pmap runner, so the same
  call refuses a declared volume at one device and runs it at two.
  `Simulation.run(devices=...)` is unaffected — it dispatches to this lane only
  for `len(devices) > 1`, and one device takes the ordinary single-device lane,
  which realizes the volume.

### BREAKING — `PreflightReport` refuses boolean evaluation (#980)

- `bool(report)` now raises `TypeError`. `PreflightReport` is a `list` of
  findings, so inherited truthiness is inverted for what the report means: a
  clean report is EMPTY and therefore falsy, while a report carrying nothing
  but advisories is truthy. `if not sim.preflight(): raise ...` and
  `assert sim.preflight()` both read as "stop unless this passed" and did the
  reverse — the assert passed exactly when preflight found problems and failed
  on a clean run, so a gate could be skipped without a trace.
- The raised message names the replacements: `report.ok` (no error-severity
  finding), `report.errors`, `report.raise_for_failure()` for a gate, and
  `len(report)` / `report.issues` when the item count is what you want. Note
  the two are different predicates — `len(report)` also rejects advisories,
  `.ok` does not.
- Every other list operation is unchanged: `len`, iteration, indexing,
  slicing, membership, `==` against a report or a plain list, `"\n".join`,
  `append` / `extend`. `any(report)` / `all(report)` consume the report's
  string items, never the report, so they keep working too.
- Migration is mechanical. A call site that meant "did preflight find
  anything" becomes `len(report)`; one that meant "is this safe to run"
  becomes `report.ok` or `report.raise_for_failure()`.

### Added — `sim.compute_s_matrix(...)`, one entry point over the S-parameter lanes (#980)

- `Simulation.compute_s_matrix(**kwargs)` reads the registered ports, selects
  exactly one of the per-family calculators, and forwards every keyword
  argument to it unchanged, so the delegate's defaults, preconditions,
  warnings and result type are identical to calling it directly. Four lanes
  (waveguide, MSL, coaxial two-port, coax↔MSL) are gated bit-identical against
  the direct call, `np.array_equal` with no tolerance.
  `Simulation.s_matrix_lane()` returns the same choice as a string and runs no
  FDTD, so routing is checkable on a half-built simulation. Both are new
  surface; nothing existing changed behaviour.
- It refuses rather than guesses in three places. A single `add_coaxial_port()`
  is ambiguous — `compute_coaxial_line_reflection` and
  `compute_coaxial_two_port` have identical registration footprints, since the
  two-port method mirrors that one port into a through-line internally rather
  than consuming a second registration — so pass
  `lane="compute_coaxial_two_port"` to choose. Lumped/wire-only raises and
  names `run(compute_s_params=True)` instead of calling `run()`, whose return
  type differs and whose `n_steps` has no default to supply. And the
  deprecated `compute_coaxial_s_matrix` is never selected, by the dispatcher
  or by `lane=`.
- Preflight behaviour is inherited from the chosen lane and is not uniform:
  the MSL and mixed lanes run preflight automatically, the waveguide and
  coaxial lanes do not. Routing through `compute_s_matrix` adds none.

### Fixed — the rendered API reference listed no method `Simulation` inherits from its mixins (#1019)

- The pdoc-rendered reference (`docs/api`, built by the `api-reference` CI job)
  contained **17 of 49** public `Simulation` methods short: every one defined on
  a private mixin — `run`, `forward`, `preflight`, `preflight_sparameters`,
  `compute_s_matrix`, `compute_waveguide_s_matrix`, `compute_msl_s_matrix`, the
  rest of the `compute_*` family, `s_matrix_lane`, `conductor_mask`,
  `export_scene`, `export_artifact_bundle`, `artifact_report`. Only the builder
  side (`add_*`, mesh, AD-memory) rendered. This had been true since the Part B
  mixin split.
- Cause: pdoc renders a class's own members in full and reduces inherited ones
  to a link list, then drops that list when the base's **module** is not itself
  documented. `Simulation`'s mixins live in `rfx.api._execute`, `rfx.api._sparams`
  … which pdoc never documents, so the block was dropped whole. The base class
  names being private is not the trigger; the module is.
- Fix: `docs/pdoc_templates/module.html.jinja2` (a pdoc template override, now
  used by CI via `-t docs/pdoc_templates`) renders members inherited from an
  undocumented module of the same package as full class attributes. Simulation
  anchors 34 → 52, none lost. No library behaviour changed.
- The gate that missed it is fixed too: `scripts/check_api_reference.py
  --html-dir` checked only three module-level substrings of the HTML and
  otherwise inspected the *live* class. It now requires an
  `id="Simulation.<name>"` anchor for every public method on the live class.
- Known limit: pdoc builds its search index in Python from each class's own
  members, which no template can reach, so these methods render on the page but
  are not found by the reference's search box.

### Fixed — a dielectric touching the domain boundary was solved with vacuum in the absorber pad whenever subpixel smoothing was on (#1043, #831)

- The CPML/UPML pad material extension — on by default, and there "so that
  guided modes in dielectric waveguides see an impedance-matched absorber" —
  reached the staircase material arrays and not the subpixel-smoothed update
  permittivity, which `run(subpixel_smoothing=…)` rebuilds from the declared
  geometry. Every structure touching a domain face was solved with `eps_r = 1`
  in its own absorber and a Kottke half-cell at the seam, i.e. terminated by an
  end facet. Fixed at all three sites that rebuild that array (Stage-1,
  Stage-2 `kottke_pec`, and the non-uniform mirror) through one shared builder.
- **This changes solved numbers for dielectrics that REACH an absorber pad
  under subpixel smoothing** — which includes one case the first draft of this
  entry did not say out loud: a `Box` whose corner already sits *inside* the
  pad is continued to the array edge and fills the whole pad, where before it
  filled only the cells it was drawn across. That is deliberate — it is what
  the staircase lane's interior-edge replication already did for the same
  geometry, so the two lanes now agree where they disagreed — and
  `geometry_in_absorber` (#61) has always warned about that configuration
  independently. Everything that reaches no pad is untouched. Measured: crossval 03's straight
  guide `|B/A|` 0.531 → 0.030 at 20 absorber cells, with the depth trend
  inverted back (it rose 0.53 → 0.59 → 0.62 over 20/40/60 cells and now falls
  0.030 → 0.012 → 0.002) and the ring-down settling witness −37.3 → −138.3 dB;
  band-mean `T` 0.9657 → 0.9682, which is **not** a recovery to 1 and was not
  expected to be. crossval 01's straight-guide flux self-check under CPML
  0.7489 → 0.9876, which moves it inside its own 0.95–1.05 gate, and its
  absorber-depth ladder goes flat (0.9876 / 0.9890 / 0.9894 / 0.9889 at 10 / 16
  / 20 / 40 cells, spread 0.0018, against 0.7489 → 0.9473 before): the depth
  dependence was the facet, not the absorber.
- Everything that reaches no absorber pad is **bit-identical** — eight
  configurations (vacuum pads, interior dielectric under CPML and UPML,
  `subpixel_smoothing=False` on the same touching geometry, PEC walls, 3-D,
  `kottke_pec`, non-uniform) SHA-256-identical over the six final field arrays
  and the probe trace, in both the x64 and float32 lanes. A ninth
  configuration — the `Box` drawn into the pad above — is carried in the same
  harness as a **declared mover** and differs in both lanes, so the table
  demonstrates that it can tell the two apart rather than only that nothing
  moved.
- Not continued into a pad, each for a measured reason: PEC volumes (the
  staircase lane does not extend `pec_mask` either), dispersive materials
  (#627b: a high-Q pole in a pad turns a stable run divergent with no NaN;
  #808: promoting such a column's statics moved a committed Debye recovery past
  its gate), and shapes with no continuation across the reached face — a
  sphere's tangency, a cylinder reached across its axis, an imported mesh.
- **New preflight advisory** `dielectric_at_absorber_seam`: a dielectric that
  ends at an absorber seam in one of those un-continuable shapes is reported,
  with the permittivity its pad will hold. It is the complement of
  `geometry_in_absorber`, which reports geometry standing *inside* the
  absorber.
- Depends on the same issue's stage A (#1047): landing this before the CPML psi
  coefficient and the Yee update read the same epsilon made the simulation
  divergent rather than merely wrong.

### Fixed — the TF/SF auxiliary grid's own absorber reflected 4–6 % (#888)

- Both auxiliary grids now build their absorber through the same
  `rfx.boundaries.cpml._cpml_profile` law the 3-D absorber uses, with `sigma_max`
  derived from a declared reflection target instead of a standalone heuristic:
  1-D (`rfx/sources/tfsf.py`) 20 → 200 cells at `R_asym = 1e-6`, 2-D Bloch
  (`rfx/sources/tfsf_2d.py`) 30 → 200 cells at `R_asym = 1e-28`. Measured `|B/A|`
  falls from 4.4e-02 to 9.4e-06 on the 1-D path and to 2.3e-06 … 2.9e-05 over
  0–70° on the 2-D one. `init_tfsf` / `init_tfsf_2d` take `aux_n_cpml`,
  `aux_cpml_order`, `aux_cpml_kappa_max` and `aux_cpml_r_asymptotic` overrides.
- **This changes the injected incident field for every TF/SF consumer.** The
  measured effect on the validated RCS path: the PEC-sphere monostatic fixture
  moved 0.57 dB, and its previous 0.06 dB agreement with the exact Mie series
  turned out to be a cancellation against an 8-cell CPML. Both sphere fixtures
  are regenerated on a converged 24-cell absorber (0.185 dB from Mie, unchanged
  1.0 dB gate). The #280 reference-subtracted bistatic pattern agrees *worse*
  with Mie on the clean injection (0.42 → 0.70 dB mean); its bar is re-derived
  from that measurement through the shared envelope policy to 1.06 dB, with a
  new falsifier asserting the uncorrected path still fails it.
- **Validity domain, gated:** the 2-D absorber meets the 1e-3 leakage bar for
  incidence up to 80° and does NOT at 82°, measured at 29.98 cells per
  free-space wavelength. Both halves of the angle domain are asserted and the
  resolution is pinned, so neither can widen silently. A cells-per-wavelength
  sweep is not run: the declared domain is one angle range at one mesh density.
- The committed cv04 / cv22 / cv23 slab-family records were produced with the
  20-cell absorber and are declared pending recompute; their echo-arrival
  witnesses are replayed against the layout each record declares, and the
  shipped absorber's arrival is earlier at every rung, so each stays admissible.

### Fixed — cv05 external geometry handoff (#959)

- Transfer complete realized sheet edges, substrate bounds and wire terminals
  to openEMS with one coordinate translation. Check finite-sheet contact before
  solving; the 28×37 mm patch and its feed now describe the same realized board.
- Preserve the realized faces in the external mesh, keep the finite antenna
  outside PML cells, and use a fresh retained output directory per external run
  so old reference files cannot silently describe a different board.

### Fixed — cv11 realized dielectric slab geometry (#812)

- Align the analytic slab fixture's dielectric Box faces to explicit lattice
  nodes, preventing a one-ulp high-face inclusion from solving an 11-node slab
  while the reference describes 10 mm. Add a build-only ten-cell contract and
  retain the VESSL failure evidence that identified the mismatch.
- Correct the refreshed artifact's extraction label: empty/slab use two-run
  modal normalization and PEC short uses single-run V/I. Future stdout records
  the actual mode; the June-to-August historical attribution remains unresolved.

### Fixed — cv02 retained verdict exit contract (#946)

- Add a source contract that requires the persisted `exit_code` and every
  `sys.exit` path in the ring-resonator crossval to use the same `_rc` value,
  preventing a later exit branch from contradicting retained evidence.

### Changed — cv02 Q gate states which of its inputs are derived (#907)

- Split the ring-resonator Q gate into three named ingredients with an explicit
  epistemic status (`Q_GATE_INGREDIENTS`): the `tau_ref/T` scale is declared
  policy, the transform into log-Q bounds is derived, and a discretization
  budget is absent. The report prints the split and the crossval record
  persists it, so a `Q` PASS reads as two-solver consistency rather than as a
  Q-accuracy guarantee. Withdraws the `1/T` resolution argument the window's
  docstring made, which was measured false for this estimator. No gate value,
  admission cut or verdict changed.
- Expose the interval inversion as `rate_interval_to_log_q_bounds(s)`, a pure
  function of the rate scale, and retain the signed log-Q ratio with the bounds
  that judged it on every gated row.
- Withdraw two claims the same docstring was still making, both flagged by
  independent review. (a) "The decimated path cv02 actually runs degrades at
  short records (3.49% there, 0.24% at the 0.25 cut)" does not reproduce: at
  the shorter rung no decimation stage fires at all, and where one does the
  decimated path is not worse. The ladder that measures it is committed as
  `tests/fixtures/cv02_ring_judge/harminv_decimation_ladder.json` (generator:
  `scripts/diagnostics/cv02_harminv_decimation_ladder.py`), so the envelope's
  provenance is now #812's published bracket alone. (b) The Q gap's attribution
  to a staircased ring boundary and subpixel treatment, which #907 retracted as
  an overclaim, is removed from all three surfaces that carried it — including
  the weaker restatement ("a property of the two discretizations rather than of
  the record"), which the same evidence does not support either: rfx's Q being
  stable across record lengths rules out a record artefact, not the two
  estimators. No gate value, admission cut or verdict changed.
- Pin which retained cv02 record the "the transform moved no committed verdict"
  guard was established against, so regenerating that record reds the guard
  instead of silently turning it into the judge checking its own output. That
  record predates the correction and still calls the Q window "not a chosen
  number"; since it cannot be regenerated without voiding the guard, the
  manifest's `claim_scope` and the pre-declaration's Correction 4(d) record
  that the note is superseded by `Q_GATE_INGREDIENTS`.
- Withdraw the decimation ladder's claim that its two frequency bands are an
  independent witness for each other. Both bands resolve to the same decimation
  plan, so the two columns are one computation and agree by construction; the
  band pair is a plan-stability check, and the independent witness is
  `decimate='auto'` against `decimate=False`.

### Fixed — cv02 Q-rate interval transform (#945)

- Transform the declared decay-rate interval into its exact asymmetric log-Q
  bounds, including an unbounded high-Q side when the rate interval reaches
  zero. Keep the existing record-resolution policy and public scalar window,
  while removing the false symmetric upper restriction.

### Fixed — TMTT paper settling witnesses (#918)

- Add passive Ex, Ez and Hy point records to the beam-steering and MSL-notch
  paper builders so NTFF and field-DFT results carry the shared ring-down
  witness without changing their solve or AD observables.

### Fixed — shared coordinates for Kottke smoothing (#833)

- Build uniform-grid smoothing coordinates from the same exact host-float64
  node spine used by rasterization, removing a separate `jnp.arange` path.
  Correction (2026-09-16 re-audit, see the #833 entry at the top of this
  section): the positions are the correctly rounded float32 of that spine at
  x64=0, not flag-independent, and smoothed-ε x64-invariance was not achieved.

### Fixed — MSL geometry and historical Z0 provenance (#752)

- Distinguish the validated conductor-plane gap from dielectric material
  extent in preflight, without predicting Z0 accuracy from either metric.
- Locate declared faces on canonical absolute coordinates independently of
  material availability; use both absolute faces in offset/graded-grid advice.
- Retire legacy sweep/anchor generation that could overwrite frozen records
  or combine old Z0 with current geometry. `--show-archive` provides explicit,
  hash-verified historical inspection; the original data remain unchanged.
- Provide a separate matched-geometry six-point measurement recipe with raw
  records and explicit quality screens. Clarify that the historically named
  HJ helper is a simplified formula; its API and numerical behavior are unchanged.

### Fixed — weekly fixture and verdict regressions (#940)

- Address the two-slab guide's material override on the padded grid so the
  declared slabs clear its vacuum-mode sources and reference stencils.
- Judge the ordered pytest subprocess by its exit code; expected warning
  prose containing `failed` no longer turns a passing run into a failure.
- Qualify the coax silence control with two finite records at the existing
  inclusive -40 dB threshold, removing its auxiliary -60 dB fixture margin.
  Retain the run length, hot/AD controls and unexplained historical decay shift.

### Fixed — Leontovich oracle fixture and observable pairing (#947)

- Tile the guide's graded absorber with canonical node bounds, removing a
  zero-conductivity gap and eight displaced ramp values introduced during
  the #834 coordinate transition. Restore the original endpoint diagnostic
  after a controlled comparison, keeping the 1% field-fit and 9% alpha gates.
- Predict Ez from the Hy-fitted modes using each mode's wave impedance and
  actual Yee sample coordinates. Add fast full-ramp and analytic comparator
  checks; clarify the existing weekly `slow_physics` coverage.

### Fixed — forward results expose recorded-probe settling (#919)

- Expose `ForwardResult.settling_db` and `settling_witness` from retained
  user-probe records, using the same decay ratio and coverage floor as
  `run()`. Missing, short or underflowed records report absence. Automatic
  source-position records and driver-internal probes do not supply coverage.
- Keep the host diagnostic outside the differentiated solver, with numeric
  probe provenance in the result and quiet lazy property reads. Eager
  forward calls retain the existing NTFF/field-DFT warning scope.
- Include both quadratures of complex records in the shared power ratio,
  so a phase rotation cannot erase a settling witness. Normalize amplitude
  before squaring to avoid overflow/underflow; any selected NaN/Inf record
  makes the witness unavailable and is named separately from underflow skips.

### Fixed — cv06b falsifier inputs and scope (#953)

- Realize the narrow stub on five geometric intervals with the baseline centre,
  and hold grid, materials and resolved probes fixed across geometry controls.
- Apply the unchanged G1 frequency gate only to baseline; report perturbed-arm
  frequency diagnostics while preserving the narrow bandwidth/depth criterion.
- Preserve historical outputs, qualify the controlled arms with retained raw
  records, and clarify that nearest-node residuals are not extent-error bounds.

### Fixed — finite flux windows exclude absorber cells (#910)

- Clamp explicit `add_flux_monitor(size=...)` windows to physical interior
  cells on both grid lanes, excluding CPML and the trailing bounding-node
  slot. Warn on physical endpoint overflow, distinguish coordinate roundoff,
  and reject empty apertures or malformed size/centre pairs before stepping.
- Preflight exposes requested/realized bounds in metres through
  `report.flux_regions`, using the same cell selection as the runners.
  `size=None` retains the legacy full allocated plane.

### Fixed — MSL clearance and accuracy claims (#726)

- **BREAKING for unequal MSL reference impedances:** return standard power-wave
  S and expose the actual per-port `reference_impedances`, separately from
  fitted Z0 and load resistance. Equal-reference wave scaling is unchanged.
  Raw dump v4 declares power waves; replay preserves v3 voltage-wave semantics
  and refuses historical records lacking verified S references.
- Interpolate bracketing transverse H samples to the existing voltage E-node
  plane using physical grid coordinates before forming MSL current and S.
  Preserve the temporal correction, port signs and reference impedances.
- Expose `probe_clearance` separately from the relative low-signal `reliable`
  mask; report resolved probe positions and signed reflector gaps without
  treating the layout recommendation as an accuracy certificate.
- Qualify layout and fitted-Z0/beta warnings, and document the first-probe
  reference planes and analytic S normalization separately from fitted Z0.
- The cv06b comparison holds source/DUT fixed, checks both realized probe
  ladders before solving, preserves unprojected results, and refuses a numeric
  comparison when settling fails. Retire the historical short experiment's
  unsupported unit-reflection verdict; report observation sensitivity without
  an exact-unit-reflection or blanket accuracy claim.

### Fixed — experiment deadlines survive blocked native execution (#790, #978)

- A supervisor enforces the submitted timeout independently of the computation
  process, then reaps it before recording failure/cancellation or releasing CPU
  capacity. The budget includes child startup, preflight, solve and export.
- Successful artifacts, final progress and terminal state are published in one
  transaction; an already-recorded cancellation wins. Retried diagnostics keep
  their originally registered bytes and hashes.
- Reopened-service cancellation uses the same durable request. Windows avoids
  terminating its supervisor to send that request; Linux also kills native
  execution if its supervisor dies unexpectedly.

### Fixed — wire-port gaps follow realized terminal geometry (#929)

- Uniform-grid preflight finds the nearest in-column PEC contact beyond one
  cell, including filament endpoints, and reports the measured distance.
  A gap remains a warning; its coupling mechanism is not inferred.
- cv05/cv15 require the registered feed's actual source span to meet their
  identified ground and patch planes before field solves. Stale geometry
  metadata, an intermediate conductor, or an entirely shorted source cannot
  certify these explicitly galvanic validation cases.

### Removed — unused stage-6 voltage de-embedding prototype (#794)

- Retired the standalone prototype and its duplicate inclusive-edge voltage
  integrators. Its numerical reports remain historical; the retained plane
  diagnostics use the production modal-voltage primitive.

### Fixed — MSL sources distinguish bounding nodes from driven edges (#729)

- Microstrip source and load support now excludes the normal edge above
  the substrate's upper bounding node. Mode normalization uses that cell
  count, and port clearing preserves normal PEC edges inside a volume trace.
- The uniform forward path uses the shared port-frame conversion for both
  x- and y-directed feeds, matching the run path's physical source position.
- MSL ports reject missing or displaced conductor planes and metal crossing
  the source interval before stepping, including when preflight is skipped.
  Plane rounding follows the conductor rule; Kottke runs check their actual
  frozen edges. Forward density reservation includes every source-edge owner.
- Direct coax-to-MSL setup preserves registered junction materials at and
  above the junction node and refuses unsupported lossy sheets. Its MSL
  reader shares the registered centre and bounding planes with other paths.

### Fixed — GPU passivity projection honors its reconstruction precision (#729)

- The concrete S-matrix projection now factors and reconstructs its small
  matrices with host double-precision LAPACK. GPU multiplication and SVD
  factor errors could exceed the clipping margin, return an active matrix,
  and amplify small differences between rotated MSL fixtures. The clipping
  rule, returned dtype and device placement, raw measurement retention, and
  AD-path exclusion are preserved; nonfinite bins still reach their audit.

### Fixed — resonance extraction preserves finite-record modal content (#872)

- Harminv excludes FIR boundary transients during automatic decimation and
  retains the caller's relative rank threshold. Joint complex amplitude fits
  prevent overlapping modes from corrupting the reported dominant mode;
  real records retain the positive-frequency conjugate's phase. cv02 uses the
  actual retained analysis duration in its existing Q gates and record planner.
- Automatic decimation preserves the pencil capacity requested by `max_modes`
  and `pencil_parameter`, preventing short multi-mode records from shrinking
  below the dimensions needed for their fit.
- The discrete NU chain model balances its recurrence and boundary equations
  before solving, preserving the existing replay tolerance across BLAS kernels.

### Fixed — public validation numbers follow the regenerated #931 artifacts

- cv07 Sheen LPF now reports the shipped rfx passivity-correction footprint:
  **3/120 bins above 0.05, worst 0.6571609**, all above **17 GHz** and none in
  the **5–15 GHz** null band. The realized strip is coarser at unchanged
  **dx = 200 µm**, so this high-band extraction change does not establish an
  in-band physics regression. Passband median Re(Z0) is **51.91227 Ω**;
  Palace structure distance is **2.8668 %** for rfx versus **0.6644 %** for
  OpenEMS. The separate first-null argmin distance is **2.3756 %**.
- Carrier assertions are tied to committed evidence, and the sweep covers
  regenerated patch, notch, MSL phase, waveguide, iris, dispersive-slab and
  nonuniform-cavity artifacts. Dated measurements retain their original
  values with current-path qualifications where regenerated files replaced
  the evidence at the same path.

### BREAKING — the lattice ownership contract: a conductor is a volume, a sheet or a wire, and the declaration says which (#931)

`two_plane` is **removed**. Passing it raises `TypeError` — no deprecation
period, no replacement keyword. Realized PEC geometry changes on every lane.
Models with no conductor body are bit-identical to 1.x.

**The contract.** An E component is PEC if and only if its own location lies
inside the closed conductor region. That one sentence, evaluated for a 3-D, 2-D
and 1-D region on the Yee lattice, gives the three rows:

| kind | what it is | declared by | E edge is PEC iff |
|---|---|---|---|
| volume | a set of primal cells | `sim.add(shape, material=<pec>)` — Box, Sphere, Cylinder | the edge is incident to an occupied cell |
| sheet | a footprint on ONE node plane, zero thickness | `sim.add_thin_conductor(shape, ...)`, or a zero-thickness `Box` through `sim.add()` | the edge lies in the plane and both of its end nodes are in the footprint |
| wire | a 1-D path of edges | `PolylineWire` below half a local cell in radius | the edge lies on the path |

Full normative statement, index conventions and worked contrasts:
`docs/design_notes/20260906_plan_realign_lattice_ownership.md` and the public
page [How conductors land on the
lattice](docs/public/guide/materials-geometry.mdx).

**What changed in realization.**

- A PEC **volume** realizes tangential walls at **both** of its drawn faces and
  shorts every normal edge between them, at every thickness, on every axis, with
  no flag. Drawn extent equals realized extent. Before 2.0 the far (`hi`) face
  was never a wall at any thickness, and `two_plane=True` put it back for one
  cell only.
- PEC volumes are sampled at **cell centres**, half-open at the tie
  (`lo ≤ x_{i+½} < hi`), instead of at node coordinates. On node planes this
  gives the same cells as before; off-lattice it rounds each face to the
  **nearest** plane instead of always outward or always inward. A Sphere centred
  on a node now realizes symmetric about that node (the old rule was one cell
  short on every `+` side). **Dielectric sampling is untouched** — node
  coordinates, half-open — so every dielectric-only fixture is unchanged.
- A **sheet owns no cell**: it contributes nothing to the PEC cell mask, writes
  no `eps_r`/`sigma`, and is realized on exactly one node plane — the plane
  nearest the shape's mid-plane, an exact half-cell tie resolving to the LOWER
  plane. The E component normal to a sheet stays live. Footprints on the same
  plane are unioned before the edge rule, so abutting sheets realize seamlessly
  instead of leaving a slit. For a Box shape the footprint is sampled **closed**
  `[lo, hi]` on the two in-plane axes, so the drawn rectangle is realized
  exactly, including its `hi` row.
- A lossy (`surface_impedance_f0`) sheet uses the SAME footprint and the SAME
  edge set as a PEC sheet, so the #677 G4 identity — `f0` toggles loss, never
  geometry — holds by construction rather than by a test comparing two rules.
- `PolylineWire` with radius below half a local cell is a filament on the
  lattice path joining the nearest nodes of consecutive vertices; a diagonal
  segment now raises instead of silently rasterizing to disconnected nodes.

**New refusals, raised when the grid exists** (nothing is inferred from raster
thickness or drawing direction). They fire at `run()` / `forward()` / `preflight()`,
NOT at `add()`: whether a shape is thinner than one cell is a question about the
LATTICE, and `add()` has no grid to ask. A `try` around `sim.add()` catches
nothing; put it around the call that builds the grid.

- a PEC shape with `0 < extent < one local cell` on any axis of its drawn
  bounding box raises — declare a sheet or resolve the thickness;
- a PEC shape that rasterizes to ZERO cells raises, naming `PolylineWire` for a
  filament and the minimum radius for a volume (the #369 silently-vaporized-metal
  class);
- a `Box` with exactly one zero-extent axis IS a sheet declaration and is
  realized as `add_thin_conductor` would realize it; two or three zero-extent
  axes raise;
- `add_thin_conductor()` with a shape thicker than one local cell along its
  normal raises.

**One source, every consumer.** `rfx.boundaries.pec.realized_pec_edge_masks(
cell_mask, sheets, wires, periodic)` is the only function that turns geometry
into PEC edges, with two helpers on top: `realized_wall_planes(edge_masks, axis,
...)` and `edge_is_pec(edge_masks, component, i, j, k)`. Consumers that
re-derived metal from `pec_mask` read these instead. Classification lives in
`rfx.geometry.rasterize_grid.classify_pec_entry` / `sheet_spec_from_shape`.
`clear_edges(edge_masks, cells, component=)` replaces the old
`pec_mask[cell] = False` port clearing, and a port releases **the one component
it drives** — releasing all three opens the two edges tangential to the port at
its foot, which where the foot stands on a conductor's node plane are that
conductor's wall (measured: 2 of 40 wall edges on a PEC block's top face, 7/7 Ex
and 7/7 Ey along an MSL feed width on the ground plane).

**Sheets and wires leave the assembler through collectors, and no lane drops
one.** Because a sheet owns no cell it cannot be returned in the PEC cell mask;
it comes back through the `pec_sheets=` / `pec_wires=` out-parameters. Omitting
them on a model that has one is now an error naming the caller, so a path that
would step or report a conductor-free model cannot be written by accident.
Every lane either realizes what it collected or refuses by name: the three
coaxial S-parameter helpers (`compute_coaxial_s_matrix`,
`compute_coaxial_line_reflection`, `compute_coaxial_two_port`) step from
material arrays only and raise `NotImplementedError` on a declared sheet or
wire, and `validate_subgrid()` reports
`subgrid_pec_sheet_or_wire_unsupported` for the model
`run(solver="subgridded")` refuses. Reads follow the same source:
`conductor_mask()` now includes a filament's path nodes (new helper
`rfx.boundaries.pec.wire_node_footprint`), `fidelity_report()` cross-checks its
own sheet resolution against the assembly's and reports a drift finding, and
`plot_geometry_2d_slice()` overlays the realized conductor footprint and picks
the slice carrying the metal — a sheet writes no `eps_r`, so the permittivity
cross-section of a clad board used to come back as bare laminate.

**Removed surfaces.** `two_plane` on `sim.add()` and `_GeometryEntry`, the IR
field, `_two_plane_cell_mask`, `_refuse_two_plane`, `two_plane_extension_masks`,
`_place_at_next_plane` and the per-lane ctx fields; `resample_sheet_node_materials`,
`sheet_normal_live_axis_masks`, `_subcell_box_axis_window`, `_statics_on_coords`,
`collect_thin_conductor_sheet_inputs` (a sheet has no "own cell" to re-sample);
`tests/locks/test_two_plane_pec_slab.py` and the resample tests. There are no
per-entry realization knobs: a test greps `rfx/` for `two_plane` and for
`realization=`-style keywords on geometry entries and fails on a hit.

**What the contract does NOT cover.** Three paths put metal in a domain
without a conductor declaration, and confusing one of them with the contract is
the easiest way to misread a 2.0 result:

- **domain-boundary PEC** (`boundary="pec"`, `BoundarySpec` faces) is a wall of
  the box, not a body — tangential E is zeroed on the face plane itself.
  Unchanged; the boundary-PEC crossval cases are the controls for this release
  and must come back bit-identical.
- **a σ fill through the low-level rasterizer** —
  `rasterize(grid, [(shape, 1.0, 1e7)])`, and the shell and pin
  `stamp_coaxial_line()` stamps. A lossy VOLUME model: it damps the field
  inside conductive cells, zeroes no edge, reports no wall plane, and samples
  its cells at NODES rather than at cell centres. Unchanged. Bringing this
  family under the contract is a follow-up, not part of 2.0 — measured price on
  the Mie sphere at ka = 0.5: 1082 σ-filled cells against 1123 for the same
  sphere declared as a PEC volume, an a_eff shift of about 1.2 %.
- **subpixel smoothing** (`subpixel_smoothing="kottke_pec"`, Dey–Mittra
  conformal) keeps its own interior selection and its own weights. One
  composition did change: on the waveguide lane the conformal path now applies
  the realized PEC edges together with Dey–Mittra where it previously applied a
  σ fold and Dey–Mittra. That is the σ fold this release replaces, but no test
  covers a curved conformal body, so treat it as an untested edge.

**IR.** The design-interop IR is at v2: the required `two_plane` boolean is gone
and sheets are expressed directly. A document carrying `two_plane` is refused
with a message rather than ignored.

**Reporting.** `fidelity_report()` prints, per PEC entry, the drawn extent
against the realized wall planes on each axis, in input units.

**Migrating a 1.x model**, in priority order:

1. foil drawn as a one-cell PEC Box (ground planes, patches, traces) →
   `add_thin_conductor` with the SAME physical corners. The realized plane is
   the one it lands on today for a face-registered one-cell Box;
2. foil drawn one cell OUTSIDE its interface to park the wall on that interface
   → draw it AT the interface as a sheet and delete the `two_plane` flag;
3. walls, irises, posts and plates drawn as volumes → drawing unchanged; the
   realization gains its far face. Every number derived from the old
   realization — oracle inputs, fixture values, lock values, gate bounds — is
   recomputed from the drawn geometry, and the compensation that produced it is
   deleted, not re-tuned;
4. anything that pinned the old mechanics is rewritten against the contract or
   deleted with it.

**Earlier entries this supersedes** (left in place as dated history; a reader
grepping the CHANGELOG should not follow their recipes):

- **#493** — the waveguide-obstacle drawing recipe: "the realized extent is one
  cell short of the drawn extent, entirely at the hi face", the transverse
  identity `(n_open + 1) * dx`, and the two-condition recipe (interior corners on
  cell midpoints AND metal depth an exact number of cells). Under the volume rule
  the realized aperture is the drawn one, transverse and longitudinal alike;
  midpoint corners remain harmless but are no longer load-bearing. Its live
  hand-copy in `docs/guides/sparameter_support_matrix.md` was rewritten in the
  same change.
- **#740** — cv15's `two_plane=True` ground fix and the +55.0 % electrical
  thickness it corrected. The keyword no longer exists; the ground is declared as
  a sheet at the substrate floor and cv15's numbers are re-measured for this release. #767 (the
  checker that could not see a sheet's cavity) is closed by construction: the
  cavity check reads `realized_wall_planes`.
- **#802/#807** — "a `Box` face declared on a node multiple realizes per the
  half-open `[lo, hi)` convention — the lo-face node kept, the hi-face node
  dropped". This still describes **dielectric** sampling, which is unchanged. It
  no longer describes conductors. The one-cell tie rule in that entry **survives**
  as the sheet plane-selection rule, deliberately, so existing one-cell sheet
  declarations land where they landed.
- **#674** — "the shape must rasterize to exactly one cell layer along its normal
  and at least one cell". The requirement is now plane-based: no thicker than one
  local cell along the normal, realized on one plane.
- **#702** — re-sampling a one-node sheet's own cell material at its live edge.
  Deleted with the mechanism. The one physical case it served — a stack-up drawn
  with a slot for the foil — becomes a preflight finding (`sheet_slot_vacuum`)
  instead of a silent re-sample.
- **#544/#556** — the wire-port dead-cell advisory against "the SAME assembled
  `pec_mask`", and port-cell clearing "unaffected under the thin-sheet rule".
  Live/dead is now `edge_is_pec` on the port's own component; clearing is
  `clear_edges`. "The thin-sheet rule" names the deleted rule.

**Landed with the phase-2a migration branches (2026-09-07).** Per-area entries
contributed by the migration groups; every number below is measured on the
merged tree, and each artifact it names is re-solved or it does not ship.

*Preflight* (input-fidelity only; owns no solved artifact):

- NEW findings `pec_box_subcell`, `pec_zero_cells`, `pec_realization_refused`
  (errors), `pec_box_one_cell` (warning), `sheet_plane_realized` (info; warning
  on a half-cell tie), `sheet_slot_vacuum` (warning, error-grade) — the lattice
  ownership contract's per-declaration realization report (#931 §3).
- REMOVED `sheet_live_edge_material_mismatch` (#703 check 2) with the #702
  resample it guarded; `_LIVE_EDGE_RTOL`, `_CAVITY_SHEET_CELL_FILL_FRAC`,
  `_CAMPAIGN_SUBCELL_FACTOR` gone; `_CONGRUENCE_SPREAD_TOL_CELLS` →
  `_CONGRUENCE_SPREAD_TOL_EDGES`.
- Every conductor-reading preflight check (`port_in_pec`, the wire-port
  advisories, the waveguide guide width, the coax junction ring, the NTFF wall
  test, the sheet-cavity report, thin metal on NU) reads
  `realized_pec_edge_masks` / `realized_wall_planes` / `edge_is_pec` instead of
  a cell mask or a bounding box; the `≤ 1.5·dx` thin-PEC H exemption is gone
  (#929); a sub-aperture waveguide fixture's guide reads 40 mm, not 42 (#868).
- Preflight builds its conductor context once per configuration
  (`Simulation._campaign_ctx`).

*Examples and the declarative front end* (BREAKING):

- Every etched conductor in `examples/` is now declared with
  `add_thin_conductor` on a zero-thickness Box — a SHEET, one node plane, no
  cell — instead of a one- or two-cell `Box(..., material="pec")`. Affected:
  `patch_antenna_demo` (ground, patch), `nonuniform_patch_demo` (ground,
  patch), `ports_and_sparams_101` (microstrip ground, trace),
  `examples/config/microstrip_thru.yaml` (ground, trace). A conductor with
  physical thickness — an imported CAD solid, a plate, a PEC sphere — stays a
  Box and gains its far wall.
- `examples/config/microstrip_thru.yaml` gains a `thin_conductors:` block. A
  config file that declares foil as a `geometry:` PEC box now gets a VOLUME,
  and a box thinner than one cell is refused outright.
- Two shipped tutorials solved a board thicker than the one they declared,
  because the mesh reserved a cell for a foil that the old rule realized as a
  plane: `patch_antenna_demo` solved 1.905 mm against a declared 1.524 mm,
  `nonuniform_patch_demo` 2.0 mm against 1.5 mm. Their recorded frequencies
  and mode lists move (VESSL 369367259175 / 369367259177).
- `examples/tutorials/ports_and_sparams_101.py` reports microstrip readiness
  from `report.ok` rather than an empty report, matching its waveguide leg.
- Fixed: `examples/tutorials/slab_rt_flux_monitor.py` no longer nudges its
  slab's upper corner down by `dx/2`. The stated reason ("an inclusive-bounds
  Box") named a convention that does not exist; what the nudge actually dodged
  was a float knife edge — `CENTER_X + D_SLAB/2` lands one ulp above the node
  and the slab realizes eleven cells against a ten-cell Fresnel oracle. The
  corners are built from cell indices and the realized extent is asserted.
- Fixed: `scripts/msl_flux_ratio_dof.py` imported rfx from a hard-coded clone
  path, which is a prefix of every sibling worktree's path, so its "is this
  checkout" guard passed while running a different tree's rfx.
- Changed: `scripts/_gallery_v3_patch_figs.py` moves from 1 mm to 0.5 mm cells
  so both faces of the 1.5 mm board are node planes (its ground and patch were
  half-cell PEC Boxes, which §1.5 refuses; the old rule realized a 2.0 mm board
  while every label said 1.5 mm; gallery assets cost ~10x per case).
  `scripts/patch_edgefed_s11_validation.py` moves from dx = 0.197 mm to
  dx = h_sub/4 = 0.19675 mm with its three foils ON the board faces (realized
  board 788 µm with a buried trace sheet → 787.0 µm = declared; its committed
  locks move). `scripts/precompute_gallery_artifacts.py` reads its stack
  coordinates back from the built graded mesh (fixed coordinates realized a
  1.361 mm cavity against a declared 1.5 mm).

*Validation scripts under `validation/research/` and `validation/tmtt_paper/`*:

- BREAKING: `validation/crossval/20_msl_phase_referee.py` refuses a pre-#931
  rfx fixture by name (`_stage_b_layout` raises when `meta` carries no
  `trace_wall_planes_realized`) instead of falling back to the declared board,
  and `scripts/diagnostics/build_msl_thru_phase_dx50um_reference.py` refuses
  `--patch-realized-only` on one. Both re-pins are a re-solve: the contract
  changed rfx's realized MSL trace, so the committed arrays are stale physics
  and a metadata patch would label them as current.
- Every microstrip foil in `validation/research/` and `validation/tmtt_paper/`
  is declared as a sheet (a zero-thickness Box) at the interface it sits on,
  instead of a 1-cell PEC Box that used to realize as a single wall plane and
  now realizes as a slab of metal: `thru_feedpost_deembed.build_thru`,
  `thru_feedpost_twoseg_extraction.build_singlepost`,
  `issue770_offdiag_adjudication.build_fix_t`, `msl_stub_notch_tuning.build_sim`.
- The beam-steering reflector plate is declared on the simulation
  (`validation/tmtt_paper/beam_steering_superstrate.py`) instead of being
  injected as `forward(pec_mask_override=)`. Preflight now sees it, and its
  realized aperture is the declared 1.5 λ exactly — the cell write was one
  cell too wide.
- The P-C trace in `validation/research/convergence_floor/fixture.py` and
  `validation/research/multiband_nu/w4r_port_supraconvergence.py` is drawn on
  NODE planes; the half-cell "knife-edge-free" margins are deleted. They were
  a workaround for the old node sampler dropping a face exactly on a node, and
  under centre sampling they shift the body by a cell.
- The rfx MSL phase-referee trace (cv20) stays a VOLUME by decision, with the
  measurement that forced it recorded in the script: a sheet at the declared
  254 µm snaps to the 250 µm node on this off-lattice board and ends up buried
  under 50 µm of realized laminate.
- Known issue, not fixed here: `rfx/fidelity.py` audits a PEC VOLUME's
  declared-vs-realized bounds with the shape's NODE sampler (`_entity_mask`
  calls `entry.shape.mask(grid)`) while the solver realizes PEC volumes from
  cell CENTRES (`pec_volume_cell_mask`). Measured on the cv20 board they
  disagree by exactly one cell on both y and z. Consumers that need a
  conductor's realized bounds must read `realized_pec_edge_masks` /
  `realized_wall_planes` (design note §1.7); the cv20 fixture producer was
  switched to it.

*Tests, locks and measured consequences*:

- BREAKING (measured on the workspace's own patch board, `dx = 196.75 µm`): a
  fixture that drew a foil as a one-cell PEC Box gets two walls where it had
  one unless it is migrated — as one-cell Boxes the ground and patch realize z
  walls `{28, 29, 33, 34}` and a patch 44 × 52 edges wide; declared as sheets,
  `{29, 34}` and 42 × 50, which is what the pre-2.0 rule gave the same
  declaration.
- A sheet's closed in-plane footprint moves in-plane extents: a 5.0 mm strip on
  a 0.5 mm cell realizes 5.0 mm where it realized 4.5 mm before. Boards whose
  in-plane faces are OFF-lattice are unaffected (closed and half-open pick the
  same nodes).
- The waveguide S-parameter lane applies the realized PEC edges instead of
  folding the PEC cell mask back into a `sigma = 1e10` fill. A hard electric
  wall and a 1e10 S/m lossy volume both reflect with magnitude ~1 and not with
  the same phase; measured on the chain battery's `pec_short` DUT,
  `max|ΔS| = 0.938` (coarse rung) and `0.498` (mid rung), while the empty
  guide reproduces to 2.5e-6. On the same lane cv11's pec-short |S11|
  magnitude deficit moved 0.0146 → 0.0560 (VESSL 369367259194; the trim A/B
  369367259198 attributes it to this change, not to the script) — an open
  item for the core, recorded, not absorbed into a gate.
  **Adjudicated 2026-09-07** (`scripts/diagnostics/pec_short_lane_ab.py`,
  per-bin |S11| + port time records, both checkouts): the 0.0560 was NOT the
  lane. cv11 drew its shorting plug to the DECLARED 22.86 × 10.16 mm
  cross-section; the grid realizes the guide as 23 × 11 mm and a volume's
  face rounds to the nearest node (§1.1), so the plug's top face landed at
  10.000 mm under a wall at 11.000 mm — a one-cell vacuum slot along the
  top broad wall that carried Ez past the "short" (single-run |S21|
  0.22–0.33; the pre-#931 node sampler had filled that row by accident).
  Drawn to the realized walls the leg reads [0.9980, 1.0019] / 3.26°,
  equal to the pre-change baseline to four decimals; the far face and the
  window do not matter, a sheet-declared short drawn to the walls reads the
  same, so the lane applies sheets. cv11, the validation battery's
  `test_pec_short_s11_magnitude` (same slot on its 2.14 mm auto mesh) and
  the broad-E5 live anchor now draw their shorts to the grid's realized
  walls and assert a full-cross-section front wall at build time. The
  preflight finding this adjudication owed — "conductor face rounds away
  from a domain wall it was drawn to" — LANDED, see the next block.
- Microstrip trace width (BREAKING for quoted numbers): a trace declared as
  foil is a sheet, and a sheet's footprint is the closed node rectangle. On the
  canonical dx = 63.5 µm / 254 µm board the realized GEOMETRIC width (node
  span, what `fidelity_report` prints) is 571.5 µm where the pre-2.0 rule
  reported 635.0 µm for the same drawing. Which width a quasi-TEM formula
  should take is a measurement, not a translation, and two groups read it
  differently: crossval-B takes the ELECTRICAL width n_rows·dx = 635.0 µm
  (historically, Re(Z0) 46.48 Ω on the pre-#931 cv06b run matched Hammerstad-Jensen at 635
  µm to 0.65 % and at 571.5 µm by 5.9 %), tests-crossval takes 571.5 µm
  (HJ 49.39 Ω). The cv06b re-solve (VESSL 369367259191) now measures
  **48.19205 Ω** (`cv06b_build_falsifiers_summary.json::criterion_A_baseline.z0_median_ohm`),
  so the old 46.48 Ω agreement is historical evidence, not the current leg.
  The electrical-width attribution remains a separate physics question; this
  docs correction does not settle it.
- Added: `tests/locks/test_volume_sheet_cavity_ladder.py` — the eigenmode
  witness for the two declarations. One parallel-plate cavity, metal starting
  at the same coordinates, declared twice: volume 52.3341 GHz on the 16-cell
  ladder, sheet 49.8924 GHz on the 17-cell ladder, each within 0.07 % of its
  own prediction and more than 4.7 % from the other.
- The three patch lock boards (`tests/locks/test_patch_edgefed_*`, the NU twin)
  are redrawn with each foil ON the laminate face it bounds: their reserved
  foil cell was vacuum in series with the cavity once the #702 resample went
  (preflight's #703 check read +84.5 % / +45.9 % on `sum(d/eps)`). Locks
  re-pinned from confirm runs: Board H Leg A −6.17 → −1.886 % (`NUM_PERIODS`
  120 → 200), Board S crossing 8.8189 → 7.7620 GHz, sheet-cavity pair
  (25.1741, 30.2153) GHz, Leontovich endpoint 0.87333.

**Known issues fixed after the phase-2a merge (2026-09-07).** Two defects the
migration surfaced are closed on this branch, both with the measurement that
closed them:

- Fixed — distributed non-uniform lane: a body whose cell was a rank's FIRST
  real cell reached its neighbour un-zeroed. The scan body exchanged the E ghost
  rows BEFORE the PEC mask and soft-occupancy stages, and those stages act on
  real cells only (ghost rows forced False by design, one owner per cell), so
  rank 0's ghost copy of the seam plane was taken before rank 1 zeroed it and
  rank 0's next H update read a stale, non-zero plane. Hard mask and soft
  occupancy failed identically, because the stale value came from the exchange
  rather than from either rule. The E ghost exchange is now the LAST stage of
  the E half-step, so a ghost row is a copy of the owner's finished real row —
  the placement the H half already gives the PMC face. Measured (Class B
  final-step relative error, gate `5e-5`, 16x8x8, 2 ranks, 30 steps): one cell
  AT the seam `2.107e-01` → `7.773e-08`; one cell 3 inside rank 0
  `4.897e-06` unchanged; three cells straddling the seam `2.131e-06` unchanged;
  no body at all `9.437e-06`. The three-cell fixtures never saw it: with body
  cells on both sides of the seam the H that reads the stale ghost sits inside
  the body and feeds only PEC edges. The T3 group's two seam fixtures lose their
  `xfail(strict=True)` markers and pass
  (`tests/unit/runners/test_distributed_nu_kernel.py`).
- Added / fixed — preflight finding `pec_face_short_of_domain_wall` (WARNING):
  a PEC VOLUME whose own realized wall plane sits exactly one node inside a
  NON-absorbing domain face. `Grid` realizes a declared domain by
  `ceil(extent/dx)` while a volume's face rounds to the NEAREST node, and the
  cell left between them is a parallel-plate line along that wall, open at both
  ends — the cv11 pec-short slot above, worth the whole `0.0146 → 0.0560`
  step. The check reads the entry's own `realized_wall_planes` against the
  grid's `interior` slices, per volume, per axis, per side: on cv11's drawing at
  `dx = 1 mm` it fires once on `z_hi` (10.16 mm rounds DOWN off the 11 mm wall)
  and not on `y_hi` (22.86 mm rounds UP onto the 23 mm wall). Silent on a patch
  in a CPML box, on a post inside a PEC cavity and on a slab drawn wall to wall.
  Before 2.0 the node-half-open sampler happened to include the top node, so
  nothing had ever had to say it.

**Recomputed artifacts.** No number in this repository was translated,
re-tuned or hand-edited for this release: a crossval case, example, fixture or
lock with a conductor body is re-solved from its migrated declaration or it
does not ship. Each case's before/after values and its VESSL run id live in
that case's results directory and its commit, not here. Dielectric-only cases
(cv04, cv17, cv22, cv23 and every example without a conductor body) must come
back bit-identical, and that identity is the change's own falsifier.

### Added — `make_band_profile`: interface-exact, ratio-law-exact band profiles on any axis

`rfx.make_band_profile(edges, cell_sizes, *, max_ratio=1.4, protected=None,
boundary_cell=None, min_cells=1)` (in `rfx.nonuniform`, exported on `rfx`)
realizes a declared 1-D stack as a cell-size profile whose every interface
lands on a node plane (to 1e-12 m), whose every adjacent-cell ratio is at
most `max_ratio` — including the seam between two PROTECTED segments, where
the coarser one is refined (more cells) because no ramp can sit between
them — and whose sum equals the declared span exactly. Ramps are geometric,
placed inside the coarser free segment on whichever side needs one, ascending
and descending, and a free run's plateau is solved so the run fits its span
without a rescale. `boundary_cell` pins both end cells bit-exactly, which is
the `dx_profile` / `dy_profile` CPML contract, so the same function serves
all three axes. Pre-declared falsifiers and measurements:
`docs/design_notes/20260907_nu_band_profile_predeclaration.md`; pins in
`tests/unit/nonuniform/test_band_profile_builder.py` (a 5-layer PCB stack,
a seeded 400-stack fuzz, an in-plane round trip through `Simulation`).
Measured on the PCB stack (core 0.8 | prepreg 0.1 | core | prepreg | core mm,
dx 0.2 mm): the old auto-z smoothing left a core|prepreg seam at ratio
8.000 (66.7 um beside 8.33 um, 25 ratios above 1.4); the builder realizes
it at <= 1.4 everywhere (23-cell cores of 34.783 um beside 4-cell prepregs).

Review pass (same lane, second pass): `boundary_cell` with an end segment
whose span equals the pin now ramps the neighbour from the pin or raises
(it returned a ratio-10 seam silently); `max_ratio` must be finite and
`>= 1.0001` (NaN and inf were accepted; the plateau solve now uses
closed-form ramp sums — 1.0001 on a 40-cell profile 8.5 s -> 0.03 s); two
edges closer than 1e-12 m or a profile past 1,000,000 cells raise instead
of looping (a 1e-9 m protected sliver between 1 mm blocks asks for 1.4e6
cells); columns of tens of metres with a seam exactly on the ratio law no
longer raise a false "cannot hold its ramps" (step-count slack 1e-12 ->
1e-10). The refinement of a coarser protected block costs cells AND, when
that block held the coarsest declared cell, a smaller minimum cell (dt):
410 of 3000 seeded stacks realize below their declared minimum, worst
0.31x (docstring, design note).

### Changed — `make_z_profile` and the auto-configured z mesh now run on that engine

- `make_z_profile` (same signature) is now what its docstring said:
  fine -> coarse -> fine inside every segment, `dx_fine` at every feature
  plane and at both domain ends. Measured on
  `make_z_profile([1.0, 1.2, 2.5, 2.7] mm, 4 mm, 50 um, 200 um, 1.4)`: the
  old loop emitted a 4.527 jump (226.4 -> 50 um) and ended on a 188 um cell;
  now max ratio 1.352, both ends 50 um, all features on nodes. The public
  guide no longer tells you to run `smooth_grading` on its output.
  `grading <= 1` still means no grading (uniform `dx_fine`, as before); a
  feature outside `[0, domain_z]` now raises (the old loop extended the
  column past `domain_z`: sum 5 mm for a 4 mm domain) and features closer
  than 1e-12 m are one plane (0.1 + 0.2 mm beside 0.3 mm used to become a
  5e-20 m cell).
- `auto_configure` z meshes, assembly step (defect present on main): an air
  gap narrower than dx/2 between or around dielectric layers was DROPPED
  from the column (two 0.8 mm cores 50 um apart at dx 0.2 mm gave a
  3.95 mm column for a 4.0 mm domain, interfaces off by up to 50 um; dx
  10 mm on a 4 mm domain gave a 0.8 mm column of 4 cells) and overlapping
  z features — bounding boxes of any two non-PEC shapes — EXTENDED it. The
  column is now partitioned at every distinct feature boundary, every gap
  is an air run of whatever width, and a feature outside the column
  raises. Stacks of disjoint layers with gaps wider than dx/2 realize as
  before.
- `auto_configure` z meshes (`_make_dz_profile`): the thirds rule is applied
  exactly as before, then the band engine smooths at 1.3 with every
  post-thirds block passed through verbatim, every air run ramped from the
  block's actual edge cell and renormalized to its declared length, and —
  new — a seam between two ADJACENT dielectric blocks refined to the cap.
  The #763 locks hold unchanged (demo block bit-identical, dz_min 21.167 um,
  column 1.754 mm). On the PCB stack: nz 45 -> 115, dz_min 8.333 um
  unchanged (it is the prepreg's thirds sub-cell — an ownership question
  handed to #931), every block seam 1.280. A float-ceil quirk that gave one
  0.8 mm core 5 cells and its identical neighbours 4 is fixed (1e-9 relative
  tolerance on the quotient).
- Support matrix: the multi-band row now states the transition law (ratio,
  local cells per wavelength, band width) instead of "up to 3 fine bands",
  with a new witness (W6, `results/w6_band_builder.json`): fine bands of
  2-64 cells between ratio-1.4 ramps, measured against the exact discrete
  chain model, every row inside its pre-declared window (gate row, 4 cells:
  1.0063e-2 vs 1.0141e-2). Bands narrower than 2 cells and in-plane grading
  remain unwitnessed.

### Added — near-cutoff layout note, and the S21 phase residual on waveguide S-matrix results

Two report-only additions from the same measurement campaign, one before the
solve and one after it. Neither gates anything.

- **`layout_measured_from_band_low_edge`** (informational) joins the two
  waveguide setup audits on `preflight_sparameters(calculator="waveguide")` and
  on `compute_waveguide_s_matrix()`. For each waveguide port it reports the
  guide wavelength at the band's lowest bin, how many of them separate the port
  from the far wall, and how many sit inside the absorber. It is emitted only
  when the lowest bin is within 6 % of that port's own discrete cutoff — the
  near-cutoff regime it was measured in — and is silent above that. Measured
  reason: on the WR-90 validity-envelope sweep a box sized from the band's own
  guide wavelength at its lowest frequency left that band's bottom bins
  non-converged at a record 16 round trips long (+16 %), while the same bins
  read within +3 % in the next-lower band's box. Input units throughout: it
  reads the declared band and the built grid's own pads, and never predicts an
  effect on any |S| number.
- **`WaveguideSMatrixResult.s21_phase_residual_deg_rms`** (plus
  `s21_phase_residual_meta`) is the post-solve discretization witness: the RMS
  over the measured bins of the S21 phase against `-beta*L`, in degrees, with
  `beta` the extractor's own discrete propagation constant at the port's
  cutoff and `L` the separation of the two reference planes the result already
  reports. `compute_waveguide_s_matrix()` prints it on one banner line after
  the settling line, on both the uniform and the non-uniform lane. Unlike a
  near-cutoff `|S11|` headline it does not pass through the absorber —
  measured invariant to absorber thickness (3x), record length (2.5x) and
  precision, and second order in dx at every band down to `f/f_c = 1.010` — so
  it answers "is the port the problem?" when a reflection number looks wrong
  — for an empty or matched guide between the two reference planes. A device
  between them adds its own transmission phase to the same number, so on a
  loaded two-port it reads the device against `-beta*L`, not the port.
  Reported, never gated: the field is `None` on a result that is not a
  single-mode two-port, on a traced AD run, when every bin fell below the
  weak-signal phase mask, or on a `normalize=True` lane (that lane divides
  the empty-guide reference's propagation phase out of S21; `normalize="flux"`
  and `normalize=False` keep it), and nothing in the library compares it with a
  threshold.

### Added — `run()` results carry a ring-down settling witness (absent, never NaN)

`sim.run()` returns `Result.settling_db` and `Result.settling_witness`. Until
now `settling_db` existed only on the S-parameter result types, so an NTFF far
field, a field-DFT plane or a probe time series came back with no truncation
guard — and a caller reading the missing attribute through
`getattr(result, "settling_db", np.nan)` got `nan`, which a `> -40` comparison
reads as settled. That is measured, not hypothetical: one 282,000-step
far-field run wrote `nan` into its artifact, and a two-arm 3-hour field
experiment returned INCONCLUSIVE for an instrument reason while the same run's
S-parameter lane recorded -156 and -154 dB (#885).

- **Route**: the worst end/peak power ratio over the user probe time series,
  scored by the same arithmetic and the same float32 underflow floor as every
  S-parameter lane (`settling_db_from_named_records`, now the one
  implementation both paths call). Host-side post-processing of an array
  `run()` already returns, so the fields cannot be perturbed.
- **Absent, never NaN**: with no user probe (or only underflowed records)
  `settling_db is None` and `settling_witness["status"] == "absent"`, with a
  `reason` naming what would make it measurable. `settling_witness` also
  carries `route`, `worst_record`, `per_record_db` and `skipped_records`.
- **One comparison**: `rfx.api._sparams.settling_verdict(settling_db)` returns
  `"pass" / "fail" / "absent"` and is now the only place the -40 dB bar is
  compared — the aggregate S-parameter warner and the `run()` advisories both
  route through it, so a missing witness cannot be read as a pass.
- **Warnings**: on a run that requests NTFF or a field-DFT plane — the
  claims-bearing open-domain numbers the settling rule governs — a failing
  witness emits the same aggregate warning the S-parameter lanes emit, naming
  the worst probe record and the record-length knob, and an absent witness
  says the guard is missing. A bare probe run gets the number on the result
  and no warning: the older envelope advisory already speaks for that record.
  A library-internal driver run (the MSL S-matrix driver drives each port
  through `run()`) stays silent too, since its own `settling_db` enforces the
  same bar.
- **Preflight**: `settling_witness_will_be_absent` says at configuration time
  that a run requesting NTFF or a field DFT with no point probe will come back
  without the witness.

Field energy is deliberately NOT used as a fallback route: the fixed-step scan
keeps no running energy record, and the final state alone gives an end value
with no post-source peak to divide it by. A one-sided end energy is not a
ring-down ratio, so a probe-less run reports the witness absent rather than
inventing a number.

### Added — two waveguide S-parameter setup checks, in input units

`compute_waveguide_s_matrix(...)` and
`preflight_sparameters(calculator="waveguide")` now run two setup audits before
any FDTD step. Both report declared-versus-realized quantities in the units the
user typed — times, lengths, indices and the knob value that changes them — and
neither predicts an effect on any S-parameter.

`record_shorter_than_far_boundary_round_trip` compares the record length
`T = n_steps * dt` against the far-boundary round trip
`tau_far = 2 * far_path / v_g(f_min)`, per port. `far_path` runs from the port
plane to the outer wall of the domain in the port's launch direction with the
absorber pad included, and `v_g` uses that port's own discrete cutoff. Below
`T/tau_far = 3` the check is a warning and below 1 it is error severity, and the
message states T, tau_far, the ratio, far_path, `v_g(f_min)/c`, `f_min`, the
port cutoff, and the `num_periods` that reaches 3. The threshold is a floor:
the WR-90 chain battery needed 3, 5 and 8 at `a/18`, `a/36` and `a/72`. When
the lowest measured frequency sits at or below the port's cutoff the check
reports `record_far_boundary_band_below_cutoff` and no ratio.

Two contract consequences of that. `preflight_sparameters(strict=True)` now
escalates ERROR-severity findings only, because a healthy two-port guide always
carries the informational note above and escalating on emptiness would raise on
every correct waveguide setup; advisories are still returned and printed.
`PreflightIssue` gains a documented `info` severity, `PreflightReport` gains an
`.infos` property, and `.warnings` no longer includes info findings, so
`errors + warnings + infos` partition a report. Only `.errors` gates. Mesh-plan
support rows read the finding's severity instead of an `ERROR:` text prefix, so
an informational finding is a `status="info"` row (and an error-severity
finding emitted as a warning is now correctly `"fail"` rather than `"warn"`).
If the grid or a port mode solve raises, the audits are skipped and report
`waveguide_setup_audit_skipped` rather than letting the exception escape a
before-the-run safety call.

`port_index_mirror_asymmetry` audits every plane index a pair of
opposite-direction ports on one axis actually uses — both source planes, the
reference and measurement probe planes, and the reference plane in metres —
and reports each pair sum against the covariant value for that plane's lattice
(`n_axis - 1` primal, `n_axis - 2` dual). The one known exception,
`apply_waveguide_port_e` placing the `-` port's E correction at `x_index + 1`,
is reported separately as `port_index_mirror_known_e_plane_offset` at `info`
severity rather than counted as an asymmetry.

### Fixed — cv15's probe feed is galvanic; its |S11| dip was measuring a floating post (#920)

`validation/crossval/15_patch_antenna_rt5880.py` fed its patch with a wire port
that touched neither conductor. The span ran from `z_sub_lo + DX` for `2*DX` —
the two INTERIOR cells of the 4-cell substrate — while openEMS's
`AddLumpedPort`, the reference this case compares against, bridges ground plane
to patch conductively. The two solvers were not modelling the same feed.

- **Root cause and its signature.** A floating post adds a series gap
  capacitance (~0.20 pF, ~-347j ohm at 2.32 GHz) that never resonates out.
  `Re(Z_in)` still peaked at ~46 ohm on the patch resonance — the resonance was
  there and near-matched — but the reactance held |S11| at 0.964..0.998 across
  the whole band, so the dip filled in to -0.32 dB against openEMS's -20.1 dB.
  The number was a correct extraction of the wrong circuit. rfx's `#556`
  preflight advisory named the defect verbatim on every run ("the feed never
  galvanically reaches it and coupling is capacitive only"); nothing gated on
  it, and the module docstring instead described the shallow dip as a property
  of the rfx lumped port.
- **Fix.** The port is anchored on the two conductors' own realized node planes
  — the ground body's `corner_lo` to the patch body's — derived from the
  assembled geometry, not typed. Its first and last cells then land inside the
  two sheets, are classified dead, and are left PEC by `run()`'s live-only
  clearing, so the feed shorts into each sheet without punching a hole in it.
  A new `assert_galvanic_feed()` re-derives that from the assembled PEC mask
  and refuses to quote a number otherwise; `#556` is now silent at both ends.
  The criterion it enforces — first and last cell INSIDE a conductor — is
  deliberately stricter than galvanic contact: a post ending on the two
  conductors' tangential node planes with no dead cells solves to bit-identical
  fields and is still refused, because that form fires `#556` at both ends and
  leaves a reviewer nothing to tell it from the floating post by. Its docstring
  says so, so a refusal is not read as a physics verdict.
- **`compare()` gates on it too.** `assert_galvanic_feed` runs inside
  `run_rfx()`, so it only ever sees the leg it is producing, while `compare()`
  is the path crossval consumes. A new `galvanic feed fidelity (probe shorted
  GP->patch, #920)` gate re-derives the recorded `feed_check` against the
  script's own `AIR_BELOW`/`H_SUB`/`DX`/`N_SUB` — no cell index typed for this
  board — and treats a missing `feed_check` as FAIL, not skip. Measured before
  it existed: the archived floating-post leg went through `compare()` with
  `ALL GATES PASSED`; it now reports `[FAIL] galvanic feed fidelity … missing
  feed_check (leg predates the #920 galvanic-feed self-check)` and
  `compare()` returns False, while the shipping leg still passes all seven.
- **Before / after** (CPU, `rfx --num-periods 45 --n-freqs 181 --gain`;
  settling -52.6 dB, SETTLED; all gates PASS):

  | | dip depth | f_dip | f0 ring-down | Q | max\|S11\| | D |
  |---|---|---|---|---|---|---|
  | floating post (`_15_patch_results/rfx_floating_post_1f005d0d.json`) | -4.43 dB | 2.310 GHz | 2.3139 GHz | 18.90 | 0.787 | 7.24 dBi |
  | galvanic (`_15_patch_results/rfx.json`) | **-21.92 dB** | 2.360 GHz | 2.3646 GHz | 10.30 | 0.989 | 7.24 dBi |
  | openEMS (`_15_patch_results/openems.json`) | -20.10 dB | 2.330 GHz | — | — | 0.992 | 7.34 dBi |

  The archived row is that leg exactly as committed at `1f005d0d`, i.e. under
  the pre-#776 extractor. Re-running the same floating-post fixture on a later
  extractor gives a dip of about -0.3 dB, not -4.43 dB, which is the bullet
  below. Two measurements, one code state apart, and neither is "today's":
  -0.3448 dB was measured 2026-09-01 (design note
  `20260901_patch_mode_identification_predeclaration.md` section 6.6, `main`
  today row) and -0.3182 dB on 2026-09-06 at `495e180c`
  (run record kept with the project,
  Z_in 45.77 - 347.00j at 2.320 GHz, settling -54.0 dB SETTLED; independently
  the #920 spot-check's E1_a run reads the same to four digits). The 2.7 mdB
  between them is the extractor moving again, not the fixture; it is not
  bisected and does not need to be, the fixture being retired.

  The f0 gate moves from 0.69 % to 1.49 % versus openEMS (bar 8 %), which is
  the honest cost of the fix: `Q` 18.90 -> 10.30 is the patch finally being
  loaded by its probe, and a loaded resonance sits higher. Directivity agrees
  to 0.09 dB.
- **#776 / #777 were right.** Those wire-port PRs changed how fully the frame
  reports a gap reactance (-56j -> -347j), which is why the dip collapsed from
  -4.43 to -0.32 dB on `main` after they merged. On a galvanic feed the same
  frame reads 52.1 + 7.9j and -21.92 dB. The extractor was reporting the
  fixture correctly both times.

### Changed — cv05's wire-port record regenerated on the corrected extractor (#912)

`validation/crossval/_05_patch_results/cv05_run_openems_369367258715.json` replaces the
2026-09-02 record as CURRENT (VESSL 369367258715, remilab-c0, SHA-guarded clone at
`f5ee3b59`, openEMS image `ghcr.io/bk-squared/rfx-openems:5b423bdfe0c8`). PR #897 advanced
the H-derived port current DFT by `exp(+j*omega*dt/2)`, so every wire-port record taken
before it is stale. Measured delta against the superseded leg: `max|dS11| = 0.006850`
against a mechanism prediction of `0.006841`, **0 Hz dip shift**, dip depth
−1.614843 → −1.583059 dB. The control leg at #897's parent reproduces the old record's
`rfx_s11` bit-identically and its openEMS leg to 0.0, so the change is PR #897 alone.
No committed gate asserts on these values; the 369367257743 file is kept as the artifact
`manifest.json` and the #812 mode-identification note cite by name.

cv06b is NOT regenerated here — issue #912 assigns it to the #812 regate lane. cv15's leg
was regenerated separately and then superseded by the #920 galvanic-feed fix (PR #932).


## [1.8.0] - 2026-09-06

Headline: the rectangular-waveguide family is **chain-closed (v1.8)** for uniform single-mode S on the two differentiable lanes, with contract criterion 1 and 3(a) read under x64 on the flux lane (forward default float32); the wire-port current DFT carries the Yee half-step phase correction; finite-region flux monitors run on the graded mesh; the MSL preflight advisories no longer pin a realized-board bound; the waveguide settling witness skips float32-underflowed records; realized geometry no longer depends on `JAX_ENABLE_X64`. Entries below are the v1.8 cycle in reverse chronological order.

### Changed — the `amplitude_kind` deprecation window moves one release: required in 1.9, default `'current'` in 2.0

The 1.6.x notice said `add_port(..., amplitude_kind=None)` becomes required in
1.8 and defaults to `'current'` in 1.9. At the 1.8.0 tag the argument still
only warns; the v1.8 cycle went to the waveguide chain closure and enforcing
the argument untested at tag time is the wrong moment. The warning text and
the public docs now say 1.9 / 2.0. Behaviour is unchanged: omitting the
argument warns and keeps the legacy meaning.

### Changed — wire-port current DFT carries the Yee half-step phase correction

The H-derived port current DFT on the wire-port lane is advanced by
`exp(+j*omega*dt/2)` (`rfx.core.dft_utils.half_step_current_phase`), so the
current and voltage samples share one time reference: the Yee update leaves E
at `n+1` while H — and with it the Ampere-loop current — sits at `n+1/2`. This
is the same factor the reference-plane path already applied
(`rfx/probes/refplane.py`), now on the wire-port accumulators
(`rfx/probes/probes.py`, `rfx/simulation.py`, `rfx/nonuniform.py`).

What a user sees: wire-port S-parameters rotate in phase by `omega*dt/2` per
bin. Because a one-port `S11 = (V - Z0*I) / (V + Z0*I)` mixes the two channels,
the rotation moves magnitude too — up to about 0.002-0.005 absolute near a
match, which is invisible off resonance but a few percent relative on a deep
dip's depth. The two-port thru's passivity singular value moves 1.003227 ->
0.998896, so the test's passivity bound is now the physical 1.0 instead of a
loosened 1.01. `|S21|` max is unchanged at 0.9954, as a pure phase rotation
should leave it.

The lumped-port lane is NOT corrected: its E sample is not established to be at
`n+1`, so the dt/2 offset is not derivable there, and deciding it needs a lumped
known-load run of its own. Recorded crossval outputs for wire-port scripts
(cv05, cv06b, cv15) were produced before this correction and are stale by the
magnitude above; they are regenerated under a follow-up issue (#912). No committed gate
asserts on those recorded values. PR #897.

### Changed — MSL preflight advisories no longer quote a pinned realized-board bound

The MSL preflight messages (`rfx/api/_preflight.py`, checks 2/2b) quoted a
realized-board bound ("within 0.4% at EVERY point") and a declared-board Z0
sequence (-7.9/-3.8/-1.2/+0.7 %) measured before the rasterizer change moved
the realized trace width at h_sub/3 across the declared 635 um (677.3 → 592.7
um; the re-solve reads +0.56 %, so the deviation changed sign). The advisories
now describe the mechanism qualitatively. No trigger, threshold, severity or
code changed; the frozen-artifact locks keep their values, re-labelled as a
stale-artifact lock. PR #895.

### Added — finite-region `add_flux_monitor(size=...)` on the graded mesh

A finite-region flux monitor now runs on the non-uniform (graded) mesh; it
previously raised `NotImplementedError`. The physical `size`/`center` resolves
to a tangential CELL window against the realized cumulative cell edges, and the
face-area weight is the realized per-cell `dA` of that window — never a
cubic-cell `dx^2`. What the monitor integrates is the REALIZED window, not the
requested one: each endpoint snaps to the nearest cumulative cell edge, and a
window reaching outside the interior is clamped to the interior, with a
`UserWarning` when a clamp exceeds half an end cell or the extent snaps past an
adjacent edge. The uniform lane does not behave this way — it saturates at the
padded array bounds and integrates absorber cells with no warning. That
discrepancy is issue #910 and is not fixed here.

### Changed — the rectangular-waveguide family is chain-closed (v1.8): criterion 1 and 3(a) read under x64 on the flux lane

The third pre-declared run of the WR-90 chain battery (VESSL run 369367258638,
`tests/fixtures/waveguide_chain_battery/fixture_v18_close.json`, replay
`tests/oracle/test_waveguide_chain_battery_v18_close.py`, pre-declaration
`docs/design_notes/20260905_v18_close_predeclaration.md`) closes the family
under `docs/design_notes/chain_closure_contract.md`: 134 pass / 51 report_only /
0 fail / 0 not interpretable of the 185 stored verdicts (the 51 report_only
are the 36 coarse- and mid-rung physics gates and referees, report-only below
the claims rung by pre-declaration, the 12 ungated power-closure keys, and the
3 zero-derivative legs), with contract
criterion 1 (forward identity, traced = untraced) and 3(a) (AD vs central FD)
**read under x64 on the `normalize="flux"` lane**
(`tests/_waveguide_chain_battery_gates.py::X64_DECLARED_LANES`) and the
forward default still `precision="float32"`. Forward identity on that lane is
at most `1.051e-8` of the `rtol=1e-5, atol=1e-7` allowance under x64 (1.0
sits at the bound); the float32 reading of the same legs, stored beside the
x64 one on every leg of the artifact, stays run 2's red (`1.083` / `1.515` /
`1.761` of the allowance — float32
reassociation of the Poynting DFT under the reverse-mode tape), so **a float32
gradient pipeline on the flux lane is outside the declaration**; the same
stage under float32 still reds, so this is a declared precision scope and
not a fix. The pre-declared zero-derivative AD leg (PEC-short `|S11|^2` under
`eps_override`, flux) is `report_only`, not pass: its x64 AD `-2.943e-7` and
FD `-5.154e-8` share the sign and sit a factor `5.7` apart, outside the
factor-3 band. The 18 cells, every reference-plane rotation and every dx
ladder are bit-identical to run 2's (VESSL run 369367258205, PR #893). `docs/guides/support_matrix.md`,
`sparameter_support_matrix.{md,json}`, `docs/agent/recipe-waveguide-sparams.mdx`
and `docs/agent/port-selection.mdx` now say "chain-closed (v1.8)" for uniform
single-mode S on the two differentiable lanes and keep "limited"; junctions,
multimode, nonuniform meshes and the `normalize=True` two-run lane stay
outside, the phase referee is analytic Airy only, and "chain-closed" is not
"supported". The two entries below that say "not chain-closed" describe runs 1
and 2 and are superseded by this one.

### Fixed — the waveguide settling witness no longer scores port records that underflowed float32

`settling_db` is the mandated ring-down witness for every claims-bearing
open-domain S number, and `settling_db_from_port_records`
(`rfx/sources/waveguide_port.py`) took its worst `10*log10((end+tiny)/(peak+tiny))`
over every port record — including records that had fallen off the bottom of
float32. Behind a PEC short it then failed in both directions, measured by the
WR-90 chain battery (VESSL run 369367257823,
`tests/fixtures/waveguide_chain_battery/fixture.json`, key
`cells[].settling_records`):

- **false alarm.** At the fine rung (`dx = 0.635 mm`, 8-cell short) the four
  far-port records are exactly zero (`peak = 0.0`, `n_nonzero = 0` of 2849
  steps), so the ratio evaluated to 1 and the witness reported **`0.00 dB`** —
  a hard fail — at 40 **and** at 80 periods, on a run whose signal-carrying
  records ring down to `-99.98` / `-101.20 dB` (40 periods) and `-113.91` /
  `-114.48 dB` (80), and whose S moves by at most `7.3e-6` between the two
  record lengths.
- **pass carried by noise.** At the mid rung (`dx = 1.27 mm`) the same records
  are float32 subnormals (peak amplitudes `1.58e-37` … `2.97e-40`) and the
  witness *passed* at `-40.85` / `-40.91 dB`, `0.9 dB` inside the bar, while
  the signal-carrying records read `-94.62` / `-94.55 dB`.

A record whose peak amplitude is below
`np.finfo(dtype).tiny * 10**(|bar|/20)` — `1.1754944e-36` for float32 — is now
skipped instead of scored, the worst is taken over the rest, and the skipped
records are reported by name (`settling_db_from_port_records(...,
return_detail=True)`). The floor is derived rather than chosen: at the floor a
record sitting exactly at the `-40 dB` bar has a tail whose rms amplitude is
the format's smallest normal, so below it the bar decision would be made on
subnormal arithmetic. Over all 18 battery cells and both record lengths it
skips exactly the records whose tail mean is subnormal and keeps every record
whose tail mean is normal. A run in which **every** record is below the floor
returns NaN **and warns**: NaN cannot pass a `<= -40 dB` gate, but the
aggregate warner skips NaN by design, so a silent NaN there would be the same
defect. The arithmetic on a record above the floor is unchanged, so no run
whose records all clear the floor moves by a single bit. The `-40 dB` bar was
not moved and the battery was not re-run.

Consequence for the chain battery: its two settling verdict keys
(`settling|pec_short|fine|{false,flux}`) are re-derived from the same stored
per-record peaks — `-113.91` / `-114.48 dB` per drive on `normalize=False`,
`-106.14` / `-106.03 dB` on `normalize="flux"`, on the claims-bearing
80-period record — and are green, so the family census is now **24 of 185 red
in four families** — this supersedes the "26 red in five families" count in the
WP7 entry below. The rectangular-waveguide family was at that point still **not**
chain-closed (criteria 1, 3(a), 3(b) and 3(c) remained red; superseded by the
v1.8 close entry above). Regression cover:
`tests/unit/sparams/test_settling_witness.py` section 4 replays the stored
records through the corrected witness — no FDTD. Addresses issue #869.

### Changed — the rectangular-waveguide support rows now carry the chain-battery verdict: measured, gates red, family NOT chain-closed (v1.8 WP7; superseded by the v1.8 close entry above)

`docs/guides/support_matrix.md`, `docs/guides/sparameter_support_matrix.md`
and `docs/guides/sparameter_support_matrix.json` previously described the
rectangular-waveguide family by its magnitude and phase referees alone. They
now also state its status against the per-family contract in
`docs/design_notes/chain_closure_contract.md`, and that status is **not
closed**. The chain battery ran one pre-declared WR-90 measurement over the
dx rungs `a/9`, `a/18` and `a/36` on the `normalize=False` and
`normalize="flux"` lanes and left 26 of its 185 stored verdicts red — 23
failures plus 3 dx ladders the pre-declared guard reports as *not
interpretable* — in five families: the flux lane's forward identity
(criterion 1, float32 reassociation of the Poynting DFT, with an x64 witness
agreeing with the untraced call to `1.5e-15`); the settling witness at the
PEC-short fine rung (criterion 2, `settling_db` reading `0.00 dB` on records
that underflowed float32 to zero — issue #869); one zero-derivative AD-vs-FD
leg (criterion 3(a)); the reference-plane rotation, `6.602` degrees against
the Yee-discrete beta with a `3` degree gate, because the port's discrete
TE10 cutoff is solved on an aperture one cell wider than the guide (criterion
3(b) — issue #868); and three dx ladders below the next admissible rung
`a/72` (criterion 3(c)). Criterion 3(d) is green at the claims rung, with the
analytic Airy slab, the PEC short and the five broad-E5 replay bands as
referees. Power closure is witnessed **independent in the plane index only (both routes integrate the same transverse window with the same uniform dA through the same flux kernel, and neither sees the reference-plane de-embedding, which is phase-only)** and is **bounded** rather than demonstrated:
two interior `add_flux_monitor` planes and the port route agree to `2.146e-05`
against a `0.02` gate at the coarse rung, but both sit at that rung's float32
field-noise floor; that measurement landed on `main` in PR #870 (`1bccdfba`).
re-run for this entry. Artifacts: `tests/oracle/test_waveguide_chain_battery.py`,
`tests/unit/geometry/test_waveguide_chain_battery_geometry.py`,
`tests/fixtures/waveguide_chain_battery/fixture.json`,
`docs/design_notes/waveguide_chain_battery_predeclaration.md`, and the
`scripts/diagnostics/waveguide_chain_battery_measure.py` /
`scripts/vessl_waveguide_chain_battery.yaml` pair that produced it.

### Changed — `normalize="flux"` waveguide S-matrix now follows `JAX_ENABLE_X64` (v1.8 chain closure, WP1)

`compute_waveguide_s_matrix(normalize="flux")` on the uniform mesh
hard-cast its assembled S column to complex64, so the lane ignored the
precision knob that `normalize=False` and the non-uniform flux lane
already honoured. The cast is gone: the result is complex64 by default
and complex128 under `JAX_ENABLE_X64`. Values move at the complex64
rounding level only — the sha-pinned float64 flux golden
(`tests/test_waveguide_sparam_ad.py`) went from 3.3e-08 to 2.2e-08
max|delta| against its 1e-6 gate, and the `False` / `True` goldens are
bit-identical. Code that asserted `s_params.dtype == complex64` under
x64 will now see complex128.

### Changed — `normalize=True` waveguide S-matrix rejects a traced `eps_override` / `sigma_override` up front

The uniform two-run lane assembles S on the host (`np.array` on the
device-run outgoing wave), so it never carried a JAX tracer: `jax.grad`
or `jax.jit` over a design variable ran one vacuum reference and one
device FDTD pass and then died inside the extractor with a
`TracerArrayConversionError`. `compute_waveguide_s_matrix(normalize=True)`
now raises `NotImplementedError` at the call, naming the lane and
pointing at `normalize=False` / `normalize="flux"` — the differentiable
lanes — the same fail-fast the non-uniform dispatch already had. A
concrete override on `normalize=True` still runs forward. Multimode
(`n_modes>1`) is host-assembled on every lane and stays outside the
differentiable chain. The docstring now also states the reference
impedance: S is a modal voltage-wave ratio referenced to each port's
own discrete modal impedance (no `sqrt(Z_i/Z_j)` renormalization), a
power-wave S only when all ports share one cross-section. Test:
`tests/test_waveguide_two_run_lane_traced_override.py`.

### Changed — the nonuniform waveguide S-matrix refuses a reference-plane span that crosses cells of more than one size

`compute_waveguide_s_matrix` on a `dx_profile` / `dy_profile` /
`dz_profile` mesh shifts each port's modal waves to its reference plane
with one `exp(-/+ jβΔ)` whose β is evaluated at the grid's boundary cell
(`NonUniformGrid.dx`), not the cell the plane sits in. Inside one
uniform zone that is a second-order arithmetic envelope — for the
committed WR-90 fixture (1.5 mm boundary, 0.75 mm fine) the boundary-vs-
local β difference is 0.082 / 0.311 / 0.705 rad/m at 8 / 10 / 12 GHz,
0.09° / 0.36° / 0.81° over a 20 mm plane offset, and the modal impedance
does not depend on the cell size at all
(`tests/fixtures/waveguide_nu_beta_cell_size_envelope.json`, produced by
`scripts/diagnostics/waveguide_nu_beta_cell_size_envelope.py` with no
FDTD run). Across a graded span a single β is right only by accident, so
the lane now raises `ValueError` naming the axis, the span and the cell
sizes it crosses; before, it silently applied the boundary-cell β. Spans
inside one uniform zone — coarse or fine — are unchanged, and every
committed nonuniform waveguide fixture keeps its planes in uniform
cells. β integration over a graded span and a fixture with a plane
inside the graded region are deferred (#854 item 1). The support-matrix
row for the nonuniform waveguide lane carries the envelope.

### Fixed — the fidelity report reads the rasterizer's own node line; a missing float64 spine now warns (#833 item 2, the #803 remainder)

`fidelity_report()` re-derived its node positions by cumsumming the
solver's float32 cell-size stores (non-uniform lane) instead of reading
the exact float64 producer the mask was rasterized on. On a graded
0.3048 mm profile the report's nodes sat 3.9e-10 m off the
rasterizer's; a uniform-valued `dz_profile` reported a declared 500.0 um
cell as 500.00002374872565 um and node-aligned faces as
(5000.000237, 5500.000261) um; exactly-on-node faces carried ~1e-12 um
residuals; and domain-filling bodies on non-uniform lanes were flagged
`inside-absorber` because the widened hi node read 27000.0002 um
against a 27000.0 um domain. The report now takes cell sizes and nodes
from `coords_from_nonuniform_grid` / the uniform node formula, so it
cannot disagree with the realized mask. Separately, the `sub_cell`
classification was an exact compare (`ext < cell`) that classed a body
declared exactly one cell thick as sub-cell on both lanes and both
`JAX_ENABLE_X64` flags (`11*dx - 10*dx` is 499.9999999999996 um against
a 500.0 um cell); it now carries a 1e-9-of-a-cell margin. Realized
masks and solve results are unchanged (the example fidelity snapshot
was re-captured: 685 report-side values moved, no `n_cells` or
preflight row did). A `NonUniformGrid` whose float64 spine is missing
(hand-built, or a spine field replaced by a non-float64 array) emits
`ExactNodeSpineMissingWarning` instead of silently widening the float32
store — `make_nonuniform_grid` always populates the spine, so no
in-repo path warns.

### Fixed — a face-touching dispersive material no longer gets an eps_inf-without-pole absorber surround (#808)

The CPML pad rule's hi-face fallback (#627a) and boundary-node repair
(#655) promoted a dispersive structure's STATIC eps/sigma/mu while its
dispersion poles stayed deliberately un-extended (#627b revert) — so the
pad ring and the repaired node carried a material that exists in no
declared model. On the committed Debye-recovery acceptance test this
moved the recovered delta_eps from its pinned 3.330 (11% error) to 3.969
(32%, past the 20% gate); a controlled pad-rule swap with geometry,
observation and optimizer held fixed toggled the two states
digit-for-digit. The fallback promotion and the node repair are now
gated off for transverse cells whose source column carries any
dispersion pole (the gate mask is replicated through the pad passes so
corner pads refuse lo-pad replicas of pole columns too). Lo-face static
replication and every static-material behaviour are unchanged — the FR4
f_res improvement #638 intended is bit-identical. The
`dispersive_pole_at_absorber_face` preflight advisory now fires for ALL
pole families touching an absorbing face (the Debye/low-Q/out-of-band
blind spot #808 exposed) and states what the pad actually contains.
Pre-declaration and falsifiers:
`docs/design_notes/issue808_debye_pad_predeclaration.md`.

### Changed — realized geometry at node-aligned faces no longer depends on JAX_ENABLE_X64 or the solver lane (#802, #807)

Node coordinates for rasterization are now exact host float64, built by
ONE formula shared by the uniform lane, the non-uniform lane and the
viewer (previously three constructions that each rounded differently in
float32). Consequences for default-precision (float32) runs:

- A `Box` face declared on a node multiple now realizes exactly per the
  documented half-open `[lo, hi)` convention — the lo-face node is kept,
  the hi-face node is dropped. Under the old float32 coordinates the
  comparison flipped per face by rounding accident, so the same
  declaration could gain or lose whole node planes vs `JAX_ENABLE_X64=1`
  (repro: a node-aligned box on a 100 µm grid realized 13230 cells at
  x64=0 vs 12750 at x64=1; now 12750 under both).
- A one-cell sheet realizes on ONE plane, the SAME plane, in the uniform
  and non-uniform lanes (uniform-valued profiles rasterize bitwise
  identically to the uniform grid by construction). At the exact
  half-cell tie of a face-registered one-cell box, the realized plane is
  the lo-face node — the node the volume rule itself keeps — instead of
  whichever side the last floating-point ulp favoured.
- Residual (documented, unchanged in kind): a corner INTENDED on-lattice
  but computed through a different f64 route (`a + b` or `a - n*dx`
  instead of `m*dx`) can sit one f64 ulp off the node and flip a plane.
  Spell such corners in lattice arithmetic or use the half-cell recipe
  (`Box` docstring).
- Traced (mesh-as-design-variable) coordinate paths are unchanged and
  stay fully JAX-traceable.

Golden/snapshot values pinned to the old float32 realizations were
re-captured as enumerated re-pins (see the per-file commits). The #589
f64 replicate is unblocked by this change.

### Fixed — dz_profile-only simulations now reach the non-uniform waveguide S lane (#811)

`compute_waveguide_s_matrix` gated its non-uniform lane on `dx_profile` /
`dy_profile` only, so a simulation whose ONLY profile was `dz_profile`
was silently solved on the uniform grid built from the scalar `dx` —
while `preflight()` described the graded mesh the solve never used (two
genuinely different dz meshes returned bit-identical S in the falsifier
baseline). A `dz_profile` now dispatches to the non-uniform lane under
its existing restrictions, and the unsupported default `normalize=False`
raises `NotImplementedError` naming `dz_profile` instead of returning
uniform-mesh numbers. dz-graded *accuracy* remains unvalidated (#810); a
dz-only contract suite locks every `compute_*` entry point's dz-only
behaviour. The non-uniform waveguide lane also carries the ring-down
settling witness now (`settling_db` plus the -40 dB aggregate warning —
the waveguide instance of #827).

### Added — two reference-plane placement checks on the S-matrix scan path (`add_port(reference_plane_cells=N)`)

Both run while the port sources are assembled for a multi-drive S-matrix run
and raise `ValueError` for configurations that used to build silently:

- **Planes off the uniform line.** A reference plane that lands outside the
  declared domain, or within a face's own absorber thickness of it, is
  rejected (message: "OUTSIDE the declared domain" / "within the absorber
  thickness of a declared-domain face"). Measured on the probe-fed microstrip
  fixture: a `"+x"` feed built its 2N plane five cells from the trace's open
  end, so the plane read the open-end standing wave, not the line.
- **Planes reaching into a microstrip port's probe ladder.** The existing
  "reach past another port" check now also walks each `add_msl_port` port's
  N-probe de-embedding ladder — the ladder the S-matrix drivers actually
  probe, with an auto `n_probe_offset` / `n_probe_spacing` resolved the same
  way the drivers resolve it — and rejects a plane zone that contains any
  rung.

Limitation, the same as the existing check's: both crossing checks compare
line-axis indices only, so a transversely separated port on a parallel trace
also trips them (conservative). Reduce `N`, or shorten the ladder, to clear.

Bookkeeping in the same change, no extracted value changes: the per-run port
entries `compute_msl_s_matrix` rebuilds now keep `n_probes` (the rebuild
omitted it, so the entry carried the dataclass default 5 for a port
registered with 3), and `compute_mixed_s_matrix` installs the resolved
entries for each run instead of the raw registration. Both drivers place
their DFT probe planes from the resolved entries before the rebuild, so
neither entry field fed an extracted number.

## [1.7.0] - 2026-09-01
### Added — crossval 10 gains a bit-exact PMC-realization gate and an image-doubling amplitude control (issue #812)

`validation/crossval/10_pmc_cpml_half_symmetric.py` gated only a *relative*
peak spread, `(peak_max − peak_min)/peak_max < 0.02`, across
`cpml_layers ∈ {2,4,6,8}`. That metric is invariant under `peak_i → c·peak_i`
for any constant `c > 0`, and deleting the boundary condition the case is named
for is exactly such a constant factor: the array truncation substitutes a PEC
(`E_tan = 0`) wall for the absent PMC (`H_tan = 0`) wall, flipping the
image-source sign and rescaling every leg of the sweep by one number the gate
divides out. Measured: with `apply_pmc_faces` monkeypatched to a no-op the
uniform spread **improves** to 0.0667% (from 0.2487%) and the non-uniform
spread reads 0.0201% (from 0.00784%), both PASS, while the probe peaks scale by
0.5077 and the field is bit-identical to a PEC wall.

Two gates now close that hole, on both the uniform and non-uniform paths:

- **Gate 3, PMC realization (bit-exact).** `max|Hx[:,0,:]|` and
  `max|Hz[:,0,:]|` on the declared `y_lo` face must equal `0.0` exactly at
  every swept `cpml_layers`, guarded by `max|H|` over the array being non-zero
  so an unexcited run cannot pass vacuously. `0.0` is definitional, not a
  tolerance: `apply_pmc_faces` writes that literal value after the CPML-H stage
  and nothing repopulates those cells. Free — no extra run.
- **Gate 4, image-doubling control arm (absolute).** The half domain is
  re-solved as its own mirrored full domain — 39 mm in y, mirror plane at
  19.5 mm, an in-phase `Ez` pair at 19/20 mm, CPML on both y faces and **no PMC
  face anywhere**, so the reference is immune to any defect in
  `apply_pmc_faces` — and the half-domain peak must reproduce that absolute
  amplitude to within 2% at `cpml_layers = 8`. One extra run per path.

The 2% window is gate 1's own existing tolerance re-used unchanged on a
stricter (absolute) comparator, never widened; it sits at least 2× above the
−40 dB reflection floor of an 8-layer CPML and more than an order of magnitude
inside the O(1) amplitude change an image-sign reversal produces. Windows and
the control geometry were frozen in
`docs/design_notes/cv10_pmc_realization_regate.md` before the judging
measurement.

`tests/test_crossval10_pmc_regate.py` pins both directions permanently,
including the falsifier: with `apply_pmc_faces` monkeypatched to a no-op, gate 1
is asserted to keep passing (that is the finding) while gates 3 and 4 fail.

Corrected in the same change: the script's docstring claimed the half-cell
PMC-plane offset "biases NO comparator here … there is no gate-3 class
comparison against a mirrored full geometry to protect." That was true only
while every gate was a within-path relative spread. Gate 4 *is* such a
comparison, so the 0.5·dx plane location is now load-bearing — it fixes the
control domain at 39 mm and the image pair at 19/20 mm.
### Changed — cv09 now gates the REALIZED PMC mirror plane; gate 3 tightened 5% -> 0.356% (issue #812)

`validation/crossval/09_half_symmetric_waveguide.py` (claims-bearing) gains a
gate 0 on realize-declared geometry and a tightened gate 3.

**Correction to the #722-ninth-surface entry further down this file.** That
entry reads the improvement "gates 0.007% / 0.007% / 0.001% (was 0.009% /
1.825% / 1.835%)" as evidence for the half-domain declaration moving from
`a/2` to `a/2 + dx/2`. That attribution is wrong: it changed the mesh and the
declaration in the same step. `Grid` takes `n = ceil(L/dx)`, and the realized
H_tan mirror plane is `x_m = (n - 0.5)*dx`, so the half domain is the image
half of a guide of broad wall `a_eff = 2*x_m = (2n - 1)*dx`. At `dx = 0.508 mm`
(`a = 45 dx`, odd) `ceil(22.5) = ceil(23.0) = 23`: **both declarations build
grid (24, 21, 61) and realize `a_eff = 22.8600 mm` identically** (measured
2026-08-31; full/half solves agree to 0.0006% under either). Where `a/dx` is
even neither declaration registers: at `dx = 0.635 mm` (`a = 36 dx`), `a/2`
realizes `a_eff = a - dx` (gate 3 measured 1.8347%) and `a/2 + dx/2` realizes
`a_eff = a + dx` (1.7224%). On a ceil-based grid the `+ dx/2` term never
converts a wrong mirror plane into a right one — the ODD-cell mesh
(0.635 -> 0.508 mm) is the entire mechanism. `HALF_X` is kept at `a/2 + dx/2`
(harmless, and it states the #722 convention), but nothing now depends on it.

- **New gate 0**: every solved extent, and `a_eff` for the half run, must sit
  within `dx/4` of its declared length. `a_eff` is read off the production
  reporter `rfx.fidelity.fidelity_report` (domain row), which already applies
  the PMC half-cell rule, so gate and solve cannot disagree about the
  convention. `dx/4` is a quarter of the smallest NONZERO misregistration the
  lattice can express (`dx` when `a/dx` is even, `2 dx` when odd) — derived
  from the lattice, not from any measured frequency.
- **Gate 3 tightened `5%` -> `(d^2/(a^2+d^2))*(dx/4)/a = 0.3556%`**, the
  frequency image of gate 0 through Pozar's log-derivative
  `d ln f/d ln a = -d^2/(a^2+d^2) = -0.6400` (exact: `a/d = 3/4`). The old 5%
  window admitted every mirror-plane defect the case exists to catch — a
  one-cell error is 2.7018% (hi) / 3.0003% (lo) and a half-cell error is
  1.7224% / 1.8347%, all measured, all below 5%. Gates 1 and 2 (10%) are
  unchanged and were not widened.
- **The windowed-FFT fallback is removed from the judged path.** Harminv
  returning no candidate is now a hard failure; the FFT peak list survives as
  a printed diagnostic. Its quantum, `1/(3072 dt) = 335.9 MHz = 4.099%` of
  `f_101`, is 11.5x the new gate-3 tolerance, so it could never judge it.
- New falsifier battery `tests/test_crossval_cv09_mirror_plane_gate.py` drives
  the script's own gate functions: correct declaration PASSES, one-cell errors
  and the pre-#762 convention at its own mesh FAIL, and the old 5% window is
  asserted to have passed all of them.

### Changed — multi-band graded-mesh z-axis warning cap raised 1.3 -> 1.4; x/y unchanged (SPEC-01 WP6, issue #780)

The constructor's abrupt-grading warning and `preflight()`'s
`_validate_cfg_multiband_grading` check share one per-axis threshold on the
max adjacent-cell ratio in a `dz_profile`/`dx_profile`/`dy_profile`. The
z-axis cap moves from 1.3 to 1.4; x/y stay at 1.3.

Provenance for the move: 1.3 was `smooth_grading`'s own per-step default,
with no measurement behind it — ratios in (1.3, 1.4] warned without
evidence they cost anything. The pre-declared multi-band witness battery
(`validation/research/multiband_nu/`, results in
`validation/research/multiband_nu/results/w2_w3.json`) measures the r =
1.4 transition directly against the exact discrete chain model: abrupt
r = 1.4 reflection -53.86 dB vs. -53.99 dB predicted by the chain model —
inside the window, not an accuracy cliff. x/y are NOT moved: every witness
in that battery grades z with a uniform transverse mesh, so there is no
in-plane provenance for loosening the in-plane lock.

`preflight()` gains two new advisory-tier findings from
`_validate_cfg_multiband_grading` (SPEC-01 WP6):

- `nu_grading_ratio_beyond_validated_cap` — an axis's max adjacent-cell
  ratio exceeds its cap (1.4 on z, 1.3 on x/y), quoting the measured
  accuracy class on both sides of the cap.
- `nu_grading_reaches_absorber` — an axis has an active absorber face and
  its adjacent interior runway (the face's own allocated layer count) is
  not uniform. No multi-band witness scores an accuracy observable with
  an absorber present (every accuracy witness in the battery is
  PEC-closed at `cpml_layers = 0`), so a graded transition landing inside
  an absorber's runway is flagged rather than scored.

Both caps and the constructor-time warning stay in sync with
`docs/guides/support_matrix.md`'s 'Multi-band graded mesh' row (the single
source of truth for the numbers is `_PreflightMixin._MULTIBAND_RATIO_CAP`
/ `_INPLANE_RATIO_CAP` in `rfx/api/_preflight.py`; the constructor imports
them rather than re-typing the literals).

### Fixed — MSL plane-primitive V/I now call the production extractor (issue #514)

`rfx/probes/msl_wave_decomp.py`'s `register_msl_plane_probes` /
`_v_from_plane` / `_i_from_plane` — the plane-DFT geometry primitive
`validation/tmtt_paper/msl_stub_notch_tuning.py` drives its inverse-design
cost through — duplicated `compute_msl_s_matrix`'s V/I integration instead
of calling it, and had drifted in three places: an inclusive `k_lo..k_hi`
Ez span (~12% low V, the same defect issue #511/PR #516 fixed in
production), a single pre-issue-#80 Hy-slab current (~1.5x undercount vs.
the closed Ampere loop), and no leapfrog E/H half-step phase correction
(issue #240). `_v_from_plane` / `_i_from_plane` now call
`rfx.api._sparams.msl_modal_voltage` / `rfx.sources.msl_port.msl_loop_current`
directly, with the trace-conductor span found by the SAME PEC-mask walk
`compute_msl_s_matrix` uses (not the `round(h_sub/dx)` proxy), so this path
cannot re-drift from production.

`register_msl_plane_probes` now registers an Hz plane alongside the
existing 3 Ez + 1 Hy planes (needed for the closed loop) and raises
`NotImplementedError` on a non-uniform mesh (`sim._dx_profile` /
`_dy_profile` / `_dz_profile` set) — `sim._build_grid()` never threads
those profiles into the `Grid` it returns, so this path had no way to
build the same `NonUniformGrid` production's non-uniform branch uses for
its trace-PEC search; anchoring on the uniform-only lookup would have
silently mis-anchored V on a graded mesh.

No production code changed (`rfx/api/_sparams.py`, `rfx/sources/msl_port.py`
untouched). The `validation/tmtt_paper/msl_stub_notch_tuning.py` -46.1 dB
single-variable-descent objective is produced by this lane and is pending
re-derivation after this fix — see the footnote in
`validation/tmtt_paper/README.md`; the -55.7 dB validated optimized null
comes from the (unchanged) production S-matrix path. The
`dx = 254 µm` (1-substrate-cell) MSL case in
`scripts/diagnostics/optimizer_bakeoff/` is not measured post-#514.

Follow-up (not this change): `scripts/diagnostics/patch_edgefed_stage6_voltage_deembed.py`
has its own hand-rolled inclusive `dz[k_lo:k_hi + 1]` voltage span
(`_V_from_plane`) — the same drift class as #514, outside this module;
needs its own issue.

### Changed — PMC-plane convention decided: REALIZE-DECLARED (issue #722 ninth surface)

`apply_pmc_faces` zeros H_tan a half-cell (0.5*dx) INSIDE the declared wall
on every PMC face (`rfx/boundaries/pmc.py`, measured 2026-04, pinned by
`tests/test_boundary_pmc_hi_faces.py` — untouched here). A PMC-mirrored
model's declared mirror plane and its REALIZED H_tan wall have therefore
always differed by half a cell; this closes the campaign-standing question
of which side owns that gap.

**Decision: REALIZE-DECLARED (odd-cell).** A PMC mirror plane must be
declared at `plane + dx/2`, not `plane`, so the H_tan zero lands ON the
intended plane instead of a half-cell short of it. This requires an ODD
cell count on the mirrored axis (so `plane` itself is an H-node); the
alternative, quote-realized (declare `plane`, always compare against
`a_eff = a - dx`), was rejected because it carries the half-cell bias
forever instead of removing it once.

- `rfx.fidelity.fidelity_report`'s domain row is now self-diagnosing on a
  PMC-faced axis (#729 spirit): `realized_um` / `realized_extent_um` /
  `face_residual_um` report the REALIZED H_tan wall (shrinks by half the
  boundary cell per PMC face), not the raw mesh line. The node-to-node mesh
  span is preserved separately as the new `mesh_extent_um` key (unaffected
  by any PMC face; the pre-existing `domain-extent-quantized` finding stays
  keyed on it). A new finding kind, `pmc-wall-half-cell-inside`, names the
  convention explicitly wherever it applies, so a PMC-mirror script cannot
  ship the offset silently.
- `validation/crossval/09_half_symmetric_waveguide.py` applies the
  convention: mesh `dx` 0.635 -> 0.508 mm (0.025 in -> 0.020 in; WR-90's
  broad wall is then 45 cells, ODD, so a/2 is an exact H-node plane), half
  domain declared `a/2` -> `a/2 + dx/2`. Measured: full 8.1958 GHz (Q
  5.11e4), half 8.1959 GHz (Q 6.47e4), gates 0.007% / 0.007% / 0.001% (was
  0.009% / 1.825% / 1.835% pre-change) — gate 3, the PMC-mirror
  self-invariant, drops from a fixed ~1.8% geometry bias to a genuine
  mesh-only residual.
- `validation/crossval/10_pmc_cpml_half_symmetric.py` (a regression lock
  with no closed-form reference, so the offset biases no gate here) and
  `rfx/interop/emitters/openems.py` (D17: the emitter maps `pmc` straight
  to openEMS's `'PMC'` on the mesh line, so an rfx-vs-openEMS comparison on
  a PMC-faced structure needs the rfx side declared this way) now state the
  convention in their own docstrings. `rfx/convergence.py`'s `sim_factory`
  gets a note: a dx sweep that clones a PMC-faced `domain` unchanged moves
  the realized mirror plane by dx/2 per refinement step.

### Fixed — cv15 patch cavity was one vacuum cell taller than its declared substrate (issue #740)

`validation/crossval/15_patch_antenna_rt5880.py`'s mandatory geometry self-check
(the `#325 AVOIDANCE` z-rasterization assert) covered the substrate's z EXTENT
only, not which node plane the bounding PEC walls actually land on. The
one-cell one-plane ground `Box` (the `add()` default, #677-validated) realizes
its electric wall on its LOWER node plane only — one cell BELOW the declared
substrate floor `z_sub_lo`, leaving a live vacuum cell in the cavity (measured
against the mask-derived realized planes: +55.0% electrical thickness versus
the declared 4-cell gap; this is the #693 "vacuum ground cell" trap, closed on
the canonical patch lane by PRs #716/#718). The patch wall was NOT displaced —
its default one-plane wall already sits on its lower face, exactly at
`z_sub_hi`.

Fixed with `two_plane=True` (issue #706) on the GROUND `Box` only (0.0%
electrical-thickness error measured after the fix); NOT on the patch, which
would add an unreferenced wall one cell above `z_sub_hi` that the openEMS
zero-thickness-patch reference has no counterpart for. A new mandatory
self-check, `assert_realized_stack()`, asserts the REALIZED wall planes across
the whole patch footprint (ground at `z_sub_lo`, patch at `z_sub_hi`), not the
declared Box extents, and `compare()`'s new `stack geometry fidelity` gate
re-verifies a leg's recorded `stack_check` against this module's own constants
— a missing `stack_check` (a leg from before this fix) is a FAIL, not a skip.

The pre-fix one-plane-ground result leg is preserved as
`validation/crossval/_15_patch_results/rfx_one_plane_ground_b29f9de7.json`
(committed at b29f9de7, `--num-periods 45 --gain`, 208 s CPU): `f_primary`
2.4719 GHz (Harminv Q 17.04), analytic anchor 2.4156 GHz, openEMS S11 dip
2.330 GHz (+6.09% rfx-vs-openEMS on the pre-fix realization), settle -59.7 dB,
gain 7.357 dBi vs openEMS 7.335 dBi.

Post-fix leg MEASURED and committed as `rfx.json` (same command, CPU, 206.5 s,
`JAX_ENABLE_X64=0`): `f_primary` 2.3139 GHz (Harminv Q 18.9) vs openEMS
2.330 GHz — rfx-vs-openEMS **0.69%** (was +6.09%), rfx-vs-analytic 4.21%
(openEMS-vs-analytic is 3.54%, so the two solvers now sit on the same side of
the closed form by a similar margin); settle −54.0 dB; max|S11| 0.787. The
vacuum ground cell was the dominant term in cv15's cross-solver gap. Every
compare() gate PASSES including the new stack gate (ground wall 7.9375 mm,
patch wall 11.1125 mm, 4 cells of eps 2.2, provenance `two_plane`). `#715`
(cv15's patch-length accuracy, `L_PATCH`/`W_PATCH`, the `--f0-env-pct` gate)
is untouched by this fix; the f0 envelope did not need to move.

Known checker gap, filed as #767: preflight's #703 sheet-cavity check does not
model `two_plane` walls and still prints the pre-fix +55% on this geometry —
the realized `conductor_mask` (walls at k = 17, 18, 22) is the record, not
that advisory.

### Added — preflight advisory for dispersive material touching an absorbing face (issue #636)

`preflight()` now emits a warning-severity `dispersive_pole_at_absorber_face`
finding when a resonance-risk dispersive material — a high-Q, in-band Lorentz
pole (`omega_0/(2*delta) >= 10`, `omega_0 <= 1.5*2*pi*freq_max`) or any
Drude-type pole — touches a domain face that carries CPML/UPML. The pad
extension replicates only the static `eps_r/sigma/mu_r` (#627a); pole masks are
deliberately not replicated, so such a structure sees an absorber matched at
`eps_inf` only: band-limited in-band reflection near the resonance. The
advisory names the mitigations (an air gap before the face, more pole damping,
moving the resonance out of band) and points at the measured evidence.

That evidence closes the #636 question the #627b revert left open. A
pre-declared one-attempt factorial (predeclaration, results, and root-cause
analysis in `docs/design_notes/i636_cpml_pole_pad_predeclaration.md`; scripts
under `validation/research/cpml_pole_pad/`) measured that extending pole masks
into the pad excites surface-polariton interface modes of the material's
`eps(omega) < 0` band inside the absorber — a regime where stretched-coordinate
PMLs violate the geometric stability condition — and that no tested CPML
parameter choice covers it: the CFS-corner alpha rule (`1.2*2*pi*f_top*eps0`,
12 layers) stabilizes the Lorentz cells but the Drude cell still diverges
(+5.2e-4/step at 60k steps). Pole extension therefore stays out, with no flag.
The composed ADE+CPML update itself is proved stable per-cell, in 1D, and in
2D by long-horizon power iteration (rho_est ~ 0.99998, an estimate within its noise band of 1; the 1D and per-cell results are exact) — the instability needs the 3D interface.

The stale 8,000-step physics lock (its separation criterion silently stopped
distinguishing the variants when #655 moved the onset past 8,000 steps) is
re-baselined: a new slow-lane test runs BOTH variants at 20,000 steps
(shipped 0.2145 decays / extended 5.032 grows, re-measured margins), and the
8,000-step test remains as the fast-lane shipped-decay canary.

### Fixed — wire-port off-diagonal S-parameters are now the whole-port physical waves (issue #770; value-changing for every wire multiport)

Wire-port off-diagonal entries (S21/S12 class) were extracted in a per-cell
wave frame (issues #308/#313) whose magnitude was a documented regression
lock, not physics — deflated 1.6–1.75x on the canonical thru (|S21|
0.55–0.61 against the extractor-independent flux referee's 0.97–1.0). With
the driven diagonal made whole-port-physical (#764) and the sampling order
decided (#683), the frame was adjudicated against pre-declared external
falsifiers (power conservation bin-by-bin, reciprocity, an absolute
|S21| → 1 witness on the matched thru; design notes
`issue770_offdiag_adjudication_*`): the per-cell frame was refuted and both
lanes now extract every genuinely excited column from the frame-consistent
whole-port pair `S[i,j] = (V_port,i − Z0·I_i)/(V_port,j + Z0·I_j)`
(receive sign pinned by the S21(DC) → +1 witness). Measured on the
canonical thru: |S21| 0.934–0.995 (flux/openEMS class), power closure
deficit 0.9–4.4% vs the 0.2–4.0% flux gap, reciprocity 2.7e-4 (28x
tighter), uniform/NU lane parity 4e-6; the NU lane's over-unity mixed-frame
off-diagonal (up to 2.18 on the 2-port stub) is retired (column power now
≤ 0.985). Diagonals, lumped ports, MSL/waveguide paths, the opt-in
reference-plane path, and the all-passive diagnostic fallback are
unchanged; the legacy per-cell decomposition survives byte-for-byte for
the reference-plane decomposer and for replaying pre-#770 V/I dumps (new
`offdiag_frame` metadata tag).

### Changed — surface-impedance sheets accept patterned shapes, not just boxes (issue #674)

`add_thin_conductor(..., surface_impedance_f0=...)` — the opt-in band-centre
Leontovich conductor loss — used to refuse any shape that was not a `Box`. The
sheets that dominate conductor loss on a printed board are patterned: ground
planes with clearance holes, meandered arms, outlines that arrive from CAD as
meshes. Those all stayed lossless PEC, which is the one case the feature exists
for.

The restriction was scoping, not physics: `sigma_eff = 1/(Rs0 * d_norm)` is a
per-occupied-cell fold, and thin conductors have rasterized through
`mask_on_coords` on both lanes since issue #369. Any shape implementing
`mask_on_coords` and `bounding_box` — `Cylinder`, `Sphere`, `MeshShape`, your
own — may now carry a surface-impedance sheet, on the uniform and the graded
(`dz_profile`) lane alike. A hole is simply a cell the fold never touches.

Two structural requirements replace the shape check, and both fail loud rather
than degrade quietly:

- the shape must rasterize to **exactly one cell layer along its normal** — a
  body with height (an imported solid, a bent sheet, a slab thicker than a
  cell) is not a sheet, and folding it per cell would multiply the sheet
  conductance by the layer count while still reporting `Rs0`;
- it must rasterize to **at least one cell** — a sub-cell mesh slab registers
  only where a grid node falls inside it, and silently vaporized metal is the
  issue #369 class.

Existing models do not move: a `Box` sheet takes the same bounds and the same
arithmetic it always did, and a Box expressed as an equivalent mask shape folds
a bit-identical `sigma` on both lanes. The issue #669 transition-node oracle
re-run with non-Box plates reproduces its numbers exactly (alpha ratios 0.9984
and 1.0005 against their locally-uniform controls).

### Added — `report_every=N` makes a long solve supervisable (issue #667)

A solve printed nothing between the call and its return, so a slow run was
indistinguishable from a hang. The case that prompted it: a 42.15 M-cell /
225,000-step `compute_msl_s_matrix` whose last log line was written at
second 0 and was still the last line 4 h 10 min later, with the job still
`running`. A rate extrapolated from the same campaign's 12.6 M and 24.5 M-cell
runs predicted ~2 h and was wrong, because per-cell throughput falls at
larger grids — so there was no way to tell a bad estimate from a stuck job
except by waiting.

`Simulation.run(report_every=N)`, `compute_msl_s_matrix(report_every=N)` and
the low-level `rfx.simulation.run` / `run_until_decay` now emit one line per
N steps on preflight's stdout channel:

```
  [PROGRESS] MSL drive p1/2: 500/787 steps (63.5%) | elapsed 0:00:02 | 185.9 steps/s | ETA 0:00:01
```

**The default is `None` — off — and nothing moves for existing callers.**
With `report_every=None` the solve executes the unchanged single-`lax.scan`
code path, so identity there is structural rather than tested-into.

**Turning it on does not move a number either, and that is gated rather
than asserted.** `run()` is one `jax.lax.scan`, and printing from inside the
scan body would mean `jax.debug.print` / `io_callback` on the hot path.
Instead the same compiled scan is driven from the host in `report_every`-step
chunks with `carry` threaded through. The carry already holds the DFT
accumulators and every port / flux / monitor state, so this is a
continuation, not a re-solve. `tests/test_run_progress_reporting.py` locks
that with SHA-256 digests over raw field bytes, the probe time series and the
extracted `S` / `Z0` / `beta` — equal, not merely close — including chunk
sizes that leave a ragged final chunk, and with a negative control proving
the digests move when the physics does. The same architecture (host loop over
constant-length jitted chunks) already shipped on the non-uniform
`until_decay` lane in #383.

**The per-chunk outputs are joined with a bounded-arity grouped
concatenate, because the obvious flat one does not scale in the direction
this feature is used.** `jnp.concatenate(parts)` takes one *argument* per
chunk, and XLA's trace-and-compile cost grows superlinearly in argument
count — so the cost lands hardest on exactly the long runs `report_every`
exists for. Measured on an isolated `(225000, 20)` float32 join, first
(compiling) call:

| chunks | flat `jnp.concatenate` | grouped |
|---|---|---|
| 2,250 (225k steps @ `report_every=100`) | 2.567 s | **0.133 s** |
| 22,500 (225k steps @ `report_every=10`) | 232.2 s | **0.994 s** |

In a real solve at 200 chunks, the concatenate compilations drop from one
per chunk to **3**. Grouping is exact — concatenation is associative, so the
joined bytes are unchanged, which is what makes the optimisation admissible
at all and is locked by `test_grouped_concat_matches_flat_concat`. The join
stays on device; a host `numpy` round-trip was faster still in isolation but
buys nothing at realistic chunk counts and would add a dtype-support
question for no gain.

**Runtime cost: below what this measurement can resolve, and the earlier
table quoting it was withdrawn.** An initial version of this entry published
−1.4 % / +1.0 % / −0.2 % / +10.7 % from a 3-run median with no stated noise
floor. Those figures do not survive scrutiny and are retracted. What five
measurement attempts on a 118k-cell / 2000-step CPU fixture actually found:

- Round-robin over 8 configurations, 21 reps: two configurations
  **byte-identical to the baseline** read **+5.6 %** and **+7.6 %**, and every
  reporting cadence sat flat at +15.7…+18.5 % — including `report_every ==
  n_steps`, which is a *single chunk* and cannot cost 17 %. The harness was
  measuring position in the sequence, not the feature.
- An order-flip A/B confirmed it: the same configuration ran **13 % faster**
  in the second block than the first, while *adjacent* pairs reproduced
  **+0.7 % / +0.8 %** for the single-chunk case in **both** orders.
- A paired estimator (adjacent off/on pairs, bootstrap CI) put the
  **off-vs-off self-control at −4.8 % [−9.3, −0.9]**, so the floor is ≈ ±9 %.
  Against it: `report_every` 2000 → −0.25 %, 500 → +1.06 %, 250 → +0.12 %,
  100 → +1.71 %, 25 → +5.02 %. Every one is inside the floor.

So: **no cadence-dependent cost is resolvable above the noise on this
fixture.** The one defensible number is the order-flip A/B's +0.7–0.8 % for a
single-chunk run, which bounds the fixed per-report cost — one device
synchronisation plus one print — at well under 1 %. There is weak,
non-conclusive evidence of a real cost at the finest cadence tested
(`report_every=25`, a chunk of ~70 ms), where several attempts land positive;
its magnitude is not pinned. Direction only: finer cadence costs more.

**What this measurement does not cover.** It is a small CPU, float32 fixture.
It says nothing about the 42.15 M-cell / 225,000-step GPU regime that
motivated the issue, where a 1000-step chunk is minutes of work and the
per-report synchronisation should be proportionally invisible — that
expectation is untested here. Size `report_every` for a useful reporting
interval rather than to minimise an overhead this benchmark could not detect.

XLA compilations, by contrast, were counted directly and are exact: full
chunks share one executable and a ragged final chunk compiles once more
(200 steps → 1 scan compile unchunked, 1 at `report_every=50`, 2 at
`report_every=60`).

Scope and fences, stated rather than discovered later:

- **Uniform lane only.** The distributed, non-uniform, ADI and subgridded
  lanes emit a `UserWarning` naming the reason instead of running silently
  to completion with the request dropped.
- **Forward-only.** It reads the host wall clock, so under
  `jax.jit`/`grad`/`vmap` it raises rather than printing one fabricated line
  at trace time. `compute_msl_s_matrix(eps_override=...)` routes through the
  traced `forward()` and warns that it is ignored there.

  The guard checks the pytrees it is handed — the carry, the per-step inputs
  **and** the material / geometry arrays — rather than asking JAX whether a
  trace is active, which its current API does not expose
  (`jax.core.trace_state_clean` does not exist in JAX 0.10, and a freshly
  built constant is a tracer only under `jit`, not under bare `grad`/`vmap`).
  The material arrays are the route `forward()` / `optimize()` actually trace
  through; a first version checked only the carry and the per-step inputs,
  which stay concrete under bare `grad`/`vmap`, and so printed trace-time
  lines instead of raising. Both are now rejected. A tracer arriving solely
  through some other closure would still slip past and print a meaningless
  elapsed and rate; the computed values are byte-identical in that case, so
  the residue is cosmetic, and the docstrings say so rather than promising a
  guarantee the check cannot make.
- Rejected together with `checkpoint_segments`, whose own scan-of-scans
  segmentation cuts the same axis.
- Nothing in the path branches on a traced value; every loop bound is
  Python-int arithmetic.
- `report_every` must be a whole number ≥ 1. `inf` (which raises
  `OverflowError` from `int()`, not `ValueError`) and `bool` (Python bools
  are ints, so `True` would silently mean "every step") are rejected
  explicitly.

### Added — `add_msl_port(direction=...)` accepts the in-board axes (issue #661)

`direction` now takes `"+x"`, `"-x"`, `"+y"` and `"-y"`. A microstrip feed
entering a board along y no longer forces the whole model to be rotated —
which mattered because for a CAD-imported `MeshShape` that workaround does
not exist at all (the mesh import path takes no rotation argument).

`"+z"` / `"-z"` raise `ValueError` naming the reason. This is a documented
rejection, not an omission: the port's geometry contract is `position =
(x, y, z_lo)` plus a scalar `height`, which fixes the substrate normal to z.
A z-propagating microstrip needs its normal along x or y, and the normal
axis is what the static-Laplace cross-section solve, the `"ez"` source
component, the modal voltage `V = Σ Ez·dz` and the trace-conductor PEC scan
all reference. Accepting `"+z"` would have returned a z-normal answer for a
board lying in a different plane. `mode="eigenmode"` stays `"+x"`/`"-x"`
only (its Schelkunoff J+M launch hard-codes the x-axis TFSF correction pair
and rides on a solver that is a fenced dead-end), and the EXPERIMENTAL
`compute_mixed_s_matrix` lane (#488) is fenced to x rather than extended
untested.

**The axis inventory was measured, not read.** Instrumenting the live
extractor split it into stages bound to the *propagation* axis (probe
ladder, DFT plane normal, the `dx_feed` in the port conductance, the
port-to-CPML and probe-span preflight checks — all relabelings), stages
welded to the *substrate normal* (the four listed above), and stages that
are genuinely axis-free (the N-probe fit, which consumes probe coordinates
and only their differences; the Hammerstad-Jensen anchor; the multi-drive
`S = B A⁻¹` solve).

**The dangerous part was the Ampère loop, and it fails silently.** The
closed-contour current needs the right-handed transverse pair `(a, b)` with
`â × b̂ = p̂`. Deriving it as a plain `x ↔ y` rename is a reflection, not a
rotation. Measured on the committed thru fixture's own recorded H planes:
the cyclic pair reproduces the x-port current to `9.2e-08` relative, the
naive swap returns exactly `−I` (ratio `−1.00000009`). That flip exchanges
`a` and `b`, mapping `S = B A⁻¹` to `A B⁻¹ = S⁻¹`; for the low-loss matched
line every MSL fixture uses, `S` is nearly unitary, so `S⁻¹ ≈ S†` — `|S11|`
moves only `0.17905 → 0.17875`, `max ||S| − |S_swapped||` is `1.3e-03`,
column power stays under 1, and `cond(A)` is `1.32`. **No guard in the lane
fires.** What actually changes is `arg(S21)`, which is exactly negated (the
two angles sum to ≤ 0.02° across the band — a negative group delay); the
complex error is `max |S − S_swapped| = 1.912`. The equivalence test
therefore compares complex `S`; a magnitude-only comparison would have
passed on this exact bug.

**Falsifier — a y-directed port on the x↔y mirrored fixture reproduces the
x-directed result** (12 bins, `num_periods=12`, dx=80 µm, CPU float32):

| quantity | agreement |
|---|---|
| `max \|S_x − S_y\|` | `3.86e-06` |
| rel `max \|Z0_x − Z0_y\|` | `2.14e-04` |
| rel `max \|β_x − β_y\|` | `3.09e-05` |
| `settling_db` | x `[−98.47, −102.96]`, y `[−98.49, −102.91]` |

Both lanes emit the same advisory set. The three tolerances differ because
the quantities differ in conditioning, not by choice: `S` is a well-
conditioned V·I split plus a 2×2 solve and sits at the float32 floor, while
`β` and `Z0` ride on the N-probe least-squares fit that
`rfx/probes/msl_wave_decomp.py` runs in float32 by explicit cast, with
`Z0 = (α − γ)/I` compounding that fit's residual through a difference.

**Existing x-directed behaviour is byte-identical.** SHA-256 over the
extracted `S`, `Z0` and `β` on the committed thru fixture
(`test_msl_thru_line_passive_gate` geometry, `n_freqs=30`,
`num_periods=12`), base `fd37c62` vs branch:

```
S     eb69f37dcf72a8fcd88a532a9607ff4e20a72199aecfadc2538b37a30f0592b6
Z0    7873d42cc7c2668d32e7cfc05afce28ddcb8b48c91465faad4e1c215dc49b64c
beta  529b08fa31f1255b6e63ad4599e7f972444c0167eca43bebde4b73ada5761277
```

identical on both trees, reproducing the recorded calibration
(mean |S11| 0.115946, mean |S21| 0.993048, mean Re(Z0) 57.5710 Ω). A
negative control — the trace width nudged by one part in 10⁴ — moves all
three digests, so the lock is sensitive rather than vacuous. No committed
gate or tolerance was changed; the one contract assertion that moved is
`tests/test_msl_port.py`, which pinned `"+y"` as invalid — the limitation
this issue removes.

Note for anisotropic meshes: the port conductance scales as `1/d_prop`, so
on a cubic grid an x-flavoured σ applied to a y port is bit-identical to
the correct one. The end-to-end rotation-equivalence test runs on a cubic
mesh and is therefore blind to that stage;
`test_port_conductance_uses_the_propagation_axis_cell_size` covers it on a
deliberately anisotropic grid.

**Sign-convention prose corrected along the way (see #524).** Generalising
the `+x`/`-x` current convention to four directions meant resolving whether
the contradiction #524 records is real in the code or only in the prose.
Measured: it is prose only, and the `msl_loop_current` docstring is the
wrong statement. On the committed thru fixture, each port on its own drive,
`Re((α − γ)/I1)` reads **+57.52 Ω** at the `"+x"` port and **−57.56 Ω** at
the `"-x"` port — same magnitude to 0.08 %, opposite sign. So the `#140`
`dir_sign` comment described the code accurately, while the docstring's
unqualified "the returned `I` is positive for a forward quasi-TEM wave"
holds only for a positive-going port. The lane is self-consistent about it:
`dir_sign` restores both reported `Z0` to positive, the wave split consumes
the un-normalised current at every port, and the shipped `S` is physical
(`|S11| = |S22|` to 5 decimals, reciprocity `max ||S21| − |S12|| = 1.27e-05`,
column power ≤ 0.99998). The docstring is corrected and
`test_loop_current_negates_on_the_direction_sign_only` pins what it now
says. No code changed for this. #524 stays open for its other two items —
the passive port's ~30 Ω termination reading and the 0.194-vs-0.073 drive
asymmetry — which this work does not touch.
### Fixed — two S-parameter lanes computed the ring-down settling witness and never compared it to its own -40 dB bar (issue #662)

`settling_db` is the repo's mechanical form of the -40 dB ring-down settling
rule: above that line the fixed-length record ended while the structure was
still ringing, so the single-bin DFTs behind every S value of that run
integrate a cut transient. `compute_coaxial_two_port` and
`compute_coax_msl_transition` computed the witness, documented the -40 dB bar
in their own result docstrings, and never made the comparison — a caller
reading `.s_params` got a plausible-looking truncation artifact in silence.
Both now route the witness through the same `_warn_if_ringdown_truncated`
warner the waveguide/MSL/mixed lanes already used, so all five lanes share one
threshold constant and one warning shape.

Measured on the committed coax through-line fixture (domain 8x8x60 mm,
`freq_max` 40 GHz), before the fix:

| `n_steps` | `settling_db` (dB) | warnings emitted |
|---|---|---|
| 400 | -6.84 / -6.93 | 0 |
| 700 | -28.15 / -29.46 | 0 |
| 1500 | -43.97 / -44.53 | 0 |
| 3000 | -67.26 / -68.09 | 0 |

The first two rows violate the bar by 33 and 12 dB. They now warn, naming
every violating drive, its measured value, and the record-length knob that
lane is actually driven by (`n_steps` for the coax lanes, `num_periods` for
the others).

No extracted number changes: SHA-256 over `S`/`Z0`/`beta` (MSL fixture) and
over `s_params`/`gamma`/`cond_a`/`recurrence_residual`/`fit_residual` (coax
fixture) are identical before and after, including on the run where the new
warning fires. The differentiable (`eps_scale`) channel leaves `settling_db`
`nan` by design — the witness needs a concrete time series — and stays
silent; the warner's finite mask, not luck, is what keeps it that way.

### Fixed — a material flush with the domain face left a one-cell vacuum gap before its CPML pad (issue #655)

A `Box` (or any shape) whose hi face lands on the domain's last interior node
lost exactly that node from its rasterized mask. #627a taught the hi-face CPML
pad to source its material from one column further in when that happens, but
wrote the material only to the *pad* — so the dropped node stayed vacuum and
became a spurious one-cell film sandwiched between the structure and its own
impedance-matched absorber:

```
[pad = material][... interior = material ...][ONE VACUUM CELL][pad = material]
```

This affected **non-dispersive materials** on the shipped path, every hi face
(x/y/z), the non-uniform lane, and `Sphere`/`Cylinder` as well as `Box` — it hit
any geometry drawn out to an absorbing face, which is the ordinary way to build
a substrate, a waveguide fill or a half-space.

**Measured reflection off the phantom film** (1-D plane-wave FDTD, `eps_r=4`
filling the domain, periodic transverse, CPML on z; isolated by field-level DFT
subtraction against the same fixture with the box drawn half a cell past the
face, so the pad is identical and only the one node differs):

| dx | cells/λ₀ @10 GHz | \|r\| (flux DFT) | \|r\| (probe FFT) | thin-film theory |
|---|---|---|---|---|
| 0.25 mm | 120 | 0.0321 | 0.0385 | 0.0393 |
| 0.50 mm | 60 | 0.0830 | 0.0792 | 0.0786 |
| 1.00 mm | 30 | 0.1914 | 0.1570 | 0.1572 |
| **1.50 mm** | **20 (rfx's default `c0/freq_max/20`)** | **0.2377** | 0.2644 | 0.2358 |

At the default mesh that is **−12.5 dB, 5.6 % of incident power**, off a film
that should not exist. The error grows as the mesh gets *coarser*, the opposite
of the direction a convergence check looks in — a fine-mesh-only test would
understate it ~6x. Theory is
`|r| = 2π(dx/λ₀)(ε_m−1)/(2√ε_m)` for a one-cell vacuum layer.

**Fix**, in the shared `rfx.geometry.rasterize_grid.extend_cpml_pad_materials`
(so the uniform, non-uniform and batched assemblers all get it at once): where
the #627a fallback fires, the replicated value is written to the outermost
interior column as well as to the pad. That is precisely what makes the hi face
behave like the lo face, where `_extend_lo` replicates the boundary node itself
and pad and boundary node cannot disagree. **The rasterizer is untouched** — the
half-open `[lo, hi)` convention is deliberate and load-bearing (see the `Box`
docstring), and the defect is not Box-specific anyway.

The one-column bound from #627a is inherited unchanged, so a genuine multi-cell
air gap before the absorber is still never bridged. `run()` is **byte-identical**
for geometry that does not touch a face (SHA-256 over raw field bytes across
PEC / CPML / lossy+CPML / mu_r+CPML / non-uniform+CPML / periodic-mixed).
After the fix, drawing a box flush with the face and drawing it half a cell past
the face produce bit-identical runs.

Regression locks: `tests/test_cpml_pad_face_notch.py` (11 tests, pinned at the
default mesh; 9 of them verified red on the unfixed tree, the other 2 being the
paired must-still-be-vacuum over-fire guards).

### Fixed — thin conductors leaked into the batched sweep's CPML pad (issue #642)

`Simulation._assemble_materials` extends material values into the CPML pad
and only THEN applies thin conductors, so `Simulation.run()`'s padding
carries the background material and never a conductor. `vmap_material_sweep`
was handed `base_materials` — the finished, post-conductor arrays — and
re-extended those per swept value, replicating a non-PEC conductor's own
`eps_r`/`sigma` outward into a pad `run()` never builds.

#643 could not close this by making the extension rule more faithful,
because the rule was never what was wrong: the batched path was given the
wrong INPUT, not running the wrong algorithm.

**Fix: the batched path is handed pre-conductor materials, and re-applies
the conductors itself.** `Simulation._assemble_materials` gained a
keyword-only `include_thin_conductors` (default `True`, and no caller other
than `rfx/vmap_sweep.py` passes it, so every existing path is unaffected by
construction). `_build_batched_materials`' material-named branch now
re-derives the pre-conductor arrays through it, builds the sweep and the pad
from those, and then re-applies the same shared
`rfx.materials.thin_conductor.apply_thin_conductor` under `jax.vmap` — the
package's single conductor rule, in the same order `run()` runs it, rather
than a second copy of it. Production assembly ORDER is untouched; only what
the batched path is given changed. The extra assembly is paid only when the
simulation declares a thin conductor.

- **0 mismatched cells, both material lanes, all three swept fields.**
  Batched element *b* vs `_assemble_materials` for a simulation carrying
  that swept value, on a `sigma_bulk=1e4` sheet spanning the domain's full
  x extent (12167 cells per array, 36501 across the three). Per swept
  element, main → this branch: `slab.eps_r` sweep 88 (40 `eps_r` + 48
  `sigma`) → **0**; `slab.sigma` sweep 88 (48 + 40) → **0**; `slab.mu_r`
  sweep 96 (48 + 48) → **0**. The `sigma` and `mu_r` sweeps were not in the
  issue's own measurement and leak the same way — the leak is the conductor
  being replicated outward, so it does not depend on which field is swept.
  A PEC thin conductor measures 0 on both trees for all three (it routes to
  `pec_mask`, not to the material arrays) and is committed as the must-pass
  companion row, not as filler.
- **This was not only an accuracy leak — it destabilised the run.** R5
  decile dump of the probe envelope at `n_steps=400` with the pre-#642 pad
  order restored: the batched path grows monotonically from decile 5
  (`3.6e-9, 3.0e-8, 4.4e-8, 9.7e-8, 8.8e-7, 2.9e-4, 9.8e-2, 3.3e+01,
  1.1e+04, 3.8e+06`, last/mid ratio 3.9e13) while the sequential reference
  decays (last/mid 9.1e-3). Fixed, the batched path's deciles match
  `run()`'s to every printed digit. Mechanism: a 175 S/m sheet
  (`sigma_eff = sigma_bulk * thickness / dx`) replicated into the CPML pad,
  on top of the absorber's own loss.
- **`Simulation.run()` does not move.** SHA-256 over the raw bytes of the
  final Yee field state plus the probe time series, base (`ef8a008`) vs
  branch, on four lanes × with/without a non-PEC thin conductor — pec
  (`6615242190bedfc9` / `d5a1a4614c419d12`), cpml (`a3ebcc1203fb43b1` /
  `6cc2b67523278d4b`), lossy+CPML (`a52029cec52bca18` /
  `97fd6ff74795c881`), non-uniform `dz_profile`+CPML (`9a79f62121917b85` /
  `5a463547b098b69c`) — all 16 digests (fields + time series per row)
  identical. Two negative controls: nudging `slab` `eps_r` 4.0 → 4.001
  moves the digest, and forcing `include_thin_conductors=False` through
  `run()`'s own assembly moves exactly the thin-conductor rows and leaves
  the conductor-free rows untouched, so the harness is sensitive to the
  edited line specifically and not merely to something.
- **The `xfail(strict=True)` witness is now a normal passing test.**
  `test_thin_conductor_pad_leak_is_issue_642_not_643` was verified XFAIL on
  base, then XPASS(strict) — i.e. red — with the fix and the marker still
  in place, and only then flipped. It is now
  `test_thin_conductor_pad_matches_run`, parametrized over PEC/non-PEC
  conductor × three swept fields, plus
  `test_thin_conductor_fixture_is_live`: a non-vacuity control asserting
  that the conductor really does sit on the column the pad replicates FROM
  (so the old code had something to replicate) and that the pad carries the
  background material anyway (so the new code does not replicate it).
- **Not reached by this defect:** the global (unnamed-material) sweep,
  which does no pad extension; and the non-uniform mesh path, where a
  `dz_profile` makes the simulation ineligible for the vmap fast path
  entirely (`_build_full_scan_fn` returns `None`) so the sequential
  fallback — `run()` per value — is exact by construction.

### Fixed — a sweep-parity test that could not see the defect it covers (issue #642b)

`TestVmapSweepCPML::test_cpml_vmap_matches_sequential` ran at `n_steps=30`
with `atol=1e-5, rtol=1e-4` and stayed green through the entire pre-#637
era for a reason unrelated to the physics it names: the pulse had not
meaningfully reached the absorber, so no pad defect could show. Both knobs
are now measured rather than chosen, by injecting each defect and sweeping
`n_steps`, reporting `max|diff| / (atol + rtol*|reference|)` — the quantity
the assertion actually tests, so >1 means it fails.

- **Run length.** With `_extend_batched_cpml_pad` disabled (the pre-#637
  defect), under the OLD gate: `0.098` at 30 steps, `0.337` at 45, `1.010`
  at 60, `7.218` at 90, `26.77` at 120, `60.77` at 200. It first crosses at
  60 — by 1%, which cross-machine float jitter can erase, so 60 is not a
  safe pick even though it nominally "sees it".
- **Tolerance is an independent axis, not cosmetic.** The tighter gate
  catches that same defect at `97x` at the ORIGINAL `n_steps=30`, where the
  old gate saw `0.098x`. Both are moved because run length is what lets the
  physics reach the absorber, while the tolerance is what a later
  flake-chase is most likely to loosen; either alone leaves the other blind.
- **`n_steps=200`, `atol=1e-8`, `rtol=1e-6`** is the only setting at which
  BOTH parametrized rows are sensitive: `1.47e4x` over the gate for the
  plain row's defect and `5.10e2x` for the thin-conductor row's (which
  measures `0.937` — blind — at 120 AND at 150, then `5.10e2` at 200 and
  `1.07e9` at 300; the jump is the divergence onset above). The clean tree
  measures exactly `0.0` on both rows at every step count tried, so neither
  knob costs anything.
- **A third blindness shape, found while fixing the second.** The
  thin-conductor fixture must span the full x extent: #642 is a
  pad-EXTENSION leak, so the conductor has to sit on the column the x pads
  replicate from. The first draft placed it interior (x 0.005–0.015) and
  measured `7.5e-3` even at `n_steps=200` — blind by GEOMETRY, on top of
  the "blind by run length" and "compared quantity cannot differ" shapes
  the issue names. Recorded in the fixture so it is not undone.

### Fixed — two independent implementations of one CPML pad-extension rule, reconciled (issue #643)

#627 (PR #638) and #637 (PR #641) each needed material values extended
from the interior edge into the CPML pad, and each landed its own
implementation. #627 then changed the rule — adding a per-transverse-cell
hi-face fallback (if the naive interior-edge column is vacuum but the
column one further in is not, replicate from that inner column instead,
recovering the node a `Box` flush with the domain's hi face loses to
`Box`'s half-open `[lo, hi)` rasterization) — while `_extend_batched_cpml_pad`
in `rfx/vmap_sweep.py` went on reproducing the PRE-#627 rule. For a slab
sitting exactly on a domain face, `Simulation.run()` read the material in
its hi pads and `vmap_material_sweep` read vacuum.

**Fix: the second copy is gone, not resynced.** `_extend_batched_cpml_pad`
now calls the package's single shared rule,
`rfx.geometry.rasterize_grid.extend_cpml_pad_materials`, under
`jax.vmap` over the sweep axis. That is what makes reuse possible at all:
the shared helper slices axes 0/1/2 and evaluates its vacuum predicate on
whole transverse planes, while the batched arrays carry a leading sweep
axis whose elements can answer that predicate differently; mapping over
that axis hides it from the helper, so the helper sees exactly the
`(Nx, Ny, Nz)` arrays it was written for and its fallback is evaluated
against each element's own materials. No axis-aware rewrite, no third
implementation. All three material arrays are now extended in ONE call
(the helper takes a single `use_inner` decision from the joint vacuum
predicate and applies it to all three, so a swept value that empties a
column changes that element's `sigma`/`mu_r` pad too — a coupling the
per-field version could not express). The no-worse guard #641 added is
deleted along with the copy it was guarding: it existed only because that
copy could discard a value #627 had already got right, and there is no
longer a second copy to do so.

- **Acceptance criterion met.** Byte-identity between what the batched
  path builds for element *b* and what `Simulation._assemble_materials`
  builds for a simulation carrying that swept value, across #637's
  geometry/boundary matrix plus the exact-hi-face case: single face, all
  six faces (exact-hi AND past-hi), corner, inset, transverse span,
  `cpml_layers=0`, pec, upml, periodic-x with CPML y/z, two materials
  (the second lossy AND magnetic, the only shape that can distinguish
  the joint vacuum predicate from a per-field one — #637 noted none of
  its fixtures could), and asymmetric per-face pads. 12 rows x 3 swept
  fields (`eps_r`, `sigma`, `mu_r`) = 36 comparisons, all three arrays
  each, 0 mismatched cells. On main, 18 of those 36 fail. Committed as
  `TestVmapBatchedPadByteIdentity`.
- **The `xfail(strict=True)` witness is now a normal passing test.**
  `test_exact_hi_face_touch_matches_run_via_shared_fallback` was verified
  XFAIL on base and XPASS(strict) — i.e. red — with the fix, before the
  marker was removed. Its DFT-plane comparison against `run()` is exactly
  `0.0` at every bin for both swept elements, versus the 1.66e-2 /
  4.25e-2 #637 measured. It gained an assert-first non-vacuity
  precondition (run()'s x-hi pad must read the slab, the naive source
  column must read vacuum) so it cannot later pass by no longer
  exercising the fallback — the failure mode this same arc already hit
  once, when the alternate-geometry test's first draft used a fixture
  that never reached the pad.
- **#637's 7-configuration representativeness sweep, re-run per swept
  element (14 elements), three states.** #637's harness is not committed
  anywhere in the repo, so these fixtures are RECONSTRUCTED from the #637
  issue body (30x20x20 mm, dx=1 mm, `cpml_layers=8`, 200 steps, base 2.0
  / 10.0, sweep {2.0, 10.0}) and PR #641's table; the absolute magnitudes
  below are one to two orders below #641's, so this is a new sweep on the
  same classes, not a reproduction of those numbers. Worst per-bin
  DFT-plane relative error against `run()`:

  | configuration | swept | pre-#637 | main | this branch |
  |---|---|---|---|---|
  | issue-table base=2.0 | 2.0 (=base) | 0.0 | 0.0 | **0.0** |
  | issue-table base=2.0 | 10.0 | 7.7037e-04 | 7.5970e-04 | **0.0** |
  | issue-table base=10.0 | 2.0 | 3.1653e-04 | 2.9872e-04 | **0.0** |
  | issue-table base=10.0 | 10.0 (=base) | 0.0 | 0.0 | **0.0** |
  | single-axis touch (y), base=3 | 2.0 | 3.1527e-04 | 2.8198e-04 | **0.0** |
  | single-axis touch (y), base=3 | 6.0 | 7.2871e-04 | 7.3497e-04 | **0.0** |
  | single-face touch (x_lo), base=5 | 2.5 | 2.2078e-06 | 0.0 | **0.0** |
  | single-face touch (x_lo), base=5 | 9.0 | 3.8385e-06 | 0.0 | **0.0** |
  | large delta, cpml=4, base=1.5 | 1.5 (=base) | 0.0 | 0.0 | **0.0** |
  | large delta, cpml=4, base=1.5 | 12.0 | 1.4852e-02 | 1.1973e-02 | **0.0** |
  | large delta, cpml=12, base=8 | 2.0 | 2.5857e-03 | 2.3729e-03 | **0.0** |
  | large delta, cpml=12, base=8 | 14.0 | 5.3260e-03 | 4.1713e-03 | **0.0** |
  | committed fixture, base=4, cpml=6 | 2.0 | 1.3487e-03 | 1.2792e-03 | **0.0** |
  | committed fixture, base=4, cpml=6 | 6.0 | 1.9302e-03 | 1.5955e-03 | **0.0** |

  Every element is exactly `0.0` with 0 mismatched material cells — not
  "at or below a floor", bit-identical. No element is worse than either
  prior state.

- **#637's two disclosed residuals, explained and eliminated.** #641
  shipped its guard with two elements measurably WORSE than the pre-#637
  state (6.421e-2 -> 6.527e-2, +1.6%; 1.193e-2 -> 1.199e-2, +0.5%),
  reproducible but with "their specific mechanism not established". They
  are not a separate effect. Running one fixture through four batched-pad
  states in the same tree (so no cross-tree float path is involved),
  reporting BOTH the wrong-cell count against `_assemble_materials` and
  the DFT-plane error. Comparator check first, since two of those states
  are re-implementations: the `pre-#637` and `main (guard)` rows below
  reproduce the real base-tree runs bit-for-bit (1920 cells /
  1.3487e-03 / 1.9302e-03 and 1140 cells / 1.2792e-03 / 1.5955e-03
  respectively, identical to the same fixture measured on an actual
  checkout of each state), so the emulation is faithful and not an
  artefact of the harness:

  | fixture / element | state | wrong cells | worst rel err |
  |---|---|---|---|
  | committed fixture, swept 2.0 | pre-#637 | 1920 / 12167 | 1.3487e-03 |
  | | main (guard) | 1140 | 1.2792e-03 |
  | | #641 draft, no guard | 1140 | 1.8661e-03 |
  | | this branch | **0** | **0.0** |
  | committed fixture, swept 6.0 | pre-#637 | 1920 | 1.9302e-03 |
  | | main (guard) | 1140 | 1.5955e-03 |
  | | #641 draft, no guard | 1140 | 8.4886e-03 |
  | | this branch | **0** | **0.0** |
  | issue-table base=2.0, swept 2.0 (=base) | pre-#637 | 0 | 0.0 |
  | | main (guard) | 0 | 0.0 |
  | | #641 draft, no guard | 5120 | 2.0642e-04 |
  | | this branch | **0** | **0.0** |

  Two things fall out. The guard did what it was designed to (the
  `swept == base` element: 5120 wrong cells and 2.06e-4 without it, 0 and
  0.0 with it). And the metric is not monotone in the wrong-cell count:
  main and the no-guard draft have the SAME 1140 wrong cells and differ
  by 5.3x in error, while pre-#637 has 68% MORE wrong cells than main
  and a smaller error on one element of this class. Mechanism: pre-#637
  the whole pad was uniformly wrong (base's value); #637 corrects the
  normal pad cells but cannot correct the hi-face-fallback cells, so it
  leaves a permittivity STEP inside the absorber that the uniformly-wrong
  pad did not have, and a step inside a CPML reflects. Whether that trade
  reads better or worse than uniformly-wrong is fixture-dependent and has
  no reason to be monotone — this branch's own reconstruction shows both
  signs (of 14 elements, pre-#637 -> main: 10 improve, 3 unchanged at
  exactly 0.0 — all three are `swept == base` — and 1 regresses,
  single-axis-y swept 6.0 at 7.2871e-04 -> 7.3497e-04, +0.86%, the same
  signature as #641's +0.5% / +1.6%). No third guard
  variant was needed: byte-identity removes the choice, and both residual
  elements' *class* is covered directly — on the committed fixture at
  n_steps 300 / 400 / 600, where main measures 1.45e-2/1.61e-2,
  3.52e-2/7.94e-2 and 1.69e-2/2.21e-2 (bracketing both disclosed
  residuals), this branch measures exactly `0.0` at every bin.
- **`Simulation.run()` does not move.** SHA-256 over the raw bytes of all
  six final Yee field components plus the probe time series, base vs
  branch, on four production lanes — pec (`e4dbb5fa327093d4`), cpml
  (`a3a6bc1d733b36e7`), lossy+magnetic+CPML (`02bdd2db2572df1b`),
  non-uniform `dz_profile`+CPML (`ef96cbf44e9aa14f`) — all 8 digests
  (fields + time series per lane) identical. Negative control: bumping
  `n_steps` 60 -> 61 changes all 8, so the harness can report
  "different".
- **Known gap this INHERITS and slightly widens, disclosed (issue #642).**
  `run()` applies thin conductors AFTER pad extension; the batched path
  only ever sees `base_materials`, which is already post-conductor, so
  extending it replicates a non-PEC thin conductor's own `sigma`/`eps_r`
  into the pad. Routing through the shared helper does not change that
  ordering. Measured on a `sigma_bulk=1e4` thin conductor: this branch
  leaves 88 mismatched cells of 36501 (40 `eps_r` + 48 `sigma`, all
  inside the x pads) where main leaves 6592 (all `eps_r`; zero `sigma`,
  because main only ever extended the ONE swept field) — a 75x reduction
  overall AND a new sigma-side mismatch on this fixture. A PEC thin
  conductor is unaffected (it routes to `pec_mask`, not to the material
  arrays: 0 mismatched cells on both). Not fixed here: #643's scope is
  the pad-extension RULE, #642's is the pipeline ORDER, and closing it
  needs the batched path to see pre-conductor materials, which is a
  production-side change this issue's own byte-identity requirement
  argues against bundling. Pinned by
  `test_thin_conductor_pad_leak_is_issue_642_not_643`, `xfail(strict=True)`.
  **CLOSED since** — see the #642 entry above; the witness went XPASS(strict)
  and is now a normal test under a new name.
- Memory footprint note: the material-named branch now materialises all
  three `(n_batch, Nx, Ny, Nz)` arrays instead of one plus two broadcast
  views, because the joint pad decision needs all three. Materials go from
  ~1 to ~3 batched arrays against the ~6 the batched field state already
  carries. Unchanged for the global sweep path and for any simulation with
  no CPML pad on any face (early return, inputs untouched).

### Fixed — `precision="mixed"` never worked with CPML boundaries (issue #644)

`Simulation(boundary="cpml", precision="mixed").run(...)` raised a raw JAX
`TypeError` ("scan body function carry input and carry output must have equal
types ... `psi_hz_yhi` has type float16[...] but the corresponding output
component has type float32[...]"). Pre-existing on every released version, and
measured identical on the trees before and after the issue #630 compute-dtype
work, so #630 neither caused nor fixed it.

- **Mechanism.** `rfx/boundaries/cpml.py`'s `psi_*` auxiliary arrays were
  allocated at the field storage dtype (float16 under `precision="mixed"`),
  while the CPML profile coefficients (`b`/`c`/`kappa`) are hard-pinned
  float32. `psi = b*psi + c*curl` therefore evaluated to float32 while the
  `lax.scan` carry had been declared float16, and the carry signature stopped
  matching its own input. Loud failure, never a silent wrong number.
- **Fix.** The `psi_*` arrays are *accumulation* state — a recursive
  convolution integrated over every timestep — so they are now allocated at
  `jnp.promote_types(field_dtype, jnp.float32)` and never sit below float32.
  This is deliberately NOT a flat float32 pin: `psi` followed `field_dtype`
  for a reason (the issue #404 oblique-Bloch path needs a *complex* carry),
  and a flat pin would have fixed float16 by silently breaking complex64. The
  promotion satisfies every caller at once — float16 -> float32 (the fix),
  float32 -> float32 (unchanged), float64 -> float64, complex64 -> complex64.
  It is the same idiom already used by `rlc_carry_dtype` in `rfx/lumped.py`
  and by #630's `_cdtype`.
- **Second, latent defect fixed in the same path.** With float32 corrections
  scattering into float16 fields, `apply_cpml_e`/`apply_cpml_h` tripped JAX's
  "cannot safely cast value from dtype=float32 to dtype=float16" *FutureWarning*
  — which JAX states "will result in an error" in a future release. Both
  functions now accumulate at the psi dtype and round back to storage dtype
  once at the end, instead of rounding at each of the four `.at[].add()` per
  component. Measured no-op for float32/float64/complex64 (`promote_types` is
  idempotent there). **This is deprecation-driven, not an accuracy
  improvement, and is not claimed as one**: it moves the mixed+CPML absorption
  floor from -59.5 dB to -59.7 dB, which is noise — the float16 *storage*
  quantization dominates, not the per-add rounding. The justification stands
  on its own: without it the #644 fix expires the moment JAX turns that
  warning into an error.
- **The `forward()` guard from #630 is removed.** #630 shipped a temporary
  `NotImplementedError` in `_forward_from_materials` for `mixed` + CPML rather
  than leak the raw JAX carry-dtype `TypeError` through the newly-`precision`-
  aware `forward()`. The root cause is now fixed, so the guard is gone —
  leaving it would have kept `mixed` + CPML blocked through `forward()`
  forever. Its two regression pins in `tests/test_precision_lane_guard.py`
  are **kept and inverted to assert success** rather than deleted: they encode
  two genuinely distinct paths (a scalar `boundary="cpml"`, and a per-face
  `BoundarySpec` carrying only one cpml face), and both must keep working.
  Measured on the rebased tree: `run()` and `forward()` are now both green
  across all of pec/cpml/upml x float32/mixed.
- **Separate pre-existing defect uncovered by that guard removal — reported,
  NOT fixed here.** The per-face guard test was passing for the wrong reason:
  the guard raised before any CPML compute ran, so it never exercised the
  per-face CPML path. With the guard gone, that fixture (per-face spec, PEC on
  x/y, `cpml_layers=16` against unpadded 8-cell x/y axes) fails in
  `apply_cpml_e` with a SHAPE error — `mul got incompatible shapes for
  broadcasting: (16,1,1) vs (8,8,40)` — because the x/y face slices `[:n]`
  still run on axes that were never padded. MEASURED on the unpatched parent
  commit: identical failure at `precision="float32"` through both `run()` and
  `forward()`, so it is a per-face CPML geometry defect, precision-independent
  and unrelated to this issue. The condition is `cpml_layers` > the unpadded
  width of a PEC axis; the test now pins `cpml_layers=4`, which reaches the
  CPML compute and is red-then-green for the #644 dtype fix as intended.
- **The absorption caveat is documented where users will see it**: the
  `precision=` parameter docstring in `rfx/api/__init__.py` (which feeds the
  API reference) now states the measured -76 dB -> -59.5 dB floor shift, notes
  the numbers come from a specific fixture rather than being a universal
  bound, and says plainly that `"mixed"` is not a drop-in `"float32"`
  substitute for reflection coefficients, S-parameters, or anything near the
  absorber floor.
- **Production paths are bit-identical — verified as an identity claim, not a
  tolerance.** SHA-256 of the raw field bytes (all six components) matches
  between a `git archive` of the base commit and this branch across four
  fixtures: PEC, CPML, lossy-material+CPML, and non-uniform-mesh+CPML, plus
  `precision="mixed"`+PEC. The harness's sensitivity was demonstrated rather
  than assumed: a deliberate 2 ppm perturbation of the CPML `alpha` profile
  changes all three CPML fixture hashes and leaves both PEC hashes untouched
  (PEC never constructs CPML state at all).
- **Accuracy of `mixed` + CPML, measured — with a real cost worth knowing.**
  On a 40^3 domain (dx = 3.0 mm, dt = 5.72 ps), mixed-vs-float32 relative L2
  error on Ez is 0.20% at 50 steps and 0.23% at 100 steps. But float16 fields
  raise the **absorber's residual floor**: total field energy 400 steps after
  the pulse settles reaches -76.3 dB below peak in float32 and only -59.5 dB
  in mixed — roughly **17 dB worse absorption**, consistent with float16's
  ~9.8e-4 machine epsilon quantizing the field storage. `mixed` + CPML is
  correct and stable (no NaN/Inf out to 800 steps), but it is not a drop-in
  substitute for float32 when the quantity of interest is a low-level residual
  or a reflection coefficient near the absorber floor.
- **Test coverage — the reason this stayed invisible.** All 13 tests in
  `tests/test_mixed_precision.py` used `boundary="pec"`, and PEC never builds
  CPML state, so the CPML dtype path had zero coverage. The file was also
  entirely `pytestmark = pytest.mark.gpu`, which `pyproject.toml`'s
  `addopts = "-m 'not gpu and not slow and not slow_physics'"` deselects from
  every default run — two independent reasons the gap could not be seen. The
  file-level `gpu` mark is **removed** (measured: the original 13 tests run in
  6.5 s wall on CPU, slowest 1.27 s — these are dtype/dispatch assertions, not
  the "needs GPU / too slow on CPU" the marker is defined for), and CPML rows
  are added: psi dtype policy per field dtype, the full boundary x precision
  2x2 from the issue, mixed-vs-float32 agreement, an absorption witness in dB,
  and a regression pin for the unsafe-cast warning. 24 tests, 17.3 s on CPU.

### Fixed — Yee update arithmetic was hard-pinned to float32 regardless of field storage dtype (issue #630)

- `rfx/core/yee.py`'s `update_h`/`update_e` computed `_cdtype = jnp.complex64
  if jnp.iscomplexobj(state.ex) else jnp.float32` — the real (non-Bloch)
  path's Yee curl/update ARITHMETIC was hard-pinned to float32 for ANY
  field storage dtype. `_fdtype = state.ex.dtype` was used only to cast
  the *result* back, so a float64 field carry was silently re-quantized to
  float32 at the top of every timestep. The public API had no way to
  reach float64 storage anyway (`precision=` only accepted `"float32"` /
  `"mixed"`), so this was previously unobservable from outside — it
  surfaced only once #630's investigation forced `field_dtype=jnp.float64`
  directly at the `rfx/simulation.py` resolution site and found the FD
  side of FD-vs-AD gates still capped at a ~1e-7 relative noise floor with
  a non-monotone, sign-flipping sub-signal response (the AD side was
  unaffected — the floor only ever inflated the FD reference).
- Fix: `_cdtype` is now `jnp.promote_types(state.ex.dtype, jnp.float32)`
  at both `update_h`/`update_e` call sites, plus the same substitution at
  all 51 literal `.astype(jnp.float32)` field-arithmetic sites across the
  NU (`update_h_nu`/`update_e_nu`), GPU-fast (`update_h_fast`/
  `update_e_fast`/`update_he_fast`), and anisotropic
  (`update_e_nu_aniso`/`update_e_aniso_inv`/`update_e_aniso`) lanes.
  `jnp.promote_types(float16, float32) == float32` (preserves the
  existing mixed-precision upcast intent unchanged) and
  `jnp.promote_types(float32, float32) == float32` (byte-identical on the
  production path — measured across `g_ad` and every FD-ladder rung).
  Material coefficients (`eps_r`/`sigma`/`mu_r`) and the CPML profile
  arrays stay float32 either way — those are fixed setup-time constants
  that measurably bias the primal but do not create the per-timestep
  rounding-lattice noise floor the compute-dtype pin did.
- **New public knob**: `Simulation(..., precision="float64")` (alongside
  the existing `"float32"` / `"mixed"`) routes float64 field storage (and
  now, with the above fix, float64 Yee arithmetic) through both `run()`
  and `forward()`. Requires the caller to have already enabled JAX's x64
  mode (`jax.config.update("jax_enable_x64", True)` or
  `jax.experimental.enable_x64()`); `preflight()` now warns
  (`precision_float64_without_x64`) if `precision="float64"` is set
  without x64 enabled, since JAX otherwise silently downcasts back to
  float32 with no other signal. `forward()` previously never threaded
  `field_dtype` at all (always float32 regardless of `precision=`), so
  this also makes `precision="mixed"` reachable from `forward()` for the
  first time.
- **Follow-up (review), lane scope**: `field_dtype` is threaded only by
  `rfx/runners/uniform.py` — the non-uniform-mesh, distributed,
  distributed-NU, and subgridded runners do not thread it, so
  `precision="mixed"`/`"float64"` would silently run float32 fields there
  with no error. `_dispatch_plan` (the single lane-decision point for
  `run()`/`forward()`) now raises `NotImplementedError` for
  `precision != "float32"` on the `run_nonuniform`, `run_distributed`,
  `run_subgridded`, `fwd_nonuniform`, and `fwd_distributed_nu` lanes;
  `preflight()`'s `_validate_cfg_precision_x64` also warns in advance for
  the non-uniform-mesh case (the distributed case is a call-time
  `run()`/`forward()` kwarg invisible to preflight, so the dispatch-time
  raise is its only enforcement point). The `precision` docstring now
  says the knob is uniform-single-device-lane-only today. New committed
  regression coverage: `tests/test_precision_lane_guard.py`.
- **Follow-up (review), schema/spec/canonical consistency**: the
  `precision` enum in `docs/design_notes/schemas/rfx-experiment-v2.schema.json`
  (widened to accept `"float64"` alongside the compute-dtype fix) was out
  of sync with `rfx/experiments/spec.py`'s v1 validator and
  `rfx/experiments/canonical.py`'s v2 validator, both of which still
  rejected anything outside `{"float32", "mixed"}` — a config with
  `precision: float64` would pass schema validation and then die at
  runtime with a message that never mentioned `float64`. Both Python
  validators now accept `"float32"`/`"mixed"`/`"float64"` consistently
  with the schema; `tests/test_experiment_spec.py`'s pinned error-message
  regex updated to match.
- **Follow-up (review), issue #644 pre-existing defect newly reachable**:
  `precision="mixed"` (float16 fields) with a CPML boundary face has
  always crashed with a raw JAX `TypeError` (`lax.scan` carry dtype
  mismatch: the CPML `psi_*` carry follows `field_dtype`, but the CPML
  coefficients are hard-pinned to float32) — pre-existing on `run()`,
  measured identical on the trees before and after the compute-dtype fix
  above, and NOT caused by it. Because that fix makes `forward()` honour
  `precision=` for the first time (see above), `forward()` newly reaches
  this same crash, where it used to silently no-op to float32 instead.
  `forward()` now raises a clear `NotImplementedError` pointing at #644
  for this specific combination instead of leaking the raw JAX error;
  `precision="float32"`/`"float64"` and `boundary="upml"` are unaffected
  (measured: UPML has no analogous hard-float32 psi carry, and
  `jnp.promote_types(float64, float32) == float64` keeps the CPML carry
  dtype-consistent for `"float64"`). Fixing #644 itself (giving `psi_*`
  and the CPML coefficients one consistent dtype policy) is out of scope
  here — tracked separately as issue #644.
- **BEHAVIOUR CHANGE, opt-in only**: nothing changes for the default
  `precision="float32"` or `precision="mixed"` paths (verified
  byte-identical: primal, AD gradient, and every FD-ladder rung
  unchanged). Only simulations that explicitly opt into
  `precision="float64"` with x64 enabled see different (more accurate)
  numbers.
- Falsifier: reverting only the two `_cdtype` sites while keeping all 51
  literal-site changes reproduces the stock (unpatched) float64-fields
  result exactly — confirming `_cdtype` is the entire load-bearing change
  and the literal-site changes alone are inert on the executed uniform CPU
  lane (`update_he_fast` is GPU-only; the literals there and in the NU/
  aniso lanes are unreachable from the CPU test suite either way).
- No existing gate/tolerance changed; this PR does not tighten anything.

### Fixed — `vmap_material_sweep` didn't sweep the CPML absorber for material-named sweeps (issue #637)

Found by an independent audit of the e4b565c..ce44661 arc: for a material-
**named** sweep (`"substrate.eps_r"`, as opposed to a global `"eps_r"`
sweep), `rfx/vmap_sweep.py`'s `_build_batched_materials` built its sweep
mask from `Shape.mask(grid)` — physical-domain geometry cells only — and
kept `base_materials` (the BASE simulation's own CPML-padded arrays)
everywhere else, including the padding. `Simulation._assemble_materials`
replicates each material's value into the CPML padding it touches
(so the absorber stays impedance-matched); a material-named sweep never
reached that replicated padding, so every swept batch element ran with
an absorber matched to the *base* material instead of its own. Any
substrate/dielectric running out to a CPML face — ordinary microwave
geometry — was affected. Measured on the committed test fixture
(box spanning the full transverse domain extent, `cpml_layers=6`, base
`eps_r=4.0`, sweep `{2.0, 6.0}`): originally 780 of 12167 cells held the
wrong `eps_r` (re-measured at 2040/12167 after this branch's rebase onto
issue #627, which independently fixed a related hi-face pad gap and, in
doing so, corrected the reference `run()` used for this count too — see
"Overlap with issue #627" below); worst per-bin DFT-plane relative error
against `sim.run()` was 5.281e-4 (8.83e-4 on the rebased fixture), which
the previous `rtol=2e-3` gate absorbed and two test
docstrings misattributed to "float32 accumulation roundoff" — the
decisive discriminator (moving the same slab off the CPML faces so no
material lands in the padding) dropped the identical comparison to
exactly `0.0`, not merely smaller, which a genuine roundoff floor would
not do. The error scaled with `|swept - base|`: up to ~6% relative on a
harder edge-touching fixture, six orders above the old gate's nominal
floor.

Fix: a new `_extend_batched_cpml_pad` helper re-runs
`_assemble_materials`'s own per-face edge-slice-copy padding rule on the
already batch-correct interior (after the sweep mask is applied), so each
swept batch element's padding matches what `Simulation.run()` would build
for that value — a no-op on any face with zero CPML depth, so it is safe
unconditionally. The GLOBAL (`"eps_r"`, no material name) sweep path was
already accidentally correct (`non_vac = eps_r != 1.0` selects the
replicated padding too, since it is evaluated on the already-padded base
array) and is untouched; a new regression test pins that it stays
correct. Verified post-fix on the original fixture: the edge-touching
DFT-plane comparison against `run()` is exactly bit-identical (`0.0`),
matching an inset (non-edge-touching) control that was already exact —
stronger than the falsifier's own bar of "toward the inset floor" and,
more generally, evidence that the vmap fast-path scan body reproduces
`Simulation.run()` bit-for-bit whenever the two are actually handed the
same materials (the padding mismatch, not independent scan-body
roundoff, was the entire pre-fix gap). Re-measured across a
representativeness sweep varying `|swept-base|`, which CPML face(s) the
material touches, and `cpml_layers` (7 structurally distinct
configurations, including two directly from the issue's own harder
table): every configuration lands at or below ~4e-7 post-fix, bit-identical
(`0.0`) on several including the committed fixture — versus 4.2e-3 to
5.8e-2 pre-fix — four to five orders of magnitude tighter, none of it
fitted to any one fixture.
`tests/test_vmap_sweep_dft_planes.py` gates tightened from `rtol=2e-3` to
`rtol=1e-6` (anchored near the measured float32/x64 floor with margin for
cross-machine floating-point jitter) and gained three new tests: a
mechanism-level pin comparing the batched material arrays directly
against `Simulation._assemble_materials`, a second DFT-plane equivalence
test on a structurally different geometry (touches the x_lo face instead
of y/z, different domain/dx/cpml_layers/delta — its first draft touched
the x_hi face at the exact domain-edge coordinate instead and turned out
to be vacuous, since `Box.mask` is inclusive on a shape's `lo` corner but
not its `hi` corner there; documented in the test's own docstring as a
falsifier-of-the-test finding), and the global-sweep regression pin
above. Two docstrings that attributed the defect's symptom to float32
roundoff are corrected (module docstring and the x64 class docstring); a
third (`TestVmapAmplitudeKindCurrent`) is partially corrected — its own
floor also included this defect (6.88e-5 pre-fix, 1.74e-7 post-fix, a
~396x drop, numbers re-measured after the rebase; conclusion unchanged
from an earlier 4.89e-5/2.60e-7 pair) alongside genuine dynamic-Cb
float32 noise it was originally trying to describe.

`tests/test_vmap_cpml_dielectric.py::test_vmap_cpml_dielectric_is_finite_and_matches_run`
(a #205 regression pin, unrelated in origin) shared the same fixture
shape as this defect but asserted only the one sweep element
(`eps_r=10.0`) that happened to equal its base simulation's own
material — the one element where #637 can never manifest by
construction. Now asserts every swept element; the previously-unchecked
`eps_r=4.0` element measured rel=9.65e-3 against `run()` pre-fix (the
#637 signature) and is exactly bit-identical post-fix.

**Overlap with issue #627 (landed separately as fce1091, this same
Unreleased block, below) — confirmed divergence, deliberately NOT fixed
here.** #627 moved `Simulation._assemble_materials`'s pad-extension rule
into a new shared `rfx.geometry.rasterize_grid.extend_cpml_pad_materials`,
and changed the rule itself — a per-transverse-cell hi-face fallback (if
the naive interior-edge column is vacuum but the column one further in is
not, replicate from that inner column instead), fixing a case where a
`Box` touching the domain's hi face loses its edge node to `Box`'s
half-open rasterization. `_extend_batched_cpml_pad` (this entry) still
reproduces the PRE-#627 rule — a straight edge-slice copy, no hi-face
fallback. Measured directly post-rebase on a slab spanning the full
domain (`Box((0,0,0), domain)`, touching all six CPML faces including
x-hi exactly at the domain's last interior node, `cpml_layers=6`, base
`eps_r=4.0`): `Simulation.run()`'s assembled x-hi pad now reads the
correct `4.0` (the #627a fix); `vmap_material_sweep`'s batched x-hi pad
for the SAME geometry stays at vacuum `1.0` regardless of the swept
value (`2.0` and `6.0` both read `1.0` there) — the pre-#627 defect,
unaffected by this entry's fix, which only ever reproduced the OLD rule.
DFT-plane impact on this geometry: worst rel err 1.66e-2 (sweep to 2.0)
/ 4.25e-2 (sweep to 6.0) against `run()` — the same order of magnitude
as issue #637's own pre-fix numbers, on a case this entry does not
correct. Both PR bodies already flag reconciling the two helpers as
follow-up work rather than something either PR should absorb now; this
paragraph is that disclosure, not a promise of a later commit in this
PR. Tracked as **issue #643**, which also covers why the fix is not a
drop-in (the batched arrays carry a leading sweep axis the shared
helper's fallback test has to be evaluated per element against, not
once) and its acceptance criterion (byte-identity between the batched
path and `_assemble_materials` across #637's full geometry matrix plus
this exact-hi-face case). Pinned by
`tests/test_vmap_sweep_dft_planes.py::TestVmapMaterialSweepCpmlPad::test_exact_hi_face_touch_matches_run_via_shared_fallback`,
marked `xfail(strict=True)` so it turns into a hard failure — not a
silent pass — the day #643 is closed.

**No-worse guard added to `_extend_batched_cpml_pad`, found in review.**
Re-running #637's own 7-configuration representativeness sweep on the
rebased tree (unmodified geometries, not the margin-nudged variants
elsewhere in this entry) surfaced that #627 didn't just leave the
exact-hi-face case unfixed — for 4 of 7 configurations it made the
vmap/`run()` divergence WORSE than #637's own pre-fix numbers, wherever
a swept value happened to equal the base value. Mechanism: pre-#637-fix,
the unconditional pad copy inherited base's OWN (post-#627, correct)
pad value everywhere, so the swept-equals-base element was accidentally
right; post-#637-fix, that same cell falls back to the naive vacuum
column instead, since `_extend_batched_cpml_pad` doesn't reproduce
#627's fallback — actively discarding a value that was already correct.
Fix: skip the pad-cell overwrite when the source column is vacuum,
using the SAME joint test `rasterize_grid._vacuum` uses
(`eps_r==1.0 & sigma==0.0 & mu_r==1.0`, not a per-field approximation —
an earlier draft tested each field against its own default independently
and, measured against this file's suite, left the same two residuals
this joint version does, since none of these fixtures carries a second
material with nonzero sigma or non-unity `mu_r` to distinguish the two
predicates; the joint version is kept because it is the one that
matches the rest of the package and generalizes to fixtures the current
suite doesn't happen to exercise).

Effect, measured per swept element (not aggregated) across all 14
elements in the 7-configuration sweep: every element where the swept
value equals the base value is now exact or unchanged (previously
already-correct by the coincidence described above; confirmed still
correct, not merely no-worse). Of the 10 elements where the swept value
differs from base, 8 improved (by 0.4% to 16.7%) or were unchanged, and
2 remain measurably worse than #637's pre-fix numbers: the "issue-table
base=2.0" configuration's `eps_r=10.0` element (6.421e-2 -> 6.527e-2,
+1.6%) and the "committed fixture" configuration's `eps_r=2.0` element
(1.193e-2 -> 1.199e-2, +0.5%). Both residuals are small, reproduced
identically across repeated measurement (not floating-point noise), and
their specific mechanism is not established — the joint-vacuum fix did
not change either number, so whatever produces them is a different,
smaller effect than the predicate mismatch the guard targets. Both sit
on the same exact-domain-edge geometry class already disclosed above
and covered by the `xfail(strict=True)` witness; shipped with the
residual disclosed rather than pursuing a third guard variant, since
the class itself is already known-broken and tracked by #643, and #637's
actual target class (material reaching a pad without sitting exactly on
the domain edge) is unaffected — the "single-face touch (x_lo only)"
configuration, which never touches a domain edge exactly, goes
4.191e-3/8.729e-4 -> 2.623e-7/2.258e-7 pre- to post-fix, unchanged by
the guard either way.

### Fixed — import-time binding pollution in the uniform-grid runner (issue #628)

- `rfx/runners/uniform.py` used to do `from rfx.simulation import run as
  _run, run_until_decay as _run_until_decay` at MODULE level. That module is
  imported lazily, the first time some `Simulation` call path actually needs
  it, so if that first import happened while a test had
  `rfx.simulation.run` monkeypatched, `rfx.runners.uniform._run`
  permanently captured the patched stub — `monkeypatch`'s teardown restores
  the attribute on the SOURCE module (`rfx.simulation`) but has no way to
  reach the copy already bound into `rfx.runners.uniform`'s own namespace.
  Every later uniform-lane run in that process then silently called the
  stale stub. Order-dependent symptom: `pytest
  tests/test_coax_two_port_fdtd.py tests/test_refplane_port_waves.py` gave
  `1 failed, 63 passed` (a `TypeError` from the leaked stub in
  `test_run_short_diagonals_byte_frozen_offdiagonals_move`); either file
  alone, or the suite's usual collection order, passed clean.
- Fix: late-bind via `from rfx import simulation as _simulation`, calling
  `_simulation.run(...)` / `_simulation.run_until_decay(...)` — a module
  reference resolved at CALL time, not import time, so it always reflects
  whatever `rfx.simulation.run` currently is. `rfx/runners/uniform.py`'s
  other five `rfx.simulation` names (`make_source`, `make_j_source`,
  `make_probe`, `make_port_source`, `make_wire_port_sources`) are late-bound
  the same way, even though none is currently monkeypatched anywhere in the
  suite: closing the whole block removes the vulnerable SHAPE from the file
  entirely, rather than leaving it one future `monkeypatch.setattr` away
  from recurring in the exact file that already produced a multi-hour false
  attribution during the #582 review. Not a hot path: all seven calls
  happen at most once per `run_uniform()` invocation (setup-time
  port/source/probe registration, or the single entry into the compiled
  `jax.lax.scan` FDTD loop for `run`/`run_until_decay`), so the extra
  attribute lookup is negligible against that call's own runtime.
- Same-shape audit (module-level `from rfx.X import Y` where `X` is
  monkeypatched by a test somewhere in the suite) across `rfx/runners/`,
  `rfx/api/`, `rfx/probes/`, and the package's other eager/lazy import
  sites: no other instance is actually exposed. `rfx/__init__.py`,
  `rfx/gpu.py`, `rfx/rcs.py`, and `rfx/sources/__init__.py` bind the same
  `rfx.simulation`/`rfx.sources.coaxial_port` names, but all three import
  eagerly, as part of `import rfx` itself, which necessarily completes
  before any test can obtain a handle on the source module to patch it —
  structurally impossible to race. `rfx/runners/__init__.py` re-exports
  `run_uniform` from a module (`rfx.runners.uniform`) whose `run_uniform`
  IS monkeypatched by `tests/test_passivity_guard_wiring.py`, but no
  production call site consumes that package-level alias (every caller
  imports `run_uniform` directly, locally, inside the calling function),
  so a stale copy there is inert. `rfx/runners/distributed.py` and
  `distributed_v2.py` import `make_source`/`make_j_source`/`make_probe`/
  `make_port_source` from `rfx.simulation` the same lazily-bound way
  `uniform.py` did, but none of those four names is patched by any current
  test — left as module-level imports, flagged as the same latent shape
  should a distributed-lane test ever patch one of them.
- Regression tests: `tests/test_runner_import_binding.py`. The primary
  test simulates the import-inside-patch-window sequence directly (forces
  `rfx.runners.uniform` out of `sys.modules`, imports it inside an open
  `monkeypatch.context()` on `rfx.simulation.run`, then asserts identity
  after the window closes) — deterministic, independent of collection
  order. A second, `@pytest.mark.slow` test locks the original two-file
  subprocess repro as an ordering regression lock.
### Fixed — CPML hi-face pad was vacuum for domain-face-touching boxes (issue #627a; #627b attempted, found unsafe, reverted — deferred to issue #636)

- Follow-up to #582's review, which found two gaps its uniform-vs-NU pad
  replication mirror faithfully inherited from the (pre-existing) uniform
  path. Only the first is fixed here, in a new shared
  `rfx.geometry.rasterize_grid.extend_cpml_pad_materials`, used by both
  `rfx/api/_compile.py`'s `_assemble_materials` and
  `rfx/runners/nonuniform.py`'s `assemble_materials_nu` — replacing the two
  hand-duplicated pad-extension blocks that #582 had verified byte-identical
  (a duplication that is itself the historical defect class here: two
  hand-maintained copies of one piece of logic drift).
- **(a) Hi-face vacuum column for a domain-face-touching `Box` — FIXED.**
  `rfx.geometry.csg.Box`'s volume rasterization is deliberately half-open,
  `[lo, hi)`, over node coordinates (see that class's docstring — the
  convention is load-bearing across the package, e.g. every WR-90
  aperture/iris measurement, and is explicitly OUT OF SCOPE to change here:
  doing so would move geometry everywhere in the package). Its documented
  consequence is that a box's hi face "contributes no node": a structure
  whose hi face lands on the domain's last interior node loses exactly that
  node from its own rasterized mask, so the naive interior-edge source for
  a hi-face CPML pad read vacuum even though the structure's real material
  sits one column further in. Measured pre-fix on the #582 fixture: x-lo
  pad `eps_r=4.0`, x-hi pad `eps_r=1.0`, for a slab spanning the full x
  extent. Fix: per transverse cell, if the naive interior-edge column is
  vacuum (`eps_r==1 & sigma==0 & mu_r==1`) but the column immediately
  inside it is not, replicate from that inner column instead — bounded to
  exactly one column inward, matching the rasterizer's deterministic
  one-node-per-box shortfall, so a genuine multi-cell vacuum buffer between
  an interior structure and the CPML pad (the overwhelmingly common
  simulation layout) is untouched and still replicates plain vacuum, as
  before. Locked by
  `tests/test_cpml_pad_material_extension.py::test_genuine_vacuum_buffer_before_cpml_is_not_bridged`.
- **(b) Dispersion poles were never extended into the pad — attempted, then REVERTED; NOT shipped, at all.**
  Debye/Lorentz pole masks are built straight from the geometry loop with
  no pad-extension step (on either face) — a dispersive edge-touching
  material has its static `eps_r` matched into the pad but not its poles,
  so the pad medium is non-dispersive: matched at DC, mismatched across
  the band. That gap is **still open**. An earlier revision of this change
  extended the pole masks the same way as the static arrays, using the
  same shared function; review's controlled four-way discriminator (one
  fixture, one harness, only the pad-fill contents varied, printed per
  variant to confirm each matched its label) found: **extending
  dispersion poles into the pad turns a stable high-Q (Q≈60) edge-touching
  Lorentz-slab simulation into a divergent one; the static extension (a)
  alone, with the same high-Q pole left un-extended in the interior,
  decays cleanly** — 20,000-step last-decile/mid-decile energy ratio 649
  (poles extended) vs 0.1557 (statics-only, poles genuinely off in both
  pads, decaying at the same order as the unpatched tree's 0.12). The
  divergence has no NaN and no exception — values stay finite and simply
  grow — so nothing downstream flags it. Because of this, **pole-mask
  extension is not included in this change at all**:
  `extend_cpml_pad_materials` only extends `eps_r`/`sigma`/`mu_r`, with no
  parameter or code path for pole masks. It is not gated behind a flag
  either — an opt-in that silently turns a stable simulation into a
  divergent one is worse than no feature. Tracked in full — the factorial,
  the mechanism hypothesis, and a separate coverage hole the attempted
  design also had (a *pole-only* material, background `eps_r` left at 1.0,
  was invisible to the hi-face-vacuum test) — in **issue #636**; that
  detail is deferred work now, not a caveat on what ships here. Guarded
  against silent reintroduction by a physics-level regression lock (see
  below).
- **Absorber-quality witness, (a) only** (4000-step run, `eps_r=9.8,
  sigma=0.5, mu_r=2.5` slab spanning the full x/y extent, probe near the
  x-hi pad interface, `cpml_layers=8`, no subpixel smoothing, no
  dispersion pole): tail/peak energy improves −85.15 dB → −90.62 dB —
  consistent in direction and rough scale with #582's own −63.2 dB →
  −76.7 dB precedent.
- **Byte-identity preserved.** `eps_r`/`sigma`/`mu_r` are bit-identical
  between the uniform and NU assemblers post-fix (0 mismatched cells of
  72,912, checked for non-dispersive, Debye, and Lorentz materials,
  including a lossy+magnetic case) — extending the property #582's review
  established. `tests/test_nonuniform_uniform_end_to_end_reduction.py`
  (the anchor that originally caught #582) stays green:
  `staircase-slab-cpml` residual 8.83e-5, `subpixel-cpml` residual
  1.40e-4 (both well under the 3e-4 gate; not expected to move much, since
  the fix is symmetric across both assemblers — the reduction anchor
  compares the two paths to each other, not either to ground truth).
- **Regression lock against silently reintroducing (b).**
  `tests/test_cpml_pad_material_extension.py::test_pole_extension_stability_lock`
  runs the (a)-only shipped code on the same edge-touching, high-Q-Lorentz
  fixture the #636 discriminator used (~8000 steps) and asserts the run
  decays (last decile below the mid-run decile). It passes on the shipped
  code and is designed to red the moment pole extension is naively
  reintroduced — that is its entire purpose, so it stays even though (b)
  itself is gone.
- **Scope.** Rasterizer semantics (`Box.mask`/`mask_on_coords`) are
  unchanged — the fix lives entirely in the post-rasterization pad-fill
  step. PEC pad replication remains out of scope (PEC has never been
  extended into the pad on either path; a PEC surface intersecting a CPML
  boundary is a pre-existing, separate situation not addressed by #582 or
  #627). Of the two gaps #582's Scope clause deferred: (a) is closed in
  full; **(b) is NOT closed** — see above.
  **Also out of scope for both #582 and #627, found in review**:
  `subpixel_smoothing=True` builds its anisotropic eps tensor (`aniso_eps`)
  directly from `sim._geometry` shapes with a hardcoded
  `background_eps=1.0` (`rfx/geometry/smoothing.py`'s
  `compute_smoothed_eps` / `compute_smoothed_eps_nonuniform`, called from
  `rfx/runners/uniform.py` and `rfx/runners/nonuniform.py`), independently
  of — and without reading — the CPML-pad-extended `eps_r`/`sigma`/`mu_r`
  arrays this entry and #582 fix. Verified directly: with
  `subpixel_smoothing=True` the field update never sees the pad-replicated
  material at all, on either path. In short, "impedance-matched absorber"
  in this file and #582 has only ever meant the non-smoothed (staircase)
  rasterization; the subpixel-smoothed path's CPML pad has always been
  plain vacuum regardless of the adjacent structure, unaffected by either
  fix.

### Fixed — arc-audit follow-up: flaky benchmark gate, an over-general `n_warmup` claim, an unsafe `field_softmax` default, and asymmetric `jacobian_fwd` safety

An independent adversarial audit of the e4b565c..ce44661 merge arc (10 PRs,
issues #571/#577/#578/#579/#582/#620/#622/#623/#625/#626/#632) found five
of our own mistakes after merge. This entry documents the fixes; it is a
correction of the arc's own errors, not new feature work. A second,
independent verification pass over THIS entry's own fixes then found
several more defects in them (an overflow guard that clipped the value
but not the gradient, a NaN misdiagnosed as a tangent-dependence
violation, a guard stricter than the code it was meant to match, an
under-sampled falsifier sweep that itself overstated its claim, and the
`_ExecuteMixin` leak turning out to be ten methods, not one) — folded
into the same bullets below rather than filed separately, since they are
corrections to fixes that had not yet shipped.

- **Benchmark flakiness (issue #632 follow-up)**:
  `tests/test_benchmark_jacobian_fwd.py` asserted `intercept_vs_plain_ratio`
  landed in `[0.5x, 2.0x]` for EVERY column including `wall_s` — confirmed
  red on main (commit 55fa85b, CI run 31464443445, fast-suite shard 1:
  `wall_s = 0.474`, just outside the band) and green again on the very
  next commit with no code change, exactly the machine-dependence #632
  itself had already diagnosed for this quantity (0.98-1.10 CPU vs
  1.41-1.87 on an RTX 4090). The assertion now gates only the
  deterministic compiler-derived columns (`flops`, `temp_bytes`); `wall_s`
  is still computed and left in the table for a human/CI-log reader, never
  gated. The batched-vs-sequential wall-time comparison (same file) is the
  same class of check and gets the same treatment: reported, not asserted.
  `tests/test_jacobian_fwd.py`'s G3 (jaxpr-structural, backend-independent)
  remains the authoritative primal-sharing check.
- **`n_warmup` truncation error is placement-dependent, not universal
  (issue #626 addendum)**: the shipped curve (near-source design cell,
  ~3 cells from the source) is the WORST case, not the general case. A
  far-from-source counter-fixture (design cell 62 cells from the source,
  `K_safe=108`) measures the AD gradient staying within this repo's own
  established ~1.5% AD-vs-FD noise floor for every `n_warmup <= K_safe`:
  <0.01% through `K_safe`-20 (deep sub-wavefront, near-exact), growing
  SMOOTHLY (not a sharp cliff — a finer sweep bracketing `K_safe`, added
  in the same verification round that found this, shows 0.26% at
  `K_safe`-4, 0.60% at `K_safe`-2, 1.19% AT `K_safe` itself), only
  exceeding that noise floor past `K_safe` — new committed script
  `scripts/diagnostics/i626_n_warmup_wavefront_locality.py`. Corrected
  guidance ships in `rfx/nonuniform.py`'s `n_warmup split` comment,
  `Simulation.forward()`'s `n_warmup` docstring, `rfx.observables.
  jacobian_fwd`'s fence note, and `rfx.runners.distributed_nu.
  run_nonuniform_distributed_pec`'s docstring: compute
  `K_safe ~= floor(min_distance(source, design_region) / (C0 * dt))`
  (`min_distance` over every active source AND each source's own spatial
  extent — a TFSF plane-wave source illuminates from an entire box face,
  not a point);
  `n_warmup <= K_safe` stays within the noise floor above (near-exact
  deep below `K_safe`, merely noise-floor-comfortable AT it). No runtime
  warning ships —
  `forward()` does not know which cells are the "design region" (that
  concept was deliberately removed with `design_mask`, issue #625), so a
  warning built on a guess would be exactly the kind of unverifiable claim
  this repo's own discipline forbids; the formula is documentation, not
  an automated check.
- **`rfx.observables.field_softmax`'s `beta` semantics changed — see the
  dedicated BREAKING entry below** (issue #619). Summary only here: the
  old default was unsafe at realistic field magnitudes; `beta` is now
  auto-scaled and DIMENSIONLESS. Filed as its own top-level BREAKING
  entry, not folded into this list, because it silently changes the
  numeric meaning of an existing top-level public-export parameter for
  every caller who passed a non-default `beta` — unlike this list's other
  four items, there is no raise or new error to notice it by.
- **`jacobian_fwd`'s two tangent-batching paths had asymmetric safety and
  one false docstring claim**: the docstring stated `batch_tangents=False`
  runs its sequential `jax.jvp` calls "inside one `jit`" — there is no
  `jax.jit` anywhere in `rfx/observables.py`; the claim was never true
  (corrected). More substantively: the batched path (`jax.vmap(...,
  out_axes=(None, 0))`) raises loudly if `sim_fn`'s primal genuinely
  depends on the tangent direction (an API-purity invariant); the
  sequential path had no equivalent check and would have silently
  returned one arbitrary tangent row's primal. It now carries two guards:
  (1) a `jax.eval_shape` abstract trace of the same `out_axes=(None, 0)`
  vmap — zero FLOPs, zero extra memory, works whether or not the caller
  wraps the call in an outer `jax.jit`; (2) an eager exact pairwise
  comparison of the actually-computed primal values (skipped only under
  an enclosing `jax.jit`, where values are not yet concrete). New tests
  `tests/test_jacobian_fwd.py::test_g8_*` cover both guards, including a
  deliberately broken `custom_jvp` rule that violates the invariant, a
  cross-call-impurity case guard 1 structurally cannot see (only guard 2
  catches it), and confirmation neither guard false-positives on a normal
  `sim_fn` or breaks under an outer `jax.jit` (the benchmark script's own
  usage pattern).
- **Small fixes**: `tests/test_n_warmup.py`'s "three uniform-lane
  siblings" comment corrected to two (`design_mask` was removed outright,
  issue #625, one commit before this comment was added — not fenced, so
  it is not part of this taxonomy). `Simulation.forward()`'s removed-kwarg
  error used to read `TypeError: _ExecuteMixin.forward() got an
  unexpected keyword argument 'design_mask'`, leaking the internal mixin
  class name (the public surface is `Simulation.forward`) with no reason
  or replacement; `forward()` now accepts `**_removed_kwargs` and raises a
  `TypeError` naming the removal reason and the one-line migration path
  instead (`rfx/api/_execute.py::_reject_removed_forward_kwargs`) — still
  a plain `TypeError`, still matched by `tests/test_design_mask_removed.py`'s
  existing `pytest.raises(TypeError, match="design_mask")` assertions, plus
  a new test pinning the improved message. `docs/public/guide/
  memory-reduction.mdx` gained a "Restricting which cells carry a
  derivative" section (the `design_mask` migration path previously existed
  only in this CHANGELOG, not in public docs).
- **The `_ExecuteMixin` leak above was not one-off — verification round
  fix, ten methods.** Every method `Simulation` inherits from its five
  mixins (`_PreflightMixin`, `_SparamMixin`, `_CompileMixin`,
  `_ExecuteMixin`, `_ArtifactsMixin`) kept that mixin's name in its
  `__qualname__` (Python sets it from the class body where a function is
  DEFINED, not where it is bound via inheritance), so ANY unrecognised
  keyword argument on ANY public method leaked the internal mixin —
  measured: `sim.run(n_stepss=2)` read `_ExecuteMixin.run() got an
  unexpected keyword argument`. `rfx/api/__init__.py` now rebinds every
  inherited method's `__qualname__` to `Simulation.<method>` once, at
  class composition time (structural only — does not change behaviour,
  identity, or MRO). New test:
  `tests/test_design_mask_removed.py::test_no_public_simulation_method_leaks_a_mixin_class_name`.
- `docs/guides/api_symbol_inventory.json` regenerated
  (`python scripts/check_api_reference.py --write`) for `forward()`'s new
  `_removed_kwargs` parameter.

### Changed — `rfx.observables.field_softmax`'s `beta` is now auto-scaled and DIMENSIONLESS (**BREAKING**) (issue #619)

- **The numeric meaning of `beta` changed for every existing caller who
  passed a non-default value — silently, with no raise.** Before this
  change, `field_softmax(names, beta=B)` computed
  `logsumexp(B * vals) / B` directly against the raw `|field|**2` values,
  so `B` had to be hand-matched to whatever physical units/magnitude the
  DFT-plane accumulator happened to carry (commonly `|field|**2` ~1e-10
  to 1e-22 in this repo). At the old default `beta=1.0`, a realistic
  field magnitude made the objective sit at ~100.000002% of the
  design-independent constant `log(count)/beta` — both the value and
  gradient measured rounding noise, not physics (measured, `#619`).
- **The fix**: `field_softmax` now computes
  `beta_eff = beta / stop_gradient(max(vals))` and uses `beta_eff` in
  place of a raw `beta` throughout, so `beta_eff * max(vals) == beta`
  identically regardless of the field's physical units. `beta` is now
  DIMENSIONLESS (a target sharpness — see the docstring's
  "What beta now controls" section) rather than a raw multiplier on
  `|field|**2`. The old rounding-noise swallow cannot recur at any
  representable field magnitude, at any beta, including the default
  (now merely LOOSE at low beta, never rounding-noise).
- **MIGRATION — rescale any beta you already tuned.** A `beta` value
  chosen under the OLD semantics (e.g. `beta=1e11`, tuned so
  `beta * max(vals) ≈ 50` for a specific field magnitude) means something
  completely different under the new one (`beta_eff * max(vals) == beta`
  identically, so passing `beta=1e11` now targets a wildly over-sharp
  softmax relative to the old intent). Do not carry an old numeric `beta`
  forward unexamined: pick the new dimensionless value directly from the
  "What beta now controls" guidance in the docstring (5-50 is a
  reasonable range for most plane sizes), or recompute it as
  `new_beta ≈ old_beta * old_max_vals` if you need to reproduce a
  specific old operating point. This repo's own callers were re-tuned by
  measurement, not by that formula: `tests/test_observables_dft_field.py`'s
  `_SOFTMAX_BETA` (`1e11` raw → `200` dimensionless) and
  `examples/inverse_design/field_observable_shielding.py`'s `BETA`
  (`2.0e24` raw → `20` dimensionless).
- **Follow-up fix, same verification round: the overflow footgun the
  auto-scaling was meant to close RELOCATED rather than closed.**
  `beta_eff = beta / max(vals)` can itself overflow for a large enough
  `beta` against a tiny field — measured: at `max(vals)` ~2.24e-22,
  `beta=2.0e24` (the literal value the shielding example carried before
  its own re-calibration above) returned `value=nan, grad=nan` silently.
  `field_softmax` now clips `beta_eff` to the working dtype's largest
  finite value when it would overflow, keeping the VALUE finite and
  accurate. The GRADIENT is a separate, tighter limit the clip does NOT
  cover: it silently collapses to exactly `0.0` somewhere in the
  `beta~1e15-1e17` range (fixture-dependent; a `1/beta_eff`
  floating-point precision limit in the VJP, not fixed here) — both
  thresholds sit many orders of magnitude above the recommended 5-50
  range, so this is a documented edge, not a practical concern for any
  beta this repo's own guidance recommends. New regression tests:
  `test_field_softmax_beta_eff_overflow_returns_finite_not_nan` and
  `test_field_softmax_gradient_can_silently_collapse_past_the_recommended_beta_range`.
- New regression tests (scale-safety, distinct from the overflow tests
  above): `test_field_softmax_default_beta_is_scale_invariant` (verifies
  `field_softmax(c*vals) == c*field_softmax(vals)` at the default beta
  across 30 orders of magnitude) and
  `test_field_softmax_default_beta_gradient_not_rounding_noise` (direct
  FD-vs-AD check at a physically tiny field magnitude).

### Removed — `design_mask` deleted from every public surface (issue #625, BREAKING)

- `design_mask` is deleted, not deprecated, from every entry point that
  accepted it: `Simulation.forward()`, `rfx.optimize.optimize()`,
  `Simulation.estimate_ad_memory()`, `Simulation.explain_ad_memory()`,
  `Simulation.plan_ad_memory()`, `Simulation.ad_memory_preflight()`,
  `Simulation.ad_memory_compiled_certificate()`,
  `Simulation.mesh_intelligence_report()`, the single-device NU runner
  (`rfx.nonuniform.run_nonuniform`), and the distributed NU runner
  (`rfx.runners.distributed_nu.run_nonuniform_distributed_pec` and the
  `shard_design_mask_x_slab` helper, also deleted). The
  `AD_MemoryEstimate.ad_active_design_fraction` reporting field — which
  existed only to report the mask's active-cell fraction — is deleted
  with it, from both the Python object AND its `to_dict()`/`to_json()`
  serialization: the key is absent, not `null`, so a consumer parsing
  the dict/JSON that indexes `["ad_active_design_fraction"]` now fails
  at READ time with `KeyError`, not at call time — check for the key's
  presence, or catch the read, before assuming it is there. Passing
  `design_mask=` anywhere now raises `TypeError` for an unrecognised
  keyword argument (pinned by `tests/test_design_mask_removed.py`), so a
  future reintroduction is a deliberate act, not a silent slip.
- **Why (measured on the production `forward()`/`nonuniform.py` path)**:
  the mechanism saved **zero** reverse-mode AD memory — the tape is
  byte-identical with and without the mask at `n_steps`=40/80/160
  (127,770,748 bytes both ways at n=160), and **+496,584 bytes WORSE**
  at `checkpoint=False` plus **+4.7% backward wall time**. This is
  structural, not an implementation bug:
  `jnp.where(mask, x, jax.lax.stop_gradient(x))` lowers to `select_n`,
  whose JVP/transpose need only the loop-invariant boolean predicate, so
  it deletes cotangents rather than shrinking storage — JAX's
  partial-eval residuals have whole-array granularity, so confining the
  design variable to 0.13% of cells shrank the tape by 0.06%. Worse, it
  corrupted the gradient in every configuration tested: an observable
  positioned outside the design region read back exactly 0.0, and one
  co-located with the mask read back **69.9%** (3^3 region) / **52.8%**
  (7^3 region) relative error against a reference matching central
  finite differences to 1e-5 — the masked gradient was a function of
  mask geometry alone, not the derivative of anything with respect to
  the design variable.
- **The 1.6.2 entry below (`#41`) and the deleted docstring described
  incompatible things, and the docstring was the wrong one.** The 1.6.2
  entry's stated intent was material-scoped — confine gradient credit to
  a design region so "gradients cannot escape the design volume". What
  was actually implemented was field-scoped: `stop_gradient` applied to
  the E/H field carry inside the scan body every step, framed in the
  removed docstring as a memory optimisation ("backward memory +
  wall-time scale with mask occupancy instead of grid volume"). That
  memory claim was simply false (see the zero-savings measurement
  above), and the field-scoped mechanism it actually shipped is not the
  material-scoped restriction the original issue asked for.
- **The stated goal was already served, orthogonally and fully, by
  segmented remat**, which this repo already ships:
  `checkpoint_every`/`checkpoint_segments` measured
  127,770,748 -> 10,687,688 (`checkpoint_every=13`) -> 3,519,260 bytes
  (n=40), identically with or without a design_mask, two days before
  `design_mask` (`#41`) shipped. No comparable package masks field state
  for this purpose either — Meep/Lumerical/Tidy3D restrict the
  parametrisation and recording, fdtdx/ceviche restrict storage via
  custom VJPs — because the adjoint field must traverse the non-design
  volume regardless of which cells a design variable touches.
- **Migration**: for memory, use `checkpoint_every` (non-uniform
  scan-of-scan) or `checkpoint_segments` (uniform segmented scan) — see
  `docs/public/guide/memory-reduction.mdx`. To restrict which material
  cells carry a derivative, construct the restriction yourself at the
  `eps_override` call site: `eps = jnp.where(region, eps,
  jax.lax.stop_gradient(eps))`. Verified independently for this removal
  (CPU, float32, an absorbing-boundary fixture with a 3x3x3 region):
  forward output is bit-identical with and without the wrapper
  (`stop_gradient` is forward-identity); the resulting per-cell gradient
  is EXACTLY zero outside the region and EXACTLY equal — bit-identical,
  not merely close — to the unmasked reference gradient inside it; that
  unmasked reference itself checks out against independent central
  finite differences to 1.9% on a single-cell spot check, within this
  repo's own established float32 single-cell noise floor (see
  `tests/test_jacobian_fwd.py`'s geometry-leg discussion).
- Tests: `tests/test_design_mask.py` deleted outright (every assertion
  survived the identically-zero/corrupted gradient the feature actually
  produced). The distributed parity tests that pinned the
  outside-mask-gradient-is-zero behaviour as correct
  (`tests/test_distributed_nu_kernel.py::test_distributed_design_mask_stop_grad_matches_single_device`,
  `tests/test_distributed_nu_composition.py::test_forward_distributed_design_mask_stop_grad_matches_single_device`)
  are deleted rather than converted, since every one of their assertions
  was mask-specific. `tests/test_design_mask_removed.py` (new) pins that
  every entry point above now raises `TypeError`.

### Fixed — `forward(n_warmup=...)` on the uniform lane now raises instead of silently doing nothing (**BEHAVIOUR CHANGE**) (issue #626)

- `Simulation.forward()` declared and documented `n_warmup` but only
  forwarded it to the non-uniform / distributed-non-uniform lanes;
  `_forward_from_materials` (the uniform single-device lane) has no
  warmup-split parameter at all, so a nonzero `n_warmup` on a uniform
  mesh was silently accepted and ignored. Measured: gradient bit-identical
  at `n_warmup=0` vs `n_warmup=60` on the uniform lane. A nonzero
  `n_warmup` on the uniform lane now raises `NotImplementedError` in
  `_dispatch_plan`, matching its two uniform-lane siblings
  (`emit_time_series=False`, `checkpoint_every`; `design_mask`, the third
  historical sibling, was removed entirely rather than fenced — see the
  entry above).
- **Decision: fail-loud, not implement.** `checkpoint_segments` already
  gives the uniform lane an EXACT reverse-mode memory reduction
  (~`sqrt(n_steps)` scaling, no gradient approximation). `n_warmup`, where
  it IS implemented (the non-uniform lane), turns out to be an
  APPROXIMATION rather than a free memory lever — see the next entry.
  Porting that approximation to the uniform lane would add a new,
  accuracy-lossy feature with no memory benefit `checkpoint_segments`
  doesn't already cover exactly, and would require threading the
  warmup/optimize scan split through the uniform-lane-only accumulators
  the non-uniform lane doesn't have (S11 DFT, Kerr χ³, `mu_r_override` —
  flux monitors, NTFF and lumped-RLC ADE state are already real
  non-uniform-lane carries, so those three do NOT add to this cost).
  Silently accepting-and-ignoring a kwarg is the SILENT_WRONG shape this
  repo systematically eliminates; a clean raise is the responsible fix.
- **`rfx.optimize.optimize()` is a second entry point for this behaviour
  change**: it accepts `n_warmup` (forwarded straight to `sim.forward()`
  at both the plain and progressive-resolution call sites), so
  `optimize(..., n_warmup=5)` on a uniform-mesh `Simulation` now raises
  through the optimizer too — the right outcome, and the surface where a
  truncated gradient would otherwise actually drive a design loop.
- **What n_warmup actually does, measured** (non-uniform lane, where it IS
  implemented): it is NOT an exact truncation. Severing the scan carry at
  the warmup boundary also severs every gradient path from a design
  variable's influence during the warmup window back into the loss.
  Swept `n_warmup=K` against an independent central-FD oracle (loss
  window held FIXED across the sweep, K varied independently — the
  existing `test_warmup_grad_finite_and_same_sign` test lets the loss
  window track `warmup`, which conflates the two and cannot isolate the
  effect) at two independent design-cell placements: forward output is
  exactly `n_warmup`-invariant (bit-identical) in both; the gradient
  error vs. the FD oracle stays near this repo's established AD-vs-FD
  noise floor (≲1.5%) while K is up to roughly a quarter of the
  pre-loss-window step count, then grows smoothly and monotonically —
  fixture 1 (`n_steps=100`, loss window `[80, 100)`): K=0 → 0.25%, K=10 →
  1.1%, K=30 → 3.3%, K=40 (half the pre-loss-window) → 6.6%, K=50 →
  12.1%, K=70 → 35.2%, K=80 (the loss-window boundary itself) → 58.4%,
  K=95 → exactly 0 (gradient fully vanished, not merely small). Two
  further placements at weaker design/loss coupling (smaller true
  gradient, so the FD oracle itself sits closer to the float32
  single-cell noise floor) reproduce the SAME large-K collapse toward
  the loss-window boundary, but do NOT cleanly reproduce monotonicity at
  small/medium K — the low-K ordering there is noise-floor-dependent on
  how well-conditioned the oracle is at that specific cell, which is why
  the regression test below only asserts strict monotonicity from K=30
  upward rather than across the whole sweep. Docstrings (`forward()`,
  `run_nonuniform`, `run_nonuniform_distributed_pec`, `jacobian_fwd`) and
  `docs/public/guide/memory-reduction.mdx` are updated to state this
  curve plainly instead of framing `n_warmup` as a free memory lever.
- **Caveat on the sweep's own monotonicity gate**: an h-sweep of the FD
  oracle shows K=0 and K=10's errors sit inside the oracle's own noise
  band (at `h=0.05` the K=10 point reads slightly BELOW K=0) — the
  published `h=0.02` figures above are correct as measured, but a strict
  monotonicity assertion across the *whole* sweep would bind that
  noise-band coincidence. `tests/test_n_warmup.py`'s regression test
  floors the low-K comparisons and only asserts strict monotonicity from
  K=30 upward, where the trend is unambiguous.
- Tests: `tests/test_n_warmup.py::test_uniform_forward_rejects_n_warmup`
  (the fail-loud regression witness — pins raise vs. no-raise, not merely
  "both run") and `::test_warmup_truncation_error_grows_with_k` (the
  measured error-curve witness). `tests/test_jacobian_fwd.py`'s G6 fence
  taxonomy moves `n_warmup` from a documented trap to an inherited raise
  (`test_g6b_n_warmup_fence_raises` replaces
  `test_g6b_n_warmup_is_a_documented_trap_not_a_raise`; the taxonomy is
  now three configurations / two raises / one docs-only trap, since
  `design_mask` — one of the prior four — was removed outright rather
  than fenced).
- **Addendum (arc-audit follow-up, ABOVE): the curve above is a
  NEAR-SOURCE worst case, not a universal property of `n_warmup`.** See
  the "Fixed — arc-audit follow-up" entry near the top of this file for
  the corrected, distance-dependent statement and the `K_safe` formula —
  read this entry's measured numbers as "what happens once the wavefront
  has already reached the design region," not as "what `n_warmup` always
  does."

### Changed — `benchmark_jacobian_fwd.py`'s intercept/plain witness text now flags itself as CPU-calibrated (issue #632)

- The printed `intercept/plain ratio (... -- expect close to 1.0)` line
  read as a regression on an accelerator: it is 0.98-1.10 on CPU but
  1.41-1.87 on an RTX 4090 (measured, VESSL runs 369367252824 /
  369367252825, commit 27c4fad), because the two-point endpoint fit
  pushes fixed per-call overhead (kernel launch, tiling) that does not
  scale with `n_t` into the intercept, and that effect is largest exactly
  where the marginal cost per tangent is smallest. Sharing is not broken
  there. Reworded the printed line and the module docstring to state the
  CPU calibration and point at G3 in `tests/test_jacobian_fwd.py` — a
  jaxpr-structural, backend-independent check — as the authoritative
  witness. No behaviour change.

### Fixed — uniform distributed lane's CPML/PEC x-hi wall displacement in the pad_x>0 lane (issue #623)

- Same class as #622, in the sibling UNIFORM-grid runner:
  `rfx.runners.distributed._apply_cpml_e_distributed` and
  `_apply_cpml_h_distributed` (called from `distributed_v2.py`'s
  `_apply_cpml_e_shmap` / `_apply_cpml_h_shmap`, which is what production
  `sim.run(distributed=True)` / `devices=...` dispatches to) left the x-hi
  CPML absorber window at the padded slab end instead of shifting it left
  by `pad_x`, whenever `nx % n_devices != 0` (the common case post-#564,
  since an even cell request now realizes an odd node count). Measured on
  a 2-device CPML fixture with `nx=59` (`pad_x=1`), probe near the x-hi
  face: `rel_err` **3.14e-01 pre-fix vs 8.13e-06 post-fix** (~38,600x) —
  a clean physics witness, unlike #622's PEC-face site which needed a
  structural array assertion because the x-hi terminal node there is an
  identically-zero fixed point under PEC.
- The legacy `jax.pmap` runner's `_apply_pec_local` / `_apply_pmc_local`
  x-hi face appliers had the matching off-by-`pad_x` bug, but this site
  is currently UNREACHABLE through the public `run_distributed()` entry
  point — it hard-raises `ValueError` when `nx % n_devices != 0` (no
  padding support there), so the fix is defensive/consistency-only,
  witnessed by a direct structural unit test (mirrors #622's F4: no
  simulation-level fixture can trigger this site).
- Fix: threads a static `pad_x` (Python int, default 0) into both CPML
  appliers and the legacy PEC/PMC appliers; the x-hi window/face index
  shifts by `pad_x` so it covers the real physical face (global node
  `nx - 1`), matching single-device `cpml.py`'s `[nx-n, nx)`. The
  `pad_x == 0` lane is unchanged (no-op shift). Four pre-existing
  2-device tests in `tests/test_distributed.py` already exercised
  `pad_x=1` (3 Debye + 1 Lorentz fixtures) — measured **0.0 rel_err
  before AND after** this fix. That is a structural, not a
  timing/reach, result: those fixtures use `boundary="pec"`, which
  routes through `distributed_v2.py`'s `_apply_pec_shmap` /
  `_apply_pmc_shmap` (already made `pad_x`-aware by #622) — the CPML
  appliers and legacy pmap appliers this PR touches are never invoked
  on a PEC-boundary run at all, so this PR's fix has no code path to
  move on that fixture regardless of probe placement or run length.
- Lane visibility: `tests/test_distributed.py` carried a module-wide
  `pytest.mark.gpu` (plus a since-superseded `os.environ["XLA_FLAGS"] =
  ...` override that the root conftest's `setdefault`-based ordering
  already made a no-op) that put its entire 2-/4-device family in the
  same runs-nowhere state #622 found and fixed for
  `test_distributed_nu_kernel.py`. The marker is removed; measured
  (2-device conftest default): 33/33 passed, 65-68 s wall, 1.74 GiB peak
  RSS — comparable to (and below) the NU kernel file's precedent (62-66
  s, 1.93 GiB) and well under the `highmem` marker's 3-24 GB band. The
  file now runs in the same fast-suite/weekly CPU shards as its NU
  siblings. `scripts/vessl_gpu_suite.yaml`'s comment is updated to match.

### Added — `rfx.jacobian_fwd`, a batched forward-mode Jacobian wrapper (issue #577)

- `rfx.observables.jacobian_fwd(sim_fn, params, *, tangents="identity",
  batch_tangents=True)` (flat-exported as `rfx.jacobian_fwd`) computes
  `(value, jacobian)` for any JAX-differentiable `sim_fn(params) -> value`
  (typically `lambda p: dft_field(name)(sim.forward(eps_override=eps(p),
  ...))`) via `jax.vmap(jax.jvp(...))` over a tangent basis, NOT
  `jax.linearize`. This is PACKAGING, not new solver capability: forward
  mode already ran end-to-end through `sim.forward()` ->
  `rfx.observables` with zero solver changes before this PR — the new
  surface is tangent-basis construction, primal de-duplication, and four
  documented fences.
- **The headline finding is a negative one, and it is the honest
  deliverable**: the issue's premise that batched forward-mode AD "shares
  the expensive primal sweep" is TRUE (verified both structurally, via
  the compiled jaxpr's scan carry, and via a cost-model fit whose
  intercept lands within a few percent of one plain solve — see
  `tests/test_jacobian_fwd.py::test_g3_primal_carry_is_independent_of_n_t`
  and `scripts/benchmark_jacobian_fwd.py`), but the issue's hoped-for
  economics ("a few times one solve, not N times") is NOT what the
  current kernel delivers. MEASURED, CPU (`jax.default_backend()=="cpu"`),
  jax 0.10.2, float32, `n_steps=120`:
  - grid 35x31x31 = 33,635 cells: wall time at `n_t=10` is **5.9x** one
    plain solve (batched) / **21.3x** (sequential, `batch_tangents=False`);
    flops **17.5x**; XLA-reported `temp_bytes` (a *compiler estimate*, not
    a measured/observed/certified runtime peak — see the honesty-label
    discipline in `tests/test_estimate_ad_memory.py`) **10.4x**.
  - grid 59x55x55 = 178,475 cells (5.3x more cells), same `n_steps`: the
    SAME `n_t=10` batched configuration moves to **7.3x** wall time /
    **18.6x** flops / **10.4x** `temp_bytes` — the flops ratio itself moved
    6.4% from the small grid's 17.5x (it is NOT a fixed constant across
    problem sizes, which is the whole point of quoting two grid sizes).
    Separately, flops and `temp_bytes` (both deterministic compiler
    outputs, unaffected by machine load) reproduce the *evidence base's own
    independent probe measurement* on the same two fixtures to within ~1%
    — a cross-check that this implementation's cost characterization is not an
    artifact of this particular run. Wall time (subject to machine load)
    moved from 5.9x to 7.3x between the two grids. Re-run
    `scripts/benchmark_jacobian_fwd.py --grid-scale 24` for the current
    number on your hardware rather than trusting either one quoted here.
  - forward-mode `temp_bytes` is measured INDEPENDENT of `n_steps`
    (`n_steps=120` vs `240` differ by <0.02% — noise, not a real
    dependency) — this is the actual argument FOR this mode: reverse mode
    on the same fixture costs `temp_bytes` tens of times one plain solve
    for a SINGLE scalar output at `n_steps=120` and cannot produce a
    many-output Jacobian in one pass at all (`jax.jacrev` raises
    `TypeError` on a complex-dtype output without `holomorphic=True`).
  - batching beats running the `n_t` tangent directions one at a time:
    measured wall time ~3x faster and flops ~1.3-1.4x fewer at `n_t=10`
    than the `batch_tangents=False` sequential control on the same
    fixture.
  - Numbers are never pinned as constants in a test or docstring (repo
    anti-rot rule) — `tests/test_benchmark_jacobian_fwd.py` gates
    RELATIONS (intercept-vs-plain-solve ratio band, batched-faster-than-
    sequential, memory-independent-of-n_steps), and
    `scripts/benchmark_jacobian_fwd.py` is the regenerable source for any
    number quoted above or in a PR body.
- Complex-Jacobian convention: for a complex-valued `value` (e.g.
  `dft_field`'s output), the returned Jacobian is `dy/dx` UNCONJUGATED —
  it differs by a conjugate from anything derived through `jax.vjp`/
  `jax.grad` on the same computation. Documented in the function's own
  docstring; gated by `tests/test_jacobian_fwd.py::test_g2_jacobian_is_unconjugated_dy_dx`.
- `tangents="identity"` is defined as per-element identity over SCALAR
  leaves of `params` ONLY, and fails loud (`ValueError`) on any non-scalar
  or non-floating leaf — a naive per-leaf identity on a multi-element leaf
  silently sums that leaf's Jacobian entries instead of isolating one
  column of them. An explicit tangent pytree/matrix (params' structure
  with a leading `n_t` axis on every leaf) is the escape hatch for
  non-all-scalar `params`, e.g. a flat `(n_p,)` design vector with
  `tangents=jnp.eye(n_p)`.
- **Scope limits, stated plainly**: uniform single-device lane only;
  "geometry parameter" means the topology-density pixel / `dz_profile` /
  `pec_occupancy_override` design channels rfx actually has, NOT a
  parametric dimension (a traced `Box` corner still raises
  `ConcretizationTypeError`) — no new geometry differentiability shipped
  here; nonlinear (Kerr) tangents are unverified at the tested chi3.
- Fail-loud fences, one INHERITED raise and two DOCUMENTED traps (see
  `jacobian_fwd`'s own docstring "Fail-loud fences" section for the full
  reasoning): non-uniform+`distributed=True` with a registered DFT-plane
  probe raises `NotImplementedError` via `forward()`'s own pre-existing
  checks, propagated unchanged through `jax.jvp`; `n_warmup` (measured
  SILENT NO-OP on the uniform lane, issue #626) and `checkpoint`/
  `checkpoint_segments` (measured EXACTLY NEUTRAL under forward mode —
  remat only pays off under reverse-mode transposition) have no raise to
  inherit and are documented traps instead, since `jacobian_fwd` is
  generic over `sim_fn` and never sees `forward()`'s own keyword
  arguments. (A fourth candidate fence, `design_mask` on the uniform
  lane, existed when this entry was first drafted; it was deleted from
  every public surface days later in issue #625 — see that entry above
  — so it is not a `jacobian_fwd` fence at all any more.)
- Provenance: the issue's own author downgraded #577 to nice-to-have on
  2026-08-06 in favour of #579 (a reverse-mode scalar-objective need);
  #579 shipped (PR #619, 2026-08-10). #577 was taken up after #579
  shipped, following #622/#582. No recorded stop or do-not-repeat note
  covers forward mode, jvp or jacfwd.
- New docs: `docs/agent/recipe-design-loop.mdx` gains a `jacobian_fwd`
  section; `docs/guides/api_symbol_inventory.json` regenerated
  (`rfx.jacobian_fwd`'s parameter names `sim_fn, params, tangents,
  batch_tangents` are now pinned by `scripts/check_api_reference.py`).

### Fixed — non-uniform-mesh CPML absorber was not impedance-matched (issue #582)

- The uniform-grid material assembler extends the interior-edge
  `eps_r`/`sigma`/`mu_r` slice outward into the CPML padding so guided
  modes see an impedance-matched absorber (`rfx/api/_compile.py`,
  "equivalent to UPML"). The non-uniform-mesh assembler
  (`assemble_materials_nu`, `rfx/runners/nonuniform.py`) never had this
  step, so a structure touching the domain's interior edge (e.g. a
  dielectric slab spanning the transverse extent) saw a **different
  absorber medium per path**: on the issue's fixture, 736 CPML pad cells
  carried `eps_r=4.0` on the uniform path and `eps_r=1.0` on the NU path.
  Found via the uniform-mesh reduction anchor (#562/#568/#570): the
  `boundary="cpml"` + `subpixel_smoothing=True` combination was the only
  one of four boundary x smoothing combinations that did not reduce to the
  uniform-path solve (amplitude off 0.18%, waveform residual 1.98e-2,
  record-length-independent). Root cause was NOT the smoother — a new
  staircase-only (no smoothing) discriminator case already carried ~90% of
  the divergence (residual 7.7261e-3, measured on the pre-fix tree) — it
  was the missing pad replication, confirmed by three independent
  witnesses (input-array diff, field dump, causal A/B relocating the slab
  away from the domain edge).
  Fix: `assemble_materials_nu` now performs the same interior-edge
  replication into the CPML pads, using the NU grid's existing per-face
  `pad_{x,y,z}_{lo,hi}` bookkeeping. Guided-mode / dielectric-waveguide
  structures on a non-uniform mesh now see the same impedance-matched
  absorber the uniform path always has. PEC-bounded simulations are
  unaffected (the new step is gated on `cpml_layers > 0`, which
  `Simulation.__init__` forces to 0 for `boundary="pec"`).
  **Scope**: the fix mirrors the uniform path's replication exactly,
  including two gaps it inherits from that path — (a) for a `Box` whose
  upper face coincides with the domain face, the hi-face replication
  copies a column the rasterizer leaves at vacuum, so only the lo-side pad
  ends up matched; (b) Debye/Lorentz dispersive poles are rasterized with
  no pad-extension step, so a dispersive edge-touching material gets its
  static `eps_r` matched into the pad but not its poles. In short: this
  closes the gap for non-dispersive media, and — for boxes ending exactly
  on the domain face — for the lo-side faces. **Both gaps are now closed,
  by issue #627** (see that entry above) — this clause is kept for
  historical accuracy about what #582 itself did and did not cover.
  `tests/test_nonuniform_uniform_end_to_end_reduction.py`'s
  `subpixel-cpml` case converts from `xfail(strict=True)` to a normal
  assertion (residual 1.9890e-2 pre-fix -> 1.14e-4 post-fix); a new
  `staircase-slab-cpml` case closes the blind spot that hid most of the
  effect (residual 7.7261e-3 pre-fix -> 8.7e-5 post-fix). Pre-fix numbers
  measured on the pre-fix tree (commit 31395e0); post-fix numbers
  reproduce exactly on both trees.

### Fixed — distributed-NU pad-lane hi-x wall displacement (issue #622)

- `rfx.runners.distributed_nu.run_nonuniform_distributed_pec` and the NU
  branch of `rfx.runners.distributed_v2.run_distributed` (`distributed=True`
  with a non-uniform `dx`/`dy`/`dz` profile) produced a distributed cavity
  effectively **one cell wider** than the equivalent single-device run
  whenever the sharded x-extent needed alignment padding to divide evenly
  across devices (`sharded_grid.pad_x > 0` — e.g. any even physical cell
  count on 2 devices, since #564 made the realized node count `N+1`).
  `_build_sharded_inv_dx_arrays` re-derived the H-update inverse-spacing
  array from a padded cell-size profile instead of reading the grid's own
  `inv_dx_h`, which moved the trailing zero coefficient (the one that
  freezes the real boundary node's H term) from the real face (global
  node `nx - 1`) to the padded slab end — so the real boundary cell's H
  term stayed live. The PEC/PMC face appliers and the CPML x-hi window
  had the matching off-by-`pad_x` bug, acting on the padded slab end
  instead of the real face. Net effect on the 13 affected 2-device
  equivalence tests: final-step probe `rel_err` up to 2.0 (gate 5e-5);
  the Class F analytic-resonance test stayed green-but-degraded (2.0%
  measured error under its 5% discretisation gate, now 0.02%).
  Fix: pad cells are now structurally inert (all E/H inverse-spacing
  coefficients zero in the pad region, preserving the grid's own
  trailing zero at the real boundary node), and the PEC/PMC/CPML face
  machinery is shifted by `pad_x` to act on the real face on the last
  rank. The `pad_x == 0` lane is unchanged in behaviour class;
  coefficients now come bit-identically from the grid's own arrays. No
  gate was loosened; the Class F resonance gate (5% discretisation
  bound) is untouched even though the measured error dropped well
  under it.
- Lane visibility: `tests/test_distributed_nu_kernel.py` carried a
  module-wide `pytest.mark.gpu` from file creation (2026-04-16, for a
  test-pollution reason superseded the same day by the root conftest's
  ordered XLA_FLAGS/jax-import sequence) that put its entire 22-test
  2-device equivalence family in a lane that never ran it: every CPU
  lane deselects `gpu`, and the 1-GPU-device VESSL pod's `-m gpu` step
  only creates *virtual* extra devices on the CPU backend, so it always
  skipped there too. That is why this regression (introduced pre-#564,
  unmasked by it) shipped undetected. The marker is removed; the file
  now runs in the same fast-suite/weekly CPU shards as its sibling
  `test_distributed_nu_composition.py`, which never carried the marker.
  `scripts/vessl_gpu_suite.yaml`'s stale comment (claiming distributed
  coverage already ran in the fast suite) is corrected to match.
  `tests/test_distributed.py` (the uniform-grid distributed family) is
  in the same runs-nowhere state and is tracked separately.

### Added — `vmap_material_sweep()` batches DFT plane accumulators on the fast path (#578)

- `add_dft_plane_probe` planes now accumulate inside the `jax.vmap`-batched
  scan carry, inlining `Simulation.run()`'s rect-window DFT kernel exactly
  (same `init_dft_plane_probe` call, same `t = state.step * dt` phase
  reference — using the scan's own step-index instead would be an
  off-by-one, per-bin phase-error class bug). `VmapSweepResult` gains a
  new field, `dft_planes: dict[str, ndarray] | None`, with a leading
  batch axis (`n_batch, n_freqs, n1, n2` complex) — the SAME accessor
  key each plane's `add_dft_plane_probe(name=...)` uses for a single
  `Result.dft_planes[name]`. The sequential fallback also populates this
  field now (by stacking each swept value's `Result.dft_planes`
  accumulator), so a registered DFT plane returns data through
  `vmap_material_sweep()` regardless of which internal path a given
  `Simulation` takes — previously flux monitors and DFT planes both
  forced the sequential fallback and neither path's output carried any
  frequency-domain data at all (`VmapSweepResult` had no such field).
  Verified against `Simulation.run()` per swept element with a predeclared
  tolerance and a one-sided falsifier (a deliberate DFT-kernel sign flip
  turns the equivalence gate red on every frequency bin); see
  `tests/test_vmap_sweep_dft_planes.py`.
- Measured speedup (batched vmap fast path vs. the sequential fallback,
  same machine, same config: CPML dielectric slab + one DFT plane,
  `n_steps=300`, CPU backend, JAX 0.10.2, AMD EPYC 9654 96-core, no
  GPU available in this environment): **1.2x at `n_batch=8`, 2.0x at
  `n_batch=16`, 4.7x at `n_batch=32`** — the fast path pays one XLA
  compile amortized over the whole batch while the fallback recompiles
  per swept value, so the speedup grows with batch size in the
  documented "moderate batch sizes (5-50 values)" regime; a GPU is
  expected to widen this further via genuine parallel kernel execution
  (untested here — no GPU device in this environment).
- **BREAKING (fail-loud, not a numerics change)**: `vmap_material_sweep(...,
  return_fields=True)` now raises `ValueError` instead of silently
  returning `VmapSweepResult.final_fields=None`. `return_fields` was
  documented since this function's introduction but never implemented on
  either the fast path or the sequential fallback — `final_fields` was
  always `None` regardless of the flag. Use `sim.run()`/`sim.forward()`
  for a final-field snapshot, or `parametric_sweep()` for full per-value
  `Result` objects.
- New eligibility guards route simulations carrying MSL (`_msl_ports`),
  Floquet (`_floquet_ports`), or coaxial (`_coaxial_ports`) ports to the
  sequential fallback instead of the vmap fast path. MSL/Floquet ports
  were a genuine silent-drop gap (the fast-path scan bodies never
  launched or recorded them, so a swept sim carrying one previously ran
  the fast path missing that physics with no warning). Coaxial ports are
  not consumed by plain `Simulation.run()` at all today; this guard makes
  that failure loud (the fallback now surfaces `run()`'s existing
  `NotImplementedError` for `add_coaxial_port`) instead of silently
  taking the fast path and ignoring the port.
- Fixed a drifted module-docstring inversion (`rfx/vmap_sweep.py`
  Limitations section used to claim ports/TFSF/dispersion/waveguide
  ports/NTFF/RLC elements were "fully supported" — the opposite
  of the function docstring and the code guards, which always correctly
  listed them as fallback-triggering).
- Angle-batched TFSF sweeps remain out of scope for `vmap_material_sweep`
  — documented as a structural limitation, not a missing feature (the
  TFSF incident field is itself an in-scan auxiliary FDTD solution,
  Method B's auxiliary grid size is angle-dependent, and rfx cannot
  express a general incidence triple today). `parametric_sweep()` is the
  documented route for illumination/angle sweeps, with the pre-existing
  oblique-Bloch-TFSF-plus-DFT-planes `NotImplementedError` noted as a
  caveat there.

### Added — `rfx.observables`: differentiable DFT-plane accessor + objectives (#579)

- New `rfx.observables` module (flat-exported at top level and in the
  curated `rfx.__all__`, re-specced 210 -> 213 for this addition):
  `dft_field(names)` is a result accessor over `result.dft_planes` (a
  single name returns the raw `(n_freqs, n1, n2)` complex accumulator; a
  list of names stacks into `(n_names, n_freqs, n1, n2)` when shapes
  match, else raises `ValueError` pointing at `stack=False`, which opts
  into a `dict[name] -> array` return instead). `field_energy(names)` and
  `field_softmax(names, beta=)` are objective factories in the
  `rfx.optimize_objectives` factory style (`callable(Result) -> scalar`,
  JAX-differentiable), for `sum(|field|**2)` and a temperature-controlled
  soft-max over space + frequency respectively. All three are lane-
  agnostic: they work on `run()`/`forward()` results from both the
  uniform and non-uniform meshes, since `result.dft_planes` is a
  name-keyed dict on every one of those four combinations. See the
  module docstring for the AD-tape contents and an E/H-mixing hazard note
  (no `h_phase_correction` kwarg — apply `exp(+j*omega*dt/2)` to H-component
  planes yourself for any E x H* cross-term objective).
- New example `examples/inverse_design/field_observable_shielding.py`:
  a normal-incidence TFSF illuminates a multilayer dielectric stack;
  `field_softmax` pools two internal DFT-plane leakage monitors (the
  register-N-planes-then-pool pattern, since each plane probe is single-
  component) into one worst-case-leakage scalar minimized via
  `jax.grad` descent.

### Changed — two new fail-loud fences for registered DFT plane probes on distributed lanes (**BEHAVIOUR CHANGE**) (#579)

- `forward(distributed=True)` and `run(devices=[...])` (2+ devices) now
  raise `NotImplementedError` when any `add_dft_plane_probe(...)` plane is
  registered, instead of silently dropping it. Neither
  `rfx.runners.distributed_nu` (the only lane `forward(distributed=True)`
  currently reaches) nor `rfx.runners.distributed_v2`/`rfx.runners.distributed`
  accumulates DFT-plane fields — a registered plane's data was previously
  discarded with no warning. Remediation: drop the DFT plane probe(s), or
  use the single-device lane (`run()` without `devices=`, or a
  non-distributed `forward()`).

### Added — explicit soft-source amplitude semantics: `add_source(..., amplitude_kind=)` (#565/#571)

- `add_source` (and `add_polarized_source`) gain `amplitude_kind='field'|'current'|None`.
  Explicit kinds are boundary- and mesh-independent: `'current'` = amperes,
  `E += Cb·I/dV` on every path (the non-uniform path's native Meep-style
  convention, resolution-independent injected power, and the future default);
  `'field'` = raw E-field increment `E += w(t)` on every path. With
  `amplitude_kind='current'` the uniform and non-uniform builders produce
  EQUAL traces — the boundary-dependent cross-path factor table disappears.
- `None` (the default) keeps the legacy per-path meaning bit-identically for
  the deprecation window and emits one `DeprecationWarning` per `Simulation`
  naming this simulation's concrete legacy meaning (uniform+PEC raw add /
  uniform+CPML/UPML `Cb`-normalized add / non-uniform current). The
  open-uniform legacy contract is named by NEITHER kind; its exact migration
  is waveform amplitude ×`dV` with `amplitude_kind='current'`. Plan:
  `amplitude_kind` required in 1.8, default `'current'` in 1.9.
- Conversion lives in one module (`rfx/api/_source_semantics.py`); the
  source-building helpers declare their native coefficient (`make_source`
  'raw', `make_j_source` 'cb', `make_current_source` 'cb_over_dv') and
  dispatch on the Python-level kind — never on a possibly-traced scale value,
  so `jax.grad` paths are unaffected. 2D grids are treated as one cell deep
  (`dV = dx·dy·dz_one_cell`).
- The field is design state, so every serialization surface carries it: the
  design IR records it on `soft_sources` (schema + registry + round-trip
  test pinned on the non-default value; a lumped entry carrying a non-None
  `amplitude_kind` is refused at export since `add_port` cannot set it), and
  the config CLI accepts an optional `amplitude_kind:` key on `type: source`
  entries.

### Fixed — reproducibility-audit corrections (independent clean-room walk-through, 2026-08-09)

- `validation/tmtt_paper/README.md` no longer claims a blanket `SMOKE=1`
  1-3-min CPU path: only the taper and beam-steering scripts honor `SMOKE`;
  the notch script always runs its full ~12-15-min (fast workstation)
  multi-start workload and the gradient check ignores the variable. The
  README now carries a per-script table, the exact editable-install
  commands, and the notch example's four expected preflight advisories.
- `validation/crossval/` gains a README (case-to-config map; the "20+
  studies" claim corrected to the 18 numbered studies present) and a
  `palace/` directory carrying the Palace mesh/config setups of the
  four-solver patch study (copied from the campaign branch), so the
  paper's validation tree now includes every solver's setup.

### Changed — validation/tap_paper/ renamed to validation/tmtt_paper/

- Finishes the TAP -> T-MTT venue rename (#598 relabeled prose only): the
  paper-support directory and every live reference (bakeoff runner paths,
  multistart test path, source/test docstrings, validation/README) now say
  `tmtt_paper`. Historical CHANGELOG entries and dated inventory snapshots
  keep the old name. The directory README now opens with a five-row map of
  all paper materials (examples, crossval suite, patch record, raw campaign
  data, release tag).

### Changed — MSL AD gate objective replaced: band-mean |S21|^2, not sum_ij|S_ij|^2 (issues #530, #515)

- `test_msl_ad_fd_converged_tight`'s differentiated objective was
  `sum_ij|S_ij|^2` summed over the gate's frequency bins. For a passive
  network `S^dagger S <= I`, so that sum is bounded by `2` per frequency —
  `16` over the gate's 8 bins — and the measured loss, `16.00599`, was
  99.96% that passivity-pinned structural constant: the gradient
  differentiated only the remaining 0.037% residue, which is why the gate
  went blind (issue #527) the first time an extractor fix (PR #516) moved
  `|S|` closer to unitary, and would have gone blind again the next time.
  Replaced with band-mean `|S21|^2` (`tests/_msl_ad_objective.py`, shared
  with the AD smoke below so the two tests cannot drift apart), a
  transmission-power quantity with real dynamic range that is not
  passivity-pinned. New envelope measured on the owner platform
  (gpu-rtx4090, VESSL): rel_err `0.0026` at the gate's `h=1e-3` (worst point
  over a 5-point h-sweep: `0.0146`), new gate threshold `0.03` (derived via
  `tests._gate_policy.gate_from_envelope`, down from the prior objective's
  `0.10`). A planted defect (an issue-#483-class bug: `eps_override` frozen
  before tracing) reds this gate at rel_err `1.0000`, 33x over the new
  threshold, confirming it still discriminates a real defect.
- `test_compute_msl_s_matrix_ad_smoke_has_finite_gradient` (issue #515)
  asserted only `isfinite`/`not isnan`, which passed on a gradient of
  exactly `0.0`. ONE root cause: the synthetic Hy/Hz test fixture was
  degenerate — a spatially uniform H-field makes the Ampere-loop current
  identity cancel exactly, collapsing the multi-drive `S = B*A^-1` solve to
  `~Identity` regardless of the differentiated parameter OR which objective
  read S21. (An earlier draft of this entry claimed a second, independent
  defect — the old `Re(S21)` objective being "structurally flat" — that is
  FALSIFIED: measured with the fixture fixed and `Re(S21)` unchanged,
  `grad = -2.973442e-02`, nonzero and 6.4x LARGER than the new objective's
  `-4.681417e-03`. `Re(S21)`'s `grad = 0.0` on main was a consequence of the
  one fixture defect, not evidence of a second one.) Fixed by giving the
  Hy/Hz planes a non-uniform (linear-ramp) shape. The objective was
  ADDITIONALLY switched from `Re(S21)` to the gate's shared
  `msl_band_mean_s21_sq` — not required to fix the zero gradient, done so
  the smoke and the #530 tight gate cannot drift onto two hand-written
  reductions — and the test now asserts a measured, non-zero gradient floor
  instead of finiteness alone.

### Fixed — wire-port dead-cell preflight advisory now shares the assembler's ground-truth PEC mask (issue #544)

- The `wire_port_dead_extent_cells`/`wire_port_midpoint_in_pec` preflight
  advisory classified a rasterized cell as PEC-dead by comparing a
  computed cell-CENTER (node + half-cell Yee offset) against the PEC
  bounding box, closed interval — a different reference point than the
  real rasterization (node coordinates, half-open interval, or the
  thin-sheet nearest-node rule for a sub-cell-thick box). On the #488
  lane's committed lumped/wire↔MSL fixture this made the advisory report
  `n_live/n = 3/4` while the assembler's actual `n_live_lw` was `4`
  (measured passive-port `Z_in = Z0/4 = 12.5 ohm`, matching `n_live=4`).
  The advisory now calls `_wire_port_live_cells` against the SAME
  assembled `pec_mask` the assembler uses, so the two paths cannot drift
  apart again. Uniform meshes only — on a non-uniform mesh
  (`dz_profile`/`dx_profile`/`dy_profile`) the advisory now emits a
  `wire_port_dead_cell_classification_unavailable` note instead of either
  silently skipping the check or checking a mismatched uniform substitute
  (pre-existing NU-blindness, previously undisclosed). **Behaviour change
  for `preflight(strict=True)`**: an otherwise-clean non-uniform-mesh sim
  with a wire port now RAISES `ValueError` where it previously did not —
  the new note is a warning-severity issue like any other, and `strict`
  escalates every issue (contract-consistent, not a new exception to that
  contract). Callers that want errors-only escalation and this warning
  passed through should call `preflight(strict=False).raise_for_failure()`
  instead of `preflight(strict=True)`.

### Fixed — the #494 advisory's test coverage was bound at one point in a five-dimensional option space

- An independent mutation battery against the merged #495 suite found **40 of 67
  meaningful mutations survived** (60%), where the author's own three-mutation
  battery had found 3/3 caught — all three had landed in the one well-covered
  region. The advisory half was the weak half: 33 of 53 survived.
- The worst survivor: gating the advisory's call site on `if not self._geometry:`
  or `if normalize != "flux":` left all 40 tests green, and **both are the actual
  settings of `validation/crossval/18_wr90_iris_modematch.py`** — the script that
  motivated #494. A one-line regression restoring precisely the #494 blind spot on
  precisely the motivating script was invisible, because the only end-to-end test
  used `normalize=False` with an empty domain.
- Coverage added for each unbound branch point: `normalize` in `(False, "flux")`
  with a PEC obstacle registered; a z-propagating port pair (the axis was
  previously hardcodable to `"x"` with no test noticing); a multimode port binding
  the lowest-cutoff mode (fence (c) had zero coverage); a two-axis sim asserting
  two warnings and a shared-cutoff cube sim plus a two-mode single-axis sim, which
  together bind both components of the `(axis, cutoff)` dedupe key; a mirrored
  per-face test with the thin face on `hi`; and the `port_reference_sims` junction
  path, which must not lose the band-edge check to its band-centre sibling.
- Every number the advisory prints is now recomputed independently from the port
  geometry and asserted, including the ripple ladder it quotes as evidence. Six of
  seven were previously unasserted — notably its only actionable output, where a
  mutant advising `cpml_layers` of 1 instead of 13 passed. The warning category is
  pinned via `pytest.warns(UserWarning)`, since `DeprecationWarning` would be
  suppressed under Python's default filters and previously survived.
- `0.5` is now the module constant `_FAR_PORT_LAMBDA_G_FRACTION`, used both to
  compute the requirement and to render the message. It was two independent
  literals, so a factor change produced a message stating 0.5 while enforcing
  something else; the factor was also only pinned to a 1.6x window (0.394-0.630).
- The `#493` characterization table gains an independent oracle. A coherent author
  could previously mutate the rasterization rule AND re-pin `_NOMINAL_EXCESS` in
  one commit and stay green — which silently falsified the ambiguity docstring and
  left the asymmetric branch of the symmetry test dead in every parametrization.
  The expected excess is now derived from the retreat mechanism and cross-checked
  against the table, and a guard asserts both the one- and two-cell cases occur.
- Re-verified: all 18 previously-surviving mutations are now caught, including the
  two that survived the first round of fixes.

### Changed — the #493 electrical-dimension identity is scoped to the transverse direction

- The `Box` / support-matrix text from #493 stated the electrical dimension as the
  span between innermost zeroed planes, `(n_open + 1) * dx`, in a way that could be
  read as holding on any axis. It is now explicitly scoped to **transverse** to the
  propagation direction — aperture and guide widths, anything setting a cutoff —
  where an independent refit of 16 committed single-iris configurations across two
  meshes pins the realized aperture to within 1/20 of a cell of it.
- The docs now warn **not** to carry that identity into the propagation direction.
  An obstacle's electrical *thickness* is set by field interaction with the
  discontinuity rather than by a cutoff condition, and is measured to fall between
  `t_cells * dx` and `(t_cells - 1) * dx` — so neither integer rule holds, and the
  residual is a fixed per-face offset rather than a discretization error that
  shrinks with `dx`. The longitudinal convention is recorded as **not settled**:
  treat it as an unknown of order half a cell and fold that sensitivity into the
  reported envelope instead of adopting a rule. (Measured during the stage-S3 /
  #499 review; no committed record carries it yet, so it is documented as a caution
  rather than as a number to build on.)
- Odd `(cells - d_cells)` parity is now presented as a **fork rather than a dead
  end**: change `dx`/the aperture so the parity works, or place fins asymmetrically
  on purpose and accept a recorded half-cell offset instead of rounding the aperture
  — the quantity that sets the cutoff — to the wrong parity. Neither option is
  recommended, because the cost of the offset has not been measured. What is
  required is that the offset be recorded and **representable by the comparator**,
  since an off-centre aperture compared against a centred oracle silently becomes
  comparator error. Also fixes a typo in the merged #493 text, which said the
  odd-parity opening is "one cell wide" where it is one cell **wider**.

### Added — thin-absorber advisory on every uniform waveguide S-matrix path (#494)

- `compute_waveguide_s_matrix` documents a "Far-port discipline" requiring an
  absorber `>= ~0.5 * lambda_g`, but nothing checked it on the plain two-port
  path: the sibling `_warn_junction_cpml_thickness` advisory runs only on the
  `port_reference_sims` junction path, and the functional entry points run no
  `sim.preflight()`. A gated revision of crossval case 18 therefore shipped a
  0.30-`lambda_g` stack in silence and the absorber, not discretization, set
  the reported accuracy envelope. A new in-method ADVISORY (warning, never
  raises) now fires whenever the absorber on a port's propagation axis is
  thinner than `0.5 * lambda_g`, quoting both the configured thickness and the
  requirement.
- Evaluated at the **lowest** measured frequency, where `lambda_g` is longest
  and the `cpml_layers=16` default weakest, because `lambda_g` diverges toward
  cutoff — the existing junction advisory uses band centre, which is what let
  the 0.30-`lambda_g` stack pass. The message reports the measured ripple
  ladder (0.0706 at 0.30 `lambda_g`, 0.0366 at 0.50, 0.0093 at 0.75) so
  `0.5 * lambda_g` reads as a floor, not a target, and names the `cpml_layers`
  values for both 0.5 and 0.75.
- Deliberately a LOWER bound, with three fences: silent when the band starts at
  or below cutoff (`lambda_g` undefined; the `port_freqs_below_cutoff` preflight
  owns that), silent when the propagation axis carries no absorbing face, and
  evaluated on the port's lowest-cutoff mode (shortest `lambda_g`, least
  demanding). Silent on a non-uniform mesh, where `cpml_layers * dx` is
  ambiguous under a graded profile. Respects per-face
  `Boundary.lo_thickness` / `.hi_thickness` overrides. No physics changed and no
  gate or tolerance was touched. Firing and non-firing gates in
  `tests/test_waveguide_geometry_hygiene.py`.

### Changed — node-rasterization convention documented where obstacles get drawn (#493)

- `Box`'s volume branch is half-open `[lo, hi)` over NODE coordinates, so a box
  whose corners land on node planes occupies nodes `i..k-1`: the realized extent
  is one cell short of the drawn extent, entirely at the `hi` face, which also
  displaces a SINGLE box by `dx/2`. For a PEC obstacle those nodes are where
  tangential `E` is zeroed, so this is an ELECTRICAL dimension error, measured
  between the innermost zeroed planes as `(n_open + 1) * dx` — the measure that
  reproduces the guide's own `a = cells * dx` exactly.
- A facing pair does NOT simply inherit that per-box displacement, because its
  two interior faces are different corner types: the lo fin's is a `hi` corner,
  which half-openness always drops (so it always retreats one cell), while the
  hi fin's is a `lo` corner, which is kept unless float32 rounding puts the node
  just below it. One retreat gives `d + dx` with the opening **asymmetric**
  (centre `dx/2` low); two retreats cancel and give `d + 2*dx` **centred**.
  Which one occurs is **not predictable from the nominal dimensions**: measured
  on WR-90 at both a/30 and a/60, 7.620 mm and 18.288 mm give `d + dx`
  off-centre while 12.192 mm gives `d + 2*dx` centred. A half-cell offset toward
  the metal retreats both faces by construction rather than by luck, giving
  `d + 2*dx` deterministically at every aperture — the drawing case 18's blocked
  revision used, and why re-comparing it against `oracle(d + 2*dx)` collapsed
  every row. This inflated PR #480's `|S11|` error against an analytic
  mode-matching oracle by 4-6x. Because it scales with `dx` it mimics
  first-order convergence, and on a resonant structure it shifts the passband
  instead of widening a magnitude tolerance.
- The float32 effect is sharper than a single ULP of the corner value: node
  coordinates are themselves double-rounded, `f32(f32(i) * f32(dx))` in
  `_grid_coords`, while a caller's corner is computed in float64 and cast once.
  An f64 reconstruction of the nodes disagrees with production on 30 of 31 WR-90
  nodes by up to 1.1e-9 m (1e-6 of a cell) — enough to move the footprint by a
  whole cell, which is precisely what separates 12.192 mm from the other two
  apertures.
- The recipe therefore has two conditions: interior corners on **cell
  midpoints** (rounding-independent) AND the metal depth an exact number of
  cells, i.e. `(cells - d_cells)` even. Under both, the realized opening equals
  the nominal one exactly (100% of ~50k even-parity combinations measured). At
  odd parity a symmetric opening of that width is not representable on the grid
  and costs one cell however it is drawn — a representability limit, not a
  rasterization defect.
- All of the above is now stated in the `Box` / `Shape.mask_on_coords` /
  `rasterize` docstrings and in the waveguide setup restrictions of
  `docs/guides/sparameter_support_matrix.md`. Characterization tests pin the
  arithmetic in `tests/test_waveguide_geometry_hygiene.py`, deriving node
  coordinates from a real `Grid` rather than an f64 `arange` — an earlier
  revision of those tests used f64 coordinates and consequently pinned
  `d + dx` at every aperture, which is wrong at 12.192 mm.
- **The rasterization rule itself is unchanged** — it is deliberate and other
  paths depend on it. No advisory was added: the predicate floated in #493
  (fire when the rasterized opening differs from the drawn opening by >= 1 cell)
  gives an AMBIGUOUS reading. At `d = 7.620 mm` the defective nominal drawing
  and the correct midpoint recipe both read +1 cell, so +1 cell cannot support a
  defect conclusion — and +1 cell is the common case. The defect is
  `realized != INTENDED`, and the intended dimension is never communicated to
  the simulator, so it is not recoverable from geometry. Pinned by
  `test_drawn_vs_realized_gap_is_ambiguous_between_correct_and_defective`.

### Fixed — MSL `eps_override` gradient: 13.7% converged deficit attributed and removed

- The auto-`eps_r_sub` launch fixture (mode profile / sigma loading / source
  amplitude) sampled the possibly-overridden materials through
  `stop_gradient`, so finite differences and `jax.grad` differentiated
  DIFFERENT functions. The fixture now derives from the registered
  materials on both sides; the converged f64 AD-vs-FD referee moves from
  13.7% to 0.011% (rel_err 0.000110; num_periods=20, full extraction). Regression-locked
  by a committed mini-referee. (#483, #486)

### Changed — DFT accumulator dtype follows the x64 state

- Point/plane DFT accumulators were hardcoded complex64, breaking the scan
  carry the moment x64 was enabled — no f64 gradient referee could run.
  Both constructors now follow `jax.config.x64_enabled`; the f32 path is
  bit-identical. (#484, #477)

## [1.6.7] - 2026-07-28

### Added — open-domain oblique RCS (Method-B TFSF) with calibrated absolute sigma

- `compute_rcs(theta_inc != 0)` now routes a compact scatterer through the
  open-domain Method-B oblique TFSF (`ez` polarization, uniform grid;
  other combos fail loud). The specular direction is validated (reflection
  law tracked across 0/20/40 deg); absolute sigma is normalized by the
  MEASURED 1D-aux incident spectrum and validated against a PO
  uniform-aperture oracle to +0.9 dB at the gate grid — with a measured
  2.4 dB resolution sensitivity, so treat absolute oblique sigma as a
  +/-2 dB-class number (docstrings carry the full envelope). A 4-plane
  vacuum guard now protects all Method-B TFSF boundaries in both the
  runner validator and `compute_rcs`. (#461, #474, #471)

### Added — differentiable plane-wave design lane extensions

- Oblique plane waves in `run()` via opt-in complex-Bloch TFSF (#414) and
  the differentiable `forward()`+TFSF uniform lane (#415); complex Fresnel
  reflection helper `rfx.probes.fresnel_reflection_coefficient` (#418,
  #419); `compute_rcs_jax` differentiable far-field post-processor (#421);
  `mu_r_override` as a differentiable DoF on `forward()` (#449); analytic
  TMM-gated multilayer/magnetic RAM inverse-design batteries (#445, #449).

### Changed — MSL auto `n_probe_offset` solves BOTH clearances (**BEHAVIOUR CHANGE**)

- The auto default previously sat at the upstream (fringing) lower edge and
  the reflector advisory pushed probes the wrong way on short feeds. At
  `compute_msl_s_matrix` time the auto offset now solves the compliant
  interval: unchanged when no downstream reflector exists, midpoint when
  one bounds it, and a loud "mutually unsatisfiable" warning (upstream-
  priority fallback) when the feed is too short. Explicit offsets are never
  adjusted. Library-internal settling-witness probes no longer pollute the
  preflight record (measured 14 -> 4 advisories/run) and no longer
  double-fire the #332 tail advisory next to `settling_db`. (#478,
  #469, #470)

### Added — CAD import (`rfx.MeshShape`) — STL/OBJ/PLY + STEP

- Voxelized mesh import with occupancy caching; STEP via the `cad` extra.
  Top-level export + docs; NOT differentiable (host-side rasterization —
  traced coordinates raise). (#453, #456, #473, #358, #467)

### Added — Kerr nonlinearity validated at absolute magnitude

- D-based self-consistent Kerr update (fixes the reactive-operator defect)
  and a TRUE-CW TFSF waveform enabling an absolute-magnitude SPM oracle:
  measured phase-shift ratio 0.955 +/- 0.03 vs closed form, independently
  confirmed against Meep. (#440, #441, #448, #450, #452, #446, #437)

### Added — design-document interop (`rfx.interop`) with an openEMS emitter

- `rfx-design-ir/v1`: dump a Simulation to a validated design document and
  emit a runnable openEMS script (mesh/boundary/port semantics carried
  explicitly; refuses non-representable constructs rather than
  approximating). Auto MSL offsets are recorded as their RESOLVED frozen
  values. (#463, #472, #478)

### Added — `until_decay` radiated-flux stop criterion

- `run(until_decay=..., radiated_flux_box=...)` stops on radiated energy
  flux instead of the domain-energy floor (which a static charge pins high)
  — both uniform and non-uniform lanes; static-floor advisories route to
  the flux-stop remedy. (#442, #443, #454, #388)

### Fixed — 7 RF-core extractor defects (dual-audit sweep)

- Includes the multimode-flux |S| half-step co-location in
  `_modal_net_power` (reactive->real leak), a sub-cutoff beta scale factor,
  reference-plane metadata, and Floquet fail-loud API validation
  (n_modes>1 / TM rejected explicitly). (#459, #404)

### Added — real-structure cross-validation campaign (governed)

- PEC-sphere and dielectric-sphere Mie ka-sweeps, rectangular PEC cavity
  vs exact Pozar, Sheen-1990 LPF vs openEMS with a Palace-FEM referee
  (three-solver doublet finding), and an RT5880 patch — all registered in
  the crossval manifest with honest roles and fail-closed evidence chains.
  (#462, #475, #476)

### Changed — MSL-FD-TIGHT gradient gate: ownership, comparator envelope, and an f64-determined AD finding

- The converged AD-vs-FD gate is GPU-lane-owned; its FD comparator carries
  an f32 evaluation-noise envelope (+/-3-5%) that straddles the 0.10 gate
  across platforms while AD is platform-stable. Docstring records the
  measured numbers; gate value unchanged. (#479, #477)
- An f64 referee (enabled by making the DFT accumulators follow the x64
  state) subsequently DETERMINED the question the noise left open: the MSL
  `eps_override` AD gradient reads ~13.7% below the clean f64 finite
  difference on this objective (true derivative ~ -0.244 by three agreeing
  estimates). Until issue #483 attributes the mechanism, treat
  `compute_msl_s_matrix(eps_override=...)` gradients as a +/-14%-class
  quantity. Forward S-parameters are unaffected. (#483)


### Changed — `compute_msl_s_matrix` returns a passivity-enforced S by default (**BEHAVIOUR CHANGE**)

- The returned `MSLSMatrixResult.S` now satisfies `||S(f)||_2 <= 1` at every
  frequency: singular values are clipped to the passive bound per bin
  (nearest passive matrix in spectral norm). Nothing is discarded — the raw
  extraction is preserved in the new `S_raw` field, the per-bin clip amount
  in `passivity_correction`, and a warning names the touched bins. Bins with
  a large correction are measurement artifacts (check `reliable` /
  `settling_db`); the projection bounds them, it does not certify them. Pass
  `enforce_passivity=False` for the previous raw behaviour. EXEMPTION: on
  the `eps_override` channel (traced or concrete) the projection is skipped
  so finite-difference and `jax.grad` objectives see the same raw function.
- New ring-down settling witness: `MSLSMatrixResult.settling_db` records the
  worst end/peak `Ez^2` ratio (dB) over all port probe planes per driven
  run, and a run above −40 dB warns loudly — a fixed `num_periods` record
  that ends while the structure is still ringing produces truncation-artifact
  S-parameters (measured: column-power poles up to ~1.8e3 on the Sheen-1990
  LPF at `num_periods=20`).

### Changed — cross-validation scripts moved to `validation/crossval/` (repo layout only; no behaviour change)

- `examples/crossval/` moved to `validation/crossval/` so that `examples/`
  holds only the user-facing learning path (see `examples/README.md`) while
  internal verification fixtures live under `validation/` next to
  `validation/tap_paper/` and `validation/research/`. The manifest
  (`validation/crossval/manifest.json`), CPU runner, CI workflows, VESSL
  YAMLs, and all docs references were re-pointed in the same commit. A
  tombstone README remains at `examples/crossval/README.md`. Script contents
  are unchanged except their own path self-references.

### Fixed — wire-port termination over LIVE cells only (issue #318; field-changing for ports with extent cells inside PEC)

- A wire port whose rasterized extent includes cells inside a PEC conductor
  ("dead" cells — e.g. the top cell of a vertical feed ending inside the
  trace) previously counted those cells in its per-cell sigma distribution,
  drive injection, and `Z0/n_cells` wave normalization. Dead cells carry no
  port current (measured on the issue-#313 thru: `|I_dead|/|I_mid|` =
  0.003–0.03), so the physical series termination came out `Z0*(n_live/n)`
  — 33.3 ohm instead of 50 on the canonical thru. Dead cells are now
  excluded everywhere: sigma is `n_live*d_par/(Z0*dA)` at live cells only
  (series termination exactly `Z0` by closed form), the drive is
  `V/n_live` over live cells, and the wave normalization is
  `Z0c = Z0/n_live`. A port whose extent lies entirely inside PEC now
  raises `ValueError`.
- The port-cell PEC-mask/occupancy clearing is likewise scoped to live
  cells: the old all-cells clearing punched a one-cell in-plane
  conductivity hole in the DUT conductor at each dead cell (witnessed:
  in-plane `|Ex|` at the dead cell 1.5 -> 0.0 after the fix; the port's
  Ez chain is unaffected under the thin-sheet rule).
- **No change for ports with all extent cells live** (`n_live == n`
  degenerates every formula to the previous one): clean fixtures,
  goldens, and the `run()`/`forward()` contract were verified bitwise
  identical. Canonical-thru movement (measured): max in-band |S11|
  0.130 -> 0.086 (mean 0.076 -> 0.051); |S21| 0.524–0.668 ->
  0.546–0.610; reciprocity `|S21−S12|` 1.04e-2 -> 0.75e-2. The
  post-fix |S11| is a V-shaped curve (0.033 at 4.5 GHz rising to 0.086
  at 7 GHz and 0.056 at 3 GHz) — this is rfx's *measured* feed-post
  reflection, not a residual termination error: the two wire ports are
  1 mm vertical feed posts (~0.26 nH each) whose reactances interfere
  across the 16 mm line, giving a reflection null near 4.5 GHz
  (H_FIXTURE re-diagnosis, decisive on three independent witnesses).
  The pre-registered `max|S11| < 0.06` falsifier missed only because it
  neglected feed-post reactance (a modelling omission in the
  prediction, not a fix failure). The lumped/wire V·I battery and the
  reference-plane battery gates are re-baselined onto this measured
  physics in the same change.
- The `wire_port_dead_extent_cells` preflight advisory now states the
  post-fix semantics (dead cells excluded; the `Z0*(n_live/n)`
  termination is cited as the historical pre-fix behaviour). **Update
  (issue #544, see the Unreleased section below)**: the advisory's own
  live/dead cell *counting method* — separate from this wording fix —
  was itself found to disagree with the assembler's actual `n_live_lw`
  on some fixtures (a bounding-box-vs-cell-center approximation drifting
  from the real node-based rasterization); it now shares
  `_wire_port_live_cells` with the assembler directly.

### Added — opt-in reference-plane port waves for the wire S-matrix off-diagonals (`add_port(reference_plane_cells=)`, issue #313)

- `add_port(..., extent=..., direction=..., reference_plane_cells=N)` registers
  two line-V/I reference planes at N and 2N cells outboard (into the DUT) and
  computes the off-diagonal `S[i, j]` (both ports opted in) from the plane
  waves: forward/backward split with the **measured** two-plane line impedance
  and phase-only de-embedding with the **measured** per-bin beta. The Phase-0
  closed-box flux referee showed the port-cell wave pair does not conserve
  power (the port plane is near-field dominated) while the plane waves close
  the power budget; the plane path removes the drive-side |S21| deflation
  kappa(f) = 1.49–1.86 of issue #313.
- Default (`reference_plane_cells=None`) is **byte-identical** to the shipped
  behaviour, and the diagonal `S_jj` always stays on the byte-frozen legacy
  path either way — `forward()` / 1-port S11 results are unaffected.
- Uniform-`run()`-lane only: the non-uniform and subgridded lanes raise
  `NotImplementedError` with the opt-in set (the distributed lane does not
  support `compute_s_params` at all, warned-unsupported).
- Placement guidance: put BOTH planes (N and 2N cells) >= 10 cells from every
  port (Phase-0 pre-registration rule). N=3 planes measured near-field
  contamination on the canonical thru (Zc Im/Re to 8.2%, beta/(w/c)
  1.16–1.20, closed-box-referee |S21| residual -3.1%); a preflight advisory
  fires below N=10, a UserWarning fires at extraction when the measured Zc
  shows the contamination signature, and a wrapped/non-positive measured
  beta fails loudly instead of de-embedding with it.
- Honesty framing (matching the docstring): the supporting numbers are from
  the canonical 16 mm thru battery (dx = 0.5 mm, 2026-07-10) — a single
  geometry class, not an external cross-solver validation; the diagnostics
  (measured `zc`, `beta`, at-plane wave pairs) are exposed for inspection
  rather than asserted as validated beyond that envelope.

### Fixed — `forward()` / `optimize()` are now wrappable in an outer `jax.jit` (blind-docs finding)

- `_assemble_materials` decided whether to return the PEC mask via
  `bool(jnp.any(pec_mask))` — a host-side boolean conversion on a
  geometry-derived device array. Fine eagerly and under a bare `jax.grad`, but
  when the whole `forward()` was wrapped in an **outer `jax.jit`** the
  geometry-derived `pec_mask` became a tracer and the conversion raised
  `TracerBoolConversionError` deep in material assembly — so a user JITing their
  optimization step (a natural performance move) crashed with an opaque error.
- The eager path keeps the exact `jnp.any` test (**bit-identical** results,
  verified across a PEC-cavity / interior-PEC / dielectric-CPML / thin-PEC /
  forward-override / degenerate-empty-mask digest gate); only under a trace,
  where a host bool is impossible, does it fall back to a static Python
  `has_pec` predicate. Now `jax.jit(loss)` and `jax.jit(jax.grad(loss))` over a
  `forward(eps_override=...)` objective both run and match the un-jitted values.
- Locked by `tests/test_forward_outer_jit_traceable.py`.

### Changed — empty-window gradient + `add_lumped_rlc`-is-not-a-port pinned in docs (blind docs-only audit, doc-pin R2-STOP)

- A blind, docs-only agent (validated across two model families) trusted a
  finite-difference-verified gradient whose loss was `~1e-7` — orders of
  magnitude too small — because the reflection it minimized never landed in
  `minimize_reflected_energy`'s late-time split window. AD and FD agreed because
  both differentiate the **same empty window**; the docs prescribed the FD check
  as the trust ritual but never warned it cannot detect an empty observable.
- Documented the round-trip **precondition** for `minimize_reflected_energy`'s
  split window (docstring + [Inverse Design](/rfx/guide/inverse-design/)) and the
  "a passing finite-difference check is necessary, not sufficient — check the loss
  **magnitude** against a physical expectation" caveat in
  [Autodiff & Adjoint](/rfx/guide/autodiff-adjoint/) and
  [Gradient Behavior](/rfx/guide/gradient-behavior/).
- Clarified in [Sources & Ports](/rfx/api/sources-ports/) that
  `add_lumped_rlc(...)` is a circuit element, **not** a reflection-referenced
  port: a single-cell lumped element reports its own self-interaction, not a
  `Z0`-referenced `S11`; drive with `add_port(..., impedance=Z0)` to measure a
  load reflection coefficient.
- R2-STOP on a preflight advisory: the split-window premise depends on the
  geometry's round-trip time and the run length, which `preflight()` cannot know,
  so the guidance lives in the docs, not a call-time gate. Locked by
  `tests/test_empty_window_gradient_caveat_docpin.py`. No physics or preflight
  behaviour changed.

### Changed — lossless-cavity infinite-Q pinned in the harminv docstrings (LLM-naive-usage audit item #4, doc-pin R2-STOP)

- Measuring a resonator Q via `harminv` / `harminv_from_probe` on a **lossless
  closed (PEC) cavity** gives a window-length artefact (infinite physical Q),
  not physics — the frequency is fine, the Q is not. Documented with a
  `.. warning::` in both docstrings (add a realistic `sigma`/`tan_delta` loss
  or use an open CPML boundary before trusting a Q).
- R2-STOP on a preflight advisory: a "closed + lossless + soft source" trigger
  has NO clean call-time discriminator — legitimate lossless-cavity resonance
  sims (e.g. the NU stage-1 cavity physics gate, memory-planning cavities) use
  the same config and would be false-alarmed. Per "a false-alarming preflight
  erodes trust worse than the silent gap," the guidance lives in the API docs,
  not in `preflight()`. No physics or preflight behaviour changed.


### Changed — RCS bistatic-pattern validation scope pinned in docs (LLM-naive-usage audit item #2, doc-pin R2-STOP)

- `compute_rcs` returns a full bistatic `rcs_dbsm` / `rcs_linear` pattern, but
  only the `monostatic_rcs` (backscatter) bin is cross-validated against the
  exact Mie series (~0.06 dB at ka~1). At the auto-placed default NTFF box
  (`ntff_offset=1`, ~1 cell off the TFSF boundary, deep in the reactive near
  field) the off-backscatter bins can be several dB to ~20 dB off — the
  committed ka~1 PEC sphere shows a spurious forward-oblique lobe near 25-55 deg
  scattering angle measured ~10 dB high vs Mie. This was already recorded
  non-gated in `tests/fixtures/rcs_sphere_mie/`; the audit asked whether it
  should surface at call time.
- R2-STOPPED to a doc-pin (no runtime advisory added). `monostatic_rcs` is
  computed at the exact backscatter direction INDEPENDENT of the
  `theta_obs`/`phi_obs` grid, and every validated monostatic test passes a full
  observation grid, so there is no call-time signal that separates
  "monostatic-only" from "bistatic" intent to key an advisory on without
  false-alarming those tests (the same trap as item #3). Wiring the
  `Simulation` NTFF near-field guard into `compute_rcs` would likewise fire on
  every validated monostatic RCS test.
- Pinned the caveat in the `compute_rcs` / `RCSResult` docstrings, the module
  docstring, and `docs/public/guide/farfield-rcs.md`. Verify-first finding also
  recorded: enlarging `ntff_offset` alone does NOT close the oblique gap at test
  scale (offset 1->2 leaves the 25-55 deg error ~10 dB and worsens backscatter;
  a larger domain did not help), so the docs steer users away from that dead
  end. No physics changed; no gate touched. Doc-contract witness in
  `tests/test_rcs_bistatic_caveat_docpin.py`.

### Added — waveguide S-matrix soft over-unity advisory (LLM-naive-usage audit item #5)

- `compute_waveguide_s_matrix(normalize=False)` now emits a SEPARATE, humble
  ADVISORY (warning, never raise) when a passive extraction's max column power
  lands in `(2.25, hard_limit]` — above the documented single-run overshoot
  envelope but below the `passivity_tol` extractor-broken hard limit. On the
  loose `normalize=False` tol (2.0 → column-power limit 3.0) the window
  `(~2.0, 3.0]` was previously unguarded: a validated PEC short sits at column
  power ~2.0 there (a documented Yee/near-cutoff artifact, `|S21|≈1` not
  cancelled by the single-run decomposition), so the existing self-check
  (`_warn_if_nonpassive_smatrix` in `rfx/api/_sparams.py`) stayed silent for a
  passive result materially above that envelope. A real coarse-mesh (`dx=2 mm`)
  WR-90 PEC short landing at column power ~2.51 reproduced the silent gap.
- The floor is column power 2.25 (`|S| ~ 1.5` for a 1-port): above the ~2.0
  documented envelope AND the committed `normalize=False` PEC short (column
  power ~2.00, `test_pec_short_s11_magnitude` /
  `test_normalize_aware_tol_tolerates_documented_overshoot`) with margin. The
  window is EMPTY on the tight-tol path (`normalize='flux'`/`True` → tol 0.10 →
  hard limit 1.10 < 2.25), so the advisory only fires for `normalize=False`. No
  physics changed; the `tol=2.0` hard threshold and every committed gate are
  untouched. Message wording is distinct from the hard `UNRELIABLE` error.
  Witness + false-positive gates in `tests/test_sparam_passivity_guard.py`.

### Changed — pec-open-radiator advisory kept NTFF-gated (LLM-naive-usage audit item #3, R2-STOP)

- The audit asked whether `_validate_cfg_pec_boundary_open_structure`
  (`rfx/api/_preflight.py`) should be ungated from its `self._ntff is not None`
  condition so an open radiator read via a near-field probe / S11 alone also
  warns. R2-STOPPED after investigation: NTFF is the SOLE radiation-intent
  signal on the `Simulation` config, so a source (and/or a finite PEC object)
  inside a `boundary="pec"` domain is config-IDENTICAL between an open radiator
  that mistakenly used PEC and a legitimate closed cavity / internal-PEC
  numerics test (e.g. `test_adi.py::test_simulation_adi_internal_pec_geometry_masks_ez`,
  `test_conformal.py::test_api_conformal_flag`,
  `test_extract_s_matrix_pec_mask.py`). Any broadening that caught the footgun
  would false-alarm that legion of valid closed-structure sims, and a
  false-alarming preflight erodes trust worse than the silent gap. The advisory
  is unchanged; the decision is locked by regression tests in
  `tests/test_preflight_false_positives.py` (NTFF radiator still warns; valid
  closed structures stay silent).

### Added — lumped R/L/C component values as a differentiable design variable (WP 4-E)

- `Simulation.forward()` now processes `add_lumped_rlc(...)` elements on the
  uniform single-device lane and gained a keyword-only `rlc_values_override`
  injection surface, so a lumped element's R/L/C can be a `jax.grad` design
  variable. `LumpedRLCSpec` stores plain floats, so a component value enters
  the AD tape AS a tracer via
  `forward(rlc_values_override={element_index: {"R": R, "C": C, "L": L}}, ...)`;
  a missing index or key falls back to the registered float. A traced meta
  builder (`rfx.lumped.build_rlc_meta_traced` / `setup_rlc_materials_traced`)
  drops the `float()` coercions and keeps element topology decisions static, so
  `jax.grad(|S11|^2)` w.r.t. R and C is finite, nonzero and FD-consistent
  (rel < 5%, scoped x64) — gated in `tests/test_lumped_rlc_ad.py`.
- **Fixed a silent no-op**: previously a registered `add_lumped_rlc` element was
  IGNORED by `forward()` (the differentiable lane never iterated
  `self._lumped_rlc`), so a sim's `forward()` |S11| was byte-identical with or
  without the element. `forward()` now correctly reflects the element even
  without an override. Because `run(compute_s_params=True)` extracts its
  S-matrix through the same `_forward_from_materials` path, that lane was
  IGNORING a co-located RLC too — it now reflects it as well (witness-locked in
  the same test file). The main field solve `run()` was always correct and is
  BYTE-IDENTICAL (the concrete `build_rlc_meta` / `run(lumped_rlc=...)` path is
  untouched; golden regression-locked).
- The lumped/wire port S11 DFT accumulators
  (`forward(port_s11_freqs=...)` / `run(compute_s_params=True)`) now derive
  their complex dtype so they promote under a scoped `jax_enable_x64` instead of
  tripping the `lax.scan` carry-dtype contract — this makes the wave-decomp S11
  AD lane (WP 4-E and the pre-existing `eps_override` channel) usable under
  scoped x64. Byte-identical with x64 off (accumulators stay complex64).
- Scope: uniform single-device forward lane only. `rlc_values_override` on the
  non-uniform / distributed forward lanes raises `NotImplementedError` (those
  lanes do not process `add_lumped_rlc` in `forward()`).

### Added — opt-in multi-start / best-iterate / step-clamp knobs on `optimize()` (WP 4-C)

- `optimize()` gained four keyword-only, DEFAULT-OFF parameters promoted
  from the MSL open-stub inverse-design example (`_multistart_adam`, issue
  #171): `n_starts` (best-of random restarts), `best_iterate` (return the
  lowest-loss visited iterate instead of the last), `step_clamp` (bound the
  L2 norm of each Adam latent update), and `seed` (reproducible restart
  inits).
- Defaults (`n_starts=1`, `best_iterate=False`, `step_clamp=None`) reproduce
  the previous single-run Adam loop BYTE-for-BYTE — start 0 always uses the
  caller's `init_latent`, extra restarts draw i.i.d. standard-normal latents
  from `seed`, and the legacy NaN/Inf gradient guard (warn + return the last
  finite design) is unchanged. A bit-identity gate against a verbatim copy of
  the legacy loop is committed in `tests/test_optimize_multistart.py`.
- The step-clamp is GENERIC (an exact whole-step L2-norm rescale, direction
  preserved) rather than the example's physical-length bisection, which stays
  specialized in the example. Multi-start fails closed (raises) only when
  every restart is non-finite; a single start keeps the fail-soft contract.
- Scope is optimizer-loop plumbing only — no objective or numerics change.
  Extra restarts help only on a genuinely multimodal loss surface.

### Fixed — `compute_rcs` monostatic extraction pointed at −z broadside, not backscatter (issue #276)

- `RCSResult.monostatic_rcs` was argmin-extracted at (θ=π, φ=0), which under
  the far-field convention (`r_hat = [sinθcosφ, sinθsinφ, cosθ]`) is the −z
  BROADSIDE direction — not the −x backscatter of the +x TFSF incidence
  (θ=π/2, φ=π). Measured on a validated exact-Mie PEC-sphere falsifier
  (ka≈1.0, dx=λ/40): the shipped number was 10.06 dB off Mie; the same run
  re-extracted at the true backscatter direction is 0.06 dB off.
- The backscatter direction is now derived from the incident propagation
  unit vector (b_hat = −k_hat) and the far field is evaluated EXACTLY at
  that direction on the already-accumulated NTFF data — no observation-grid
  snapping (the default φ grid `[0, π/2]` does not even contain φ=π).
  `monostatic_rcs` is therefore independent of `theta_obs`/`phi_obs` and is
  now always computed (previously `None` for empty observation grids).
- New committed evidence + gate: `tests/fixtures/rcs_sphere_mie/`
  (exact-Mie oracle self-validated by four rfx-independent witnesses —
  Rayleigh 9(ka)^4, GO→1, term-doubling convergence, bistatic-bridge — plus
  fixture JSON with the full H-plane trace) and
  `tests/test_rcs_mie_fixture.py` (live recompute at the committed
  resolution, gate |Δ| ≤ 1.0 dB vs Mie; measured 0.06 dB). Claim scope is
  MONOSTATIC magnitude at the committed resolution only — the same run
  shows a NON-GATED spurious forward-oblique lobe (25–55°, ~10 dB high vs
  Mie; TFSF/NTFF forward-face contamination suspected) and a ~1.6 dB
  forward-scatter delta, documented per-angle in the fixture rather than
  hidden.

### Fixed — `estimate_ad_memory` counts the live-segment rematerialization tape (#277)

- Both segmented paths (`checkpoint_segments` and `checkpoint_every`) now model
  peak reverse-mode AD memory as
  `(2 x active_segments + live_tape_steps) x field_bytes + forward + ntff`.
  The previous formula (issue #39) counted only the segment-boundary
  carry + cotangent term; during the backward pass each segment is
  rematerialized as a unit, so one segment's per-step field tape
  (`n_steps // checkpoint_segments`, or `checkpoint_every` on the padded
  non-uniform path, capped at the active step count) is resident on top of it.
  At segment counts far from `sqrt(n_steps)` the old estimate under-counted
  peak by up to `~(segment_len / (2 x segments))x` (a hypothetical
  far-from-sqrt(N) knob: ~272x at `n_steps=6999`, `checkpoint_segments=3`;
  the committed desk ladder's sqrt(N) path shifts only ~1.5x); the VESSL 369367233509
  inverse-design gradient peaks (5.84 GB at chunk=100/n_steps=10000 vs the old
  ~3.1 GB estimate) confirm the missing term.
- Planning numbers shift accordingly: `ad_segmented_gb` grows, is minimized
  near `sqrt(2 x n_steps)` steps per segment (no longer monotone in the knob),
  and `preflight`/`estimate_ad_memory` VRAM warnings fire more often — that is
  the estimate becoming honest, not a regression. Warnings now point at the
  dominant term (increase or reduce the knob toward `sqrt(n_steps)`).
- `explain_ad_memory` decomposes the new term as a
  `segmented_live_segment_tape` component; `plan_ad_memory`'s does-not-fit
  diagnostics now report the true least-memory candidate (balanced segment
  size) instead of `checkpoint_segments=1` / `checkpoint_every=n_steps`, which
  are ~full-AD-sized under the corrected model.

### Added — waveguide multi-port junction references (`port_reference_sims`)

- `compute_waveguide_s_matrix(..., port_reference_sims=[...])` exposes public
  plumbing for interior-PEC multi-port structures (T-junctions / branches /
  septa). Each `port_reference_sims[i]` is a `Simulation` describing the matched
  STRAIGHT continuation of driven port `i`'s guide (same domain / `dx` /
  boundary, no junction); its PEC-folded materials feed the flux extractor's
  per-port incident-power reference so the guided `P_inc` is correct. The
  default shared VACUUM reference strips the interior PEC and mis-normalizes
  `P_inc`, inflating every `|S|` (measured on the compact 3-port T-junction:
  `normalize=True` max|S|~230; `normalize='flux'` max|S|~9.8, |S11|~1.9).
- Only valid with `normalize='flux'` (raises otherwise); single-mode ports,
  uniform mesh only; not combinable with `eps_override` / `sigma_override`;
  each reference grid must match the device grid (shape + `dx`); one reference
  per waveguide port.
- Two in-method advisories (pure NumPy, no FDTD) warn when the **far-port
  discipline** is not met: probe clearance < 5 evanescent decay lengths of the
  next higher mode, and CPML thickness < ~0.5 guide wavelengths at band centre.
- **Far-port numbers (verified 2026-07-06).** On a far-port geometry (arms
  90/90/70 mm, 48 mm CPML, dx 1.0/0.667 mm) the matched-reference flux path
  reaches passivity 1.006/1.002, reciprocity 0.001, mesh-convergence 0.0297 and
  0.087 vs MEEP (r2000, cross-device). **Necessary-but-not-sufficient caveat:**
  on COMPACT geometry it fixes |S11| (1.86 → 0.49) but the overall matrix stays
  non-physical (residual max|S|~3.9); this enables junction measurements only
  under the documented discipline, not for arbitrary compact junctions.
- Companion committed evidence: `tests/fixtures/waveguide_tjunction_e4/` +
  gate test `tests/test_waveguide_tjunction_e4e5_gates.py`; guard / advisory /
  A/B-witness coverage in `tests/test_waveguide_port_reference_sims.py`.

### Added — coaxial S-parameters: AD-traceable + end-to-end differentiable + `broad_e5_passed` (PRs #260, #261, #262)

- `compute_coaxial_line_reflection(...)` is now **end-to-end differentiable** via a new
  `eps_scale` design channel: `grad(|S11|**2)` w.r.t. the dielectric flows through
  FDTD -> DFT plane accumulators -> modal voltage -> matrix-pencil reflection -> Gamma.
  Pass a scalar or `(nx, ny, nz)` `eps_scale` to optimize a coaxial reflection under
  `jax.grad`; `eps_scale=None` is byte-identical to the validated numpy path.
- The reflection extractor (`coaxial_line_reflection_from_plane_voltages`) is now
  `jax.numpy`-traceable (dual-path: concrete -> numpy float64, traced -> jnp), and a
  differentiable voltage line-integral `coaxial_line_plane_voltage_jnp` was added.
- **`coaxial_port` promoted to `broad_e5_passed`**: with the committed broad-E5 analytic
  envelope + broad-E4 MEEP comparison (PRs #256/#259) and the passing composition
  AD-vs-FD gate (`tests/test_coax_end_to_end_ad.py`, 2.6%), the clean-checkout auditor
  (`check_port_external_references.py`) returns `coaxial_port` PASSED. Tolerances unchanged.

### Fixed — multi-port wire `run(compute_s_params=True)` S-matrix (item-5 Stage 4)

- Multi-port wire ports now return the FULL S-matrix from `run(compute_s_params=True)`
  on a uniform mesh. Previously the uniform fast-path filled only the diagonal
  `S[j,j]` and silently dropped the off-diagonal (a 2-port wire `S21` came out
  identically `0`); multi-port wire now routes through the production-scan driver
  (`compute_lumped_wire_s_matrix_via_scan`), which fills the full matrix. The
  well-conditioned single-port wire fast-path is unchanged.
- **Behaviour change**: a MIXED lumped + wire port set with `compute_s_params=True`
  now raises `NotImplementedError` (their wave-decomposition conventions differ)
  instead of silently returning a wire-only diagonal matrix that dropped the
  lumped ports. Use a homogeneous all-lumped or all-wire port set.
- The eager `extract_s_matrix_wire` is no longer on the `run()` hot path (kept for
  diagnostics / openEMS-crossval tooling), removing the last hand-maintained
  second-FDTD-loop drift-class root (siblings of #203/#205/#206).

### Added — MSL S-parameters on non-uniform meshes (PRs #238, #239)

- `compute_msl_s_matrix()` now runs on non-uniform (`dz_profile`/`dx_profile`/
  `dy_profile`) meshes with the default `mode="laplace"` (and `"uniform"`) feed,
  routed through the non-uniform runner. `mode="eigenmode"` on a non-uniform
  mesh raises `NotImplementedError` (previously ALL non-uniform meshes were
  rejected). The extractor math (probe abscissae, transverse integrals) is
  NonUniformGrid-aware (#238); uniform-mesh results are byte-identical.
  Scope: the NU lane is internally gated (settled-S11 GPU physics gate,
  `tests/test_msl_nu_sparam_gate.py`); external cross-solver validation of the
  NU lane is still outstanding — see `docs/guides/sparameter_support_matrix.md`.

### Fixed — MSL V·I current DFT leapfrog half-step (PR #240)

- The MSL port's Hy/Hz current DFT now applies the Yee leapfrog `exp(+jω·dt/2)`
  half-step correction (H fields live at half-integer time steps). Reported MSL
  S-parameters change slightly (~0.3–0.7° phase-scale over the validated bands).

### Deprecated — removal slated for rfx v2.0

Both functions below already carried `DeprecationWarning`s; this release only
pins the removal version (v2.0) in the warning text and here.

- `compute_coaxial_s_matrix()` (single-plane V/I in a closed PEC box; reports
  non-physical `|S11| > 1` for a lossless short) — use
  `compute_coaxial_line_reflection()` (validated coax-line method).
- `minimize_s11_at_freq()` (time-gating heuristic biased for short-round-trip
  antennas, issue #72) — use `minimize_s11_at_freq_wave_decomp` +
  `Simulation.forward(port_s11_freqs=...)`.
- (Matching the existing v2.0 removal notices on `pec_faces=` and
  `set_periodic_axes()`.)

### Added — AD-memory planning explainability (PR #231; diagnostic/planning-only, no numerics-path change)

- `Simulation.explain_ad_memory(...)` decomposes the selected AD-memory estimate
  into named contributors (field tape, segment-boundary carries, CPML/material,
  NTFF) with a component-sum invariant. New public types `ADMemoryComponent` and
  `ADMemoryExplainabilityReport` (exported from `rfx`).
- Evidence-class labels on AD-memory artifacts (`static_estimate` /
  `calibrated_conservative_plan` / `static_ad_explainability`) so a planning
  estimate is never confused with profiler evidence or a bounded certificate.

### Changed — AD-memory planning (PR #231)

- Checkpoint knobs separated: `checkpoint_every` (non-uniform scan-of-scan chunk
  length) vs `checkpoint_segments` (uniform segmented-scan count; must divide
  `n_steps`; mutually exclusive).
- Conservative `AD_MEMORY_FIT_SAFETY_FACTOR` (1.30) applied before the
  full-AD / segmented fit flags; `design_mask` is recorded but does NOT reduce
  the estimate until masked-state memory has observed calibration. Strict input
  validation, strict-JSON (`allow_nan=False`) serialization, and MB-aware
  formatting (sub-10 MB no longer rendered as `0.00 GB`).

### Added — AD compiled-memory certificate, saved-residual diagnostics, Pareto + checkify tooling (diagnostic/planning-only, no numerics-path change)

- `Simulation.ad_memory_preflight(...)` composes the static AD-memory planner,
  explainability, and mesh-intelligence reports (plus an optional saved-residual
  diagnostic) into one `ADMemoryPreflightReport` with actionable
  `ADMemoryActionHint`s. Does not run FDTD.
- `Simulation.ad_memory_compiled_certificate(...)` reads a caller-supplied
  compiled executable's `Compiled.memory_analysis()` once and fails closed into
  an `ADCompiledMemoryCertificate` bounded to one exact scope. The verdict is
  estimate-framed (`compiler_estimate_within_budget` /
  `compiler_estimate_exceeds_budget`, boolean `estimate_within_budget`): it is a
  JAX compiler **estimate**, not a runtime peak-memory guarantee — it excludes
  allocator fragmentation/scratch, and the fit recommendation reports the
  estimate's utilization of the target budget.
- AD saved-residual introspection: `inspect_ad_saved_residuals`,
  `diagnose_ad_saved_residuals`, `parse_saved_residual_line` parse JAX's
  saved-residual output into JSON artifacts (`ADResidualInspection`,
  `ADSavedResidualDiagnosticReport`, …). Read-only; not a runtime profile.
- Multi-objective sweep tooling: `pareto_front`, `pareto_mask`,
  `weighted_scalarization`, `epsilon_constraint_mask`,
  `select_epsilon_constrained` (+ `SweepResult.pareto_front`) — optimizer-agnostic
  numpy utilities returning JSON-serializable Pareto artifacts. `atol` is a
  strict-improvement tolerance (a strict partial order: a larger `atol` retains
  more points and never empties a non-empty front).
- Opt-in JAX invariant checks: `checkify_invariants` with `check_finite`,
  `check_positive`, `check_bounds`, `check_courant_number` wrap
  `jax.experimental.checkify` so RF/design invariants survive jit/grad/vmap/scan.

### Changed — `maximize_directivity` objective defaults (behaviour change)

- `maximize_directivity(...)` now defaults to **`log_ratio=True`** — the full,
  sign-correct quotient gradient `U'/U - P'/P` — instead of the legacy
  `-U/stop_gradient(P)` mode, which is wrong-sign for any degree of freedom that
  changes total radiated power (PEC/conductor topology, lossy/σ, magnitude-only
  dielectric reshape; GitHub #129). Pass `log_ratio=False` for the old behaviour.
  The loss is now `-(log U - log P)` (positive below ~11 dBi), not the old
  fixed-negative ratio.
- The directivity denominator `P_rad` is now integrated over the **full sphere**
  (matching `farfield.directivity()` / `antenna._total_radiated_power`) rather
  than the upper hemisphere, so the optimized quantity is the true directivity;
  the hemisphere-only integral inflated it (~+3 dB) for any radiator with back
  radiation. The shipped T-MTT-paper beam-steering example is unaffected (it builds
  its own full-sphere `4π U/P_rad` objective and never called this function).

## [1.6.6] - 2026-06-24

Maintenance release: a behaviour-preserving internal refactor (extract the
waveguide mode solver into its own module — byte-identical, GPU-suite-confirmed)
plus repo hygiene (remove dangling internal-doc references from shipped code and
add a CI guard). **No user-visible behaviour or public-API change.** Per-release
GPU gate green: `pytest -m gpu` on the release commit = 187 passed / 62 skipped /
2 xfailed (VESSL gpu-rtx4090).

### Internal — refactor + repo hygiene (no user-visible behaviour change; PRs #218, #219)

- Extracted the rectangular-waveguide transverse mode solver and mode-profile
  linear algebra (10 pure-NumPy helpers) out of the 3364-line
  `rfx/sources/waveguide_port.py` into a new sibling module
  `rfx/sources/_waveguide_modes.py`, re-imported so every existing import path
  (`rfx.sources.waveguide_port.*`, the `rfx/eigenmode.py` private imports, the
  public re-exports) is unchanged (`waveguide_port.py` 3364 → 3090 LOC). A
  verbatim, behaviour-preserving move: the helpers' outputs are byte-identical
  pre/post (verified by output digest on both `main` and the branch), the
  `jax.grad` S-parameter tape is unaffected, and the GPU suite is unchanged
  (187 passed / 62 skipped / 2 xfailed). A new contract test
  (`tests/test_waveguide_modes_extraction_contract.py`) pins the re-export
  surface and the pure-NumPy (no-import-cycle) invariant. (PR #219)
- Removed 23 dangling references to gitignored internal docs from
  shipped code and examples — public clones do not contain those paths — and
  repointed the two with public equivalents to `docs/agent/recipe-*.mdx`. Added a
  CI guard (`.github/workflows/lint.yml` `agent-docs-hygiene`) so the class cannot
  regress. Docstring / comment / warning-message text only; no behaviour change.
  (PR #218)

## [1.6.5] - 2026-06-19

Highlights: a validation-framework **reframe** — the `broad_e5_passed`
port-external-reference verdict now means magnitude envelope + an (approximately)
convention-free phase witness + an AD-vs-FD differentiability moat + a live-physics
anchor + committed-artifact enforcement (it was a magnitude-only checkmark) — plus
machine-readable per-port physics-set validation ceilings, several
documentation-honesty corrections, a public-docs surface narrowing, and MSL /
Floquet / non-uniform / distributed test hardening. This is mostly validation rigor
and honesty; the only user-visible runtime change is a per-port reported-Z0 sign
normalization (S-parameter-invariant).

### Changed — port-external-reference validation reframe (T0–T2.5; PRs #184, #190, #186, #187, #188, #189)

- `scripts/diagnostics/check_port_external_references.py`'s `broad_e5_passed`
  verdict now requires, beyond the magnitude envelope: a documented numeric
  breadth floor (≥4 cases, ≥2 mesh, ≥2 geometry/eps, a freq-span ratio, all cases
  pass) enforced for **every** family (was waveguide-only); an approximately
  convention-free TE10 propagation-phase witness (`tests/test_waveguide_phase_gate.py`);
  an **AD-vs-FD differentiability gate wired into the verdict** (a family whose
  extractor is numpy / not-traceable — e.g. coaxial — cannot pass); a live-physics
  anchor that runs a real `compute_waveguide_s_matrix` PEC-short / empty-guide check
  rather than only replaying a frozen JSON; physics-derived (measured-envelope)
  tolerances; and git-committed-artifact enforcement (`--require-committed`) so
  evidence living only in gitignored `.omx/` no longer counts. `missing_evidence`
  now gates the verdict. (T2.4 note: the planned `C·(k·dx)²` dispersion-tolerance
  model was falsified by the committed data and replaced with a measured envelope —
  a stop-and-redesign, not a tweak.)

### Added — per-port physics-set target ceilings + usage rules (PR #191)

- The port-external manifest and auditor now declare, per family, a
  machine-readable `target_ceiling` (the validation ceiling the port can physically
  reach) and `usage_rule`, from a controlled vocabulary. broad-E5 is **not** a
  universal goal: `rectangular_waveguide_port` = broad-E5 (achieved);
  `microstrip_line_port` = broad-E5 matched-regime only; `coaxial_port` = broad-E5
  pending a differentiable API; lumped/wire = E4 natural ceiling (single-cell feeds
  have no transmission-line oracle — "validated to ceiling", not a failure);
  `floquet_port` = broadside structural-partial; generalized-planar = unimplemented.
  Descriptive context emitted alongside the verdict — it does **not** change the
  pass/block gate logic.

### Changed — public documentation surface narrowed (PR #198)

- Public `/rfx/` docs were narrowed to maintained workflows + bounded support
  envelopes: the route inventory was trimmed, generated-API and agent-deploy-sync
  surfaces removed, and public wording rewritten around documented evidence
  envelopes (temporary surfaces such as SBP-SAT subgridding stay out of user docs).
  No library behaviour change.

### Fixed — documentation honesty (T0; PRs #192, #193)

- Corrected a stale claim that the coaxial family was *"the current validated"*
  method and *"the only family currently passing the clean-checkout port
  external-reference audit"* — true only before the rectangular-waveguide broad-E5
  evidence was committed (PR #181, v1.6.4). Coaxial evidence still lives in
  gitignored `.omx/`, so the auditor reports `coaxial_port` BLOCKED and
  `rectangular_waveguide_port` is the single passing family
  (`coaxial_port` → `broad_e5_demonstrated_evidence_uncommitted` across README,
  support matrix, port-selection guide, evidence-rule doc, manifest, CHANGELOG, and
  the reference-lane doc).
- The MSL thru-line openEMS smoke comparator
  (`compare_msl_thru_openems_reference.py`) no longer reports a bare `passed` when
  its |S11| channel is non-discriminating (on a matched line the reference |S11| ≈
  the tolerance, so a degenerate output would have "passed"); it now flags the S11
  channel informational and rests on transmission. Added a committed
  estimator-level test for `rfx.harminv` (synthetic known-frequency recovery,
  float32 robustness), and corrected the cv05 metric label (a Harminv-vs-Harminv
  resonance-frequency agreement, not an S11-vs-S11 match).

### Fixed — microstrip-line reported characteristic impedance sign (issue #140, PR #194)

- `compute_msl_s_matrix` now reports a positive `Re(Z0)` on **both** ports. A `-x`
  port previously reported a negative Z0 (it inherited the sign of the
  direction-aware closed-Ampère loop current), which also false-fired the |Z0|
  honesty guard at ~228% deviation. This is **S-parameter-invariant** — the reported
  Z0 never enters S11/S21 (those use the static analytic Hammerstad-Jensen Z0); the
  genuine ~20–27% Yee-staircase Z0 warning correctly remains. A new `@slow`
  thru-line test locks |Z0| length-invariance + the positive-sign behaviour. The
  earlier PR-#134 alarm (non-physical Z0 corrupting S-params, runaway passivity) was
  verified-and-refuted; **issue #140 closed**.

### Added — validation test coverage (PRs #195, #196)

- Floquet: an extractor-level AD-vs-FD **agreement** test for
  `compute_floquet_s_params` (the differentiability moat — `jax.grad` agrees with
  central finite-difference to <1e-2 at a fixed step; previously only a finiteness
  smoke existed).
- Non-uniform mesh: an analytic-gated NonUniformGrid accuracy test against a
  **graded-axis-dependent** mode — an air PEC cavity TM111 resonance (p=1, whose
  closed-form frequency moves with the graded *z* extent, unlike the existing
  `test_stage1_nu_physics_gate` TM110 p=0 gate, which is z-independent) reproduced to
  ~2.7% on a genuinely graded mesh. This gates the graded axis against a number it
  actually changes.

### Fixed — distributed tests on a single-GPU pod (issue #162, PR #197)

- The multi-GPU `tests/test_distributed.py` tests are now device-count-adaptive
  (shard across `min(4, jax.device_count())`) and skip cleanly when <2 devices are
  present, instead of failing a hardcoded `len(devices)==4` assert on a single-GPU
  pod (where the host-device-count sentinel does not add virtual devices). The
  distributed runner is verified equivalent to single-device by the committed tests
  (rel-err ≤1e-3) — this was test brittleness, not a runner defect. The GPU suite
  goes green because the multi-device tests now SKIP cleanly on the single-GPU pod;
  reliable multi-device CI coverage is environment-gated (a known follow-up — needs
  an isolated pytest lane). **issue #162 closed**.

## [1.6.4] - 2026-06-16

Highlights: the rectangular-waveguide-port **broad-E5 close** (committed
analytic-Airy band envelopes + an rfx-vs-Palace-FEM external comparison, with the
port-external-reference audit GREEN for `rectangular_waveguide_port` on a clean
checkout) and removal of the orphaned legacy 3-probe MSL extractor — on top of the
accumulated correctness, preflight, AD-tape, and validation-lane work since 1.6.3.

### Added — rectangular waveguide port broad-E5 evidence, committed (PR #181, 2026-06-16)

- `compute_waveguide_s_matrix(normalize='flux')` broad-E5 evidence now survives a
  clean checkout: five WR-band (WR-28/62/15/340/10, eps_r 2 & 4) analytic-Airy flux
  envelopes (20/20 cases, max |S| diff ≤ 0.0414) committed under
  `tests/fixtures/waveguide_broad_e5/`, plus an rfx-vs-Palace-FEM broad-E4 external
  comparison across the empty / PEC-short / dielectric-slab geometry axis (max |S|
  diff 0.0707, gate 0.10). Previously this evidence lived only in gitignored
  `.omx/` outputs, so `scripts/diagnostics/check_port_external_references.py`
  reported the family `blocked` on a clean checkout while the manifest claimed
  `broad_e5_passed`; the auditor now reports `rectangular_waveguide_port` passed.
  New gate `tests/test_waveguide_broad_e5_envelope_gates.py` re-derives both
  verdicts from the committed fixtures and mirrors the auditor's broad-E5/E4
  acceptance. R5 note: coarse Meep (res 3/4) gives a non-physical PEC-short
  |S11|>1, so the converged Palace high-order FEM reference is used for that
  geometry; rfx itself is exact (|S11|=1.0000).

### Removed — orphaned legacy 3-probe MSL extractor (2026-06-15)

- Deleted the pre-issue-#80 closed-form 3-probe MSL de-embedding helpers
  from `rfx/sources/msl_port.py`: `_solve_3probe`, `msl_forward_amplitude`,
  `compute_s21`, and the unused `_integrate_v` / `_integrate_i` line
  integrals.  They had **zero callers in `rfx/`** — the production MSL
  S-matrix path uses the closed Ampère-loop current (`msl_loop_current`,
  retained) plus the SVD N-probe wave decomposition (`extract_msl_nprobe`)
  — and were only kept alive by one unit test
  (`tests/test_msl_port.py::test_compute_s21_round_trip`), removed with its
  imports.  None were exported (no `__all__`; absent from top-level `rfx`),
  so the public surface and the api-reference inventory are unchanged.
  Closes architect-review item NEW-1.

### Fixed — normalize='flux' waveguide S-matrix joins the AD tape (issue #148, 2026-06-12)

- `extract_waveguide_s_matrix_flux` is now jnp-native end to end: the
  `np.array(flux_spectrum(...))` concretizations and the in-place numpy
  S-matrix assembly are gone, so
  `compute_waveguide_s_matrix(normalize='flux', eps_override=<traced>)`
  works under `jax.grad` (previously: `TracerArrayConversionError`) —
  design loops can optimize directly through the production-recommended
  power-flux extraction instead of the normalize=False-then-validate
  workaround.
- The rewrite adds double-where guards at the two genuine gradient
  singularities (sqrt of a zero power ratio at a perfect match/null,
  angle of a zero modal ratio); primal values are preserved exactly.
- Forward regression: S-matrix unchanged vs the numpy path within the
  float-reassociation envelope (measured max|diff| 1.1e-7 on the WR-90
  fixture). New CI gates in `tests/test_waveguide_flux_ad.py`
  (composition-level grad finite + central-FD agreement ≤5% + forward
  no-op-override equivalence); support matrix `ad_evidence` updated.

### Fixed — MSL N-probe extractor NaN gradient at tiny field scales (2026-06-12)

- `extract_msl_nprobe`'s β-refinement (`_estimate_beta`) produced `nan`
  gradients when the plane-integrated probe voltages were very small
  (|V| ~ 1e-14, measured on the density-PEC/Kottke forward path): the
  float32 residual curve over the β scan went numerically flat, the
  parabolic second-difference collapsed below its 1e-20 guard, and the
  **single-where** division guard leaked `0 * nan = nan` through the
  backward pass — the exact trap class the module's `_solve_q`
  custom-JVP comment documents, reintroduced by the lstsq rewrite.
  Forward values were always finite (the failure was invisible to
  value-level checks and to unit-scale AD tests — composition-level
  only). Fixed with the double-where idiom plus scale-normalizing the
  β-estimate input (`v/max|v|`; α/γ/Z0 keep absolute scale via the raw
  final lstsq). Found by the msl_stub G2 re-run (VESSL 369367242390:
  Adam grad=nan from iter 0 while the 17-point brute scan stayed
  finite). Regression-locked by
  `test_nprobe_grad_finite_and_scale_invariant_at_tiny_v` (fails on the
  old code; locks finiteness at scale 1e-14 + scale-invariance + FD
  match).

### Fixed — cv03 flux-region congruence (issue #160, 2026-06-12)

- `examples/crossval/03_straight_waveguide_flux.py`: the rfx flux monitors
  are now bounded to the same `2*wg_width` region the Meep `FluxRegion`
  measures, instead of the full y-plane (UPML padding included). The
  full-plane `flux_in` additionally integrated the line source's radiation
  cone — power that physically exits through the transverse absorber before
  `flux_out` — so the self-transmission read 0.913 against the [0.95, 1.05]
  gate with **no flux-normalization bug present**. Measured matrix
  (resolution 10/15/20): full-plane 0.913 / 0.986 / 0.958 (non-monotonic,
  not a convergence curve); bounded 0.974 / 1.011 / 0.997 — passing at every
  resolution including the recipe mesh. Truncation witness: bounded
  resolution-10 T(f_peak) = 0.977 at 3x run length. Gate unchanged.
  Falsifier matrix: `scripts/diagnostics/cv03_flux/sweep_t_deficit.py`.
- Second comparator defect (same script, surfaced by the lane's first real
  Meep execution): the rfx integration time was slaved to Meep's
  `stop_when_fields_decayed` wall clock — when Meep stopped at t=200 the
  rfx flux DFT was truncated mid-tail and read T=1.155. rfx now runs a
  fixed 400 a/c0 units (measured band: 0.9736 at 1x, 0.9772 at 3x).
  `until_decay=1e-5` was tried and rejected for this geometry: the point
  stopper triggers at ~2200 steps while the eps=12 guide's slow tail is
  still carrying flux (T=0.745) — point-field decay is not a
  flux-convergence witness here (filed as issue #169).
- Gate statistic re-specified to the **central-band mean** T (fcen ±
  0.15·df), tolerances unchanged at 1.0 ± 0.05 and cross-diff < 0.05.
  Measured first (sweep matrix + lane runs 27393931821/27394439174): at
  the recipe mesh — 11.5 cells/λ_eff at freq_max, below the preflight's
  own ≥20 floor for flux extraction — rfx's per-bin T(f) carries the
  preflight-documented ±5-10% coarse-mesh ripple while Meep's curve is
  smooth, so the old single-bin gate sampled at Meep's peak bin landed
  in ripple valleys (0.902 at f=0.1510) even at resolutions where the
  band-energy transmission is clean (band-mean 0.966 / 1.005 / 0.989 at
  resolution 10/15/20). The band mean is the physically meaningful
  energy-transmission estimator; peak-bin values remain printed for
  information.

### Fixed — preflight 2D false positive + unit-adaptive warning text (issue #166, 2026-06-12)

- **`absorber_overlap` no longer false-trips on the collapsed z axis in 2D
  modes.** The preflight thickness mirror assumed an absorber on every
  non-PEC/PMC/periodic axis, but 2D grids collapse z to a single cell with
  no absorber at all (`Grid` sets `pad_z = 0` and strips z from
  `cpml_axes`) — so every 2D source/probe, necessarily at z=0, warned
  "near/inside UPML region" (cv03: one line per line-source point, 20 lines
  of spam per preflight). Real x/y overlap in 2D and all 3D behaviour are
  regression-locked unchanged.
- **Scale-sensitive preflight messages now pick units adaptively**
  (`_fmt_len` / `_fmt_freq`): the mesh-resolution and absorber-placement
  warnings printed fixed mm/GHz, rendering optical-scale setups as
  `dx=0.000mm`, `lo=0.0mm`, and `freq_max=74950.00GHz` — values that read
  like bugs while being correct (cv03: 100nm, 2µm, 74.95THz). Remaining
  RF-lane messages (NTFF, MSL, ports) keep mm/GHz, which is correct at
  their scale, and can migrate incrementally.
- New gates in `tests/test_preflight_structured_and_guards.py` (2D-z no
  false positive, 2D-x/y still fires, formatter units, optical-scale
  mesh-warning text).

### Fixed — waveguide-port default source spectrum (issue #150, 2026-06-12)

- **`f0=None` now defaults to the center of the requested DFT band** instead
  of the unrelated `freq_max / 2`. The old fallback could land at or below
  the port mode's cutoff (canonical WR-90 toy: 6 GHz < fc_TE10 = 6.56 GHz),
  launching an evanescent near-cutoff crawl whose extracted S-parameters were
  physically meaningless and **grew with `n_steps`** (max column power
  20 → 57 → 114 over 600 → 2400 steps on the recorded #150 toy; post-fix
  1.107, identical at 4800 and 9600 steps). Explicit-`f0` setups unchanged.
- **New preflight guards** `port_source_below_cutoff` and
  `port_freqs_below_cutoff`: the resolved source center or any requested
  measurement bin at/below the excited mode's cutoff is now flagged loudly
  (below-cutoff bins also NaN gradients under `jax.grad`).
- `examples/inverse_design/differentiable_s11_design.py` setup corrected
  (issue #149): ports moved clear of the CPML, measurement band kept inside
  the TE20 contamination bound, preflight now runs visibly and aborts on
  issues. AD↔FD relative error after the cleanup: 2.8e-4.
- New gates: `tests/test_waveguide_port_spectrum_guard.py` (preflight codes,
  f0-omitted empty-guide transmission |S21|≈1, and the #150 toy's
  column-power growth signature locked at the measured envelope).

### Current main status (2026-06-10)

- **Recommended public lane remains uniform Cartesian Yee RF/FDTD.**
  Non-uniform mesh, distributed execution, Floquet/Bloch, guarded
  subgridding, and broad inverse-design workflows remain lane-scoped and must
  be described through their support/evidence envelopes.
- **All-port broad-E5 is still incomplete.**  The external-reference audit is
  intentionally blocked until lumped, wire, MSL, Floquet, generalized planar,
  and clean-checkout waveguide artifact tracking satisfy the manifest.  Do not
  turn one port-family promotion into a blanket S-parameter claim.

### Removed — dead multimode waveguide extractor (2026-06-11)

- Deleted the internal helper
  `rfx.sources.waveguide_port.extract_multimode_s_params_normalized`.  It
  was the would-be `normalize=True` multi-mode waveguide S-matrix extractor
  but was never wired into the public API: `compute_waveguide_s_matrix`
  raises for `normalize=True` with `n_modes > 1` (cross-mode channels hit a
  0/0 in the two-run normalization) and routes multi-mode work to
  `extract_multimode_s_matrix` or `extract_multimode_s_matrix_flux` instead.
  Verified zero callers across `rfx/ tests/ examples/ scripts/ docs/`
  (only its own definition plus two docstring cross-references, now
  repointed at `extract_waveguide_s_params_normalized`).  The function was
  not exported (no `__all__` entry, absent from `rfx/api/_sparams.py`
  imports), so the public surface is unchanged.

### Added — preflight, finite-result, and automation guards (2026-06-10)

- `Simulation.preflight()` and `preflight_sparameters()` now return coded
  `PreflightReport` / `PreflightIssue` records while preserving legacy
  list-of-string behaviour.  Automation can gate on `.errors`,
  `.warnings`, `.by_code(...)`, `.raise_for_failure()`, `.to_dict()`, and
  `.to_json()` instead of scraping warning text.
- `run()` now uses the consolidated preflight path with `skip_preflight=...`,
  while preserving hard failures for structurally impossible configurations
  such as UPML + refinement and Floquet + non-uniform z.
- `Result.assert_finite()`, run/forward non-finite warnings, S-matrix
  passivity guards, and optimizer NaN-gradient recovery now surface bad
  states before they silently contaminate inverse-design loops.  Sweeps run
  preflight once and avoid repeated per-case warning floods.
- Added PR/CI guard coverage for the preflight/guard suites and re-enabled the
  tree-wide ruff lint gate.

### Added — coaxial line reflection evidence envelope (2026-06-08)

- `Simulation.compute_coaxial_line_reflection(...)` is the coaxial
  transmission-line reflection path.  Its broad-E5 physics was *demonstrated*
  (analytic Γ envelope over short/open/matched plus resistive 25/100 Ω loads,
  two characteristic impedances and mesh-resolution cases, max |Γ| dev 0.037)
  plus an independent broad-E4 MEEP power-flux short/open comparison over
  4–12 GHz (max |S11| diff 0.063).  **The evidence artifacts live in gitignored
  `.omx/` and are not committed to the repo**, so
  `check_port_external_references.py` reports `coaxial_port` BLOCKED on a clean
  checkout; do not cite this path as `broad_e5_passed` until the artifacts are
  committed and the auditor returns PASSED.  (See the 2026-06-17 documentation
  honesty correction under [Unreleased].)
- `Simulation.compute_coaxial_s_matrix(...)` remains available for backward
  compatibility but is deprecated as the older single-plane V/I path; it is
  not the promoted coaxial claims surface.

### Added — waveguide S-matrix memory control (2026-06-09)

- `Simulation.compute_waveguide_s_matrix(checkpoint_segments=...)` now
  threads segmented checkpointing through the uniform waveguide extractors.
  Regression tests pin bit-identical forward S-matrices for
  `normalize=False`, `normalize=True`, and `normalize="flux"`, finite
  gradients through `eps_override`, rejection for non-divisor segment counts,
  and a loud `NotImplementedError` on non-uniform meshes.

### Fixed — public analysis and objective correctness (2026-06-08 to 2026-06-10)

- Finite-size `FluxMonitor` bookkeeping is regression-locked as
  machine-precision equivalent to summing the same full-plane integrand window
  in standing-wave-heavy fields.  The older "finite-size flux is less stable"
  caveat is superseded by a coverage distinction: finite monitors intentionally
  exclude cells outside their requested window.
- `maximize_directivity(..., log_ratio=True)` / the log-ratio directivity
  objective fixes the wrong-sign gradient for power-changing design variables
  by differentiating the full `log(U_target) - log(P_rad)` ratio instead of a
  partially stopped absolute-power proxy.
- The MSL S-parameter AD tests are restored to CPU CI, with checkpointed tape
  usage so the lane remains covered without requiring GPU-only memory budgets.

### Fixed — waveguide port extractor correctness (2026-04-22)

- **`_co_located_current_spectrum` sign flip.**  The H-derived DFT
  correction was `exp(-jω·dt/2)`; the correct sign from the leapfrog
  timing derivation is `exp(+jω·dt/2)`.  On a lossless empty WR-90 the
  mean `∠(Z_formula / Z_actual)` on a pure forward wave drops from
  −8° to −1°.  No public API change.
- **`_shift_modal_waves` direction-awareness.**  Added a
  `step_sign: int = 1` parameter (+1 for `+x/y/z` ports, −1 for
  `-x/y/z` ports).  Previously the shift formula silently applied the
  `+x` convention regardless of port direction, producing the wrong
  sign for negative-direction ports.  Two-run normalized S-matrices
  are unaffected (the shift cancels in the device/reference ratio),
  but any external caller of `extract_waveguide_port_waves` that
  captured the single-amplitude output for a negative-direction port
  now sees the physically correct sign.
- **`_compute_mode_impedance` below-cutoff sentinel.**  Returns
  `1e30` for TE / `0.0` for TM below cutoff, replacing `jnp.inf`.
  `inf × complex(r, 0)` generated a NaN in the imaginary component
  on most NumPy/JAX implementations and cascaded into NaN
  S-parameters on any multi-mode frequency sweep that straddled a
  higher-mode cutoff.  Regression-locked by
  `tests/test_waveguide_port_validation_battery.py::test_below_cutoff_z_mode_no_nan`.
- **`_compute_beta` Yee-discrete branch.**  Optional `dt, dx` kwargs;
  when both are positive the Yee 3-D dispersion relation is used
  instead of the analytic continuous form.  Now threaded through
  `_compute_mode_impedance`, `extract_waveguide_sparams`,
  `extract_waveguide_port_waves`, and `extract_waveguide_sparams_overlap`
  so Z and β stay internally consistent.

### Changed — defaults (2026-04-22)

- **BREAKING:** `Simulation.compute_waveguide_s_matrix()` now returns
  S-parameters referenced to each port's user-facing `x_position`
  (the plane passed to `add_waveguide_port`).  Previously the default
  was the internal `reference_x_m = x_position + ref_offset·dx`
  (three cells inward), which silently phase-shifted the returned
  complex S-matrix by `exp(-jβ·3·dx)` relative to the user's port
  plane.  Users who explicitly passed `reference_plane=` on the
  port entry see no change.  Magnitude (|S_ij|) is unaffected; the
  phase convention now matches what users get from Meep's
  `get_eigenmode_coefficients` at a monitor placed at the same
  absolute position, and what any analytic formula written against
  the port plane produces.
- **`Simulation(cpml_layers=8)` → `cpml_layers=16`.**  Waveguide-mode
  CPML back-reflection measured on an empty WR-90 scales as 11.7%
  (10 layers) → 4.2% (20) → 1.8% (40).  The previous default was
  tuned for free-space simulations and was inadequate for guided-
  mode absorption.  A parallel `kappa_max` sweep confirmed
  `kappa_max > 1` degrades guided absorption in the current CFS
  formulation, so `kappa_max = 1` is preserved.  Free-space
  simulations see a modest (but monotonic) improvement in peak
  CPML absorption from the thicker default.
- **CPML polynomial order 2 → 3** (`_cpml_profile(order=3)` default
  in `rfx/boundaries/cpml.py`).  Matches the Taflove & Hagness 3rd
  ed. §7.9 recommendation for guided-mode absorbers.

### Added

- **Preflight P2.8 — waveguide-port reference-plane sanity.**
  `Simulation.preflight()` now verifies each waveguide port's
  effective reference plane lies inside the domain, outside the
  CPML absorbing region, and does not intersect a geometry box.
  Raises `ValueError` for out-of-domain; emits `UserWarning` for
  CPML or device overlap with an actionable remediation message.
- **Validation battery** (`tests/test_waveguide_port_validation_battery.py`):
  nine tests locking physical-correctness invariants with Meep-class
  gates where achievable and explicitly-ratcheted gates where the
  extractor still has a known residual.  Supersedes the older loose
  `test_passivity_*` / `test_unitarity_*` gates in
  `tests/test_conservation_laws.py` (those remain as broad
  regression detectors with a loosened lower bound to reflect the
  real extractor accuracy ceiling, documented inline).
- **Two-port contract lock** (`tests/test_waveguide_twoport_contract_v1.py`):
  three tests fixing the v1 normalized two-port invariants (empty
  preservation, PEC-short strong reflection, reference-plane
  invariance on empty guide).
- **WR-90 crossval skeleton** (`examples/crossval/11_waveguide_port_wr90.py`):
  a diagnostic reporter against analytic Airy and (when present) a
  Meep reference JSON.  Not a regression gate — gates live in the
  battery above.
- **Diagnostic scripts** under `scripts/`:
  `waveguide_port_canonical_diagnostics.py` (before/after snapshot
  harness with `--json`), `isolate_extractor_vs_engine.py`
  (empty-guide V/I spillover diagnosis, scriptable CPML and
  kappa_max sweeps), and `slab_physical_diagnostics.py` (per-freq
  rfx vs analytic vs Meep with magnitude and phase breakdown).

### Known issues (carried from earlier sessions)

- `|S11|` at resonance nulls (e.g. dielectric-slab quarter-wave
  minimum) remains ~0.05–0.10 on the default grid; halving `dx`
  locally via `dx_profile=` cuts this by ~30%.  Meep at equivalent
  resolution shows a comparable ~0.05 floor, so this is a
  shared-FDTD discretization limit, not an rfx-specific bug.
- rfx vs Meep `∠S21` residual on the WR-90 crossval slab case
  (`examples/crossval/11_waveguide_port_wr90.py`) fits a linear
  `Δφ(rad) = slope·β + intercept` model to RMS 2.3° with
  slope ≈ −5.9 mm and intercept ≈ −57°
  (`scripts/phase_offset_beta_sweep.py`).  Applying this correction
  back to the slab rfx S21 reduces the RMS phase diff from 113° to
  2.3° — VERIFIED (`scripts/verify_phase_alignment.py`).

  Decomposition against physics:
  - `exp(−j(β_slab − β_empty)·L_slab)` (material-contrast phase that
    appears in two-run normalization through a dielectric slab):
    linear-in-β fit gives slope ≈ −1.95 mm, intercept ≈ −44°
    (range −56° to −69° over the band).
  - Measured: slope ≈ −5.87 mm, intercept ≈ −57°.
  - Physics explains ~1/3 of the slope and most of the intercept;
    a residual of **−3.9 mm slope + −13° intercept** remains
    unexplained.

  Experiment 1 (2026-04-22): rfx `dx` 1.0 mm → 0.5 mm, Meep unchanged.
  Result: slope −5.87 mm → −6.0 mm, intercept −57.3° → −58.2°
  (essentially identical). **Cell-snapping / Yee-discretization
  hypothesis FALSIFIED** — the residual does not scale with rfx mesh
  size.  Remaining candidates: (a) Meep's `get_eigenmode_coefficients`
  α⁺ is referenced to a different plane than rfx assumes (cell
  centre vs monitor plane); (b) implementation difference in how
  either code handles the E/H overlap at a material-discontinuity
  edge during the two-run device/reference pair.

  The same (slope, intercept) also does NOT transfer to the
  PEC-short case (`|S11|` RMS stays 104° → 103°), so the offset is
  slab-geometry-specific rather than a universal convention shift.
  Magnitude agreement (|S21|) remains within 3–5% across the band.
  Practical guidance: compare rfx per-geometry against analytic
  Airy (where rfx matches |S21| within ≈ 5% on the slab); do not
  expect bit-level phase agreement with an external Meep script
  that has its own monitor / source-pulse conventions.

### Do-not-repeat log (carry-over from diagnosis)

- Do **not** retune `kappa_max` above 1 in pursuit of better guided-
  mode absorption under the current CFS-CPML formulation — the
  effect is **negative** (sweep evidence 2026-04-22).  Use thicker
  CPML instead.
- Do **not** treat `max|Ez|` over the full simulation window as a
  source-directionality metric — it is dominated by CPML round-trip
  reflection and has led multiple sessions in a circle.  Use an
  early-time-windowed envelope; the regression-locked version lives
  in `test_source_directionality_early_time`.

---

## [1.6.3] - 2026-04-17

(reconstructed from commit log)

### Fixed

- **Periodic boundary + CPML allocation** (`#68`): `set_periodic_axes` was
  not honoured during CPML layer allocation, causing CPML to be placed on
  periodic faces.  Preflight now detects and rejects this configuration.
  (`fix(boundary): #68 honor set_periodic_axes in CPML allocation + preflight`)

### Added

- **`distributed=True` threaded through `optimize()` and
  `progressive_optimize()`** (`#69`): the `distributed` keyword introduced
  in v1.6.2 for `forward()` is now propagated to the higher-level
  optimisation entry points.
  (`feat(optimize): #69 thread distributed=True through optimize + progressive_optimize`)

---

## [1.6.2] - 2026-04-17

(reconstructed from commit log)

### Added

- **`Simulation.forward(distributed=True)` public API** (`#44`, Phase 3):
  opt-in multi-device execution via `distributed=True`.  Covers the full
  non-uniform runner: sharded grid metadata, ghost exchange, CPML on
  x-slabs, Debye/Lorentz ADE ordering contract, soft-PEC occupancy
  sharding, segmented remat + warmup + `design_mask` + `emit_ts`.
- **`progressive_optimize` multi-resolution orchestrator** (`#42`):
  `Simulation.progressive_optimize(...)` chains resolution levels with
  geometry transfer.  API demo added as crossval 08.
- **`design_mask` stop-gradient on non-design cells** (`#41`): cells
  outside the design region are hard-stopped so gradients cannot escape
  the design volume.
- **Non-uniform sentinel hardening** (`#45`): tracer-safe `dz_profile`,
  soft-PEC occupancy, and bit-identical CPML path verified against the
  uniform runner.

### Fixed

- **Multi-device grad NaN at rank-0 corners** (`#44` Phase 4): corner
  cells at rank-0 were not receiving a ghost exchange contribution,
  producing NaN gradients in distributed training runs.
- **`Simulation.__init__` host-coercion** (`#44`): closes NU sentinel #2 —
  non-uniform grid parameters are coerced to host arrays at construction
  time, preventing JIT-time shape errors.

---

## [1.6.1] - 2026-04-16

(reconstructed from commit log)

### Added

- **Preflight auto-run before `forward()` / `optimize()` /
  `topology_optimize()`** (`#66`): preflight is now invoked automatically
  by all three execution entry points; pass `skip_preflight=True` to
  suppress for benchmarking.
- **`optimize()` routed through `sim.forward()`** (`#64`): optimizer now
  uses the single differentiable forward path, removing a separate
  code branch and unifying the differentiable-path surface.
- **Simulation-time breakdown utility** (`#58`): `Simulation.profile()`
  returns a per-phase timing breakdown (CPML init, Yee loop, probe
  accumulation, post-processing).
- **Patch antenna ground-plane size sweep** (`#59`): parametric test
  verifying that ground-plane size does not affect resonance frequency
  within the validated range.

### Fixed

- **Preflight: PEC inside CPML region** (`#61`): raises `ValueError` when
  any PEC geometry box overlaps the CPML absorbing region.
- **Preflight: Taflove dispersion check** replaces the earlier ratio
  heuristic with the exact Yee dispersion criterion from Taflove &
  Hagness Ch. 4.
- **Preflight: probe-in-PEC check**; aspect-ratio threshold tightened to
  2.0:1.
- **Preflight: Courant asymmetry warning** for non-uniform grids with
  per-axis `ν` values.
- **Preflight: NU cell aspect-ratio warning** at > 2.5:1.
- **Decimated Harminv** fixes F3 post-processing OOM on fine-mesh
  convergence runs.

---

## [1.6.0] - 2026-04-16

(reconstructed from commit log)

### Added

- **Memory-efficient inverse design on non-uniform mesh** (`#35`, `#36`):
  segmented scan + remat path; `estimate_ad_memory()` gains
  `ad_segmented_gb` field (`#39`).
- **Non-uniform runner feature parity + inverse-design unblock** (`#34`):
  NU runner now supports all source/boundary types available in the
  uniform runner relevant to inverse design.
- **Per-cell `dx`/`dy` profile support** for non-uniform grids.
- **`n_warmup` stop-gradient split** (`#40`, `#56`): warmup steps are
  detached from the AD tape, preventing spurious gradients from the
  initial transient.
- **Streaming multi-frequency NTFF sweep** (`#43`, `#55`): a single
  forward pass accumulates DFT data at multiple frequencies without
  storing full time-series.
- **3D structure + far-field visualisation API** (`#38`, `#54`):
  `Simulation.visualize_structure()` and `visualize_far_field()`.
- **`minimize_s11_at_freq` objective** (`#50`, `#52`): single-frequency
  S11 proxy usable directly inside `forward()`.
- **2-port wire-port S-matrix with passive loads and direction** (`#34`
  area): `add_wire_port` supports two-port extraction with explicit
  termination impedance and `+`/`-` direction.

### Fixed

- **Physics-based resolution thresholds in preflight** (`#37`, `#53`):
  replaces heuristic cell-count thresholds with wavelength/skin-depth
  criteria.
- **Thin-PEC on non-uniform mesh** (`#48`, `#51`): rasterisation fix +
  preflight warning + mesh-aligned patch visualisation.
- **`excite=False` guards + `forward()` profile check + preflight**:
  sources with `excite=False` no longer contribute to the excitation
  sum used by normalisation.
- **`NameError` `base_materials` in differentiable forward path**.

---

Earlier releases (v1.0.0–v1.3.0) predate this changelog's version sections; see git tags.
