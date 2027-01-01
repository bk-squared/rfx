# rfx Known Limitations

> **Using an installed release?** This list is for the current `main`. The release has
> limits that `main` has since repaired: read the [list of 2.3.2](https://github.com/bk-squared/rfx/blob/docs/v2.3.x/docs/guides/known_limitations.md),
> which also gains the limits found after the release.

Defects and limits that a user can hit today, on the current `main`. This page
is the companion to the [support matrix](support_matrix.md): that page says what
is supported and within what limits, this one says what is known to be wrong or
unevidenced inside those limits.

Each subject has its own heading and a `Tracker:` line: issue/PR numbers, or
`none — accepted limitation (<reason>)` for a deliberate untracked limit.

Each entry gives the symptom you would see, the mechanism in one line, what to do
about it now, and the tracking issue. **The issue is the evidence**: measured
numbers, the fixture they came from, and the commit they were measured on live
there, not here. An entry disappears from this page when its defect is fixed and
a committed test pins the fix, not when someone believes it is better. An entry
whose wrong result is now refused, with a committed test pinning the refusal,
moves to the **Refused inputs** table of the [support matrix](support_matrix.md)
and leaves this page.

Nothing here is a substitute for the repo's standing rule: a warning's absence is
not an accuracy guarantee, and a preflight pass is not a convergence study.

## General constraints

### A traced port waveform leaves the drive end unknown

Tracker: none — accepted limitation (warns at default: tests/contracts/test_traced_port_waveform.py::test_traced_settling_reason)

`jax.grad`, `jax.jvp`, `jax.vjp` and `jax.jit` can trace these fields of
`waveform=` through `forward()`: `amplitude`, `f0` and `bandwidth` of
`GaussianPulse` and `ModulatedGaussian`, and the fields of a JAX-compatible
callable, such as delay and phase. Keep `cutoff` concrete: its lower limit is
not checked for a traced value. This is tested on one device for lumped and
wire ports on uniform and graded meshes and for a coaxial port on a uniform
mesh. Use field probes for gradients. The stored port time records stop
gradients, and S of a linear structure does not depend on the amplitude.
On a graded mesh keep `n_warmup=0`: the derivative leaves out whatever is
injected during the warm-up.

The settling witness warns once and names the first traced waveform in
`result.settling_witness["reason"]`, for a source of any kind. It cannot tell
when injection ends.
Wire-port `forward(ringdown=...)` refuses the drive because it must verify
that the source is off throughout the identification window. Repeat the
solve with concrete waveform values to judge settling or complete ring-down.

### The settling check of a record that passes can take several seconds

Tracker: #2044

Where the fit's plan thins no window although a factor would fit (windows of about 350 to 2260 samples), the check
reads a thinned window first. That reading stands when it fails, or when the late-echo rule refuses the record anyway;
otherwise the full windows decide. After a 3840-step dielectric slab run whose record is too short to judge, that takes
0.3 to 0.6 s instead of 17 s on one core. A record that passes still costs the full fit of both windows: about 10 s in
total for windows of about 2000 samples on one core of a desktop computer.

### A `ModulatedGaussian` on a soft source leaves a static field that falsifies spectra

Tracker: #1668

`add_source` and `add_polarized_source` with any waveform whose time integral is not zero leave a field that never decays.
DFT planes, flux, far field and probe spectra are then off, and a longer run does not help. The settling check counts the
part that is missing for each probe. It does not count it for a DFT plane, a flux monitor or a far-field box: a static field falls
off faster than the wave, so a far probe can read "pass" while a plane near the source is off. A run with such an output warns when a pulse that has
ended leaves more than 1 % close to its source, and gives that share, from the pulse alone. In a resonant structure a plane can
be off by more than that share, and by more than 1 % without the warning. Put a probe where the plane is to have it judged.
In an empty box, 18 mm from the source and at half the centre frequency of 3 GHz, a plane was off by 0.1 % at bandwidth 0.35,
9 % at the default 0.5 and 19 % at 0.6. Use `GaussianPulse` with `f0*bandwidth` = 1.41 times the band centre, or a bandwidth of at
most 0.35. A circular source (`"rhcp"`, `"lhcp"` or complex weights) refuses a `GaussianPulse` and has the bandwidth 0.5 by
default: give it a `ModulatedGaussian` of at most 0.35. Ports are not affected.

### A strong probe can hide a weak one from the settling check at single frequencies

Tracker: #2030

Of two probes of one field component the check leaves out, at each frequency, the one below 1 % of the other, wherever they
stand. A probe left out at every frequency that does not pass alone makes the check read "undetermined" by name. A probe left
out at only some of the frequencies is not named, and "pass" then says nothing about its part at those frequencies. Look at
`settling_witness["dropped_per_bin"]`, or judge the weak part in a run with its probe alone. In single precision a probe left out
at every frequency that peaks below 0.03 % of the strongest one is not told from rounding, so the check reads "undetermined" and
names it at any record length, also where it holds only rounding or has settled. Where the component is zero by symmetry, record its
cell with `add_vector_probe`: the check then sees that it is rounding. Otherwise judge that part in a run with its probe alone or
in double precision, or remove the probe if nothing is read there. In a run that reads only S-parameters, a probe left
out in this way does not withdraw the verdict of the ports. A probe that fails, or whose record cannot be fitted, still does: remove
it if nothing is read there.

### Traced full-tensor CPU builds on older jaxlib issue pieces serially

Tracker: #2095

On a CPU with jaxlib before 0.11.1, `forward(subpixel_smoothing="full_tensor")` with traced geometry
solves its 3 x 3 matrices in pieces of 1,024 to 4,096, one after another. A larger call would hand its parts to the
threads that run it, and several such calls at once could wait for each other forever. The tensors agree
with those of one large call to rounding. So does their derivative, except at a few nodes, where it can jump as it does
for a one-step change of a radius. On 10 threads such a build takes three to four times as long with its derivative:
4.5 instead of 1.3 s at 275,000 nodes.

A `jax.vmap` around the build multiplies the size of a piece, so a batch of builds can still stop. Set `PJRT_NPROC` to
a number larger than the CPU count before JAX starts, which makes that less likely, or run the builds one by one.
jaxlib 0.11.1 and later has neither the fault nor the cost. In a fresh environment, pip selects it on Python 3.12 or
newer, and 0.10.2 on Python 3.11. An rfx upgrade can leave jaxlib at 0.10.2 even on Python 3.12.

### One Python process that compiles many distinct grids can abort inside the JAX compiler on Linux hosts with the default vm.max_map_count

Tracker: none — accepted limitation (warns at default: tests/contracts/test_map_count_warning.py::test_public_run_warns_once)

The process can die with a segmentation fault or abort inside `backend_compile_and_load` (JAX's compiler),
with no Python error and memory to spare. No wrong number is returned; unsaved results are lost.
This was measured at about 151 distinct grid shapes compiled in one Python process at the Linux default
limit of 65,530, for example a mesh or domain-size sweep in one notebook or script.
Each new grid shape compiles new programs and JAX keeps them mapped. Reusing the same grid shape is
expected not to add to the mapping count; not measured.

Check the limit with `cat /proc/sys/vm/max_map_count` or `sysctl vm.max_map_count`; 65530 is the default
on many distributions. Raise it with `sudo sysctl -w vm.max_map_count=262144`; to persist it, put
`vm.max_map_count = 262144` in a file under `/etc/sysctl.d/`.
Alternatively, inside the sweep call `jax.clear_caches()` and `gc.collect()` every few tens of grid
shapes. The measured mapping count stayed below 23,000 when cleared every 50 shapes; later calls recompile.
rfx warns once per process (`MapCountWarning`) when the limit is below 262,144 on Linux.
This limitation was measured on Linux. macOS, Windows and GPU backends were not measured.

### Lumped S on uniform and graded meshes

Tracker: #1373

For lumped ports without subgridding, `run()` returns the full S matrix on 50 bins
from `freq_max / 10` through `freq_max` by default, on one or several devices.
The two meshes round the default bins slightly differently. Pass the same
`s_param_freqs` to compare exactly the same frequencies. A model with just
one port reuses its main record if that port is driven. Otherwise the scan
adds one solve per port, including a lone passive port. Each solve drives just its selected port and keeps all
terminations. A port declared with `excite=False` ignores its waveform even
in that scan. Its column uses `GaussianPulse(f0=freq_max / 2, bandwidth=0.8)`.

The main fields, probes and V/I time records keep the declared drives.
`compute_s_params=False` skips the S calculation and retains those records.
With a plain source beside lumped ports, the default warns and returns
`s_params=None`. An explicit S request refuses that combination.
`add_port(impedance=0)` is invalid at declaration. Use `add_source()` for
a plain source. Periodic axes are supported on one device only.
→ [#1373](https://github.com/bk-squared/rfx/issues/1373)

### Which columns forward() measures

Tracker: #3271

`forward()` needs `port_s11_freqs` for lumped S. On one device, on either
mesh, `forward()` without ringdown drives each port of a multi-port set in
turn, including passive ports, and returns every column, wires first. On a
uniform mesh N ports take N solves when one port is driven and N + 1
otherwise; a gradient of S keeps the records of N solves, also when the
objective reads one entry. `estimate_ad_memory()` counts one solve and names
the size for all ports. To pay for one solve only, replace the other
terminations by resistors: `add_lumped_rlc(R=Z0)` for a port on one cell, and
for a wire port one resistor on each of its m live edges, `R = Z0 / m` on a
uniform mesh. One resistor of Z0 on a single edge of a longer gap is another
structure, and S11 differs by up to 1.2. Graded `forward()` does the same
on several devices. Uniform `forward(distributed=True)` uses one record:
it requires exactly one driven port and leaves the other columns NaN.
S with a Kerr material is refused by `forward()` and `run()`: it would depend
on the drive amplitude.
A single passive port has no driven record and an explicit
`forward()` S request is refused on both meshes. `run()` gives the S11 of a
single passive lumped port and refuses that of a single passive wire port.

With lumped and wire ports in one model, `run()` on a uniform mesh refuses to
form S; `forward()` returns every column there. On a graded mesh both calls do.

Graded scans also accept mixed wire and lumped ports, with wires first.
The uniform scan of `run()` requires a single family. Uniform multi-device runs still
refuse passive wire ports. A single passive wire on one device or on
several graded slabs gives a warning and no S by default. Requesting S
explicitly requires a drive for that wire.

### Several excited ports in a single S record

Tracker: none — accepted limitation (refused at default: tests/contracts/test_lumped_wire_s_isolated_drives.py::test_several_excited_ports_on_several_devices_refused_before_step)

Before 2.0.0rc1, graded run()/forward() and uniform forward() could return
mixed S-parameters from one record with several excited lumped or wire ports.
Each reported entry b_j/a_k was the sum, over every driven port m, of S_jm
times its incident amplitude a_m divided by the incident amplitude a_k.
Measured on a 50 Ω two-port through line driven at both ports by the same pulse:
every reported entry had magnitude 1.00 ± 0.01 across the band, because the
reported S11 was S11 + S12. At the line's match frequency, where S11 is -48 dB,
the reported S11 was 0 dB: an error of 100 % of max |S|.

One-record extraction now requires an isolated drive. For a full lumped
matrix use `run()`, or `forward()` on one device, which solve each column
separately when there are several ports. Ringdown still needs one isolated drive in the main record.

### A partly metal cell (metal density between 0 and 1) is an artificial loss

Tracker: none — accepted limitation (warns at default: tests/unit/autodiff/test_topology_endpoint_materials.py::test_a_design_that_is_partly_metal_is_named)

At a metal density strictly between 0 and 1, the default occupancy model scales the field on an edge every step by a
weight. (`pec_occupancy_model="kottke"` uses a high permittivity without loss instead.) The weight is the product of
the parts that the cells around the edge leave free, and acts as a conductivity -eps0 ln(weight)/dt, so the loss grows as
the mesh is refined: in a 12 GHz PEC cavity a 2 x 2 mm post at metal density 0.01 lowers the mode Q from above 1e10 to 73
with 1 mm cells and to 36 with 0.5 mm cells. A density between 0 and 1 is a path for an optimizer, not a structure.

It comes from `topology_optimize` with PEC as one of its two materials, or from an array given as
`pec_occupancy_override` or `design_occupancy_override`. `topology_optimize` warns when the design it returns holds such
cells, of a density between 0.0001 and 0.9999, and gives their number; it is silent where the call is traced. Go on with a
larger beta, set each cell to 0 or 1, and check that design with `forward(pec_occupancy_override=...)`. An array that you
pass is not checked. A PEC body declared with `add(..., material="pec")` or a PEC sheet is always 0 or 1.

A source on a partly metal edge is scaled by the same weight on every path. With `pec_occupancy_override` the cells around
the edges of ports, lumped RLC elements and surface-impedance sheets stay free of this metal, and a warning names them. A
design box over such an element can be refused, and `topology_optimize` refuses a model with a surface-impedance sheet.

### Lossy Box film area on a traced mesh is checked only on a concrete grid

Tracker: none — accepted limitation (refused at default: tests/contracts/test_film_drawn_size.py::test_t1_box_area_strict_refusal_and_declared_warning)

Box DC films retain their fold on traced coordinates; the area comparison runs on the concrete realized grid in
preflight, and with traced widths on `nominal_profiles`. Its drawn rectangle is clipped to the sampled tangential extent, including absorber padding (one period
on periodic axes). Non-Box films retain their existing admission rule. Surface-impedance sheets use the same
`sheet_effective_size` check and solved-edge model as PEC sheets.

### A resistive film acts about 0.4 cell longer than drawn at each edge where its current ends

Tracker: none — accepted limitation (refused at default: tests/contracts/test_edge_offset_rule.py::test_a_resistive_patch_is_reported_at_its_solved_size)

Where the current of a resistive film (`add_thin_conductor` below 1e6 S/m) ends at an edge, as on a resistive patch, a film
of low sheet resistance acts longer than drawn, as a metal sheet does. A square film of 6 mm, one per 10 mm period, on 2 mm of relative permittivity 3
over a metal plate, with its edges on mesh lines, was solved at normal incidence. At 10 and 35 ohm per square its
reflection dip near 11.5 GHz reads 6.9 and 6.6 % low with 12 cells across, 3.6 and 3.5 % with 24, and 1.8 % with 48,
against the value extrapolated to zero cell size. That is 0.42 cell at each edge. At 100 ohm per square the dip is
another, flatter one, and no offset was drawn from it. On long strips, which have no corners, the edge lies 0.34 to 0.36
cell out at 10 and 35 ohm per square.
The size check now judges a Box film that nothing joins by its solved size, and `run()` refuses one that is more than
1 % off. `edge_aware_profiles(..., equal_normal_cells=True)` builds a mesh that solves it at its drawn size. The check
uses this rule up to 35 ohm per square with cells up to 1/30 of the free-space wavelength.

Beyond that range the reports give the size the film covers, but where its current ends the film is still solved longer.
How much depends on s = 2π (R / 377 Ω) (h / λ) (e1 + e2), with R the sheet resistance, h the cell, λ the free-space
wavelength, and e1 and e2 the relative permittivities on the two sides. With square cells each such edge lies 0.33 to 0.36
cell out up to s = 0.1, about 0.30 at s = 0.4 and 0.24 at s = 1.1. This was measured on strips at normal incidence, from
10 to 1000 ohm per square with cells up to 1/75 of the wavelength, in vacuum and on 0.8 mm of relative permittivity 3.9.
With mesh lines on its edges such a film is therefore about 0.7 cell too long, and its length is right to 1 % from about
70 cells on. The report says so. To solve it at its drawn size, put the last mesh line 0.35 cell inside each edge where the
current ends (`docs/public/model/conductors.mdx`, "Straight-edged resistive films"). A film that the current runs along
conducts over its drawn width when its edges lie on mesh lines.

### A curved lossy film's absorption still changes with the mesh at its rim

Tracker: #1958

A lossy film (`add_thin_conductor` below 1e6 S/m) is now placed where it is drawn (cell-centre footprint), and a film that
fills the whole cross-section converges at second order to the resistive-sheet closed form (absorbed fraction 4/9 at
377 Ω/sq, error 6e-4 / 1.5e-4 / 4.5e-5 at 1 / 0.5 / 0.25 mm). A finite curved film does not yet converge that way: a 377 Ω/sq
disc of radius 3 mm in a 40 × 15 × 30 mm metal cavity changed the cavity's decay rate by −1 % from 1 to 0.5 mm and by −16 %
from 0.5 to 0.25 mm, with its realized area right to 1 % on both meshes. The change comes from the staircased rim: the
loss is too high there, about in proportion to the cell. Measured on a disc of 4 mm radius alone in a closed box at 2.1 GHz,
at two places of the mesh, against the closed form: 43 to 59 % too high with 6 cells per radius, 20 to 23 % with 12 and 8 to
10 % with 24 at 150 ohm per square; 23 to 31 % with 6 and 13 to 15 % with 12 at 1000 ohm per square. Check a curved film's
loss on three meshes before using it as a converged number.
Preflight prints the mean over the film's place on the mesh (`film_edge_loss`, `tests/contracts/test_film_edge_loss.py`; `tests/oracle/test_film_edge_loss_closed_form.py` solves
both discs with 6 cells per radius). One place can give more or less. The value rests on round discs alone in vacuum. The line gives no
number for a film with a hole, a narrow one, one that touches a conductor or another film, one that conducts very well and
one of fewer than 6 cells. It is silent below about 10 % and for a film whose outline runs mostly along the mesh lines.

### A resistive film that carries current along a free edge loses up to about 30 % too much

Tracker: #3912

Current along the edge of a thin film crowds there over a distance of about R/(ωμ0), with R the sheet resistance.
Cells wider than that spread it over half a cell of film, and the loss (`add_thin_conductor` below 1e6 S/m, a `Box`
with edges on the mesh lines) comes out too high. The excess is largest, up to about 30 %, for sheet resistances between 40
and 800 ohm times the cell across the edge over the wavelength in vacuum, for example between 2 and 40 ohm per square
at 20 cells per wavelength. Where the edges carry a smaller part of the current it is smaller: at 100 ohm times that
ratio it was 23, 19, 10 and 2 % in films 0.1, 0.3, 0.55 and 0.8 wavelength wide, and 8 % in one 0.43 wavelength wide
that lies 2 mm over a metal floor. Refining does not help at first: a film of 2.4 ohm per square and 12 mm width in a closed
box, in an Ez mode at 7.9 GHz with its current along both edges, lost 18, 21, 17 and 9 % more than calculated without
a mesh on cells of 1, 0.5, 0.25 and 0.125 mm (`tests/oracle/test_film_edge_current_mode.py`). These figures are for
cells about as high as wide; cells twice as high beside the film make the largest excess at one edge 1.8 times as
large (calculated). `edge_aware_profiles` does not reduce it. Below 40 ohm times that ratio the excess falls, the loss
passes the true value and then reads too low: the same film on 1 mm cells gave +7, +1 and -2 % at 0.8, 0.4 and 0.2 ohm
per square, so meshes that agree there do not show convergence. A published microstrip line, 51 µm wide on 75 µm of
GaAs at 20 GHz with only its strip lossy, read 18.0, 21.7 and 15.9 % too high with 16, 32 and 64 cells across. The
excess falls to about 10 % where the cell across the edge is R/800 ohm of a wavelength: 13, 12, 10 and 9 % were
calculated at R/606, 612, 796 and 802. Preflight names such a film (`film_edge_current`,
`tests/contracts/test_film_edge_current.py`). It names a `Box` film that metal, a wall, a period, another `Box` film
or a port joins at an end. It says nothing about one that is joined only to a round film, nor about one with four free
edges, whose current it cannot tell.

### A surface-impedance sheet one cell in front of a PEC face gives no loss to a field whose E is normal to it

Tracker: none — accepted limitation (warns at default: tests/contracts/test_f0_sheet_backed_gap.py::test_s1_cavity_fires)

Use `add_wall_loss(faces=...)` or `add_wall_loss(shape=...)` for opaque PEC wall conductor loss.

A surface-impedance sheet (`add_thin_conductor(..., surface_impedance_f0=...)`) is a penetrable film: it carries current
only through the tangential E on its edges. Two cases are measured. With a PEC face one cell behind the sheet, a field
with E normal to the sheet and H tangential passes into the one-cell gap, and the sheet adds no conductor loss.
Synthetic case: a closed 30 × 12 × 24 mm vacuum cavity, TE101 at 8.0 GHz, one wall pair replaced by f0 sheets one cell
inside the PEC faces. With sheets on the y faces (E normal to them), the mode's field decay rate was 22,134 1/s against
25,108 1/s with PEC sheets in the same place; a Leontovich wall of the same resistance gives about 1.55×10⁷ 1/s. With
sheets on the x or z faces (E tangential), the cavity Q matched the closed form within 4×10⁻³ at 1 mm cells. With only
air and the absorber behind the sheets, the sheets carry the conductor loss: a probe-fed patch and its ground plane,
both f0 sheets (copper, and ten times copper's resistance), with the E between them mostly normal to them, lost
1.17–1.22 times the cavity-model estimate in the sheets on the bins where |S11| is below −10 dB, at three meshes; input
power equalled radiated, substrate and sheet power within 3×10⁻⁴ of the input (both measured; records kept with the
project). Other spacings between a sheet and a lossless conductor behind it were not measured. For a wall one cell in
front of a PEC face that must carry loss for every field orientation, put the loss on the PEC face with `add_wall_loss`, or use a thick lossy Box.
Preflight warns when realized conductors bound both sides, or realized PEC owns the sheet's tangential edges away
from its footprint boundary rows; domain PEC faces contribute only to the two-sided conductor check.

### A metal strip declared as a surface-impedance sheet loses 1.4 to 4.2 times as much as a copper foil

Tracker: none — accepted limitation (warns at default: tests/contracts/test_sheet_strip_loss.py::test_a_strip_and_a_patch_are_named)

`add_thin_conductor(..., surface_impedance_f0=...)` gives the sheet the surface resistance of one metal face and no
thickness. A strip carries current on both faces, and its thickness spreads the current at its edges. The sheet carries
both currents together and crowds them at its edges, so the strip's conductor loss reads too high on any mesh.
Against solid copper foils of 17.5 and 35 µm, the strip alone loses 2.1 and 2.3 times as much at 1.016 mm width on
0.508 mm (10 GHz), 1.8 and 1.9 times at 0.4 mm on 0.05 mm (20 GHz), and 2.8 and 3.4 times at 0.1 mm on 0.2 mm (20 GHz)
on a fine mesh. With 8 to 32 cells across it is 1.4 to 3.2 times on an `edge_aware_profiles` mesh and 1.7 to 4.2 times
with the edges on mesh lines. All are calculated from the cross-section at relative permittivity 3.5. No single factor on
the resistance corrects them.
The mesh adds its own error to a metal strip, whose current crowds into the outermost row of grid edges and reads one
value there. Against the converged loss of the same sheet, calculated from the grid equations for gold on 100 µm of
relative permittivity 12.9 at 20 GHz, the loss reads 0.7 to 15.8 % too low with 16 and 32 cells across on an
`edge_aware_profiles` mesh. With the edge on a mesh line it moves by -2.8 to +10.6 % when the first cell outside is half
to twice as wide as the strip's own. In a run at 22.4 GHz with 8 cells across 70 µm, the edges on the lines of a uniform
mesh, it read 17 % too high.
Preflight names every metal sheet of this kind that does not fill its plane of the domain (`sheet_strip_loss`), a ground
plane that ends inside it as well: whether the field lies on one side, where the resistance of one face is the right one,
is a matter of the solution and not of the drawing. For the loss of a line, draw the strip as a PEC `Box` of its thickness
with `add_wall_loss(shape=...)`. On a line of 44.5 ohm its loss per length reads 3 % below the static
current calculation from the power along the line and 8 % below from S21, and on a measured gold line 0.93 of the
measured mean (support matrix, "Wall loss on PEC faces").

### `add_wall_loss` on shapes without stated normals keeps the loss of the staircase

Tracker: #3827

For `Cylinder`, `Sphere`, `PolylineWire`, `OrientedBox` and `MeshShape` each stair counts for its part of the drawn
surface. A round wire in a square shield, with the current along it, then loses 0.93, 0.95 and 0.98 times the closed
form with 4, 8 and 16 cells per radius, and a rod two radii above a ground plane 0.89, 0.93 and 0.97. Metal from a CAD
file follows its triangles: an STL wire of 256 sides is within 0.15 % of the `Cylinder`, and a coarse export keeps the
area of its flat facets on any mesh. Where solids touch or overlap, only the open faces of the metal together count.

`Box` lies along the mesh. `CurvedPatch`, shapes of your own, every subclass and a CAD surface that is not closed do
not state their normals and keep the loss of the stairs. On equal cells and a fine mesh that is 4/pi times
that of a round rod, 1.5 times that of a sphere and up to 1.73 times that of a plane. A few cells across the metal can
read low instead, as their current is not resolved. A slanted or curved body with stated normals keeps the stair loss
as a whole while a cell at its open surface is taken by solid metal of such a shape or has a face in common with a
cell of it, also where that shape is flat. Contact away from the open surface changes nothing; the end of a body on a
wall of the domain is not open. The rule goes by the cells of the mesh: once a cell lies between the shape and the
cells at the open surface, the body has the loss of its drawn surface. Preflight names both kinds of body, unless they
are known to lie along the mesh. Use shapes with stated normals where their loss decides.

Even with the area correction, a gap of a few cells beside the metal is unresolved. A wire of 12 cells radius
at 1.5 cells above a ground plane reads 16 % too low, where the stairs read 5 % too high. Give such a gap more cells. On
cells of unequal size across the metal the loss of a slanted face depends on the direction of the current. The worst
plane calculated reads 4 % too high with cells that differ by a factor of 1.2 between the axes, 10 % at 1.5, 20 % at 2
and 36 % at 3, on any mesh, and no limit is known; preflight warns above 1.2 for a body that is corrected. Where the
surface resistance exceeds 0.1 omega mu0 times the cell the loss reads low, by another 4 % at 0.2. Preflight judges this
at `f0`; at a lower frequency of the fields the error is larger.

### Two resistive films less than a cell apart can be joined where they come close only at a corner or along a curve

Tracker: none — accepted limitation (warns at default: tests/contracts/test_conductor_gap_joined.py::test_a_gap_that_the_cells_close_is_named)

Metal sheets and lossy films (`add_thin_conductor`) on one plane join only where their drawn extents touch, so a gap drawn
between two of them along an axis stays open at any width, also across a period (a sub-cell gap is solved as one empty cell
row). Two lossy films can still be joined by the mesh when the gap is below about one cell:
- films whose cells meet only at a corner share its node, and current crosses there;
- round films whose bounding boxes touch share an edge or a node where the drawn gap is narrowest.
With `snap="declared"`, corners up to a cell apart on each axis can round to one node.
Preflight names the two films and the place (`conductor_gap_joined`). It reads the drawing at 16 points per cell: it does not
see a gap below about a tenth of a cell, and is silent for a film thinner than that. Use smaller cells, or draw the films
two cells apart there.

### The size at which sheet metal with a round or slanted edge is solved is not known

Tracker: #1958

The mesh gives such an edge steps, and where the fields end on them depends on the mode. So rfx states no solved size for the
sheet and does not refuse it. Preflight names every such sheet (`sheet_outline_unjudged`). A
square patch of 16 mm turned by 45 degrees was solved 3.5 % too large on 0.75 mm cells and right within 0.1 % on 0.5 mm.
Compare the result on three cell sizes. A sheet with edges along the axes is judged by its size (`sheet_effective_size`).

### A sheet that ends on a round, slanted or imported metal solid inside a cell can stay open

A flat PEC sheet that ends inside a cell on a `Box`, or on an upright sheet, is joined to it. A solid of another shape
(`Cylinder`, `Sphere`, `OrientedBox`, `MeshShape` or a shape of your own) gets no such joint. It covers the cells whose
centres it holds, and the sheet covers the mesh edges that lie wholly in it. If the two meet in the second half of a
cell, a slot one cell wide stays open, and no message names it. On 1 mm cells a strip that ends at x = 12.9 mm on the
side of a rod shares no mesh node with it; one that ends at 12.4 mm does. Let the sheet reach one cell into the solid.

A flat strip or an upright sheet that meets a bent metal `CurvedPatch` wholly between two grid rows can stay open too, also
where it is one cell wide. So can a round post or a sphere that only touches the end of the bend. Draw the overlap across a grid row, and check the shared nodes in `sim.realized_geometry()`.

Tracker: #3891

### Conductor thickness is not solved: a metal sheet has zero thickness

Tracker: none — accepted limitation (warns at default: tests/unit/preflight/test_thin_conductor_thickness.py::test_t1_pec_ten_percent)

`add_thin_conductor` with a metal (`sigma_bulk` at or above 1e6 S/m) is a perfectly conducting sheet on one mesh plane, or
with `surface_impedance_f0` a sheet of the metal's surface resistance. That is what it is for: a foil costs no cells and no
time step. Its `thickness` is not solved, so a microstrip line reads electrically longer than with its real copper: on three
meshes by 0.45 to 0.50, 0.56 to 0.61 and 0.98 to 1.03 % at a thickness of 4.5, 8.5 and 17.5 % of the substrate height.
Preflight reports a thickness above 2 % of the height of the nearest dielectric `Box` that the sheet overlaps, with the
expected shift. It does not report a sheet that covers that whole `Box`, nor a PEC `Box` drawn with zero extent, which has no
thickness to compare.

To solve the thickness, draw the metal as a PEC `Box` that thick, with mesh planes on its faces and two cells across it.
The same line then reads 0.25, 0.19 and 0.30 % long on cells of an eighth of the substrate height, still falling with the
mesh. The time step shrinks with the cells across the metal, to between a sixth and a half of the sheet's.

---

### The AD memory estimate reads low with checkpoint levels and with several outputs at once

Tracker: #1739

The Kerr memory estimate depends on the materials present on the grid. Registering a material with
negative `chi3` without assigning it to a shape leaves the gradient memory estimate for vacuum unchanged.

`estimate_ad_memory` and `plan_ad_memory` remain static estimates. On one graded scene
(737,009 nodes, float32, RTX A6000, JAX 0.10.2), single-output device peaks were
1.00 to 1.14 times the estimate; leave 15 % above it with checkpoint levels.
For simultaneous pullbacks, `cotangents=` now adds 7.5 carries per extra output:
one boundary carry plus 6.5 carries of backward working arrays.
This calibration uses one graded whole-grid scene, not a runtime guarantee.
Design boxes use the same whole-grid adjoint workspace estimate and are unmeasured;
other scenes, backends, and JAX versions are also unmeasured for this coefficient.
With a lossless design box and `checkpoint=False`, a gradient keeps half the per-step field history it kept in rfx 2.0.0, and the estimate counts the cells the box writes.
For that field term the estimate allows up to twice the stored amount, so it can read high.
Measure a representative run or pull back one output at a time when memory is tight.
The former 2.2-times advice was exceeded by the measured 16-output row (2.25 times).
Since rfx 2.0, on a single-device graded run on a GPU, `estimate_ad_memory(..., compiled=True)` compiles the gradient program without running it and returns its device peak in `compiled_total_bytes`: 0.992 to 1.000 of the measured peak on four graded rows on two GPU models, for one compile of 9 to 31 s.
It refuses wherever it was not measured: uniform, multi-device and subgridded runs, other backends, a preallocated GPU memory pool (`XLA_PYTHON_CLIENT_PREALLOCATE` must be "false"), design boxes, float64, warmup steps, plans that do not segment the run, and outputs other than probe and waveguide-port records.

### The first gradient of `compute_smoothed_eps` by a drawn size or position compiles for a long time

Tracker: #3984

The first gradient of `rfx.geometry.smoothing.compute_smoothed_eps` by a drawn size or position takes about half a minute or more to trace and compile for two or more boxes or rods, even on a small grid.
`run()` and `forward()` refuse such a gradient, so a gradient through `Simulation` does not meet this wait. `jax.jit` or `jax.vmap` over the radius of a rod in `forward()` with `subpixel_smoothing` traces the same smoothing.
With two boxes on 12 × 26 × 26 nodes, the smoothing alone takes 27 s on one Linux node, where rfx 2.3.1 takes 40 s and rfx 2.0.0 took 2 s. A later call takes 0.13 s, where rfx 2.3.1 takes 0.09 s.
On 12 × 41 × 41 nodes three boxes take 36 s, four 48 s and eight 103 s, with 2.5, 3.2 and 5.9 GB of host memory. A later call takes 0.8, 1.4 and 7.9 s.
What remains is the smoothing calculation with its backward pass, one copy for boxes or rods of traced size that follow each other, one for each other body. rfx 2.0.0 did not have it.
Bodies that touch share a copy only if each meets the same neighbours on the same sides, and if their fixed faces lie on sample planes in the same way. Otherwise each is compiled by itself: on one Mac 15 s instead of 9 s for two touching boxes. Values do not depend on it.
On a GPU each body keeps its own copy, because the shared one made later calls slower there. Measured before the repairs of #4007 on an RTX PRO 4000, the first gradient takes 84 s for two boxes on 65 nodes a side and 189 s for four rods on 49.
The gradient itself is right: it agrees with a central difference in float64.
Later calls of the same compiled function do not compile again. A design with fixed geometry is not affected.

### jax 0.11.2 and 0.12.0 run the time step slower than jax 0.10.2, on CPU at every measured size and on GPU on a large grid

Tracker: #2125

rfx's install range (`jax>=0.10.2,<0.11.2`) does not install these versions; this entry applies where they are installed by hand.

Measured at two grid sizes, with and without one lumped RLC element. This is not a trend over grid size.
On one RTX A6000 at 3.05 M cells (CPML included), jax 0.11.2 takes 1.18 times as long per time step as jax 0.10.2.
On the GPU at 0.53 M cells, the two versions take the same time (1.00).
On both devices the slowdown appears with and without the lumped element.
Peak device memory is the same on both versions.
`estimate_ad_memory` still reads 1.007 to 1.009 of the measured gradient peak with `checkpoint=True`.
On CPU (one node, 8 cores, the same two grids), jax 0.11.2 takes 2.7 to 3.0 times as long per step at 0.53 M cells.
At 3.05 M cells it takes 1.6 to 2.4 times as long.
The compiled CPU step holds 18 more domain-sized copies on jax 0.11.2, with and without the lumped element.
Peak host memory is unchanged on CPU (0.91 to 1.01 times).
jax 0.11.0 and 0.11.1 run the CPU step at jax 0.10.2's speed (1.00 to 1.01 times, 8 domain-sized copies); jax 0.12.0 is slower (5.6 times at 0.53 M cells, 2.4 times at 3.05 M cells).
On CPU, every domain-sized copy that jaxlib 0.11.2 adds comes from the absorber (CPML) write-back. That write-back is a chain of partial updates of each field, and from 0.11.2 the compiler recomputes such chains (openxla/xla#50977). This holds in 40 of 43 measured scenes.
On the GPU the write-back takes another form, and the extra copies do not appear; the cause of the GPU's 1.18 times at 3.05 M cells is not measured.
An rfx-side change, a compiler barrier after each absorber update on CPU, removed the extra copies. In its first form the step on 0.11.2 took 0.98 to 1.00 times jax 0.10.2's time, and the fields stayed bit-identical. That form was also in the gradient, where it cost time, and it was not released.
This ratio comes from a second CPU node; on it, the unchanged step on 0.11.2 took 1.5 to 1.7 times jax 0.10.2's time, so the size of the slowdown depends on the machine.
A CPU run without derivatives now has this barrier, whatever the install range. The step times without it, above and below, are those of rfx before this change. On jax 0.12.1 (64 and 128 cells a side, uniform and graded) such a run takes 0.94 to 1.06 times as long per step as on 0.11.1 without the change. Without the change, 0.12.1 takes 2.4 to 2.7 times as long. On the admitted versions the results stay bit-identical. On 0.12.1 they can change by rounding: the record of a lumped port moved by at most 8.4e-6 of its peak after 240 steps (arm64 CPU).
A gradient on CPU does not have the barrier and is still slower: on jax 0.12.1 it takes 2.1 to 2.3 times as long per step as on 0.11.1 (64 cells a side). This is not solved, and the install range is unchanged.
No XLA flag found restores the step: `--xla_cpu_experimental_enable_tiling_propagation=false` leaves it 2.4 to 3.0 times slower, and jaxlib 0.11.2 rejects `--xla_cpu_use_fusion_emitters`.
Keep JAX within rfx's install range. JAX 0.11 requires Python 3.12 or newer.
In a fresh environment, pip selects JAX 0.11.1 on Python 3.12 or newer and 0.10.2 on Python 3.11.
When you upgrade rfx, pip can keep an installed version within the range.

### Shape-dependent GPU step rate

Tracker: #2777

On an RTX A6000 with jaxlib 0.10.2, the measured (132,153,329) vacuum grid ran at about 330 steps/s, versus 1025 steps/s for (133,153,329).
The cause of this shape-dependent timing difference is not known.
In this measured case, increasing the x cell count by one restored the rate to about 1025 steps/s.

### Magnetic interfaces under subpixel smoothing

With `subpixel_smoothing=True`, second-order Yee on one device averages permeability
on uniform and graded meshes when every medium volume is an axis-aligned `Box`
and the permeabilities in a cut cell and beside it are concrete and at least 1.
Metal, sheets and wires do not count as media.
Each H component takes the arithmetic mean over its transverse rectangle and
combines those means harmonically along its dual width. The last volume covering
a point wins. Nonperiodic walls clip the support and periodic seams wrap it.
A Box face lies on a mesh plane when it is within 1.9e-6 of the domain length along that
axis, absorbers not counted, and at most 0.0005 of the larger cell beside it: 15 nm on 1 mm
cells in a domain of 8 mm. The band is the same at every plane of an axis with equal cells,
at both ends of a period and where an absorber starts. So on a 1 mm mesh `np.float32(.008)`
is a face at 8 mm, and a layer with both faces in one band is not there. A face as close to
the declared end of the domain lies on the solved wall, except at a conformal wall, which is
solved where it is drawn. All other faces keep the supplied
coordinates in float64, and a layer between them counts by its thickness: 1 nm of
`mu_r=1000` in the middle of a 1 mm cell of air raises its mean to 1.001. A share below
2⁻³⁰ of a cell, or of the volume around an H sample, is taken as the rounding between
Boxes that touch, and is left out. A cell cut by no more than that keeps the value at its
centre, also where a body that small covers just the centre. A slit from mixing
`np.float32` and Python coordinates away from the mesh planes is a cut: draw both faces
from one number. Mesh-aligned Boxes keep their cell means.
A directly declared volume that contains no cell centre is still refused.

With a non-unit or traced permeability, keep every Box, every magnetic body and the
mesh widths concrete. Both `run()` and `forward()` refuse a traced one before building
the grid, including a coordinate of a separate vacuum Box. This applies under `jit`,
`vmap`, `jvp` and `grad`. Fix the geometry or turn smoothing off. A traced dimension of
a nonmagnetic sphere or cylinder that changes no permeability is taken. Traced widths along
an axis are taken when each magnetic Box spans that axis and no cell holds two permeabilities.
The usual restrictions on shape gradients still apply with smoothing off.

The average needs concrete permeabilities. Where a cell holds two of them, a traced
`mu_r` in that cell or in a cell beside it is refused by the name of its Box, and so
is a `mu_r` below 1. A traced or low permeability elsewhere keeps its whole cells.
To take a derivative by `mu_r`, put the faces of its Box on mesh planes or turn
smoothing off.

A body of another shape than a Box is taken where it changes no permeability: clear of every
magnetic Box, inside a nonmagnetic Box drawn into one, wholly under a later Box, or inside Boxes of its own `mu_r`.
Elsewhere its surface is a magnetic interface without an average, and smoothing refuses it. A sphere or a
cylinder is judged by its own surface, any other shape by its bounding box, which can refuse a wire that
runs diagonally past a magnetic Box. The absorber behind a high face repeats the cells at that face. A body that
changes their permeability is refused too, also where a later Box that ends at the face covers it (#4022): draw
that Box one cell past the face.

If any magnetic interface cuts cells, smoothing refuses the model when any medium
volume is not a Box. This includes a separate dielectric sphere and a vacuum
cylinder that cuts into an earlier magnetic host. Smoothing only permittivity
there can cause spurious reflection or unstable fields. Place magnetic
interfaces on grid-aligned Box faces or use `subpixel_smoothing=False`. When all
magnetic interfaces follow cell faces, the solver retains the cell means without
a permeability notice. On one device a `mu_r_override`, concrete
or traced, sets every cell, and no permeability is averaged. The Courant check applies to the
realized E and H samples. With `"full_tensor"`, only the electric tensor has
off-diagonal terms.

Electric smoothing still follows the drawing in the pad for a sphere or the curved side
of a cylinder. A Box or a cylinder's axial end can continue through the pad.
For whole-cell permeability the pad continues the interior material at the seam.
A surface ending there can reflect the field.

In nine controls without a magnetic Box or a physical wire, the recorded fields,
probe traces and available S-parameters matched the previous implementation.
This comparison covers those cases only. A zero-radius wire ending at a periodic
seam now includes node zero in the conductor mask.

Tracker: none — accepted limitation (refused at default: tests/contracts/test_magnetic_smoothing.py::test_magnetic_sphere_refuses_smoothing)

### Subpixel smoothing makes a curved high-contrast dielectric's resonance converge slowly, and can be worse than no smoothing.

`subpixel_smoothing=True` and `"kottke_pec"` keep only the diagonal of the smoothed inverse-permittivity tensor.
True gives first-order convergence at curved dielectric interfaces, worst at high contrast (eps ~30 and above).
The electric contrast warning (`CurvedSmoothingWarning`) applies to a smoothed `Sphere` or `Cylinder` at 10 times the contrast of the background or of another declared dielectric, or more.
Below that threshold convergence can still be first order. A lossless eps-4 sphere's extinction converges first order against Mie over three meshes.
There smoothing is still closer to Mie than the staircase at each mesh.
A measured eps-38 rod resonance was off by 1–2% on practical meshes, and up to 8x further off than without smoothing.
Grid-aligned faces are not affected. Judge such resonances by at least three refinements and compare against
`subpixel_smoothing=False`; disagreement means neither series has converged.

`subpixel_smoothing="full_tensor"` uses full anisotropic averaging (Farjadpour 2006; Oskooi 2009;
Werner–Bauer–Cary 2013 node form) on single-device Yee meshes, uniform or graded. Extinction cross section on a synthetic eps-4
sphere measured second-order convergence over three meshes. On an εr 38 rod in free space, against an independent solver, the HEM21 resonance closed at second order over the two finest of three graded meshes. Every judged resonance was within 0.10 % at 0.21 mm cells, where `True` was up to 0.68 % off (support matrix). One structure; no general order for high-contrast bodies.
Multiple devices, subgrids and the waveguide S driver refuse this option.
Kerr and declared-shape gradients remain refused for every smoothing option.
The full_tensor diagonal can jump where an interface enters an absorber pad (triplet interior, Kottke midpoint pad); oblique TFSF refuses a noninvariant padded periodic axis; use a closed box (#1632).
Tracker: #1632

### Smoothed dielectric faces hold their loss for one frequency, on the diagonal only

Tracker: #1632

With `subpixel_smoothing=True` or `"full_tensor"`, an E edge that a lossy face cuts
holds one permittivity and one conductivity. Up to a loss tangent of 6.4 they are its
complex permittivity at half of `freq_max`: the mean of ε − jσ/ω along a flat face and
its harmonic mean across the face. Away from that frequency the true value across a
face varies and the pair does not. For one edge filled 10 to 90 % with εr 4 to 40, the
power absorbed at a given D at half or twice that frequency is within 3 % at a loss
tangent of 0.1. It is up to 2.5 times too large or 1.6 times too small at 1, and up to
3.9 times too large or 3.7 times too small at 6.4. Set `freq_max` to twice the frequency
at which a strong loss matters. `"kottke_pec"` smooths the permittivity alone.

A flat face along the mesh is exact at that frequency. An edge that an oblique or curved
face cuts is fitted. For εr 4 the loss of one edge is then off by up to 0.3, 12, 21 and
34 % at loss tangents 0.1, 1, 3 and 6.4, against the same average taken at the complex
permittivity, and by less for a higher εr.

Off-diagonal conductivity vanishes on axis-aligned faces. The solver also omits it on
oblique and curved faces, where it can matter. With `"full_tensor"` the fit can give an
edge just outside a curved face a small negative conductivity. The solver sets it to
zero, so that a lossy body only takes energy out.

### Smoothing does not improve the loss of a strongly lossy curved body

Tracker: #1632

Above a loss tangent of 6.4 at half of `freq_max`, a cut edge returns gradually to the
lossless smoothed permittivity and the mean conductivity of the cells around it. In
between, the reciprocals of the two complex permittivities are mixed. Above 12.8 a lossy
body is filled as before, also on flat faces, where the complex permittivity would have
been exact. On a curved one the complex permittivity is farther from the reference there.

A sphere of εr 4 in a metal box shows it. With `subpixel_smoothing=True`, 1/Q over the
closed form (spherical waves) reads as follows. The loss tangent is taken at the
resonance and is 1.18 times larger at half of `freq_max`.

| Loss tangent | 0.13 | 1.9 | 6.4 | 10 | 13 | 100 |
|---|---|---|---|---|---|---|
| 3 cells across the radius | 1.15 | 1.28 | 1.71 | 2.28 | 2.26 | 2.23 |
| 5 cells across the radius | 1.08 | 1.13 | 1.34 | 1.60 | 1.58 | 1.62 |
| conductivity of the cells, 3 cells | 1.74 | 2.14 | 2.30 | 2.28 | 2.26 | 2.23 |
| conductivity of the cells, 5 cells | 1.37 | 1.57 | 1.63 | 1.60 | 1.58 | 1.62 |

On the same sphere `"full_tensor"` reads up to 1.4 % more 1/Q than the conductivity of the
cells at a loss tangent of 9 to 10 with 3 cells across the radius, and 0.4 % at 10 with 5
cells; every other point run is at or below that rule or within 0.005 of it.

For such a body the mesh has to resolve the skin depth.

### Full-tensor smoothing needs a declared conductivity and fixed geometry

Tracker: none — accepted limitation (refused at default: tests/contracts/test_full_tensor_sigma_follows_fill.py::test_no_cell_sigma_override)

With `subpixel_smoothing="full_tensor"`, differentiate a dielectric's declared
σ with eager `jax.jvp` or `jax.grad`. Keep the mesh and shape fixed. A second
lossy material on the same edge makes this derivative unavailable. Full-tensor
smoothing refuses `forward(sigma_override=...)` because the cell array has no subcell fill.
Lumped conductances and films remain on their own edges.
Under `jax.jit`, `jax.vmap` or `jax.remat`, keep the declaration fixed and use
that override without `full_tensor`. With `subpixel_smoothing=True`, the array
is stepped as given and the permittivity is smoothed as if the shapes had no loss.
At or above 10⁶ S/m a volume or DC sheet selects PEC. Its conductivity is inactive
and tracing it is refused, including on a Via. With `surface_impedance_f0=`,
sheet resistance depends on `sigma_bulk` even above that threshold.

### On a traced mesh a body does not follow its nodes past half a cell

Tracker: none — accepted limitation (refused at default: tests/contracts/test_moved_bodies_on_traced_mesh.py::test_a_face_on_another_node_stops_the_run_in_every_calling_mode)

A body keeps the metres it was drawn in, and a cell belongs to it when its centre lies inside. Traced cell widths may differ
from `nominal_profiles` as long as every body keeps its cells; then a run equals the one with the body drawn on the moved nodes
(within 1×10⁻⁴ of the record's peak in a closed 24 × 14 × 6 mm box on 1 mm cells, moves up to 0.4 mm; more where the body hides
the probe from the source and little field arrives). A run whose mesh puts a face on another node is refused in every calling
mode, also with `skip_preflight=True`. In that box a slab of permittivity 4 moved by 0.8 mm had come out 37 % off, where the
move itself changes the record by 23 %.

A round body is refused as soon as one of its cells changes sides, and a sheet with `surface_impedance_f0=` as soon as it covers
other mesh edges. Drawn exactly on nodes, such a sheet allows no move: draw its edges between nodes. A thin metal sheet stays on
its nodes and is not refused. To go on after a refusal, set `nominal_profiles` to the current widths and draw the bodies at their
current place. Not judged: a traced axis without `nominal_profiles`, where there is nothing to compare with, and the part of a
body inside an absorber. Without `nominal_profiles` the size of metal is compared with the traced cells, as on a concrete mesh: a
plate one cell thick is refused once its cell grows past it. With `nominal_profiles` the plate follows its cell.

### With `subpixel_smoothing=True` a face a rounding error off a mesh plane can move a resonance where a round body ends at it

Tracker: #2441

A dielectric face drawn a rounding error off a mesh plane gives the same model as one on the plane where the face is flat.
At the rim of a round body that ends at the face it does not, and no message appears. In a closed 20 mm metal box on 1 mm
cells, with a puck of permittivity 11.7 on a board of 4.4, one resonance is at 8.830 GHz with the board's face on the
plane, at 8.791 with the face 1e-12 m above it and at 8.899 with the face 1e-12 m below it. For a slab with a hole that
ends at its face the shifts were -0.12 and +0.28 %. Offsets from 1e-16 m on do this, so a coordinate from a `float32`
number does. The rounding of plain Python numbers in the height of the face did not. In the centre or radius of the round body
it can, in cells of any size: rods on quarter-cell coordinates that end at the joint of two Boxes had single edges up to 75 %
apart. With offsets of 1e-6 to 2.3e-6 of a cell, different for centre and radius, none of ten such drawings changed. It can
also where a body reaches 1,000 cells or more beyond the grid. Give the face as a whole number of cells:
`3 * dx`, or `round(z / dx) * dx`. Also with such numbers a compiled call with a traced size, which works in single
precision, can take another side of the step than the plain call beside a round body: 2.72 for 1.83 at one edge where a rod
and two Boxes meet.

### With `subpixel_smoothing=True` a gradient by a fixed cell under a smoothed body is not a number

Tracker: #2755

`NominalProfile(cells, traced_cells=(first, last))` declares that all other cells keep their width, so a body among those
cells keeps its smoothing. Smoothing leaves the body where it was drawn, so a derivative by the width of a cell that holds it in
place would be wrong. `jax.jvp` in such a direction stops and names the cell. `jax.grad` cannot know which entries you use, so
it returns NaN for these cells and leaves the others as they are. `jax_debug_nans` stops at that NaN. A design that reaches all cells through a mask, such as
`widths + delta * mask`, multiplies that NaN by zero and gets NaN too: write `widths.at[first:last].add(delta)`, or
join the fixed and the moving cells with `jnp.concatenate`. To differentiate by such a cell, put it into `traced_cells`
and leave smoothing off.

### With `subpixel_smoothing=True` a traced radius can give another permittivity than the same number where a round body and Boxes meet

Tracker: #3987

This needs four things together: a `Cylinder` or `Sphere` with a traced size, a touching `Box` of the same material, further
Boxes of another material that share a corner with that Box, and a surface that passes the corner within a cell. In some
drawing orders one edge at the corner is then averaged across another face than in a run with the same size as a plain
number, and no message appears. In a model with permittivities 6 and 4.5 one edge was 4.22 with a traced radius and 3.99
with the number, where the content of the cell gives 4.19; in another order 5.6 and 6.0, for 5.65. In a closed metal box the
probe records of the two runs were 2 % and 1.4 % of their peak apart. It concerns `jax.jit` and `jax.vmap` over such a size,
and gradients of `rfx.geometry.smoothing.compute_smoothed_eps`; `run()` and `forward()` refuse a gradient by it. To check a
model, run it once with the number and once with the same value under `jax.jit`: where it is not affected the two records
agree within about 1e-4 of their peak.

### With subpixel smoothing an edge at the rim of a rod steps when the rod's end or its joint with another rod enters the cell

Tracker: #4011

Two coaxial `Cylinder`s of different permittivity, joined end to end, and a third body beside their rim: while the joint lies
outside the cell, the cell is read along the tangent plane of the rim; with the joint inside, it is read in layers. With
permittivities 4 and 2.2 in the rods and 6.5 beside them one edge stepped from 2.21 to 1.90, where the content of the cell
allows 1.77 to 2.26. One rod that ends just above the face of a Box does this too. With permittivity 9 in the rod, 4 in the Box
and air above, an edge was 4.5 while the rod's end lay in the cell, more than the 4.06 that the content allows, and 3.57 with
the end above the cell; 2.3.1 gives 4.5 in both. A gradient by the place of the joint or the end does not contain the step.
These cells end on mesh planes and halfway between them. Between two such places this step does not occur, but another one can,
as in 2.3.1: where the end is as far from a sample as the round side, an edge went from 2.6 to 6.6.

### On a GPU, with subpixel smoothing a drawing with several traced bodies takes long to compile

Tracker: #4014

On a GPU every body keeps its own copy of the smoothing calculation, as in rfx 2.3.2. Compiled for a CPU, that form took about
3.5 times as long as in 2.3.1 and about 2.6 to 3.6 times the memory: about 2.3 GB for two pads of traced width on a board, about
19 GB and some minutes for nine. It was not timed on a GPU. Later calls with other sizes use the compiled function again. To make
it cheaper, pass the sizes that do not change as plain numbers. On a CPU alike pads share one copy: nine compile in 8 s with 1.9 GB.

### On Apple silicon with JAX 0.10.2 a compiled smoothing call with a traced size can end the Python process

Tracker: #4018

The compiler of `jaxlib` 0.10.2 can generate machine code that writes past the end of a field; the program it gets from rfx is
correct. It needs `subpixel_smoothing`, a size or position traced through `jax.jit`, `jax.vmap` or a gradient, and several
bodies that touch. Python then stops with a bus error or a segmentation fault. Of 25 random drawings of two to four such
bodies on a graded mesh one did this, of 120 on a uniform mesh none, and with JAX 0.11.1 none of 22. Use JAX 0.11.1, which
needs Python 3.12 or newer, or set `XLA_FLAGS=--xla_cpu_use_fusion_emitters=false` before Python starts.

### The gradient of `compute_smoothed_eps` by a face that lies exactly on the end of a cell is too small

Tracker: #4017

The averaging cells end on grid planes and halfway between them, so a face drawn at a round number of cells is enough. There
the smoothed permittivity has a kink: its slope below the face differs from the one above. The gradient should lie between the
two, but it can lose a part of both. For the top of a box at 3.5 cells it was 28.9 per cell for 99.6 below and 115.5 above, and
2.3.1 gives 30.7. The permittivity itself is right. `run()` and `forward()` refuse a gradient by a drawn face, so only a caller
of `rfx.geometry.smoothing.compute_smoothed_eps` meets this. Move the face by 0.001 cell before you differentiate: at 3.499
and 3.501 cells the gradients were 99.8 and 115.5.

### Subpixel smoothing with dispersive materials

Tracker: none — accepted limitation (refused at default: tests/contracts/test_smoothing_with_poles.py::test_cut_refusal)

Use `subpixel_smoothing=True` in `run()` or `forward()` for fixed scalar poles on one uniform or graded float32
Yee mesh, including `constant_loss_tangent` laminates. After overlaps, each pole material on an edge must
occupy a physical cell centre. Absorbing pads and storage beyond a high wall do not count.
Refine the mesh if the layer falls between centres.

The solver forms the pole law on the host in float64. JAX can differentiate a source amplitude. Use
`subpixel_smoothing=False` to trace material values, coordinates, cell widths or the time step. With smoothing,
`sigma_override` stays cell based. The solver refuses `eps_override` and permittivity design regions.

At a plane between one dispersive layer and a lossless dielectric, tangential edges average
permittivities in parallel. A cut normal edge uses a series law with shifted poles. An aligned
face needs no shift. Corners and curved faces use a fit without a planar accuracy guarantee.
In `tests/contracts/test_smoothing_with_poles.py`, the four-pole laminate at 0.25 mm gave maximum complex
reflection or transmission errors of 0.00158 uniform and 0.00138 graded. At 0.5 mm the partially filled
cavity gave frequency and decay errors below 0.051% for both Debye and Lorentz layers.

The Courant check reads the smoothed E edges and H faces, also without poles, and bounds the fastest wave cell by
cell. Where ε and μ are at least 1 it never asks for a shorter step. Where one of them is below 1, it can
ask for a shorter step than the model needs. The Lorentz check reserves a relative margin of 0.00001 in edge
permittivity. Reduce the time step if the check fails. Echo and settling estimates
bound the stored edge responses over the read band: shifted resonances where they lie in it, relaxation and
conductivity at its lowest frequency. An undamped resonance in the band prevents a finite estimate.
A Drude term, or conductivity with a band that reaches DC, gives infinite spectral delay. The stored-energy
stop uses the background transit time in that case. A current-moment monitor must enclose every edge that holds
part of a body, with or without poles, also where a remaining layer misses all cell centres. The cells per
wavelength that preflight and the result report are those of the drawn media, not of a shifted edge resonance.

- Across a cut, use passive Debye poles with optional conductivity, or Lorentz and Drude poles
  with equal damping and no conductivity. Several pole materials sharing a normal edge need a
  conservative relative error bound of at most 0.001 for the first-order approximation.
- Any edge containing a pole material refuses a constituent whose conductivity gives a loss
  tangent above 6.4 at half of `freq_max`. Other edges keep the ordinary strong-loss transition.
- Absorbing pads continue a body with Debye poles whole. For a body with a Lorentz or Drude pole
  they copy the static permittivity and conductivity of the outer cells and leave its poles out, and
  the pad at a high face stays background where the body ends there. The change in dispersion
  reflects waves, and a body that ends there and its mirror image give other fields. Leave a background cell if possible.
  A body drawn past the domain puts pole cells directly in the pad. Diagonal smoothing refuses
  Lorentz and Drude cells there. End the body at the domain face.
- Spatial pole maps, float64 fields, waveguide ports, wire-port radius stamps, conformal PEC,
  `"full_tensor"` and `"kottke_pec"` are unsupported here. `save_materials` refuses smoothed edge laws.

### A curved body of negative permittivity absorbs the wrong power, on meshes that look fine.

Tracker: none — accepted limitation (warns at default: tests/unit/preflight/test_negative_permittivity_body.py::test_plasma_ball_and_rod_are_named_with_cells_in_the_radius)

A plasma, or a metal at optical frequency, has a negative permittivity. On the cell
staircase the steps of a curved surface are small corners, and corners of negative
permittivity resonate by themselves, so the body absorbs another power than the
drawn one. Diagonal smoothing now accepts scalar Drude poles. The planar laminate
checks above do not establish its accuracy for absorption by a curved plasma.
A Drude sphere of 3 mm radius (plasma frequency 11 GHz, collision rate 0.5 GHz) in a plane wave, absorbed power over the power that falls on its cross-section:

| cells in the radius | 3 GHz, permittivity −12 | 4.77 GHz, −4.3 | 6 GHz, −2.3 | 7.5 GHz, −1.1 |
|---|---:|---:|---:|---:|
| 10 | 0.095 | 2.50 | 4.16 | 1.25 |
| 14 | 0.080 | 1.87 | 5.82 | 1.11 |
| 20 | 0.073 | 1.56 | 6.27 | 1.00 |
| the three extrapolated | 0.071 | 1.35 | 4.66 | 0.73 |
| Mie | 0.051 | 0.50 | 9.17 | 0.56 |

Near the sphere's own resonance (permittivity about −2) it absorbs too little, elsewhere too much. At 4.77 GHz it is still three times too much with 20 cells in the radius, which are 420 cells per wavelength. With 7 cells it reads 2.31, so 7 and 10 cells agree within 8 % on a value five times too large.
More meshes show that the value is not settled. They do not lead to the right one: the extrapolation (second degree in the cell size) is 2.7 times too large at 4.77 GHz and half the right value at 6 GHz.
A static model with the same cell rule and 10 % loss shows how far it reaches. Absorption over the exact value, for a sphere:

| permittivity | −1.5 | −2.5 | −4 | −6 | −10 | −20 | −50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7 cells in the radius | 0.7 | 2.6 | 4.2 | 13 | 2.9 | 2.0 | 1.7 |
| 14 cells in the radius | 1.0 | 2.3 | 3.7 | 5.1 | 1.8 | 1.4 | 1.3 |

Preflight names a `Sphere` or `Cylinder` whose permittivity is negative between a tenth of `freq_max` and `freq_max`. It does not judge a pole map or another shape.
A flat slab with its faces on mesh lines agrees with the closed form. A cube on mesh lines is better than a sphere but not right: at permittivity −10 with 10 cells in half its side the static model absorbs 1.4 times too much, because the field at a real edge is resolved at first order only.
Take the absorbed or scattered power of such a body from a closed form, or from a solver whose mesh follows the surface.

### Under a trace, preflight does not judge a traced permittivity, and two traced materials are smoothed as two media.

Tracker: none — accepted limitation (warns at default: tests/unit/preflight/test_preflight_not_judged_traced.py::test_p1_material)

`jax.grad`, `jax.jit` and `jax.vmap` over a material's `eps_r` now run through `subpixel_smoothing=True` (uniform and graded mesh) and `"kottke_pec"` (uniform mesh); `"full_tensor"` refuses a traced `eps_r` (#2441; see the full-tensor entry on non-Box shapes).
With the default `skip_preflight=False`, `forward()` with a traced `eps_r` runs: each preflight check that reads the traced permittivity warns that it was not judged and names the input, for example `not judged: _validate_mesh_quality reads a traced input (add_material(eps_r))` (`tests/unit/preflight/test_preflight_not_judged_traced.py`), and the gradient equals the one with `skip_preflight=True` (`tests/unit/geometry/test_traced_eps_smoothing.py`).
Those checks judge the model only on a concrete value: run `sim.preflight()` once with a concrete `eps_r`.
Under a trace the curved high-contrast check cannot judge a traced material; it warns (`CurvedSmoothingWarning`) that the check was not judged and names the material.
Two materials given different tracers are smoothed as two media even when their values are equal; a concrete run merges equal values into one medium.
Two touching or overlapping bodies of different shape then give another result than the concrete run: in a 20 mm metal box with permittivity 4 the eight lowest resonances differ by up to 0.32 %, 0.28 % and 0.07 % on cells of 1, 0.8 and 2/3 mm. The concrete run makes the same step where two permittivities stop being equal. Where two bodies are to have one permittivity, give both the same traced value.

### `subpixel_smoothing="full_tensor"` keeps the one-plane rule next to a sphere, a cylinder or another non-Box shape, and refuses traced coordinates beside a Box.

Tracker: #2441

The full-tensor build gave each node one plane, the nearest face. At a box edge on a grid node, or on the bisector of a box edge, rounding chose the face and the model jumped: on main 5150ed340 a face moved by 1e-12 m changed the 20-step probe loss of an eps_r 10 box by 15 %.
Fixed for axis-aligned Boxes, also overlapping ones: a node within 1.25 times the reach of its edge supports (1.53 cells on a uniform mesh, from the realized cell sizes on a graded one) of a Box takes, on each support, the exact content of the Boxes that meet it, painted in declared order as the assembled model paints them. On the on-node and the bisector box scenes a face moved by 1e-12 m changes no diagonal value by more than one float32 step. Every node farther from all Boxes keeps the one-plane values bit for bit.
Next to a non-Box shape the exact and the one-plane triplets are blended over one cell, with the weight rising from 0 at the reach from the shape's bounding box to 1 one cell farther; within the reach the one-plane rule stays, with its jumps where a box face plane ties, and at ordinary radii where the wall of a hole in a Box first reaches the cell face of a node beside the Box's flat face: with a hole of 2.912 mm radius in a Box of permittivity 11.7 a change of the radius by 1e-6 of itself changed 64 values by up to 2.1. Measured on an eps_r 10 box beside an eps_r 10 sphere of radius 1.5 mm whose bounding box sits at the reach, half a cell and one cell beyond it, the sphere moved by 2e-9 m: no diagonal value changes by more than the one-plane build changes it plus 1.7e-6 of the value (uniform and 1.0 / 0.8 mm graded meshes); 26 to 50 nodes are blended; the 20-step loss does not change in float32.
Within that reach the jump is large. A 12 mm PEC box with εr 10 shapes was measured on 1 mm cells (record kept with the project), uniform and graded in z (1.0 / 0.8 mm). Moving a shape coordinate by 1e-12 m changed the 20-step probe loss by 0.39 % to 39 % at a Cylinder rim on grid nodes, whether the cap was translated or the radius changed, along x, y or z. At a Box edge on a node with a sphere 1 cell away it changed by 10.7 % (uniform) and 24 % (graded); at a Box edge with nodes on its bisector, with those nodes 1.4 mm from the sphere's bounding box, by 7.6 % and 12 %. There the jump is the one-plane face flip at the bisector nodes; the nodes next to it, whose normal comes from the sphere and reaches the Box within one cell, count the Box's content along that normal, and that corrected model responds more to the same flip (measured: main's model with this fix's values at only those nodes gives this fix's losses exactly, on both meshes). The diagonal jumped by up to 6.5×10⁶ float32 steps in 20 to 56 cells. A gradient or a sweep through such a coordinate sees a step. Until one content rule covers every shape, use `subpixel_smoothing=True` near cylinders and spheres (measured for cylinder coordinates and for a Box face beside a sphere; a sphere's own coordinates were not moved). On the same scenes and meshes, `True` was measured continuous (it is not where a round body ends at the face of another dielectric; see the entry on a face a rounding error off a mesh plane): at ±1e-12 m no cell moved by a float32 step and the loss did not change, and from 1e-9 to 1e-6 m its changes grow with the move. Its slope can differ on the two sides of a face that lies on a node (a kink, not a step). Its accuracy against `"full_tensor"` near curved shapes was not measured. Two bodies of one permittivity less than two cells apart are read there as one plane as well: midway between two εr 4 rods 0.4 of a cell apart an edge reads up to 0.57 off the value it has when their permittivities differ in the last digit. Two cylinders of different permittivities end to end keep the rule at the rim of their interface: with εr 7 and the next larger double, radius 2.3 cells, 50 to 62 diagonal values differ from the cylinder in one, by 1.6 to 3.9. `True` reads both drawings the same. A non-Box body thinner than a cell keeps the one-plane rule too: a `Cylinder` disc (εr 4) 0.3 of a cell thick reads a diagonal Ez of 1.951 where the series average is 1.290, on uniform and graded meshes, while `True` reads 1.290 there. `OrientedBox` is not reachable under `"full_tensor"`: it raises `NotImplementedError` by name.
Beside a magnetic wall this rule shows in a sphere, or a cylinder that is round across the wall, whose surface comes nearer than 0.55 of a cell to the wall or crosses it. At a node on the wall the doubled model takes one plane for both sides, that of the body or that of its image, so it is not symmetric itself, while the half model is. For an εr 8 sphere and cylinder of about 3 cells radius the fields at the wall beside the body differ between the two models by 0.1 to 24 % of the peak in the first 60 steps, and the lowest cavity mode by at most 0.07 %, where the mesh error is 0.4 to 2.1 %. With `True` the two models agree within 2.3×10⁻⁴ of the peak, and within 6×10⁻⁷ in 11 of 12 cases, when the body and its image are one material.
`True` and `"kottke_pec"` count the content of the cell at the corner of a Box, but still take one face per edge at the rim of a cylinder. So where a cylinder and two other materials meet in one cell, the drawing order can still matter: for an εr 7 cylinder that touches two Boxes of εr 3 and 4, 36 edges differ between the six orders, by up to 1.0. For three Boxes of εr 7, 3 and 4 none differ.
Where a later Box of one permittivity sits inside an earlier Box of another, the triplets carry the later Box's value. A later shape whose permittivity repeats an earlier one is painted in declared order with `True`, `"kottke_pec"` and `"full_tensor"` alike: in an εr 4 Box nested in an εr 10.2 Box after another εr 4 shape, every mode reads 4.0 inside the nested Box.
A traced permittivity with `"full_tensor"` is refused by name in any scene. With a Box in the scene a traced shape coordinate or mesh profile is also refused by name: the scope of the exact content is decided on concrete coordinates and realized cell sizes, and under a trace the build runs in float32 (plain and `jax.jit` losses 9.7×10⁻⁴ apart with a traced sphere radius beside a concrete εr 2 box, 8.8×10⁻³ with a traced permittivity on an εr 4 box). This is a capability change: main admitted a traced Box coordinate, and its build equalled the host build in shared-face scenes and moved a plain-versus-jit loss by up to 9.65×10⁻⁴ elsewhere (a traced sphere radius beside a Box); restoring it with the exact content formed on traced coordinates is #2473. More than eight boxes meeting one edge support are refused by name. Use `subpixel_smoothing=True` or `"kottke_pec"` for a gradient over `eps_r`.
→ [#2473](https://github.com/bk-squared/rfx/issues/2473)

### A metal face resting on a dielectric between grid nodes makes `subpixel_smoothing=True` and `"kottke_pec"` worse than no smoothing.

Tracker: none — accepted limitation (warns at default: tests/contracts/test_kottke_pec_warning.py::test_kottke_pec_volume_warning)

Where a PEC body rests on a dielectric and the shared face lies between grid nodes, the cell under the face is not averaged by its content.
With less than half of that cell metal, the smoothed inverse permittivity is larger than the content gives. Under a PEC strip on εr 4.4, with a quarter of the cell metal, `"kottke_pec"` reads 0.315 and `True` 0.420, where the content gives 0.170.
With more than half of that cell metal, the field there is set to zero, where the content gives 0.085.
With exactly half, `"kottke_pec"` read 0.307 on 0.5 mm cells and zero on 0.125 mm cells, where the content gives 0.114.
On a 30 mm PEC strip resonator in a closed box (εr 4.4), with only the substrate face under the strip off the grid, the first resonance against a reference mesh on which every face lies on a node is off by:

| cells | `True` | `"kottke_pec"` | `False` (staircase) |
|---|---:|---:|---:|
| 0.5 mm | −4.28 % | −4.28 % | −1.97 % |
| 0.25 mm | +5.99 % | +3.15 % | −0.90 % |
| 0.125 mm | −1.40 % | −1.40 % | −0.23 % |

The error follows how much of the cell under the face is dielectric, not the cell size, so refining the mesh does not make it fall steadily.
The second resonance moves the same way.
With `"kottke_pec"`, an off-grid side edge of the strip also adds error that does not fall with refinement: −1.40 % at 0.125 mm with the edge half a cell off the grid, against −0.15 % for the staircase.
Faces on grid nodes are not affected: with every face on a node, the three settings read the same resonance.
The cause lies in the metal model itself, not in one coefficient.
Under `"kottke_pec"`, any part of a cell that holds metal freezes the field component parallel to the metal face; with `True` and `False` the edge ownership rule freezes the same row.
So, on the 0.5 mm and 0.125 mm meshes measured, the tangential field row just below the off-grid metal face is frozen in all three settings (on the 0.25 mm mesh that row lies clear of the metal).
That cuts the half cell of dielectric between that row and the drawn face off from the rest of the substrate, so the metal acts as if it began one row lower.
A correction to the field normal to the face was measured and cannot reach that row.
`"kottke_pec"` is therefore not recommended where a metal body rests on a dielectric face that lies between grid nodes.
Put the dielectric face under the metal and the metal's edges on grid nodes: choose the cell size so that they fall on whole cells, or build the profiles with `rfx.mesh_edges.edge_aware_profiles(..., solids=[...], axes="xyz")`.
Otherwise use `subpixel_smoothing=False`, which converged on every mesh measured.

### Subpixel smoothing with `"kottke_pec"` leaves a late field around a closed curved metal body, so its scattering depends on the record length.

Tracker: #1651, #2291

With `subpixel_smoothing="kottke_pec"`, a plane wave on a PEC sphere (ka 6, cells of λ/20, 8–11 GHz) leaves a field of 3–5 % of the peak outside the body after the pulse has passed.
This field stays to the end of the record instead of decaying.
The backscatter then depends on the record length: from 6 to 12 ns it changed by 2.3–2.7 dB at most frequencies and by up to 7.7 dB at a backscatter null.
The extinction from the optical theorem differs from Mie by 20–51 % across the band; the staircase (`subpixel_smoothing=False`) on the same mesh differs by 13–14 %.
A late field of 1e-2 to 5e-2 of the peak was also seen at ka 10 and on three meshes.
Declaring a PEC `Sphere` or `Cylinder` under `"kottke_pec"` warns before the run, naming the body and its material,
with these measured errors and the advice below (`ConfigurationWarning`). After the run `run()` warns "no ring-down
settling witness" and names the outputs read from that record, but does not refuse the run.
Until a fix lands, use the staircase on a closed curved PEC body.
Conformal PEC was not measured on this sphere, and it cannot be combined with `"kottke_pec"` (see the entry on conformal PEC below).

### With `subpixel_smoothing="kottke_pec"`, the last digit of a metal body's coordinate can move a resonance by several percent.

Tracker: #2291

This setting makes an E edge that runs along a metal surface metal when its centre lies less than half a cell from it, and leaves it free at half a cell.
An edge that stands across the surface is metal on the surface and keeps half its inverse permittivity just outside it.
A drawing in round numbers can put many edges at exactly these distances. Rounding then decides their class, and a change of 1e-12 m switches them.
The run warns against this setting for metal, but does not name this jump.
The table gives the error of the lowest resonance in a closed PEC box against its exact value.
The rod has a radius of 4.5 mm and joins the floor and lid of a 20 mm × 20 mm box; its radius is drawn 1e-12 m smaller, 1e-12 m larger and one whole cell larger.
The wall is a PEC `Box` whose face lies half a cell off the nodes; the face is drawn 1e-12 m to either side.

| cells | rod 1e-12 m smaller | rod 1e-12 m larger | rod one cell larger | wall, one side | wall, other side |
|---|---:|---:|---:|---:|---:|
| 1 mm | −3.16 % | +3.71 % | +15.97 % | +1.37 % | −1.43 % |
| 1/3 mm | +0.26 % | +0.58 % | +5.00 % | +0.46 % | −0.47 % |
| 1/5 mm | +0.15 % | +0.27 % | +2.82 % | +0.28 % | −0.28 % |

The jump falls with the cell. At the flat wall it is almost as large as the effect of moving the wall by one whole cell.
The default size check refuses these two drawings on all three meshes; they run with `snap="declared"`.
It admits others: beside a sphere of radius 3 mm and a cylinder of radius 2 mm and length 4 mm, both centred on a node, the field changed by up to 140 %, 3.4 % and 3.3 %, and by up to 74 %, 26 % and 0.5 % of its peak on the three meshes.
A tolerance in the comparison does not remove the jump; it moves it to another distance.
For a `Box`, put every face on a grid node: the field at a probe then stayed the same on all three meshes.
For a `Cylinder` or a `Sphere` that does not help, also with flat ends on nodes. Use `subpixel_smoothing=False`, which gave the same field for every body tried on all three meshes.
With `conformal_pec=True` the field beside a `Cylinder` or a `Sphere` changes too: by up to 10 %, 1.6 % and 1.0 % of its peak on the 1, 1/3 and 1/5 mm cells.

### Conformal PEC on a curved metal body converges only first order.

Tracker: #1651

`conformal_pec=True` (and `Boundary(conformal=True)`) gives each cut E edge eps/l̄ (l̄ is its PEC-free length) and each cut H face mu·s̄ (s̄ is its PEC-free area).
A stability clamp (Zagorodnov's SC) limits each edge, and a second check bounds the combined curl of each cut cube (in 2-D each cut face), so the ordinary time step holds.
The second check can shorten edges between two bodies less than a cell apart, also where the run was stable without it. Refine the mesh until the gap is resolved before you use the field in it.
A flat PEC wall sits at its drawn plane within 0.01 cell.
On a PEC sphere (radius 9 mm, plane wave 8–12 GHz, cells 0.75 / 0.5 / 0.375 mm), the extinction fitted against Mie reads a sphere larger by 0.19 / 0.18 / 0.20 cell; the staircase reads 0.69 / 0.74 / 0.70 cell.
The backscatter errors are 0.56 / 0.34 / 0.28 dB, against 2.35 / 1.75 / 1.19 dB for the staircase.
The offset stays constant in cells, so the error falls only first order in the cell size.
A user gets conformal PEC only on request: `run(conformal_pec=True)`, or any axis declared `Boundary(conformal=True)`, which turns it on for every PEC body in that run. The default is the staircase. A run with conformal PEC warns.
Under conformal PEC these are refused: `conformal_min_weight` other than 0.1; PEC shapes with no signed distance (polyhedra, extrusions, volume wires); a body that holds no grid node strictly inside, except a Box with every face on a node plane or a domain face; a zero-thickness PEC sheet off the node lattice; and `subpixel_smoothing="kottke_pec"`, refused before any time step on every path.
Graded meshes, multiple devices and subgrids refuse conformal PEC. `forward()` has no `conformal_pec=` argument: on a uniform mesh on one device it takes conformal PEC from a `Boundary(conformal=True)` declaration, and it refuses one together with `pec_mask_override`, `pec_occupancy_override` or `design_occupancy_override`. `optimize()`, `topology_optimize()`, `compute_mixed_s_matrix()`, `differentiable_material_fit()`, the fast path of `vmap_material_sweep()` and a traced PEC shape refuse conformal PEC.
Judge a curved body by a mesh series of at least three refinements.
With conformal PEC a layer of background stays between a dielectric and the flat end of a `Cylinder` or of a turned body, and between a dielectric and any metal in a 2-D model, where less than half a cell of the dielectric lies between its last grid plane and the metal. A round post 14 mm across on a slab 20.2 mm high with εr 38 resonates 36 % high, the same on 1, 0.667 and 0.5 mm cells: such a mesh series does not show it. On 0.333 mm cells more than half a cell lies there, and the error is gone. Choose `dx` so that the contact lies on a grid plane.
A closed-form check of the conformal update, the TM010 resonance of a hollow PEC cylinder (`tests/oracle/test_conformal_convergence.py`), stays marked as an expected failure until a fix lands.

The v2.1 opt-in `run(conformal_pec="cut_cell_floor")` with an explicit half- or quarter-Courant step reduces the measured sphere offset; the q = 0.5 result remains first order and misses the order >= 1.5 target (see the [support matrix](support_matrix.md#conformal-pec-cut-cell-floor-opt-in-v21)).

### Edge-aware y-axis placement refuses one sheet layout

Tracker: none — accepted limitation (refused at default: tests/unit/nonuniform/test_edge_aware_buildable_gaps.py::test_the_refusal_names_blocked_runs_under_each_refused_axis)

A zero-thickness PEC sheet measuring 12 mm along x and 600 µm along y, placed at z = 254 µm with 177.8 µm between each y end and the corresponding domain boundary, is refused by automatic y-axis mesh placement when the maximum cell width and boundary-cell width are each 84.6666667 µm and the maximum adjacent-cell ratio is 1.3. For this input, the diagnostic proposes setting `dx` and `boundary_cell` to 82.55 µm in the y-axis placement call while keeping `Simulation(dx=...)` unchanged. Ask for z in the same call (`axes="yz"`): with z cells of 84.67 µm `run()` then refuses the sheet, because its 600 µm side is solved as 614.7 µm.

```text
edge-aware axis y cannot close under the cell rule.
Axis y:
[0.0, 0.00017779999999999998] m, gap=0.00017779999999999998 m (2.1 dx): this gap closes for no cell sizes at its ends; it closes at nearest_below=0.000139699 m and nearest_above=0.000182359 m.
[0.0007777999999999999, 0.0009555999999999999] m, gap=0.00017779999999999998 m (2.1 dx): this gap closes for no cell sizes at its ends; it closes at nearest_below=0.000139699 m and nearest_above=0.000182359 m.
Rule: max_ratio=1.3, edge_offset=0.35, end cells=8.466666666666666e-05, dx ceiling=8.466666666666666e-05 m (pinned ends exempt), dx/10 floor=8.466666666666666e-06 m.
Use edge_aware_profiles(..., axes='y', dx=0.0000825500, boundary_cell=0.0000825500), the largest dx' found below dx on a 1 % grid (12 bisection steps).
These calls together build every requested axis; keep Simulation(dx=8.466666666666666e-05) unchanged.
```

### Inside a user `jax.jit`, `run()` refuses a single port's S-parameters on a uniform mesh, `until_decay`, `report_every` and a closed-box plane wave

Tracker: none — accepted limitation (refused at default: tests/contracts/test_user_jit_drive_and_probe.py::test_refused_under_user_jit)

On one device, a fixed-step `run()` inside a user `jax.jit` stays within the cross-trace bar of plain `run()` on Linux CPU (9 float32 ULP of the probe peak per step, 1e-4 of the peak summed over the record) for a point current source and for a lumped or wire port, on uniform and graded meshes. The same holds for `forward()` with a traced `eps_override` and a point source or a lumped port, and for `run(devices=...)` and `forward(distributed=True)` with a point source or a lumped or wire port, on uniform and graded meshes (`tests/contracts/test_user_jit_drive_and_probe.py`). A scan with two driven lumped ports also returns its default S under `jax.jit` on one device on both meshes (`tests/contracts/test_lumped_default_scan.py`). On a uniform mesh, call `run()` outside `jax.jit` for S from a single driven port's main record, for S of two or more wire ports (`compute_s_params=False` keeps the compiled fields) or for multi-device S. The same restriction applies to `until_decay` and `report_every` (`test_host_control_keeps_its_user_jit_behavior`). `run()` refuses a closed-box plane wave under `jax.jit` on one device and on several; `forward()` takes it on one device and refuses it on several.

### Each lumped RLC element adds its own block to the compiled time step, so compile time grows with the number of elements.

Tracker: #1946

The time per step and the field values do not depend on the number of elements; the compile does. On a 40 x 40 x 49-cell
box run for 200 steps on one 8-core CPU node, a repeat `run()` on the same `Simulation` took 0.72 / 2.91 / 10.78 s with 0 / 100 / 400
series R+C loads, and the first `run()` 4.4 / 6.9 / 17.1 s; the growth is linear in the count (log-log slope 0.93 over
50 to 400 loads). `run()` compiles again on every call.
What to do: with many elements, call the solve inside one `jax.jit` (for example around `value_and_grad` of the
objective) so that the compile is paid once.

### Under a caller's `jax.jit`, a multi-device run holds whole-domain setup arrays on every device, most of them for dispersive materials

Tracker: #2486

Wrapping a multi-device run in `jax.jit` (`run(devices=...)` or `forward(distributed=True)` inside a caller's jit) puts some of its setup arrays into every device's compiled program as constants of the whole domain, not of the device's slab (#2486). Field values are the same bit for bit on uniform meshes and within 4.7e-8 of the peak on graded ones; device memory and program size grow. A plain multi-device call, with no enclosing `jax.jit`, holds none. This is accepted, not queued for repair: JAX turns every concrete array that a caller's `jax.jit` meets into a constant of the whole program.

Each such array costs every device the same number of bytes:

    bytes per array = n_devices × (⌈nx / n_devices⌉ + 2) × ny × nz × 4

where nx is the cell count along x, the axis the run splits; the 2 counts one ghost row on each side of a device's slab, and each cell holds 4 bytes (float32). This cost does not fall as devices are added. The number of such arrays a model holds, measured on a 25 × 13 × 13-cell box:
- a material with one Debye pole: 13 arrays; with one Lorentz or Drude pole: 11 (Drude takes the Lorentz route; not measured). Materials with more poles: not measured.
- a dielectric without poles, on a uniform or a graded mesh: one array where it fills the domain, two for a slab across it, three for a body that ends inside it (one permittivity per field component), and six if that body also has a conductivity (measured on a uniform mesh). A lumped port adds one. A lossy thin film holds two.
- a thin PEC wire: two masks of 1 byte per cell, not 4.

Example, measured: a Debye box of 25 × 13 × 13 cells holds 13 × 20,280 = 263,640 bytes on each of two devices, and 13 × 22,308 = 290,004 bytes on each of three. By the formula, a model of 10⁸ cells with one Debye pole holds about 13 × 0.4 GB ≈ 5.2 GB on every device, whatever the device count.
What to do: if a model fits only when split over devices, call `run(devices=...)` or `forward(distributed=True)` without an enclosing `jax.jit`. Such a call with concrete float32 materials, in one process with a CPU backend, assembles the whole grid on the host and needs host memory for about 16 float32 arrays of the whole grid plus 2.3 GB (measured on two GPUs with 30, 121 and 311 million cells, a uniform mesh with one lossy block, one metal plate, five probes and no poles or ports; a run of the same model on one GPU needs about 15 arrays plus 1.3 GB); each device then holds its slab.
For a material with one Debye or Lorentz pole (more poles: not measured) that must run under `jax.jit`, the environment variable `JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=1`, set before Python imports jax, lowers the memory. **Do not set it for a model without poles or conductivity: there it raises the memory.** The table compares what each device needs (constants, inputs and temporaries, by XLA's estimate on simulated CPU devices; 25 × 13 × 13 cells, uniform and graded):

| Model | Setting on against off, two devices | Three devices |
|---|---|---|
| one Debye pole | 0.75 | 0.60 |
| one Lorentz pole | 0.80 | 0.65 |
| dielectric that fills the domain | 2.3 | 2.1 |
| dielectric body that ends inside the domain | 1.4 | 1.2 |
| the same with a conductivity (uniform) | 1.1 | 0.9 |
| lumped port | 1.7 | 1.6 |
| thin PEC wire | 1.9 | 1.8 |

With the setting, no constant is as large as one device's slab and no program input is as large as the domain, but more arrays become inputs. In these cases the recorded values are the same bit for bit on uniform meshes and differ by at most 8.2e-8 of the peak on graded ones. Setting it from Python after jax is imported has no effect. The variable is process-wide: it changes how every jax program in the process takes in the arrays its functions close over.

### `preflight()` and `realized_geometry()` keep the model's whole-domain inspection arrays until a solve or `clear_inspection_cache()`

Tracker: #1432

`preflight()` and `realized_geometry()` keep the model's assembly context, its realized-geometry record and the coax
stamp on the `Simulation`, so repeated inspection calls share them. A solve (`run()`, `forward()`, the S-matrix
calculators, `topology_optimize()`) releases them when it is dispatched; a refused solve keeps them, and
`Simulation.clear_inspection_cache()` frees them for a model you only inspect
(`tests/contracts/test_inspection_release.py`). A `realized_geometry()` record you keep still holds the arrays it
refers to: about 40 bytes per grid node after `preflight()` and `realized_geometry()` (42 to 48 on a uniform mesh of
32 768 nodes with a few boxes). Volume bodies add almost nothing to that: each `Box` is kept as its index range and any
other shape as the mask of its index box, where 2.3.x kept 3 bytes per node for each dielectric body and 13 for each
metal one. A thin PEC wire still adds 12 bytes per node. 1.43 GiB of device memory stayed reachable from a kept record's
`conductors` on a synthetic model of 161 thin sheets on 3.05 M cells before the thin-sheet change below; that has not been
measured since. On main after 2.0.0, thin PEC sheets keep only
their plane masks, so the GPU memory these arrays hold no longer grows with the number of sheets (host memory not
measured): a board of 161 sheets on 3.05 M cells, with `preflight()`, `realized_geometry()` and a second model kept in
the same process, completes with the GPU pool capped at about 5.6 GiB at a 0.46 GiB peak, where 2.0.0 ran out of
memory. What to do: call `clear_inspection_cache()` after inspecting a model you will not solve, and drop any
`realized_geometry()` record before a large solve.

### An automatic mesh needs material values that are not traced.

Tracker: none — accepted limitation (refused at default: tests/contracts/test_followed_declarations.py::test_auto_mesh_names_the_traced_material_input)

The wavelength in the materials sets the automatic mesh. Set `Simulation(dx=...)`
from an untraced design before differentiating `eps_r`, `sigma`, `mu_r` or a pole
of `add_material`. Under `jax.jit` this also holds for a sheet's `sigma_bulk`.
`auto_configure` resolves built-ins unless a supplied definition overrides the
name. For a spatial pole map, pass `dx_override=` and check the local wavelength.
The observed `max_eps_mu` remains available when the phase bound is unknown.

The standard plan targets 20 cells per shortest phase wavelength. The reported
resolution uses the widest cell after sheet placement and grading. A requested
pitch or memory budget may give fewer cells. The bound combines scalar pole
contributions on each frequency interval from zero to `freq_max`. Preflight
includes scalar poles in the attenuation length of a conducting volume.
A later dielectric can replace an earlier volume. The planner omits provable
replacements, including coverage by a union of Boxes, and conservatively retains
uncertain overlaps. A PEC declaration leaves the background material in place.

Spheres, cylinders and wires are closed. A cell centre on their surface, a flat end of a
cylinder included, belongs to the body on every side. This keeps a round cross-section
centred on a sample symmetric on a uniform grid. A cylinder drawn from one cell centre to
another fills the cells of both, one more than its length. One that lies in the plane of a
2-D model is sampled as a `Box`. The flat face of a `Box`, an axis-aligned face of an imported
solid and a `Via` layer give a tied sample to the volume starting there.

For the flat face of a `Box` the tolerance in metres is 10⁻⁹ times the local width plus the smaller of
16 float32 epsilons times the absolute face coordinate and 0.0005 times the width.
For 1 µm cells at 0.75 m the cap is 0.5 nm, below the 59.6 nm float32 spacing.
Move the origin closer before converting coordinates to float32. A sphere, a cylinder or a
wire applies this tolerance, taken at its farthest coordinate, to each component of the
distance, and adds two float32 epsilons of its radius or half length, at most another 0.0005
widths. A direct `mask_on_coords` query takes the smallest spacing of its coordinates as the
width; for a single point the limits in widths do not apply. Near the edge of the tolerance
the two sides of a body, or plain and compiled evaluations, can still disagree.

`export_geometry_sdf` spaces samples uniformly between both endpoints of each
axis with at least two samples. A sheet takes the nearer sample plane. If the
distances agree within the rounding tolerance, it takes the lower plane even in the last interval.

### An imported solid loses walls and slots thinner than a cell.

Tracker: none — accepted limitation (warns at default: tests/unit/geometry/test_mesh_thin_features.py::test_closed_slot_and_retained_slot)

`MeshShape` fills the cells whose centre lies in the solid. A thinner wall between two centres gets no cell, and a
slot between two centres closes. Preflight warns (`mesh_import_underresolved`) with the axis and a point of the lost
wall or slot, but only for flat faces across x, y or z; no warning is no proof. A closed metal housing with side
walls of 0.2 mm had none of them on cells of 0.5 and 1 mm, and 3 % of the field inside came out; on cells of 0.25 and
0.2 mm it was closed. Use cells of at most 0.8 times the thinnest wall and at most half the narrowest slot: a slot
that runs at an angle to the grid can close on larger cells. This keeps the wall or slot, not its exact size: the
realized width can still be off by up to one cell. Before the run, count the cells across each wall and slot with
`shape.mask_on_coords(x, y, z)` at the cell centres. `MeshShape.from_file` refuses a surface that is not closed.

### Traced material values on a backend without host callbacks or in a GPU process without a CPU backend (`JAX_PLATFORMS=cuda`) bypass the cell time-step limit.

Tracker: #2755

A `jax.jit`-traced ε or μr on a backend without host callbacks (including MPS on Apple silicon), or in a GPU process without a CPU backend (`JAX_PLATFORMS=cuda`), is not judged against the cell time-step limit, on one device or on several. Below ε·μr = 0.98, such a run goes non-finite with no named refusal ([#2755](https://github.com/bk-squared/rfx/issues/2755)). Concrete values and eager `jax.grad` / `jax.jvp` primals and `jax.vmap` members are still judged on the host. What to do on a GPU: start the process with `JAX_PLATFORMS=cuda,cpu`; the traced values are then judged, on several devices as on one.

## Ports and extraction

### The field at the end of a coaxial port's line has the stray capacitance of the mesh's stairs.

Tracker: #1958

The line of a coaxial port has the impedance of its drawn radii on every mesh. Beyond the line's end, at the aperture and
around the continuing pin, `run()` and `forward()` keep the staircase of the pin and the shell. A bare open end of the
default radii (0.635 / 2.055 mm) then has 48, 31 and 34 fF on 0.4, 0.25 and 0.2 mm cells, read from S11 at 5 GHz, where a
round end has a static 30 fF: the phase of S11 is off by about 3, 0.2 and 0.7 degrees. `compute_coaxial_line_reflection` corrects its own open and
matched ends by a measured factor: static solves are then 1 to 11 % high on 0.5 to 0.2 mm cells. What to do: read the aperture's phase on three meshes; `line_impedances` and |S11| of the line are not affected.

### A coax-fed patch resonates up to 2 % low until its free edges are placed by the edge rule.

Tracker: none — accepted limitation (refused at default: tests/contracts/test_edge_offset_rule.py::test_a_coax_fed_patch_is_refused_until_its_edges_are_solved_where_they_are_drawn)

A synthetic coax-fed patch (15 x 12 mm on a 1.5 mm substrate over a finite ground plate, `add_coaxial_port()` on `run()`)
has its S11 minimum at 7.461, 7.493, 7.519 and 7.535 GHz on uniform 0.30, 0.25, 0.1875 and 0.15 mm cells. The patch is
solved longer than drawn: a sheet's free edge lies 0.354 cell beyond its last node on cubic cells. With the nodes at the
patch's edges 0.354 cell inside the drawing the same meshes give 7.575, 7.584, 7.596 and 7.598 GHz. `run()` refuses a patch
solved more than 1 % off its drawn size (`sheet_effective_size`), unless `snap="declared"` accepts it. On cells fine enough
to pass, this patch still reads up to 0.8 % low. What to do: place the nodes so, as the refusal says, or state the trend of three meshes.

### A microstrip strip drawn past an MSL port to the domain edge is an open stub that can short the port.

Tracker: #1512

rfx ends a two-conductor line at its port: the piece of strip between the port plane and an
absorbing face ends at the absorber's entrance, so it is an open-ended stub. Near the frequency
where that stub is a quarter guided wavelength long, its input shorts the port, the line between
the ports becomes a low-loss resonator and S is wrong. The bad band moves with the overhang length,
not with the mesh, the absorber or the simulation time.
The port refuses the stub, also with `skip_preflight=True`, when an odd quarter-wave resonance of
its effective length lies within a factor of 1.5 of the band the call reads
(`rfx/preflight/line_stub.py`); a stub resonating outside that band is only reported by
preflight, and S is not checked for it. The effective length is the node-to-node
overhang on the grid plus the open-end extension (Hammerstad's closed form for a microstrip; none is added
for a coax pin). The message reports the lengths on the grid and the declared lengths, the extension and the
effective length, and prints the port's grid-node coordinate along its axis.
Start the signal strip at that coordinate (the port's grid node), so it covers the port node
and nothing behind it. The absorber pads lie outside
the declared domain, so drawing the strip "into the absorber" is not possible today.
→ [#1512](https://github.com/bk-squared/rfx/issues/1512)

### The default wire port is a mesh-sized probe.

Tracker: none — accepted limitation (warns at default: tests/unit/ports/test_pec_filament_radius.py::test_preflight_names_a_wire_port_without_a_radius)

`add_port(..., extent=...)`
with `radius=None` acts as a probe of radius approximately `0.20 * dx` on a
square transverse mesh. Refinement therefore changes its series inductance;
it is not a fixed-radius physical pin. Between two meshes, or between two solvers, the
leading difference is the reactance of a thin wire, `j ω μ0 l / (2π) · ln(r1 / r2)`: 6.4 Ω per halving of the
cell for a 3.2 mm probe at 2.3 GHz. The RT5880 patch test compares its |S11| with openEMS after this correction
(`tests/crossval/rt5880_patch`). An antenna drawn with `PolylineWire` needs the same radius on its wires and on the
port: with 0.15 mm on both, the reactance of a 30 mm dipole at 4.5 GHz is -22.5, -25.1 and -24.7 Ω on cells of 3, 1.5
and 1 mm. With `radius=0` on the wires it is still 28 Ω from its next value at 1.5 mm, and preflight names the pair
(`wire_radius_mismatch`). Opt in to `radius=` in metres to use
the local thin-probe model, within `radius <= 0.20 * dx` and a locally uniform
square transverse stencil and uniform spacing along the pin. Axial grading
across the port refuses this model. It is carried by 3-D
second-order Yee `run()` and `forward()`, on one device or several; other solvers,
design-box updates and unsupported traced mesh metrics refuse it.
On one device, `subpixel_smoothing=True` and `"full_tensor"` require the
smoothed permittivity on each pin edge and its four parallel neighbours to
agree with the plain edge mean within 4 float32 ULP of that mean. On an active `"full_tensor"` edge, any nonzero
incoming cross coefficient at either endpoint is refused. A planar face with
zero cross coefficients can pass. If the check fails, move the pin at least
one averaging cell from the face. The four H edges around the pin must keep the
permeability of the plain cells within the same tolerance, even when the radius equals
the lattice radius and the magnetic correction is zero. Smoothing a remote scatterer can
change S11 even when the feed operands agree. The 1e-4 peak S tolerance in
the parallel-plate comparison applies only to its uniform εr 4 domain.

Graded runs and direct graded S-matrix scans accept only `False`, `True` or
`"full_tensor"`, with or without a radius. A radius also excludes `"kottke_pec"`
on uniform meshes because the inverse precedes the stamps, conformal PEC
because it rescales H-edge permeability, and traced permittivity because the
edge comparison needs concrete values.

The 1 % size check uses per-axis fill for a single Box in a smoothing group
or for separate Boxes in a nonperiodic group of disjoint Boxes. It integrates
lines containing fully filled samples for each component. In a nonperiodic
3-D scene with only Box dielectrics, `"full_tensor"` integrates the actual
dual subintervals for each isolated Box, including one-cell slabs and unequal
cell widths. When separate extents are unavailable, the check uses the
volume-equivalent length of the shape or material union if a reference exists.
Standalone `preflight()` checks the cell mask.

The pin may stand in a medium with conductivity or with Debye, Lorentz or Drude poles, on one device or several
(`tests/contracts/test_wire_radius_poles.py`). Pins of 0.025 mm radius between plates were compared
with the closed form from 6 to 14 GHz, in media of permittivity 2 with and without a pole or conductivity: the largest
impedance error was 1.9 to 3.5 % on 0.5 mm cells, 0.3 to 0.6 % on 0.25 mm and 0.06 to 0.10 % on 0.125 mm.
Resolve larger wire ports geometrically with a coax feed or a volume wire.
Each halving of the transverse cell adds `ω·(μ0·ℓ/2π)·ln 2` of series reactance
to a port of length `ℓ` without `radius=`, about 5 Ω per halving at 5.8 GHz for a
1 mm port, so its S does not converge with the mesh. `run()` and `sim.preflight()`
report it (code `wire_port_no_radius`). A YAML lumped port takes `radius:` the
same way, with the same bound and the same refusal.

Give a thin PEC arm its own `PolylineWire(radius=...)` in metres. A pin and
an arm can have different radii. If only one declares a radius, preflight
reports `wire_radius_mismatch`. This includes a lumped port without `extent=`.
With `radius=0`, the arm has the lattice filament's effective radius, which
decreases on refinement.

For each axis-aligned leg, let u and v be the two transverse cell widths,
each averaged over the cells on either side of the wire node. Let d be the
smaller mean and a the declared radius. The lower bound is `0.005 d`. The
upper bound is the smaller of the lattice radius `exp(−γ) sqrt(u² + v²) / 4`
and `0.5 d`, where γ is Euler's constant. The lattice limit is inclusive,
but the half-width limit is strict. On 1 mm square cells, 5 through 198.505 µm
are usable values. On 1 × 4 mm cells the lattice radius is 578.739 µm, but
the filament radius must be below 500 µm.

If a exceeds the lattice radius but is below `0.5 d`, use transverse cells
at least about 5.04 radii wide or refine until `a ≥ 0.5 d` on every leg.
At and above that threshold rfx draws a volume, which must cover cell centres.
A bent wire cannot mix volume and filament legs. Successive filament vertices
must land on distinct mesh nodes. Drop a redundant vertex or refine along
the leg until the mesh separates them.

In 2.3.1 a short axial cell selected volume sampling.
Only the transverse widths now decide. On 1 × 1 × 0.25 mm cells, a z-directed
wire of radius 150 µm between PEC walls becomes a snapped filament. The same
wire with free ends is refused because the axial cells are shorter than 0.5 mm.
A 300 µm radius exceeds the 198.506 µm lattice limit and is still below the
500 µm volume threshold. Both radii previously produced volume wires.
For a volume, refine the transverse pitch to at most 300 µm or 600 µm,
respectively, and check cell-centre coverage. To reproduce a previous rectangular
set of sampled cells, declare a PEC Box spanning those cells.

Adjacent widths across the wire may differ by up to a factor of two. At a free
end, both neighbouring axial cells must be at least half as long as the widest
transverse cell. When either filament has a physical radius, keep their nodes
at least two cells apart unless they meet at a node or share a feed. This includes
a neighbour with `radius=0`. Declare sheet and volume contacts as geometry.
Where a wire's mesh edges lie in a PEC solid, on its surface, on a sheet or on an electric
wall, they are part of that metal: the radius has no effect there, and it acts from the
node where the wire leaves the metal. A wire drawn less than half a cell beside a face can
snap onto it. Draw it at least a cell away if it is to be a separate wire. A thin wire is
perfect metal, as every body of 1e6 S/m or more: the conductivity, poles and `chi3` of its
material are not used.
The radius correction requires static local geometry and second-order 3-D Yee.
It excludes `pec_mask_override` and all `pec_occupancy_override` models, conformal
metal, ADI, subgridding and fourth-order stencils. Smoothing requires uncoupled
corrected edges. The zero-radius filament still accepts both cell overrides.

A port or lumped element keeps its own electric storage. A soft current
source reads the step's corrected permittivity, conductivity and pole weights.
A prescribed field increment is independent of this storage. Each H face carries
at least the largest electric divisor on its four edges, so the wire needs no
reduction of the ordinary Yee time step. The material stability checks still apply.

The correction can shift modes with H along the wire. A free end uses a
line-charge model and changes the inductance of the last cell. For short
arms, nearby metal or a feed spanning only one cell, check convergence with
the physical radius fixed and keep each mesh inside an accepted range.

### 1 − |S11|² of a wire port with a long gap is more than the power fed into the structure.

Tracker: #3730

S11 refers to the voltage of the whole gap. Where the field changes along the gap, the resistors in its cells also
take power among themselves, and 1 − |S11|² counts it. For a 15 mm gap in a 39 mm wire the excess was 0.2 to 5 % from
3 to 14 GHz on cells of 1/3 mm, up to 8 % on 0.6 mm and up to 14 % on 1 mm. Read the fed power from `port_power`, and
keep the gap short against the wavelength.

### With `reference_plane_cells`, S11 of a short or an open can have a wrong phase on lines whose section is not solved.

Tracker: #3766

rfx takes the line impedance and the propagation constant from the mode of the line's cross-section. It measures them
from the voltages and currents at the two planes, N and 2N cells from the port, for a port along x or y, a return that
does not reach the edge of the domain (a finite ground sheet), a third conductor in the section, conformal metal,
smoothing, `stencil_order=4`, a magnetic wall below or above the line or beside it, a section periodic across the line,
an absorber at the near plane, and frequencies without a mode. The same holds where the section at the near plane has
dispersive or Kerr material, wall loss, a sheet with `surface_impedance_f0`, a lumped element, a design box with one
conductivity per edge, or conductor occupancy above 0. A warning names the port and the reason. A compiled call that puts
occupancy on that section is refused. With `pec_occupancy_model='kottke'` any occupancy is measured this way.

The section at the near plane stands for the whole line up to the farther plane, with two effects:

- A slope by single cells is not that of the cells. The cells at the near plane hold the change of the whole line. On
  one line the slope of |S21| by the occupancy of the two cell layers there was -0.33 and -0.35, while metal in one of
  these layers alone changes S by -0.02 and -0.04. Use only the sum along the line, as a design that is uniform along it does.
- A body more than two gap heights away that stands at the near plane alone counts for the whole line. With a
  permittivity of 4 to 10 this moved S11 by up to 0.009 without a message; from 2.5 to 3.3 GHz up a warning names it.

There a total reflection has a wrong phase where the middle of the two planes is a whole number of quarter wavelengths
from the short or open: both differences that the measurement divides vanish. With a short 40 mm from the port and
planes at 10 and 20 mm that is 2.998 GHz: the phase was off by more than 5° from 2.94 to 3.06 GHz and by 86° at 3.00
GHz, on cells of 1, 1/2 and 1/3 mm. The more of the wave a load absorbs, the smaller the error. Run once more with a
clearly different `reference_plane_cells` and compare the complex S11, not its magnitude. The jump in phase moves with
the planes, the right phase does not: where the two runs differ, do not use the one whose phase jumps there.

### A multi-cell wire port's load-plane reflection misses the 2 dB and 0.1 bars on two loads at 25 µm.

Tracker: #1614

A wire port (`add_port(..., extent=...)`) on a coaxial line closed by a load, read at the load plane
over 1–10 GHz with 25 µm cells, gives a reflection magnitude 2.34 dB off at 8.8 GHz on a 2·Zc load and
`|Γ|` 0.103 at 10 GHz on a matched load. The bars are 2 dB and 0.1. Short, open and Zc/2 loads stay inside them.
The error ripples over frequency, with maxima that grow toward 10 GHz.
No message reports it. Only one mesh was measured, so the trend with the cell and the cause are not known.
Check a wire-port reflection on three meshes before using it as a converged number.

### The coax→microstrip transition reads more power out than in.

Tracker: none — accepted limitation (warns at default: tests/contracts/test_coax_msl_deprecation.py::test_transition_deprecation_precedes_admission_and_warns_once_per_call)

The coax-to-microstrip transition is not supported in rfx.
Its status is **not supported (deprecated); removed after 2.3**. Each call to
`compute_coax_msl_transition(...)` emits `DeprecationWarning` before any work.
It returns a matrix that is not passive: on the 0.1 mm test board, with a settled record of 10,000 steps, the wave
driven from the microstrip comes back with 1.08 to 1.11 times its power at 6 to 10 GHz, the wave driven from the coax
with 0.95 to 0.96 of it, and |S12| is 7 % above |S21|. The cause is not known. A record too short for the coax planes
returns NaN. The call refuses it by default (`strict_passivity=True`,
raising `ValueError`); pass `strict_passivity=False` to get the diagnostic matrix
back with a `UserWarning`. Transition S-parameters from this path are not usable
as an absolute power reference. Use the single-family extractors separately
(`compute_msl_s_matrix(...)`, the coaxial two-port and line-reflection calculators)
for a result you can cite within their documented scope.

Part of the excess came from the coax side's plane voltage, which counted the cells next
to the inner and outer conductors at half weight and so read 0.84 of the line voltage on
the 0.1 mm test mesh. With the whole-cell voltage, the short test fixture's |S21| falls
from 3.81 to 3.22 at 6 GHz and its column power from 14.6 to 10.5; the matrix is still
far from passive, and the rest of the excess is not attributed.

### Inside `jax.jit` or under a traced material, and on several devices or with refinement, each source keeps its own waveform.

Tracker: #3074

On one device `run()` and `forward()` store equal source waveforms once and multiply by each
source's own factors inside the step. A source keeps its own waveform of `n_steps` samples where that
factor or the pulse is traced: a current source or port cell inside your own `jax.jit` or under a
traced `eps_override`, `sigma_override` or `pec_occupancy_override`. Multi-device and refinement runs
always store one per source. The stored sources then grow as sources × steps × 4 B (8 B in float64), 80 MB
for 400 sources and 50 000 steps, and the process holds them about 2.4 times at its peak. What to do:
nothing for records that fit; for a longer one use fewer source points, or a source with
`amplitude_kind="field"` and a built-in pulse, whose samples do not depend on the material
(it adds the waveform to the field, not a current).

### Up to 2.3.0 a coax port's S11 near a resonance could be far off on a fine mesh.

Tracker: #3054

Up to 2.3.0 the port read its voltages on planes 8 to 52 cells from the junction. On a fine mesh those planes stood where
the TE11 mode had not yet decayed. On a closed lossless cavity (coax 1 / 6 mm, εr 2.1, 1.5–4.5 GHz), where |S11| is 1, the
worst |S11| was 1.00063, 5.21 and 695.66 at dx = 1.0, 0.5 and 0.25 mm. 2.3.1 starts the planes where TE11 has decayed to
the port's `layout_tolerance`, and returns NaN at a bin whose fitted wave does not propagate. The same cavity, on a coax
line of 100 mm because the port now refuses the shorter ones, reads |S11| within 7e-6 of 1 at each of 735 bins on all
three meshes, with no NaN. S11 of a coax port on a fine mesh from 2.3.0 or earlier must be computed again.

### On an open device end, `compute_coaxial_line_reflection`'s S11 changes with the line length by about 1e-3.

Tracker: #2975

With `termination="open"` the returned S11 changes when the line, and the domain with it, is lengthened behind the probes.
With the probe planes that the calculator chooses, S11 moved by up to 1.3e-3 over six lengths from 120 to 300 mm of a coax of
radii 1 mm / 6 mm (1 mm cells, 1.5-4.5 GHz), and by up to 9.3e-4 over six lengths from 45 to 110 mm of an SMA-size coax of
radii 0.635 / 2.055 mm (0.355 mm cells, 1.8-18 GHz), both filled with eps_r 2.1. That is about 0.01 dB on |S11| near 1. The
largest change sits at the top of the band, and each further length changes S11 by about as much as the one before. With
`termination="short"` S11 moved by at most 4e-6. With `termination="matched"`, which leaves the line open behind its resistor,
it moved by 3.5e-4 from a 150 to a 250 mm line of the first kind. Finer meshes were not measured on this release. Before
2.3.1, when the calculator left its feed end open, the change was up to 4.9e-3 and did not fall as the mesh was refined.

The wave that carries the change travels outside the shell. On the SMA-size line at 4-12 GHz, lengthened
in four steps of 9.94 mm, S11 changes by at most 8.1e-4 per step, and its phase turns with the added
length as a wave of 1.01 to 1.03 times the free-space phase constant does; the wave in the filling would
give 1.45. This holds on 4, 6 and 9 cells across the filling. With a shorted end the steps change S11 by at
most 1.4e-6. An open coax of finite length has this wave on its outer surface, so the change belongs to the
modelled device, line length included.

The change therefore enters at the open device end. In runs before 2.3.1 on the 1 mm / 6 mm line, a shield and a cap over the
matched end brought it down to 2e-9 to 5e-7, a box 40 or 92 mm wide instead of 24 mm did not change it, and a PEC ground plane
at the device plane left 0.32 to 0.70 of it. Whether it passes through the slot between that ground plane's rim and the
absorber or arises at the opening itself is not decided. A radiating device such as an antenna was not measured.

The S11 of `compute_coaxial_line_reflection` and of the `run()` coax port, both referred to the line's own impedance,
differ on an open end of the SMA-size line with 0.5 mm cells by 0.007 at 4 GHz and 0.010 at 6 GHz. The calculator
corrects the stray field of the end and the port does not; without the correction the two agree within 3e-6 there.
Whether the `run()`/`forward()` coax port's S11 changes with the line length on an open
end was not measured.

What to do: on an open or matched end, take the calculator's S11 as uncertain by the change above,
and see its size on your case by running the calculator at two domain lengths along the line and
comparing S11 at the frequencies you read. A shorted end is not affected at this level. `compute_coaxial_two_port` and
`compute_coax_msl_transition` (deprecated) build their lines with the same builder and stamps and
were read only.

### A slow mode above the identification band can affect settling

Tracker: #2977
→ [#2977](https://github.com/bk-squared/rfx/issues/2977)

After decimation, both windows can identify the same filtered image of a slow mode.
Before accepting a record, the settling check screens the last tenth of each
identification window for unexplained high-frequency content at the original
sampling rate. If that content could change a pass, it tries a wider identification
once. The retry targets frequencies that contribute most to the estimated
residual at the read bins. A memory refusal can leave the result undetermined
after the run. If a residual remains after a successful fit, only the affected
passing entries lose their verdict. In a synthetic case the retry recovered a 32.5 GHz
line and a 1.021% share at 7.15 GHz, above the 1% limit.

The finite residual spectrum is a diagnostic. It cannot bound every missing mode.
Weak images can still bias small reported shares. Near a channel null, a small
in-record DFT still amplifies the share whenever the channel is just above its
group's 1% cutoff. If you expect slow ringing above
the specified band, check a longer record and a band that includes the slow modes.

### Which microstrip waves enter S

Tracker: #2393

`compute_msl_s_matrix`, on one device or several, and `compute_mixed_s_matrix`, on one (it refuses `devices=`), use a
single discrete mode: that of the line on the port's side of the first probe. A line whose permittivity, conductivity, permeability, metal or sheets change
between the feed and that probe within two board heights of the strip is refused by name; a change farther out, in `chi3` or
in the parameters of a pole is not seen. A change below that check's 1e-5 does not change the reader. A strip centred on one magnetic wall is solved as the whole strip.
Each drive accumulates four extra complex transverse planes per port and frequency.
The sparse CPU mode solve runs once per distinct port section, not per drive.
Up to five frequencies are each solved. With more it solves 5, then 9, 17 and 33 points spaced for
interpolation until the neglected terms are below 1e-5, and solves the requested frequencies themselves where those are
fewer. A requested frequency that is one of the points is not solved again, so 6, 9 and 17 frequencies can cost up to 9, 12
and 24 solves. Equal sections share their solves only outside `jit`, `vmap` and derivatives.
Up to four are solved at a time, each on one processor core.
Memory and compute cost grow with the cross-section, including absorber cells.
The line's mode is the one that holds more than half of the energy of the section's static field, searched among the 24
modes nearest to the static line. At high frequency under a thick cover of high permittivity the field moves into the cover
and no mode may hold that much; that frequency then goes back to `voltage_current`, as after a failed solve, and S can step
there. So does a frequency so low that the wave turns by less than 1e-4 rad in one time step (33 MHz on cubic 0.25 mm cells).
`mode_bins` marks the frequencies read by the mode, and `wave_reader_reason` says why the others are not. The derivative of a poorly
conditioned mode raises. Settling still describes the original
voltage, loop current and witness channels.

Check `wave_reader` and `wave_reader_reason`. The `voltage_current` reader remains
for fourth-order stencils, any other magnetic wall across the section,
periodic or conformal boundaries, and a first probe at additional conductors, dispersive or Kerr
material, RLC, wall loss, a surface impedance specified at `f0`, the absorber or the domain end.
It also remains where the ground plane ends inside the domain and touches no wall, as under most printed antennas: the domain's own
outer wall then counts as a further conductor. `wave_reader_reason` starts with `msl_section_multiconductor` there. No warning is
given, and S can still move with the probe plane. Read it at two planes and trust it only as far as they agree.
What is drawn there decides, not its value: a pole of strength zero, a given `chi3=0` or a lossy film of conductivity zero
counts as the material it is declared to be. Leave `chi3` out of a linear material. Existing run and uniform-line
admission checks still apply. A V/I dump replays only its voltage/current matrix.
In the mixed calculator the lumped and wire rows keep their voltage. The flux channel measures power at the
first probe and adds the line's loss up to the feed plane, where S is given.

The historical V/I measurements below do not establish mode-overlap accuracy.

### With the voltage and current reader, S between microstrip ports on strips of different width is not scaled to power.

Tracker: #2393

Where `wave_reader` is `voltage_current`, and at the frequencies with `mode_bins` false, S between two microstrip ports is the ratio
of their voltage waves. That is the power-wave ratio only when both strips carry the same power for the same voltage and current. On a lossless step between strips of 1.9 and 5.1 mm on a 1.27 mm board of
permittivity 6.15, S21/S12 was 1.006, 1.019 and 1.030 at 1.5, 3 and 4.5 GHz, and up to 5 % off 1 on another board. The column
powers then lie above and below 1. A longer record or a finer mesh does not change it. For a reciprocal structure take
sqrt(|S21·S12|) as the magnitude of both. S11, S22 and S between two equal strips are right. The `mode_overlap` reader scales each
mode to the power it carries: on the same step in a closed box S21 and S12 agree within 0.1 %
(`tests/contracts/test_msl_mode_reader.py::test_unlike_strips_conserve_power`). On a lossy line the scale keeps S21 = S12, and
the power is the carried one only nearly: within 0.13 % at 0.3 S/m in the board and up to 3.7 % at 3 S/m.

### The microstrip S-matrix can come back non-passive, and says so.

Tracker: none — accepted limitation (warns at default: tests/unit/autodiff/test_msl_forward_identity.py::test_a_nonpassive_extraction_is_named_bin_by_bin_in_one_warning)

`compute_msl_s_matrix(...)` returns the S it extracted; it no longer projects it
onto the passive set by default, so that the S a user reads and the S a gradient
differentiates are one function. When a bin's largest singular value exceeds 1
(beyond float32 rounding) the call warns with the bin count and the worst value,
and `result.sigma_max_excess` carries the per-bin amount. A passive structure
cannot do that: read it as a record that ended before ring-down or a mesh too
coarse for the geometry (`settling_db`, `reliable`), as a thin absorber close
to the line (the next two entries), or as two ports on strips of different width (entry above), not as gain.
`enforce_passivity=True` returns the projected matrix instead. On a reflecting
fixture the raw S is what the record keeps: on settled 40-period records the
microstrip chain battery's open-stub notch reaches a maximum column power of
1.0012, 1.0022 and 1.0028 on 100, 50 and 25 µm cells
(`ladder.notch.max_column_power` in `tests/fixtures/msl_chain_battery/fixture.json`),
inside its 1.02 bar. Why the excess grows as the mesh refines is not
established. No CI test judges the 50 and 25 µm values; the 100 µm drift lock
(`tests/locks/test_msl_chain_battery_drift.py`) holds that mesh's live column
power at or below 1.02.

### A microstrip S-matrix exceeds unit column power when the absorber above the line is close and thin.

Tracker: none — accepted limitation (warns at default: tests/unit/autodiff/test_msl_forward_identity.py::test_a_nonpassive_extraction_is_named_bin_by_bin_in_one_warning)

On a passive microstrip, `compute_msl_s_matrix(...)` can return S whose column
power is above 1 on nearly every bin. On a synthetic board with a 0.3 mm
substrate, the excess is about 0.2 % on a matched thru and 1 % on an open-stub
notch, 0.01–0.05 dB on `|S|`. It grows slightly as the mesh is refined. On that
board, with 1.5 mm of air above the line and 8 CPML layers, the extra power
enters the board region through the top face, from the absorber. With 4.5 mm of
air above the line, or with 16 layers (the default), the column power stays at
or below 1 on every bin from 1.5 to 7 GHz. A wider lateral margin does not
change it.

A power balance on a closed box around the board (diagnostic: one board, one
50 µm mesh, 1.5–7 GHz) measures the same thing directly. With 8 layers, the
top and side faces return up to 0.2 % of the driven power into the board
(2.0×10⁻³, near 5.8 GHz). On this board's |S21| that is at most 0.009 dB. A
record 1.5 times longer moves the balance by at most 0.1 %. With 16 layers on
every face the returned power falls to the noise level (+1.1×10⁻⁴), at 1.26
times the cells of the 8-layer run. Sampling E and H from one absorber profile
at their own Yee positions lowers the 8-layer excess to 0.72 of its size and
does not remove it. The absorber depth matters more than the E/H profile
offset. The returned power follows the strip, not the domain: moving the side
absorbers 6 mm farther from the strip ends changes it by at most 1.3 %, and its
swing over frequency has the strip's one-way transit time (within 3 %). Whether
the thin top absorber reflects the line's near field or is not passive for it
is not measured. Not measured either:
16 layers on the top face alone, other substrates and air heights, and how the
balance moves with the mesh.

An optimiser objective that rewards `|S21|` can exploit that 0.2 % of
returned power. Keep 16 layers (the default) when passivity matters.

The non-passive warning from this call also names too few absorber layers as a
cause. That is the one that fits here: these records ring down to −86 to −95 dB,
and a finer mesh makes the excess slightly larger. Give the line more air below
the top absorber, or keep the default 16 layers.

### An antenna array steered beyond the visible range can read |S| above 1 when the absorber is near.

Tracker: #3068

Past a certain phase step between its elements an array no longer radiates: its field only decays above it. The CPML
does not absorb such a field as it absorbs a wave. If the field reaches the layer, S reports power that no source
delivered, or a loss that is not there. How the layer does this is not measured. Any other near field that reaches a
thin layer is open to the same error, such as a guide below cutoff or a microstrip line (the entries above and below).

Measured on one cell of an infinite patch array: 10 x 10 mm between metal walls, so that neighbours across the H plane
are in opposite phase; an 8 mm patch on a lossless 1.5 mm board of permittivity 2.2, a 50 ohm port, 8 to 12 GHz. Nothing
can leave, so |S11| must be 1. It is within 0.0003 of 1 under a metal lid. Lowest and highest |S11| with the absorber:

| Air above the patch | Layers of 0.125 mm | Lowest | Highest |
|---|---|---|---|
| 3 mm | 12 | 0.93 | above 4 |
| 3 mm | 16 (default) | 0.95 | 2.7 |
| 3 mm | 48 | 0.932 | 1.048 |
| 10 mm | 12 | 0.999 | 1.081 |
| 10 mm | 48 | 0.996 | 1.002 |
| 20 mm | 12 | 0.9999 | 1.0013 |

- The peak is at the patch's resonance, 11.2 to 11.5 GHz. From 8 to 9 GHz the error is at most 0.016.
- A finer mesh makes it worse, because the same number of layers is thinner: with 16 layers and 3 mm the highest
  |S11| is 1.40 on cells of 0.25 mm.
- More layers alone were not enough here, and neither was `cpml_kappa_max` (5 and 15 with 16 layers: 1.10 and 1.43).
- What works: air. The field in this cell falls by a factor e in about 5 mm, so 20 mm are four such lengths.
- To check a model, move the absorber farther away and compare S. A longer record does not remove the error.

Not every array shows it: four monopoles 6 mm high and 5 mm apart, with 3 mm of
air and 12 to 24 layers of 0.125 mm, keep their largest singular value at 0.996.

### On a microstrip line close to a side absorber, fewer than 12 CPML layers change S, and |S| can exceed 1.

Tracker: none — accepted limitation (warns at default: tests/unit/preflight/test_line_side_absorber.py::test_the_measured_lines)

The near field of the strip reaches the side absorbers along the whole line, and a
thin absorber returns part of it to the line. The error therefore grows with the
length of the line. It also grows on a finer mesh, because the same number of layers
is then physically thinner. Preflight names the port, the face and the layers
(`line_beside_thin_absorber`).

Measured on a straight 50 ohm line (eps_r 3.66, substrate height h = 254 µm, strip 2h
wide and drawn 1h from the side absorbers, 0.5 to 5 GHz), as the largest change of an
S entry against a deep absorber (32 layers; 16 for the 128h line), at 3 / 4 / 5 cells per h:

| Layers | 32h between the ports | 64h | 128h |
|---|---|---|---|
| 8 | 0.0022 / 0.0031 / 0.0038 | 0.0069 / 0.0093 / 0.0111 | 0.018 / 0.024 / 0.029 |
| 10 | not run | 0.0029 / 0.0042 / 0.0054 | 0.0066 / 0.0101 / 0.0132 |
| 12 | 0.0003 / 0.0006 / 0.0008 | 0.0008 / 0.0014 / 0.0021 | 0.0020 / 0.0035 / 0.0049 |
| 16 (default) | below 0.0002 | 0.0001 / 0.0002 / 0.0004 | reference |

The power out of the 128h line is up to 2.6 % above the power into it with 8 layers,
0.9 % with 12 and 0.15 % with 16, at some frequencies, and lower than it at others.
Preflight is silent from 12 layers on, so keep 16 (the default) or more on a long line
when passivity matters. Measured on the 32h line with 8 layers: the side faces alone
make this excess, and a record twice as long moves S by at most 2×10⁻⁵. With the strip drawn 3h from
the side absorbers, 8 layers change S of the 64h line by at most 0.0019, and preflight
is silent there. The distance is read to the solved strip edge, and metal that stands
between the strip and the absorber is not considered. Not measured: other substrates and strip widths, distances between 1h
and 3h, frequencies above 5 GHz, and graded meshes.

S reports this growth because the mode of the line itself grows in the run. On a strip 4.2h from the side absorbers and 3h
below the top one (eps_r 2.2, h = 0.8 mm, 4 cells per h) the power of the mode rises by 0.50 % over 8 mm at 12.7 GHz with
8 layers, by 0.12 % with 12 and by 0.01 % with 16.

### The fitted microstrip propagation constant differs from the Hammerstad–Jensen closed form, and the difference is not attributed.

Tracker: none — accepted limitation (diagnostic, does not enter the result: tests/unit/sparams/test_msl_fitted_beta_does_not_enter_s.py::test_s_is_bit_identical_when_the_fitted_beta_is_wrong)

The fitted `beta` sits off the
closed form on every in-band bin, by an amount that changes with the cell size;
no trend is claimed, because the strip was one cell thick in each measured run.
It is a diagnostic that does not enter S (pinned by a test), so it is not a bias
on the phase of an S-parameter. #830 is closed as characterized.

### Microstrip `Z0` and `beta` are unreadable when the probes sit near a reflector.

Tracker: none — accepted limitation (diagnostic, does not enter the result: tests/unit/sparams/test_msl_power_normalization.py::test_reference_metadata_is_neither_fitted_z0_nor_the_50_ohm_load)

The N-probe fit rides the standing wave instead of measuring the
line: the fitted `Z0` follows the reflection's ripple, while `reliable` can stay
True on every in-band bin. `S` itself is referred to each port's declared
`impedance=` (`reference_impedances`), with its waves formed at the analytic
Hammerstad-Jensen line impedance (`line_impedances`), not at the fitted `Z0`. Judge by
`probe_clearance` and `beta_railed`, not by `reliable`; the
fix is a longer uniform feed or a moved reference plane. Every warning about
this condition carries one shared text (`rfx.preflight.msl.MSL_PROBE_CLEARANCE_EFFECT`).
Settled in #726 (closed): the guard and preflight used to contradict each other
about this, and a measurement decided it.

### Microstrip `Z0` and `beta` at 0.50–0.81 GHz change by up to 2.1 % with parts of the board far from the probes, while S does not.

Tracker: #3065

`compute_msl_s_matrix(...)` fits each port's `Z0` and `beta` from the voltages at its probes, which span `(n_probes - 1) * n_probe_spacing` cells.
At bins where the line's phase across that span (`beta` times its length) is small, the fitted values change when parts of the board far from the probes change.
On three of these layouts, measured with float64 runs beside them, float32 rounding in the running DFT sums made part of these changes; the sums are now compensated. At 0.50–0.81 GHz the change still reaches 2.1 % and its cause is not isolated. Two identical builds give bit-identical values, so it is not run noise.
One board was measured: εr 3.66, h 254 µm, strip declared 600 µm and solved 651.9 µm (cells of h/3), 5 probes 2 cells apart (0.677 mm), 0.5–5 GHz in 30 bins.
Every number in this entry but the last paragraph's is from float32 runs, rfx's default precision.
Only the feed's distance from the domain's x faces (3.6 to 65.6 cells) and the CPML depth (8, 16 and 32 layers) changed. Each of the other 23 layouts was compared bin by bin with the 47.6-cell layout of the same depth (4.53–5 GHz is marked unreliable on those reference layouts and was not compared):

| phase across the probes | bins | largest change in `Z0` | largest change in `beta` |
|---|---|---|---|
| 0.012–0.020 rad | 0.50–0.81 GHz | 2.1 % | 2.0 % |
| 0.024–0.043 rad | 0.97–1.74 GHz | 0.88 % | 0.81 % |
| 0.047–0.107 rad | 1.90–4.38 GHz | 0.93 % | 0.94 % |

At 0.50 GHz the returned `Z0` ran from 44.2 to 45.1 Ω on this one line.
`probe_clearance` was `satisfied` on every layout and `reliable` was True at 0.50–0.81 GHz on every layout, so neither marks these bins.
Neither fitted value enters S: across these layouts no S entry changed by more than 4.9e-4 at any bin.
Neither the `Z0` warning nor the `beta` scan's ±35 % warning fired on any of the 26 layouts. The `Z0` warning points to `fit_span_phase` and `fit_amplification` and does not advise a finer mesh: with the probe counts fixed in cells, a finer mesh shortens the span and the phase across it.
Do not quote `Z0` or `beta` from a bin where the phase across the probes is below about 0.016 rad: at 0.012 rad (0.50 GHz) the change exceeded 2 % on this board, and at 0.016 rad it did not.
That edge comes from one board on one mesh; no layout with a longer probe span was measured.

In float64 runs of two of these layouts (feed-to-face 3.6 and 6.6 cells, 16 CPML layers) with 17 probes, the part of the returned `beta` that changed with the layout fell with distance from the driven port's feed. Fitted per bin at 1.43–4.22 GHz over probe windows centred 11–19 h from the feed (h the substrate height), it is under 1 % from 8.3 h from the feed to the first of 5 probes 2 cells apart (9.7 h to their centre). That distance lies below the measured windows and is an extrapolation of the fitted fall. At 1 read bin the difference did not fall with distance, and it is left out. The distance is not shown to carry to 8 CPML layers: on an 8-layer layout the table's 0.94 % (2.52 GHz, probes centred 11.0 h from the feed), carried toward the feed with the fall fitted on the 16-layer layouts, reaches 1 % with the probes centred about 10.7 h from the feed, against about 9.9 h on 16 and 32 layers by the same step. The feed and the board end behind it were not separated, and a part common to all layouts is not seen. This concerns the returned `beta` only: S does not use it. It is not a clearance rule for the field launched at the feed.

### Where the microstrip port reads voltage and current, |S11| and |S21| move with the probe position

Tracker: #2393, #2270

By default the port projects the fields onto the mode of its own line (`wave_reader="mode_overlap"`), and the reading does not depend on the probe plane: on three matched lines with the first probe at 5h, 12h and 25h from each port, |S11| changes by at most 0.0005 and |S21| by at most 0.0011 over the band (`tests/oracle/test_msl_probe_offset_spread.py`; εr 2.2, h 0.8 mm, to 12 GHz; εr 3.66, 0.254 mm, to 40 GHz; εr 10.2, 1.27 mm, to 12 GHz; cells of h/4, h/3 and h/4).
Where the result says `wave_reader="voltage_current"`, with the reason in `wave_reader_reason`, the port splits voltage and current at one constant impedance, the Hammerstad–Jensen Z0 of the declared strip. The line's own impedance changes with frequency, and near the port the voltage and the current also hold field that does not belong to the line's mode.
On the same three lines that reader spreads |S11| by 0.043, 0.110 and 0.173, and |S21| by 0.010, 0.009 and 0.023. On the first line |S21| exceeds 0 dB by up to 0.096 dB above 10 GHz, and power read as V·I* differs from the real flux by up to 10 % within about 10 mm of each feed plane.
With that reader, place the first probe plane 12 mm or more from the feed plane on lines like the first one (`add_msl_port(..., n_probe_offset=...)`, in cells), and keep the offset fixed when you compare designs.
On a line with a stub the default reader has not been measured against the probe position.

### Microstrip first-probe distance at the default 5h offset

Tracker: none — accepted limitation (warns at default: tests/unit/autodiff/test_msl_forward_identity.py::test_the_raw_path_warning_has_a_rounding_floor)

(a) On the stored thru at the default first-probe distance of 5h (h is substrate thickness), the peak of C=|S11|²+|S21|² rises from 1.0202 to 1.0222 to 1.0243 as cell size decreases from 50.8 to 42.33 to 36.29 µm; the band minimum falls, and changes in solved strip width and physical CPML thickness prevent a fixed-geometry convergence claim.
(b) Provisional, on one wider-clearance fixture and one 50.8 µm mesh: placing both first V/I probes at 12h or 16h keeps C within 0.3% of one at all 81 frequencies from 20 to 40 GHz.
(c) For current calculations, set n_probe_offset so the first V/I plane is at least 12 substrate heights from each feed, and check |S11|²+|S21|² against one on a lossless line; this first-column check does not establish full-network passivity.

### Above a waveguide port's second cutoff, `normalize="flux"` with one mode reports the power of every mode.

Tracker: #3966

`compute_waveguide_s_matrix(normalize="flux")` takes |S| from the whole power through the port's plane. With the default
`n_modes=1`, a device that turns part of the wave into a second propagating mode then reads too large: a guide 22 mm wide
with a block at one side wall gives |S11| 0.60 where 0.35 is right, and |S21| 0.80 for 0.55, at 18 GHz (TE20 propagates from
13.6 GHz). The same holds for a port driven in TE20 while TE10 travels. A warning names the port and the other mode. Where no
other mode travels, or the device excites none, the value is right.

What to do: use `normalize=True`. On a uniform mesh `normalize=False` and `n_modes=2`, or as many as propagate, are right too.

### A conformal wall fills the wider part of a guide beside a narrower port.

Tracker: #1373

With `Boundary(conformal=True)` on side walls rfx closes the domain at the narrowest port aperture, along the whole guide. That is
right only where the whole guide has that width. A wider part is filled with metal down to the width of the narrow port, and no
message says so: on a step from 24 to 18 mm with `normalize=False` the column powers are 1.07 and 0.94 to 0.98 from 9.5 to 12
GHz, and 1.000 without `conformal`. With `"flux"` the powers are 1.000 and hide it: |S11| at 12 GHz is 0.000 where 0.085 is right.

What to do: where a port is narrower than another part of the guide, draw the narrow part's walls as PEC boxes, leave
`conformal` off and use `normalize=False`. `normalize=True` and `"flux"` refuse such a port.

### The exported openEMS script can hold other metal than rfx solves.

Tracker: #3967

The script writes metal as it was drawn, and openEMS makes a mesh edge metal when its midpoint lies in the drawn shape. Where a
face lies between mesh lines that differs from rfx: a sheet whose edge lies more than half a cell past a line comes out one cell
wider at that edge, a block whose face stops short of a line by less than half a cell one cell shorter, a round pin thinner, and
a thin wire further from a line than its radius is missing. The header of the script names the four cases, not where they occur.
This follows from openEMS's rule for metal edges; openEMS was not run on these models.

What to do: put the edges of metal on mesh lines before exporting, and compare the metal of both models before the results.

### Weak waveguide reflections depend on the DFT summation order

Tracker: #3358

In a custom stepping loop, `update_overlap_dft` adds each complex term directly.
The default `extract_waveguide_sparams` replays the recorded voltage and current
in blocks. It compensates for rounding when adding the block totals, but each
block still rounds internally. Both paths use the same samples and time stamps.

When V and ZI nearly cancel, small errors in either spectrum can change the
reflected wave by a large fraction of its amplitude. Compare the absolute
complex S11 difference on the incident wave scale. For weak reflections,
retain the V/I traces and use double precision for both the DFT sums and
the wave separation V − ZI. In JAX, enable 64-bit mode before creating the
arrays so that complex128 inputs retain their precision. A longer record
alone need not improve agreement.

### Differentiating a waveguide port section

Tracker: #3243

For single-mode ports, `compute_waveguide_s_matrix` and `forward()` give the first derivative of S by the
permittivity, conductivity or permeability of any cell, also of the cells a port reads and launches in. The derivative
is taken at the homogeneous, lossless fill the run holds over the port, so the conductivity there is zero. Under plain
`jax.grad`, `jax.jvp` and `jax.vmap` this may be another fill than the drawn one. A batch over several fills is refused:
all its entries need the fill of the first. Inside `jax.jit` or `jax.checkpoint`
the value is not known when the port is solved, and the port takes the **drawn** fill: another one is refused at run
time. Draw the fill of the run there, or take the derivative outside. A traced permittivity or permeability number, of
the fill or of any other body, hides the drawn fill inside such a call: the port is then solved for vacuum, and a filled
guide is refused at run time. Draw the model with plain numbers there and pass what varies as `eps_override` or,
in `forward()`, as `mu_r_override`. On a graded mesh `compute_waveguide_s_matrix` does not compile
with a traced override at all: it stops with JAX's `ConcretizationTypeError`, in an empty guide too. Take the derivative
outside `jax.jit` and `jax.checkpoint` there.

The material behind a port's source is lead, not device. A change of the cell behind the source changes the lead and
the impedance S is referred to. Every cell further in is device, also between the source and a `reference_plane`: that
plane moves the phase of S along the declared lead and changes no other reading.

The slope is that of the value rfx returns, once the record is long enough. With `normalize="flux"` a record that ends
too early gives another one: 0.189 instead of 0.231 after 350 steps in one guide, right from 1500 steps on. The call
warns there that the settling check has not passed. For the port that looks towards lower coordinates (direction "-x", "-y"
or "-z") the cell just inward of the plane its waves are read at is outside the checked section, but the port still
reads half a cell into it. A change in that one cell is therefore read wrongly, in value and in slope alike. In a guide
of permittivity 2.25 on cells of 2 mm the error is 10 to 24 % of the slope of S by that cell with `normalize=False`
and in `forward()`, and with `normalize="flux"` 16 % for permittivity and up to 94 % for conductivity (TE10). Keep one cell
between that plane and the design: move the port away from it, or set a smaller `ref_offset`.

With `normalize="flux"` the reference guide holds the fill of the run as a fixed number. What the absorbers at its ends
return is then subtracted from S11 in value but not in slope, so the slope of S11 carries the change of that echo, as it does with
`normalize=False`. In a 24 mm wide guide of permittivity 4 at 10 GHz it is 2.5, 0.10 and 0.020 per unit
of permittivity on cells of 4, 2 and 1 mm, beside a slope of S21 of 4.3, 2.9 and 2.7. In a matched
guide the size of S21 is touched in second order: its slope is 0.37, 1.2e-3 and below 2e-4 where it should be zero.
Beside a reflecting device it is touched in first order, and near cutoff the error can exceed a small slope: with a lossy
insert and the TM11 mode the slopes of the sizes of S11 and S21 were 0.025 and -0.0031 instead of -0.015 and -0.0017.

`normalize=True` refuses a traced override, and so does a port of several modes. A second derivative by material over
a port section is refused; by a body between the ports it is available.

### A waveguide port built without a uniform Grid is unchecked in a caller's own loop.

A configuration built with scalar `dx` or a graded grid warns when the aperture exceeds the declared guide size by more than half the last cell on either transverse axis; the walls remain unchecked when stepped through `inject_waveguide_port` and `update_waveguide_port_probe` in the caller's own loop.
A whole node plane there drives and reads the row outside the high electric wall; use the cell span `(0, n - 1)`, as `Simulation` builds it.

Tracker: none — accepted limitation (warns at default: tests/unit/ports/test_waveguide_whole_plane_aperture.py::test_initializers_warn_without_uniform_grid)

### WR-90 S-parameters near cutoff need a record of about 16 000 steps at a/45.

Tracker: none — accepted limitation (warns at default: tests/unit/sparams/test_settling_witness.py::test_settling_populated_and_truncation_warning_fires)

Below f/fc = 1.2 the guide's slow group velocity rings long after the source
ends. In an empty WR-90 at 7.0–7.9 GHz (f/fc 1.07–1.20) on a/45 cells |S11|²+|S21|² is within
1.5e-3 of 1 at 8 000 steps, 4.2e-4 at 16 000 and 1.9e-4 from 32 000 on. With `normalize=True`
the settling check passes from 12 000 steps on (−61.9 dB; −65.3 dB at 16 000, also with
`"flux"`). With the default `normalize=False` it does not pass at any length up to 128 000 steps,
although S no longer changes; its advice to lengthen the record does not help there.
Give `n_steps` explicitly when the band starts below 1.2 fc.

### MSL S-parameters under `eps_override` refuse an override that varies under a port line, and a call under `jax.jit`

Tracker: none — accepted limitation (refused at default: tests/unit/sparams/test_msl_feed_shift_eps_override.py::test_override_varying_along_the_shifted_length_is_refused_by_port_name)

`compute_msl_s_matrix(eps_override=...)` moves S from the probes to the feed planes along the line the override sets under each port (its beta and Z0; the gradient carries that term). Two cases are refused by name:

- an override whose permittivity varies under a port line between its feed plane and its first probe. The move uses one line over that length; keep the override uniform there or move the probes with `n_probe_offset`.
- a call under `jax.jit`, where the override has no values to check (`::test_override_without_values_is_refused_under_jit`). Call it outside `jax.jit`; `jax.grad` and `jax.jacfwd` work.

### A two-stub microstrip stopband filter's group delay is at the 1 % bar against HFSS, and its stopband minima are shallower

Tracker: #2203

On a two-stub microstrip stopband filter on the edge-aware non-uniform mesh (`rfx.mesh_edges.edge_aware_profiles`),
the passband group delay over 5.0–5.6 GHz is 0.7 to 1.0 % above an HFSS reference at h/12, where h is the substrate
thickness: at the 1 % bar. It falls with the mesh, from 1.1–1.4 % at h/4 over 0.8–1.1 % at h/8. The range is the choice of
the line constant (HFSS's or rfx's own, 0.6 % apart) and impedance (50.8 to 51.5 Ω) that move S along the feed lines to
HFSS's ports. Near the stopband edges the per-bin
difference is larger and not flat. The stopband minima are shallower in rfx: −35 and −41 dB, against −39 and −59 dB in
HFSS. The cause of that is not known. On a uniform mesh the delay gap is larger,
because a free PEC sheet edge is solved 0.35 cell beyond its last node.
The delays above were read with the `voltage_current` reader. With the default `mode_overlap` reader the gap is 1.25 % at h/4
and 1.02 % at h/8, read with rfx's own line constant.
With `mode="eigenmode"` and the `mode_overlap` reader the gap is 1.25 to 1.6 % at h/12, above the bar. The range is again the
choice of the line constant and impedance.

S also changes with the length of the feeds, because of the feed itself and not of the plane where S is read. With feeds 12.5 mm
longer (h/4, `mode_overlap`), `S21` changes by about 0.008 (−42 dB) over 6.5 to 10 GHz. In the passband that is at most 0.30 dB.
The stopband minima go from −37 and −43 dB to −42 and −61 dB. Moving only the first probe plane, by 2 to 12.5 mm, changes `S21` by at
most 0.0004. A further 12.5 mm of feed still changes it by up to 0.005. The end of the strip behind the port and the shape of its
source do it. No message reports it (largest singular value of S 1.006). Where `|S21|` below about −35 dB matters, run once more
with clearly longer feeds and trust the depth only as far as the two runs agree.

### Microstrip S-parameters on a dispersive board are referred with the line of another board

Tracker: none — accepted limitation (warns at default: tests/unit/sparams/test_msl_line_material_warning.py::test_identify_only_the_material_on_each_port_line)

Where the substrate at a port holds Debye or Lorentz poles, the result says `wave_reader="voltage_current"`, and
`compute_msl_s_matrix` and `compute_mixed_s_matrix` move S to the feed with a closed-form line that knows `eps_r` of one
cell under the strip and not its poles. The fields are right, S is not. On 1 mm of
board with relative permittivity 4.4, written as 2.0 and a Debye step of 2.4 with its pole at 2 THz, the phase of S21 is
off by 10, 22 and 45 degrees at 2, 4 and 8 GHz, and |S11| at 8 GHz reads 0.47 for 0.04. A finer mesh does not help.
rfx warns and names the port and what it found under the strip. On a dispersive board pass `eps_r_sub=` to the ports, the
permittivity at the frequency you read. It is one number for all frequencies, so with a pole inside the band make one run
for each frequency you read.
A magnetic board (`mu_r` other than 1) is right where `mode_bins` is true, the default case: the port then reads the mode
of its own line, `mu_r` included. Elsewhere the closed-form line leaves `mu_r` out too, and there is no way around.

### On a lossy line or fill, |S| at the reported reference plane is |S| at the plane where it was measured

Tracker: #2944

A port measures its waves at one plane and moves them to the reported reference plane. The move multiplies them by
exp(∓jβs) with a real propagation constant β. The attenuation α over the shifted length s is left out.

Where the move happens:
- the microstrip calculators move S from probe 0 out to the feed plane, but only at the frequencies read by voltage and
  current: all of them where `wave_reader="voltage_current"`, and those with `mode_bins` false where it is
  `"mode_overlap"`. Where `mode_bins` is true they use the solved complex constant α + jβ: the loss is already in S, so do
  not correct it again;
- the waveguide port moves its waves from the modal record plane to `reference_plane`;
- the opt-in wire reference planes (`reference_plane_cells`) carry S to the port with the solved complex constant α + jβ:
  the loss is already in S, so do not correct it again. Only a port or frequency that a warning names as measured from
  its two planes is moved with β alone.

On a lossless line nothing is lost. On a lossy substrate, a lossy fill or a conductor with loss, the phase is right and
the magnitude is that of the measuring plane:
- a move outward, away from the device (the microstrip feed plane read by voltage and current), reports |S11| high by exp(2αs) and |S21| high by
  exp(α(s₁ + s₂));
- a move inward reports them low by the same factors.

For example, a microstrip on h = 1.0 mm, εr 4.4, tan δ 0.02 with probe 0 at 5 mm from the feed has α_d ≈ 2.1 Np/m at
6 GHz. Its feed-plane |S11| reads about 0.18 dB high. This is an estimate from the dielectric-loss formula, not a
measurement.

Until it is fixed, take a waveguide port's reference plane at the measuring plane, or correct |S| by the line's α yourself.
A microstrip result needs no correction at the frequencies where `mode_bins` is true; elsewhere the distance from the feed
to the measuring plane is in `reference_plane_offsets_m`. The fix moves S with α + jβ for the remaining port kinds too.

### Long records can lose precision in direct DFT sums

Tracker: #3035

For long port records, use `Simulation.run()` or `Simulation.forward()` where available. Their running port
spectra use compensated summation, including the coax voltage, lumped and wire channels, drive references,
reference planes and ring-down emulation. Field planes, flux monitors and point-probe DFTs also use compensation.
Waveguide extraction replays recorded modal voltage and current with compensation across blocks. The design-region
sums of `gradient="adjoint"` are compensated too. Streaming and replay keep the low bits of a concrete time step
when frequencies are traced, and of concrete frequencies when the time step is traced. A traced float32 input
uses its float32 value. Precision lost before passing the input to rfx cannot be recovered.

Direct complex64 additions can accumulate rounding error over a long record. The following paths still use them
when working in complex64.

- Explicit calls to `update_floquet_dft` and `update_overlap_dft` sum the tangential fields and modal overlaps
  directly. The simulation drivers do not call these helpers.
- Eager lumped and wire probe updates and their drive references, `extract_s_matrix`, `extract_s_matrix_wire`,
  `probe_loop` and `UniformSlabPorts.update` use direct sums. See the [support matrix](support_matrix.md).

NTFF time samples already use compensation. The later JAX far-field transform sums spatial blocks.
The ring-down tail routines reduce saved records offline, with complex128 chunk products on the host.
Neither operation is a per-step port accumulator. If a passive port appears to return more power than it
receives, check the power balance before interpreting the result.

## Ring-down completion and the early stop

Ring-down completion (extrapolating the time signal past the end of the run from fitted decaying poles; cf. the CST AR filter).

Ring-down completion, kept amplitude and non-decaying kept content, in `run(ringdown=)`, the settling check and traced `forward(ringdown=)`, read the filtered joint fit when samples are decimated. The joint columns are the guarded kept poles followed by every finite discarded-growing pole from the same extraction. Discarded-growing amplitude and finite-window content read the raw-window joint fit on those same columns. A traced `forward(ringdown=)` report repeats the extraction and both fits on the host in float64 under the same rule, so its poles and values equal `run(ringdown=)`'s exactly; the traced completion uses its own traced record, which can differ from the host record at float32 rounding and is checked by the traced witness. This raw content share is conditional on the identified poles and can include raw projection bias. Conditional coefficient uncertainty and identified flags are diagnostics, not acceptance gates. Joint capacity overflow refuses with `joint-pole-capacity`. Factor 1 preserves its previous completion. Harminv amplitude and phase retain their current fitting window. Pole frequency, decay and Q continue to come from the pole estimator. A small fitted residual does not establish that the pole model contains all of the signal: out-of-band aliases, guard-discarded modes and weak in-band modes omitted by rank selection can still leave an unmodelled tail. The reported tail therefore does not bound missing spectral content.

The settling verdict reads the S entry's record-end error: a channel's tail share can exceed 1e-2 at a band-edge bin while the S error stays below it (shorted line at 38 ns, 13.49 GHz: 1.07e-2 against 0.0048).

### Derivative of a completed ring-down right beside a growing pole

Tracker: #3930

A growing pole is left out of the completed value, and the derivative accounts for its motion by fitting it together
with the kept poles. On a record that is not decimated for pole identification, this fit is used where the growing
poles can move the record by more than the fit magnifies a small error of the record: 1.2e-5 of the record in single
precision, 100 times its rounding, and 3e-9 in double precision. All poles of a record then take their derivative from
it. Otherwise the derivative ignores the growing part.

The magnified rounding matters where poles lie much closer together than one resolution cell (the inverse length of
the identification window), where the growing part is weak, or where the damping is very small and the amplitudes move
much more than it does. In a sweep of about 1,000 groups of two to four poles with neighbours 0.03 to 1.5 cells apart,
and growing parts of 1e-3 to 10 times the kept mode, the slope of 1/Q was more than 1 % off in 9 groups in single
precision, 65 % at worst, and in none in double precision. Four poles within a tenth of a cell can still give a wrong
slope of the completed spectrum in either precision.

In about 4,000 further records the growing part was weak and stood still, while the amplitude moved 5 to 20 times as
much as the damping. In double precision the slope of 1/Q was right to 0.1 %. In single precision the gradient that rfx
returns was 0.7 % off in the median, more than 3.6 % in one record of ten and 19 % at worst. Ignoring the growing part
in all of them gives 1.3 %, 4.2 % and 19 %. The caller's own sum over the record in single precision adds rounding of
the same kind: 1.1 % in the median, more than 14 % in one record of a hundred and 74 % at worst. The value is not
affected. Double precision or a longer record separates the poles.

### Mode amplitude and phase after decimation

Tracker: #3174

On a ring-down window filtered and decimated for pole identification, the mode amplitudes and phases returned by `matrix_pencil`/`harminv`, `matrix_pencil_from_probe` (including its deprecated alias) and `Result.find_resonances` are still fitted to the original unfiltered samples. Strong content removed before identification can bias them. Kept completion and kept-tail settling shares use the common filtered objective. Discarded-growing content deliberately uses the separate raw joint objective described above.

Filtering only the fitted data without accounting for the same filter on the exponential basis is not a validated workaround. See [issue #3174](https://github.com/bk-squared/rfx/issues/3174).

### A return slower than the echo-delay bound can still arrive after the record ends.

A settling pass or a completion needs 2.05 longest round trips in its identification window.
The bound uses the realized domain diagonal, the largest phase index and the waveguide group velocity.
Each mode contributes only its travelling read frequencies, evaluated on the longest cell it crosses.
The slowest group speed relative to the speed of light in that medium sets the group factor.
A return outside the bound can still arrive after the record ends and be missed.
The echo-delay bound does not cover a return whose path exceeds the domain diagonal, such as a meander, a slow-wave structure or several bounces.
On dispersive media the echo bound covers the phase index; the group delay near a resonance can exceed it: below a Lorentz pole at 8 GHz (eps_inf 4, κ = ω0², δ = 0.1·ω0) read over 2–4 GHz the group index at 4 GHz is 2.479 against the bound's 2.307, and below a pole at 9 GHz with ω0/δ = 57 (eps_inf 2, mu_r 1.5) over 0–12 GHz it reaches 47.9 at 8.78 GHz against 6.74.
Just above a cutoff frequency fc the group speed is c·√(1 − (fc/f)²), which is zero at fc. A record can pass once it holds 4.1 round trips of the domain at c over the largest index, or 2.05 round trips after the source ends if that is later. A slower return can then be missed: in a hollow guide driven without a waveguide port, within about 3 % above the cutoff for a short pulse at the start of the record, and within up to about 15 % when the pulse comes late. A model with a Drude medium does not pass this check: its delay has no finite bound, so the status is `undetermined`.
In a hollow guide 15 m long, read 0.32 % above its cutoff on the mesh, in double precision, records of 491 and 982 ns both got `pass` and agreed within 0.03 %, while a record of 2.14 µs, which holds the first return, changed the value by 68 %, on cells of 3.75 and 2.5 mm; the return came 1.18 µs after the pulse.
What to do: on such a structure, estimate the slowest return at the frequencies you read: 2L over the group speed, with L the full length of the slow section along the path that the wave takes (unfolded for a meander). Above a cutoff, use the read frequency closest to it, and do this for every cutoff below a frequency you read, since each mode of a guide has its own; in a filled guide divide c by the index of the filling. The mesh lowers a cutoff a little: by up to 1.2 % with 6 cells per half wave of the mode across the guide, by up to 0.3 % with 12. TE10 has one half wave across the width, TE20 has two. So treat a read frequency that close below fc as lying just above it. Near a Lorentz pole use the group index there. At fc itself no record is long enough. Run past the slowest return, counted from the end of the pulse. Then keep doubling the record until the complex result, and separately its derivative, stop changing. Without `ringdown=` that comparison does not depend on the pole fit. If the delay is unknown, two records that agree do not show that the result has settled.

Tracker: #2846

### The pre-run echo-delay helper does not cover values traced through a compiled run.

In a graded decay run with a design box, the propagation bound uses the design cells. The energy check uses
the permittivity of each electric edge. A held feed edge keeps its background value even inside the box.

`echo_delay_bound(grid, sim=sim)` sizes a record from the declaration. Its bound is at or above the one every run of that declaration on the same grid judges with, the smoothing term included. Where a run builds inputs that the declaration does not hold, it is refused by name: a waveguide, coaxial, microstrip or Floquet port, a lumped RLC element, a dispersive medium, an impedance port beside a PEC sheet or wire, or a smoothing shape (not a PEC conductor) whose eps_r is not a positive number. With `sim=` it is refused inside `jax.jit`.
A traced material value on a fixed mesh stays inside the declaration. A `forward()` material override, a design box, a traced cell width, or any traced value a shape reads (a dimension, position, exponent or other parameter) is a run input outside it. With x64 off a compiled run then decides in float32 which cells a shape covers. The coordinate term in the tie band is about 3e-5 of a local width at 16 uniform cells from the origin and stops growing at 0.0005 local widths. At large offsets even one float32 spacing can exceed this cap. Move the origin closer before casting the coordinates.
What to do: for such a run, and for a refused scene, size the record from the `settling_echo_bound` that the run attaches; a run of a few steps already holds it. Do not pass the helper's bound as `echo_bound=` there.

Tracker: #3426

### Forward ring-down checks run when you read the report.

Tracker: #1961

A finite `forward(ringdown=...)` spectrum can fail a check. Read
`result.ringdown.report.ok` on a concrete result before using the completed
S-parameters or probe spectra. The first read warns about failed checks on
a completed value. The report is `None` during tracing. For a gradient, also
check `rfx.ringdown.gradient_witness`.

### A pair of modes that no window of the record separates is completed as one mode, and every early-window vs late-window comparison agrees.

Tracker: #1514

`run(ringdown=...)` and
`forward(ringdown=...)` identify the ringing's poles on the record's second
half. Two resonances closer than the record can resolve come back as one
blended pole, and the completion from any window of that record makes the same
blend. The comparison of an early-window and a late-window completion then agrees while the completed S can be several
percent off near the pair. In one measured case, a pair 0.03 % apart was resolved at about a fifth of its decay time.
How often, on synthetic float32 records of 2250 to 9000 steps with one fast mode and two or three weak lines (Q 2000 to
50000, features of 0.01 to 0.05 in |S|), T being the length of the window read, half the record: with the closest lines
less than 0.8/T apart, 300 of 492 completed S were off by more than 0.01; with 2/T to 6/T between them, 16 of 320 were,
15 of those 16 at 2250 steps. In another set, a record twice as long agreed within 0.01 in 33 of 52 wrong cases, so one
agreement is no proof either. Four rules that would have refused such records were tried; each let wrong ones pass or
refused too many good ones, and none is in rfx.
What to do: where a structure can hold close weak lines (coupled equal resonators, a slightly broken symmetry), keep
doubling the record until S stops changing over two doublings, and put `identification_probes` where those modes are strong.
#1381 was closed as a stated limit (decided 2026-09-30); this is a standing limitation.

### The early stop can end the run before a weak unresolved high-Q pair is resolved.

Tracker: #1514

The rule is `run(..., until_identified=True)`: stop once the early-window and late-window completions agree
twice and the record is half the decay time of the slowest mode that moves S.
A weakly coupled pair of very high-Q modes (Q about 5e4, each feature 0.02–0.03
in |S|, 40–60 MHz apart) beats inside a short record. The record reads the beat
as fast decay, the blended pole's weight falls below the bar, and the floor
does not hold. Measured on a synthetic one-port: the stop fires at 2250 steps
with the completed S up to 3e-2 off at the pair while that comparison reads about 1e-4.
Stronger or single weak modes do hold the stop. What to do: where weak high-Q
features matter, use a fixed record (`run(n_steps=..., ringdown=...)`) long
enough to resolve them. Pinned as a strict xfail in
`tests/unit/sparams/test_ringdown_early_stop.py`.

### A plain record shorter than a weakly coupled resonance's decay misreads S near it on any port, and the end-of-run decay check can miss it.

Tracker: #1514

A lossless PEC box with a one-cell port rings on its first
mode for far longer than a plain record; the port is its only loss. On a plain record,
|S11| near the mode departs from 1, and the per-frequency decay check (`settling_db`) at the end of the run can pass: its reference
peak is the direct response, and the weakly coupled mode rings below it.
On the same record, one-cell wire-port completion restores |S11| to 1 within 1e-3 with its early-window vs late-window comparisons passing
(`tests/unit/sparams/test_sparam.py::test_wire_port_pec_cavity_s11_around_the_first_mode`).
`run(ringdown=...)` and `forward(ringdown=...)` refuse one-cell lumped ports (`add_port` without `extent=`).
What to do: record well past the slowest mode's decay, or use a one-cell wire port
(`add_port(..., extent=dx)`) with `run(ringdown=...)`.
#1255 was closed as a stated limit (decided 2026-10-01); this is a standing limitation.

### A probe at the rounding level of a much stronger probe in the same cell is not judged by the decay check.

Tracker: none — accepted limitation (diagnostic, does not enter the result: tests/unit/sparams/test_settling_rounding_only_records.py::test_weak_ringing_record_at_rounding_tail_is_skipped)

When two point probes of the same field kind (two E components, or two H components) sit in one Yee cell, the
per-frequency decay check (`settling_db`, `settling_witness`) skips a record as rounding only when its peak is 52 dB or
more below the stronger record (2.4×10⁻³ in float32) and its level over the last 10 % of the record is at most
2.9×10⁻⁴ (−71 dB) of the stronger record's peak. Such a record cannot be told apart from float32 rounding at that point:
records on a field null were measured ending at 1.4×10⁻⁵ to 2.8×10⁻⁵ of the co-located peak, still about 0.2 of their own peak.
A weak record still ringing above −71 dB is scored like any other record. The skipped records are listed in
`result.settling_witness["skipped_records"]` with their `tail_ratio`.
What to do: to judge a component that weak, put a probe of its own at a neighbouring cell, or run in float64.

### The printed ring-down settling level can move by more than 10 dB when the fields change only at rounding level.

Tracker: #1687, #2848

→ [#2848](https://github.com/bk-squared/rfx/issues/2848)

`settling_db` is the share that the tail past the end of the record adds to the in-record transform, extrapolated from
poles fitted to the record after the source ends. A second fit over a check window (the first 90 % of the main
window, or in a long enough record a window that starts earlier) gives the identification-error indicator
`settling_witness["error_per_bin"]`; the check window does not enter the printed level. A rounding-level change of
the record (a code change, or another host's arithmetic) can change which poles the main-window fit returns, and the
printed level follows. Measured before 2.3.0 on the scene of `examples/tutorials/antenna_farfield_pattern.py` (a point source in a
60 mm vacuum cube with a CPML, one probe, read at 8 GHz) with 400 steps instead of its 1040 across one rfx change that moved the probe's field
by at most 1.1e-5 of its peak (7.5e-3 of the decayed field's peak inside the main window): the fit over the 0.55 ns
main window returned a slow non-oscillating pole (time constant 5.1 ns) before and not after, so the level moved from
-66.8 to -80.2 dB (share 4.6e-4 to 9.8e-5), while the check-window fit returned it on both sides (5.1046e-4 against
5.1053e-4) and the directivity stayed 1.761 dBi. After the change the error indicator read 4.15e-4, 4.2 times the share it qualifies,
and the status stayed "pass"; the same version read -80.2 dB on one host and -79.7 dB on another. At 800 and 1600
steps the two versions' shares agree within 15 % and 8 %. Since 2.3.0 the check answers "undetermined" at 400 and 800 steps, because
the record ends before a late reflection could be seen. At the −40 dB rule (a share of 1e-2), if the main window
crosses it and the check window does not, the status is "undetermined" with `settling_db` nan, not the opposite
verdict.
The same rounding-level choice of poles reaches a gradient taken through the completion. For a weakly coupled
resonance (a lossy PEC box, eps_r 2.2, Q about 5000, its TM110 resonance at 12.425 GHz seen through a short corner wire
port), dS11/d ln(eps_r) with the poles identified from the port alone was 2.1 % off on one machine, and up to 6.8 % at
another source scale, while the gradient check of 2.3.1 (the same gradient through the completion from [T/4, T] against
[T/2, T], 1 % per bin) read 0.27 % and passed. The check now ends its earlier window at 3T/4 and can still pass a wrong
gradient there: at one source scale it read 0.995 % while the error was 3.9 %. With `RingdownSpec(identification_probes=...)` the error was 0.18 to
0.20 % on every run, and the check read it at 0.94 to 0.99 of its size.
The number of maths threads is enough: the error estimate of one S22 bin of a guide with a dielectric block read 1.48e-2 on one
thread and 1.10e-2 on two. So is `jax.vmap`: on one record of a slotted box it kept 45 poles where the plain call kept 49, and the
completed spectrum differed by 4.0e-5 of its peak, inside its error witness of 6.7e-4 (#2848).
What to do: do not read a `settling_db` difference between versions or hosts as a change of the field; read
`settling_witness["error_per_bin"]` beside it, or compare at a longer record. For a gradient at a weakly coupled resonance, pass
`identification_probes`.

### `until_decay` judges the energy of the whole box, not each output

Tracker: none — accepted limitation (warns at default: tests/contracts/test_energy_stop_limits.py::test_a_weakly_fed_room_that_still_rings_is_named)

The run ends when the energy in the box has fallen to the given share of its value after the drive.
A part that holds little of that energy can still ring then. In two metal rooms joined by a narrow opening, the source
in the lossy one, `until_decay=1e-3` ends while the spectrum in the other room is 39 % of its peak off.
The settling check of the finished run says so where a probe sees it, and without a probe the run says that nothing was judged.
Where a stronger probe of the same field component stands elsewhere, the check says `undetermined` and names the weak probe, unless that probe is above the rounding level and passes alone.
What to do: put a probe in the weakly fed part and read its verdict, or give a fixed `n_steps`.

### An open plane-wave scene can run `until_decay` far past its drive end.

Tracker: none — accepted limitation (diagnostic, does not enter the result: tests/contracts/test_decay_stop_one_rule.py::test_empty_plane_wave_run_lasts_past_its_settled_flux)

The energy stop takes its reference after the drive ends, when the pulse has already left, so the reference is the small
remainder itself. Measured on the slab tutorial's 2-D vacuum reference (drive end at step 406, `until_decay=1e-3`): the
run stops at step 25,500, although its flux no longer changes after 2,350. An empty 3-D box (36 x 24 x 3 mm, 1 mm cells,
y and z periodic) stops on the float32 floor, at step 700 with the default pulse and at 13,950 with the tutorial's
(9 GHz, `bandwidth=0.9`).
What to do: on an open plane-wave scene, run a fixed `n_steps`, the same for the reference run and the run with the
object, and read the settling check of each. A record of only the drive and one transit is too short for that check.

### `compute_rcs` judges whether the target may still ring for the backscatter only, not for the other angles.

Tracker: #2030

`compute_rcs` checks that its record covers the plane-wave pulse, its launch and the trip of the scattered field to the
farthest corner of its NTFF box. A shorter record returns `settling_witness["status"] == "undetermined"` with one
`AccuracyWarning`. After that trip a resonant target can still radiate. For `monostatic_rcs` the far-field record-end
check judges this at every requested frequency, and one warning names those that are not shown to be settled. A
frequency stays `"undetermined"` without a warning when the check cannot exclude that a small remainder grows, while its
bound and what the second half of the record added are both at most 1 % of the value. A static remainder near 1e-5 of
the peak often causes this in settled records. An instability that is still that small at the record's end would also
pass without a warning, so read `settling_witness["status_per_frequency"]` where one is possible. The angles
of `theta_obs` and `phi_obs` are not judged: in a null of the pattern the part after the record can be a larger share.
What to do: for a pattern, run `compute_rcs` with two record lengths, for example `n_steps` and twice `n_steps`, and use
the angles where the two agree.

## Absorbing boundaries

### Behind a Box that ends exactly at an absorbing high face, the absorber can hold an earlier body

Tracker: #4022

A Box holds the cells whose centres lie between its faces. A Box that ends at an absorbing high face is continued into the
absorber all the same, unless an earlier body holds cells past that face: a Box, sphere or cylinder that covers cell centres
half a cell beyond it. Then the whole absorber behind that body takes its material. With an earlier
Box of permittivity 10 drawn 1 mm past the face, and a later one of 4 that ends on it, three probes changed by 19 to 22 % of
their peak, as in 2.3.1. Preflight says that the earlier body extends into the absorber, not that the later one is lost there.
With `subpixel_smoothing` two nonmagnetic bodies did not show this. Under a later magnetic Box an earlier Box still does, by up
to 4.5 %, and a body of another shape that changes the permeability there is refused. Draw the later Box past the face as
well, by one cell or more.

### A dielectric near a CPML face can hold a field that grows after the source ends

Tracker: #3034

S-parameters from a record of such a structure change with record length without
settling. The settling witness reports this growth, and the warning names the
identified growing pole, its e-folding time in steps and its largest share.
A passive structure cannot gain energy after its source ends.

`run()` on one device with an explicit record length, with `num_periods` or with `until_decay` names the growing pole of
a probe record in the same words, on uniform and graded meshes. It judges a probe whose level rises over the last half
of the record, by at least 1 % and by more than twice the scatter about that rise. It names a pole that makes up at
least half of the rise and that the third and the last quarter of the record each show on their own. Two steady modes
closer in frequency than the record can resolve, as in an empty closed metal box, can be named too. The warning says so:
one check run with twice the record length names growth again, and not two steady modes. Not named:

- a run without a probe, on several devices, or under `jit` or `grad`
- a record shorter than 1,024 steps, or one whose source is still on in its last half
- a growth still below the rest of the field
- a growth without oscillation, or with fewer than 8 periods in the last half of the record
- any probe after the three that rise fastest

What to do: compare with a deeper absorber, or end the record before the growth matters. A longer record is worse.

For waveguide records that supply S, the check also looks for a discarded growing
term below the mode cutoff. Both overlapping fit windows must find it in the
same channel, with frequency and growth agreeing within 0.01% and 1%. In each
window its contribution at its own frequency must exceed 1% of the full-record
DFT there, subject to the usual channel floor. This fitted growth can make an
otherwise passing report undetermined even when all requested bins propagate.
The pole share can then refer to its own frequency. No withheld bin receives
an S score. The two fits share samples, so agreement alone cannot prove a
physical instability.

In a WR-90-size guide with a 22.86 × 2.406 mm cross-section, an eps_r 10 slab
2.406 mm thick and 2.0 mm from the face of a 12-layer CPML holds a TE10 field near 4.76 GHz that
grows by a factor e about every 3,050 steps at dt 0.765 ps. The measured TE10 growth
rate falls with distance d close to exp(-2 alpha d), where alpha is the mode's evanescent
attenuation constant, so a mode near its cutoff falls slowly with distance.

A periodic cell under a tilted plane wave does the same without a metal guide. FR-4 (eps_r 4.4, loss tangent 0.02),
3.2 mm thick on metal behind 8 mm of air, on 0.4 mm cells with the default 16 layers, holds a field at 4.81 GHz under a
TM wave at 30 degrees with `f0` = 10 GHz that grows by a factor e every 8,614 steps (6.6 ns). With 128 layers it does
not grow. A flux monitor has no such check, so place a probe beside the layer.

Below 1 GHz the absorber follows `freq_max`. In a mode calculation of partly filled metal guides at `freq_max` 100 MHz,
more of them grow than with the fixed setting of 2.3.1. The growing field can lie above `freq_max`. In a guide 190 mm
wide and 20 mm high, on 5 mm cells with `freq_max` 100 MHz and the default 16 layers, a plug of eps_r 4.4, 25 mm thick
with 40 mm of air on each side, holds a field at 687 MHz that grows by a factor e every 2,650 steps. With the fixed
setting of 2.3.1 it does not grow.

### Far below `freq_max` the default absorber reflects, whatever the cell size.

Tracker: none — accepted limitation (warns at default: tests/contracts/test_absorber_low_frequency.py::test_preflight_names_the_reflection_and_a_depth_that_is_enough)

The absorber is set for the band up to `freq_max`. With the default 16 layers and a `freq_max` of 1 GHz or more, a face
returns 0.05 % of a normally incident wave at 300 MHz, 6 % at 100 MHz, 44 % at 30 MHz and 81 % at 10 MHz, on cells of
0.1 to 10 mm. Below 1 GHz the absorber follows `freq_max`: a model with `freq_max=80e6` returns about 1e-5 at 48 to 80
MHz, and the values above apply at the same fraction of the band, 6 % at `freq_max / 10`. Preflight
(`absorber_low_frequency`) uses the lowest positive frequency declared on a DFT plane, flux or current-moment
monitor, waveguide or Floquet port, or far-field box. It also considers the default microstrip S-matrix band.
It estimates the reflection from each active face, including a face with a single layer.
Above 1 % it looks for a common depth through 256 layers. Apply every listed change. A face with an explicit
`lo_thickness` or `hi_thickness` keeps that setting when `cpml_layers` increases. The latter must be at least
as large as the greatest face thickness. Preflight cannot see frequencies given only at the call, as in
`run(s_param_freqs=...)`, or a time record. The estimate assumes normal incidence in air. A guide or
an oblique wave can give a larger return.

### Magnetic faces require the single-device second-order Yee image.

Tracker: none — accepted limitation (refused at default: tests/unit/sparams/test_pmc_waveguide_refusal.py::test_pmc_waveguide_mode_solver_refuses)

Uniform and graded run/forward place the wall on the declared E-node face.
The multi-device runners take a magnetic face through the same single-device
image (#1761). There, wire ports and lumped-port S-parameters refuse it on a uniform mesh, and a lumped
RLC element refuses it on both. Current moments refuse a magnetic face on any number of devices.
Subgridded paths refuse magnetic faces (the `pmc_face` row of
`tests/contracts/path_disposition.py`).
Waveguide-port execution also refuses magnetic faces: its aperture mode solver
implements PEC walls only. The fourth-order stencil refuses them because
its far neighbors have no magnetic image. Subpixel smoothing reads a dielectric with its mirror image,
so it may end on a magnetic face or at any distance from it. A conductor has no such image: its surface
within half an adjacent cell of the face is refused, and extending it at least a cell beyond the face is
supported. A sphere, or a cylinder that is round across the face, is refused when its centre lies behind the
face and the body reaches inside. No issue plans these kernels or the conductor's image; they stay refusals.

### A plane wave requires compatible transverse faces and an invariant absorber replacement.

Tracker: none — accepted limitation (refused at default: tests/contracts/test_tfsf_boundary_admission.py::test_finite_box_is_refused)

At normal incidence on both meshes, and at oblique Bloch incidence on the uniform mesh, dispatch refuses absorbing transverse faces for an open TF/SF plane wave when
materials on the grid, conductors or localized field updates vary along that axis,
including in the pads. The refusal also applies with `skip_preflight=True`.
For an array, declare its axes periodic. Where material reaches a periodic
seam, the NTFF box must span the whole period along that axis, from 0 to the
end of the cell. An interior box is suitable for a finite element surrounded
by air. An open plane wave with implicit periodic sides refuses an NTFF box.
Use flux monitors for slab transmission
and reflection. For a finite scatterer at normal incidence use
`closed_box=True` or `rfx.rcs.compute_rcs`. Oblique `compute_rcs` measures a
z-invariant strip over an effective height of two z cells. It requires at least four cells along z.
For an oblique finite scatterer, use
`add_tfsf_source(closed_box=True, theta_deg=…, phi_deg=…, polarization='s' or 'p')`
in 3-D with CPML on all six faces. On the graded mesh, for propagation along x with E along z, the
admitted wall pairs are PMC on y and PEC on z. Each
transverse axis takes only a matched pair: both faces absorbing, both the wall
that suits the polarization, or both periodic (`rfx/boundaries/tfsf.py::replacement_axes`).
A wall that does not suit the polarization is refused (for E along z, PEC on y or
PMC on z), and so is a pair that mixes a PMC face with an absorbing one. A wall
pair admits only an invariant model; finite transverse
structure with those walls is refused.
The uniform plane-wave path solves y and z (Method B: z) periodic, including their pads, when no
boundary or `boundary='cpml'` is given, and reports the affected faces in preflight. Its grid and period do not
change. On the uniform mesh it refuses absorbing or wall faces declared explicitly on those axes (a `BoundarySpec`,
`Boundary` or dict), since it would solve them periodic: declare them periodic or omit them. Traced material overrides run
with a warning when invariance cannot be judged. Open oblique Method B keeps its
absorbing y faces; its z faces remain periodic.

At normal incidence the graded mesh closes undeclared side faces the same way, and solves declared ones as declared. It
applies the same rule: a laterally invariant structure runs, and on a graded profile with the uniform mesh's cells
its probe record equals the uniform mesh's within 2×10⁻⁶ of its peak
(`tests/contracts/test_plane_wave_admission_both_meshes.py`). Traced overrides run
with the same warning. A structure that varies along an absorbing or wall axis, also one given to `forward()` as an
override or a design box, is refused there. An array runs when y and z are both declared periodic and both x faces are
`cpml`; a finite scatterer needs `closed_box=True`, which runs on the uniform mesh only.

A continuous wave or modulated Gaussian requires a travelling carrier
below temporal Nyquist, including through the widest cell on a graded
incident line. Reduce the cell width or lower `f0` when the mesh cannot
carry the wave. Its incident E amplitude is calibrated at `f0`. The
differentiated Gaussian and a custom waveform use the long-wave limit.
On a uniform axial line the latter calibration leaves a spectral factor
of `1/cos(k*dx/2)`, about 1.0125 at 20 cells per wavelength. Pulse peaks
depend on dispersion. To reproduce an earlier drive, scale `amplitude` by
the old node drive divided by the new one for the same engine, waveform,
mesh and angle. Only a linear response scales directly with this change,
with powers scaling quadratically. In a Kerr medium the phase can change too.

### An oblique Bloch plane wave rings at its cutoff along the source plane, so a value read at f0 depends on the simulation time.

Tracker: none — accepted limitation (warns at default: tests/unit/sources/test_tfsf_bloch_cutoff_warning.py::test_bloch_cutoff_warning)

With `add_tfsf_source(angle_deg=θ, method="bloch")` (the default method), the part
of the pulse at the cutoff f_c = f0·sinθ does not
leave the source plane: it rings there for the whole record, and a rectangular-window
DFT of a probe's time series picks it up, so a value at f0 changes with the simulation
time. rfx warns when the pulse level at f_c is above −60 dB of its level at f0
(`rfx/sources/tfsf_discrete_plane_wave.py`); the warning names the angle,
bandwidth, f_c and level. Narrow the bandwidth, or taper the tail of the time series
before the DFT.

### An oblique Bloch plane wave is read by flux monitors and DFT planes only on a uniform mesh with one device, and never by an NTFF box.

Tracker: none — accepted limitation (refused at default: tests/contracts/test_oblique_bloch_flux_planes.py::test_ntff_still_refused)

On a uniform mesh with one device, `run()` and `forward()` accept
`add_flux_monitor` and `add_dft_plane_probe` with oblique Bloch incidence.
Both accumulate the physical field. The source fixes the transverse
wavenumber, so each propagating bin sees `sin θ(f) = sin θ₀ · f₀ / f`.
For a periodic slab, subtract the empty-cell monitor with
`subtract_flux_monitors` before computing reflected power. Use the same
fixed `n_steps` in both runs. NTFF and `until_decay` remain unavailable
on this path. Graded meshes, distributed runs and the adjoint scan refuse
this source.

## Gradients and optimization

### Multi-device forward supports four whole-grid overrides

Tracker: none — accepted limitation (refused at default: tests/unit/runners/test_forward_distributed_uniform.py::test_unsupported_keyword_refused)

On uniform and graded meshes, `forward(distributed=True)` takes `eps_override`, `sigma_override`, `pec_mask_override` and `pec_occupancy_override`. The Boolean mask adds PEC cells. The other three inputs support gradients of probe signals. Use the default `edge_keep` occupancy model on several devices. Use one device for design boxes, `mu_r_override` and `rlc_values_override`. To save memory in a gradient on several devices, pass `checkpoint_every=n` with one number of steps, on either mesh. `checkpoint_segments` and tuples of lengths need one device. Uniform multi-device forward also refuses `checkpoint=True` and gradients through port S.

### A gradient with respect to conductivity does not settle with simulation time on lossless or nearly lossless design cells

Tracker: none — accepted limitation (warns at default: tests/unit/autodiff/test_conductivity_gradient_record.py::test_lossless_design)

`jax.grad` through `forward()` admits a conductivity design. Where T·σ/ε on
those design cells is not large, the gradient depends on the phase at each frequency bin set by the simulation time: a static sensitivity remains although the field
decays. A longer record does not help.
`gradient_record_length_witness` detects it; the mechanism was measured in #1571.
`gradient="adjoint"` refuses every
conductivity design (`design_sigma_override`), lossy or not, and returns
settled-spectrum gradients only.
`forward()` now attaches an advisory record `conductivity_gradient_record_length` to `result.diagnostics` when a conductivity design is supplied.

### In single precision the gradient of one small flux power can be wrong without a message.

Tracker: #3968

Flux powers of a port driven with 1 V lie near 1e-26. The gradient of one such power loses digits in the reverse time loop: 11 %
low at 77 GHz on 0.15 mm cells, right at 5.8 and 28 GHz. With a weaker source it can have the wrong sign. The powers themselves
were right in these cases.

What to do: divide the power by a fixed number of its own size, such as the power of a reference run, with
`power_ratio(out, reference)`. For two planes of one run use `power_ratio(out, incident)`: `jax.grad` of a plain
`out / incident` returns `NaN`.

### With `precision="mixed"` a weak drive loses digits without a message.

Tracker: #3696

Half precision keeps all its digits only above 6.1e-5, and the magnetic field of a wave (A/m) is its electric field (V/m) over
377. Largest error of a probe record against `precision="float32"`, as a share of its peak, for a plane wave at 6 GHz in an empty
30 mm box on 1 mm cells:

| Wave, V/m | 1 | 0.125 | 0.03 | 0.01 | 0.003 | 0.001 |
|---|---|---|---|---|---|---|
| Error | 0.2 % | 0.4 % | 0.6 % | 1.8 % | 6 % | 17 % |

A point source is worse, because the field in its own cell is far stronger than the field around it: 7 cells away the record was
4 to 5 % off at every `amplitude_kind="field"` drive from 1 to 1000 V/m a step, 19 % at 0.1 and unusable at 0.01. A port or point
source that rounds to zero is refused; a plane wave that rounds to zero runs and warns only that no field energy was recorded.

What to do: use `precision="float32"`, the default, wherever a weak field is read. Otherwise launch a
plane wave of at least 0.1 V/m, and read a field near a port or a point source only with `float32`: 7 cells from a port at
its default 1 V a probe was 12.5 % of the record's peak off with one cell across the gap and 2.0 % with three.

### With `precision="mixed"` a small forward derivative can be rounded off.

Tracker: #3696

Reverse mode (`jax.grad`) through the half-precision fields is refused. `jax.jvp` runs, and it stores its derivative
fields in half precision too, so a derivative asked for with a very small direction is rounded off. For the energy at a
probe inside a slab on 1/2 mm cells, a direction of 1 gives +0.364, as `precision="float32"` does; the same direction
scaled by 1e-5 gives +0.23 after scaling back. Use a direction near 1, or compute derivatives with
`precision="float32"`, the default.

### Port-only ring-down completion can miss the gradient of a weakly coupled high-Q resonance.

Tracker: #1514

A pole and the completed S-parameter can be accurate while
its material derivative is tens of percent wrong at the resonance bin. Add
interior field channels with
`RingdownSpec(identification_probes=(((x, y, z), "ez"),))` on `run()` or
`forward()`. They inform pole identification; S still uses the port V/I
residues. The report lists snapped identification channels and per-pole
residue/RMS shares as information, without an observability threshold or a
check of their own for these channels.

Judge completed gradients with `gradient_witness(g, g_early, ringdown=result.ringdown,
bin_axis=k)` when axis `k` carries frequency: it normalizes each bin of each
parameter leaf independently and returns the worst bin, so pass only the bins
your objective reads (a near-zero gradient at an unused band edge reads large). Exactly zero reference
bins are skipped and counted. Without `bin_axis`, normalization is per leaf;
a scalar objective's gradient is already per objective. A passing early-window vs late-window value comparison
does not establish a passing early-window vs late-window gradient comparison. Where the early-window vs late-window gradient comparison
cannot be formed, compare against a record 1.5–2 times longer.
The weak-port cavity contract is in
`tests/unit/sparams/test_ringdown_identification.py` (#1419, fixed by the
identification-probe option; port-only identification remains the default).

### A gradient can be wrong by tens of percent on a record whose value is converged.

Tracker: #1514

Every frequency-domain quantity rfx differentiates is a DFT of a
finite time record. A structure still ringing when the record ends leaves a term
in every bin whose phase is `(ω − ω_r)·T`; a parameter that moves the resonance
spins that phase, and because the phase grows with the simulation time the spin
lands in the derivative magnified while staying nearly invisible in the value.
In the measured cases the sign of the slope was right and its size was not — an
optimizer reading them takes steps of the wrong length, and a check on a gradient
value passes or fails on the simulation time rather than on the physics.

The committed reproduction is a lossy-filled PEC cavity
(`tests/unit/autodiff/test_gradient_record_length_witness.py::test_cavity_gradient_needs_a_longer_record_than_its_value`):
its short record passes the −40 dB decay rule and the DFT power a user reads is
converged to 0.4 %, while the gradient with respect to the fill permittivity is more
than 10 % from the gradient of a record twice as long.

Neither existing check sees it. `settling_verdict` scores the end of the record
against its peak, which is a statement about the value. AD against a finite
difference agrees to the precision floor at every simulation time, because both
sides differentiate the same truncated record. Score a gradient you intend to
report or optimize with `gradient_record_length_witness(objective, params,
n_steps, tol=...)`: it takes the same gradient from a record 1.5 to 2 times
longer (`factor`, default 2) and judges, per frequency bin, the larger of each
parameter leaf's largest element change over that leaf's largest gradient
(floored at `floor_frac` of the bin's largest gradient) and
`‖g_long − g_short‖ / ‖g_long‖` over the whole parameter vector, reporting
the cosine between the two — so a change of step length reads differently from a
turn of the descent direction. Complex observables (an S-parameter, a DFT
phasor) are compared as complex sensitivities, since a parameter that rotates a
phasor at constant magnitude moves only its imaginary part. A per-element table
comes with the result to locate where a failure sits; it is not the pass/fail result,
because an element carrying a millionth of the dominant sensitivity moves by
100 % on its own rounding. The comparison with a longer run does not replace the −40 dB rule — a
record too short by more than `factor` can still pass it, because both runs then
carry a similar leftover — and it has no default tolerance, because the right bar
depends on the structure's Q and on what the gradient is for.
Measured in #1181; the comparison with a longer run above landed with #1186.

### An optimization on a fixed record can walk into a design that the record does not settle.

Tracker: #1514

The simulation time is usually chosen so that the starting design
settles. During the descent the optimizer can build a weakly coupled, high-Q mode:
for example a mode that the structure's symmetry keeps orthogonal to the port mode,
coupled only through a small asymmetry the descent itself introduces. Its ringing
outlasts the record, the truncated DFT reads a response the settled structure does
not have, and the objective can keep improving on the truncated record while the
settled response does not. A synthetic case: a dielectric insert in a rectangular
waveguide whose permittivity varies only along the guide keeps every higher mode
across the broad wall orthogonal to the dominant drive; once the permittivity may
also vary across the wall, a higher mode held inside a high-permittivity region
can couple to the drive very weakly and ring far longer than the record.

What to do: judge the per-frequency decay check (`settling_witness` on the
S-parameter result) on the final design, and periodically during the descent, on
a concrete solve rather than inside the traced objective. When it fails, lengthen
the record if the decay is within reach; when the decay time is far longer than any
affordable record, lengthening does not help, and constraining the design space so
that the mode cannot be excited (for instance tying parameters so the design keeps
the symmetry that makes the mode orthogonal to the drive) removes the cause. This
is a property of optimizing on a truncated record, not a solver defect. At default
settings nothing flags it during the descent, so it is tracked with the same cause
as the decay check blind spot near weakly coupled resonances.

## Examples and validation coverage

### A shipped paper example's headline numbers are not WR-90 numbers.

Tracker: #2531

`validation/tmtt_paper/waveguide_dielectric_taper.py` declares 22.86 × 10.16 mm.
On this release the file stops at set-up, because its right port's section holds two media (#737); it runs at the tag
`paper-tmtt-2026`, and the numbers below are of that tag.
Its default SMOKE test run meshes at a commensurate dx = 1.27 mm and realizes WR-90
exactly. Its paper run does not: dx = 0.5 mm realizes 23.00 × 10.50 mm
(46 × 21 cells, +0.61 % / +3.35 %) and the dx = 0.25 mm production mesh realizes
23.00 × 10.25 mm (92 × 41 cells, +0.61 % / +0.89 %). Both have a TE10 cutoff of
6.517 GHz against the declared 6.557 GHz. The −26.7 dB and −38.0 dB figures the
docstring quotes were measured on those guides.

Decided 2026-09-19 (#1122, closed): disclosed, not corrected — no erratum and no
re-mesh. The file states the guide on the grid in its docstring, in its README entry
and in the result block the run prints, and derives every analytic reference from
the walls on the grid, so a reader meets the right structure beside every number.
The SMOKE half was #1100.

### Committed examples are verified at build time, not by their results.

Tracker: #737

The
example-fidelity check builds every reachable example and pins the preflight rows
it emits; it does not step time, and it does not check that any example's printed
result is right. Seven tutorials, `hello_world` and `examples/inverse_design/pareto_front_sweep.py` are
additionally run end to end: the far field, radar cross-section, resonance and slab tutorials with
physics assertions, the others for finite results. Everything else in `examples/` and `validation/` is
covered only as far as its build.
→ [#737](https://github.com/bk-squared/rfx/issues/737)

---

## What this page is not

It is not the issue tracker: an entry here exists because a *user* can hit the
thing, not because work is scheduled on it. Internal bookkeeping, campaign
tracking, decisions pending, and research narrative are deliberately absent — for
open work see the
[issue tracker](https://github.com/bk-squared/rfx/issues), and for what is
supported at all see the [support matrix](support_matrix.md).
