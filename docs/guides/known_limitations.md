# rfx Known Limitations

Defects and limits that a user of rfx 2.3.1 can hit. This page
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

## Found after 2.3.1 was finished: wrong results without a message

These cases were left out of the list when 2.3.1 was made, or measured only after it. Each gives a wrong number
and no message that names the cause. The order says nothing about weight. Each entry names the way around it on
2.3.1 where one is known.

### `compute_rcs` takes `phi_inc` and does nothing with it.

Tracker: #3808

Every azimuth of incidence returns the pattern of a wave along +x. A metal block of 10 x 50 x 30 mm at 3 GHz reads
-18.6 dBsm at `phi_inc=0` and at `phi_inc=90`, where -29.9 dBsm is right: 11 dB. Leave `phi_inc` at 0 and turn the
target.

### Microstrip S-parameters on a dispersive or magnetic board are referred with the line of another board.

Tracker: #3800

`compute_msl_s_matrix` and `compute_mixed_s_matrix` move S to the feed with a closed-form line that knows `eps_r` of one
cell under the strip, and neither its Debye and Lorentz poles nor `mu_r`. The fields are right, S is not. On 1 mm of
board with relative permittivity 4.4, written as 2.0 and a Debye step of 2.4 with its pole at 2 THz, the phase of S21 is
off by 8 degrees at 2 GHz and 38 to 40 degrees at 8 GHz, on 1 mm cells by 55, and |S11| by up to 0.37. A finer mesh does
not help. On a dispersive board pass `eps_r_sub=` to the ports, the permittivity at the frequency you read; with the
pole at 2 THz the two then agree within 0.03 degrees. It is one number for all frequencies, so with a pole inside the
band make one run for each frequency you read. For a magnetic board there is no way around.

### `compute_coaxial_two_port` can return NaN with `status="passed"`.

Tracker: #3726

A line with a record of 600 steps, which ended before the wave reached the far port, returned NaN in every S-parameter
and the status `"passed"`; `compute_coaxial_line_reflection` shares the check. With 1,800 steps the values are finite.
Test S with `np.isfinite`, and since finite values can come from too short a record as well, compare them with a run
that is 1.5 to 2 times longer.

### A run on several devices can call S-parameters settled that one device rejects.

Tracker: #2030

This concerns `run(devices=...)` on a uniform mesh with two or more driven lumped or wire ports, or with one lumped port
and `s_param_n_steps`, when the model has a point probe. The S-parameters are those of one device. Their verdict
(`settling_db`, `settling_witness`) comes from the point probe in the run that drives all ports together, not from the
port records. In a strip resonator, a record that leaves S21 up to 0.78 dB off gets "fail" at -20 dB on one device and
"pass" at -89 dB, without a warning, on two. Take the record length from a run of the same model on one device.

### The gradient of a ring-down completion can be off by tens of per cent on a short record.

Tracker: #3930

`forward(ringdown=...)` leaves a growing pole out of the completion, and its derivative ignores that part of the record.
The completed values do not have this error. In a closed box of 12 x 11 x 5 mm with one port, 575 steps, the gradient of
|S11|² is off by 11 %, of the resonance frequency by 25 % and of 1/Q by 23 %; with 800 steps by 5, 5 and 2 %; beside a
growing pole close to the mode by more than 100 %. Records above about 4,500 steps, with at least 8 time steps per
period of `freq_max`, are filtered and decimated first and do not have this error. `rfx.ringdown.gradient_witness`
catches most of the wrong gradients, not all; `report.ok` alone does not.

### `jax.grad` of a frequency-domain plane is exactly 0 with `precision="mixed"`.

Tracker: #3801

The value and the forward-mode derivative are right within a few per cent, the reverse-mode gradient of the spectrum and
of its squared magnitude is 0, and an optimizer that follows it does not move. An objective divided by its own reference
can give a gradient that is wrong by a factor of two. Use `precision="float32"` for gradients.

### `add_wall_loss(shape=...)` on a solid that lies in other metal gives no loss.

Tracker: #3862

A lossy piece drawn into perfect metal loses nothing: a late field read 1.0000 where 0.042 is right, with "All checks
passed". Draw the perfect metal beside the lossy piece, not under it.

### A plane wave does not see a metal or magnetic wall declared at the far end of its own axis.

Tracker: #3825

`add_tfsf_source` takes the incident wave out in front of that face, so the wall reflects nothing and the record is that of
an open end. The wave ends `cpml_layers` + `margin` cells (19 by default) in front of the wall, and a metal `Box` behind
that plane stays dark too. Read the plane from `sim.tfsf_box_indices()["x"]` and draw the wall as a metal `Box` over the
whole cross-section, behind the target and at least two cells inside that plane. For a magnetic wall no way around has been
tested.

### A plane wave with `amplitude=A` launches about 0.875 A.

Tracker: #3854

The factor belongs to a cubic mesh with the default time step and pulse; another mesh, pulse or angle has another one.
`compute_rcs` and `scattering_response` divide by the launched wave and are right. For absolute fields divide by the field
of the same run without the target and multiply by A. With a Kerr material scale `amplitude` instead, because the material
answers the field that arrives.

### `Cylinder(axis="Z")` builds a cylinder along x, and a misspelt smoothing word counts as `True`.

Tracker: #3847

Any axis other than `"x"`, `"y"` and `"z"` gives x: a rod drawn along z in a closed box resonated at 6.365 instead of 5.031
GHz. `subpixel_smoothing` and `conformal_pec` take every unknown word, `"off"` among them, as `True`. Check the spelling; to
switch them off pass `False`.

### A 2-D model takes a source of the other polarization.

Tracker: #3845

With `mode="2d_tez"` the default plane wave and an `"ez"` source are solved in the other polarization, and Ex, Ey and Hz
stay zero. Use `polarization="ey"`, or a source along x or y; `"ez"` belongs to `mode="2d_tmz"`.

### Two equal poles in one material count once.

Tracker: #3882

A Debye or Lorentz pole listed twice, or split into two equal halves, is solved as one of them: in a filled cavity the
record moved by 72 % of its peak. Add the strengths and list each pole once.

### `water_20c`, `rogers4350b` and `rogers4003c` differ from the tables they stand for.

Tracker: #3848, #3819

`water_20c` relaxes like water near 25 °C: its loss at 2.45 GHz is 11.5 % too small, its permittivity from 20 to 40 GHz
about 10 % too high. `rogers4350b` has the process permittivity 3.48 and not the design value 3.66, so a resonator filled
with it reads 2.6 % high. `rogers4003c` has a loss tangent of 0.00135 at 10 GHz, half of the data sheet's. Declare your own
material, for water at 20 °C `eps_r=5.6` with one Debye pole of `delta_eps=74.61` and `tau=9.36e-12`.

### An automatic mesh does not see poles or permeability.

Tracker: #3867

The cells follow `eps_r` alone. With `water_20c` at 4 GHz they are 1.5 mm, 5.7 to a wavelength in the water where the report
says 50; with a relative permeability of 9 there are 8.3. A horizontal sheet can land half a cell off its height. Give `dx=`
yourself.

### `Stackup` leaves 35 µm of vacuum above each inner copper plane.

Tracker: #3849

A 50 Ω trace on `Stackup.standard_4layer()` is solved as 62 Ω. Draw the laminates and planes as `Box` shapes that touch.

### A metal `Via` gets pads one full cell thick.

Tracker: #3840

In a closed box of 20 x 20 x 10 mm the first resonance was 12.4, 4.4 and 2.4 % too high on cells of 1, 0.5 and 0.33 mm with
the via on the floor, and 12.1, 6.4 and 4.6 % too low with it on the lid. Add the pieces of `via.to_shapes()` one by one,
each with its own material. If a pad is then refused because a sheet is solved 0.35 cell beyond its last node, grade the
mesh as the message says or pass `snap="declared"`.

### `stencil_order=4` drives at the wrong frequency, and is wrong beside metal and with lumped parts.

Tracker: #3866, #3844, #3846

Sources and lumped parts use the longer time step of order 2: a pulse declared at 6 GHz runs at 7.0 GHz on a cubic mesh. An
inductor acts as 0.73 of its value, so an LC resonance of 4.97 GHz read 5.79. A source and a probe one cell from a wall give
records up to 8 % apart when they are exchanged. A closed metal sheet inside the box lets 0.5 to 2.4 % of the peak through.
Keep the default `stencil_order=2`.

### `vmap_material_sweep` overwrites a second dielectric inside the swept body.

Tracker: #3786

The cells of an insert take the swept value, and records differ from single runs by up to 100 % of the peak. Use
`parametric_sweep`.

### `find_resonances()` without `waveform=` can list the pulse as resonances.

Tracker: #3833

It takes the length of the pulse from the frequency range. After a pulse of bandwidth 0.2 it gave 6.63, 8.72 and 5.51 GHz in
a box whose modes lie at 4.96, 7.18 and 8.44 GHz. Pass the `waveform=` of the run.

### `target_impedance` assumes a port of 50 Ω.

Tracker: #3817

For a port of 75 Ω and a target of 75 Ω the smallest loss lies at 112.5 Ω. Pass the target times 50 divided by the impedance
of the port.

### `oblique_reflection_coefficient` returns the phase with the opposite sign.

Tracker: #3813

It gives -70° where +70° is right in the convention of the S-parameters. Take the conjugate.

### `replay_smatrix_from_vi_dump` returns no transmission for terminal voltages and currents.

Tracker: #3873

With the default frame S21 is 0 for a pad of 3 dB, where 0.708 is right. Reflections are right. Change the sign of the
voltages at every port that is not driven (`V[d, p]` for `p` other than the driven port of record `d`) and keep the default
frame.

### The short of `compute_coaxial_line_reflection` stands one cell in front of the reference plane.

Tracker: #3264

With `termination="short"` S11 is off by twice the phase across one cell, 0.18 rad at 6 GHz on 0.5 mm cells. Open and
matched ends are right. Multiply S11 by `exp(-2*result.gamma*dx)`, with `dx` the cell size.

### On a mesh graded along a waveguide the reference plane is shifted with the phase constant of the boundary cell.

Tracker: #3856

With 1 mm cells at the boundary, 2 mm at the port and a shift of 24 mm the phase of S11 was 5.8° off at 15 GHz. Keep the
cells at the port equal to those at the boundary; about 1° is left.

### A `ModulatedGaussian` on a soft source leaves a static field that falsifies spectra.

Tracker: #1668

This holds for `add_source` and `add_polarized_source` with any waveform whose time integral is not zero. DFT planes, flux,
far field and probe spectra are off, a longer run does not help, and the settling check says "pass". In an empty box, 18 mm
from the source and at half the centre frequency, a plane was off by 0.1 % at bandwidth 0.35, 9 % at the default 0.5 and 19
% at 0.6. Use `GaussianPulse` with `f0*bandwidth` = 1.41 times the band centre, or a bandwidth of at most 0.35. A circular
source (`"rhcp"`, `"lhcp"` or complex weights) refuses a `GaussianPulse` and has the bandwidth 0.5 by default: give it a
`ModulatedGaussian` of at most 0.35. Ports are not affected.

### A strong probe can hide a weak one from the settling check.

Tracker: #2030

Of two probes of one field component the check leaves out, at each frequency, the one below 1 % of the other, wherever they
stand. "pass" then says nothing about a weakly fed part. Behind a slot of 1 x 3 mm in a metal box the check read "pass" at
-142 dB while a plane inside the box was 34 to 130 % off. Look at `settling_witness["dropped_per_bin"]`, or judge the weak
part in a run with its probe alone.

### With `subpixel_smoothing=True` a dielectric face does not follow a traced mesh.

Tracker: #2755

`forward()` with a traced `dx_profile`, `dy_profile` or `dz_profile` leaves the face where it was drawn, and the derivative
by the thickness of a layer is wrong. In a closed metal box with a layer of permittivity 3 the resonance changed by +0.048 per
mm of thickness, relative to itself, where -0.094 is right. Leave smoothing off for such a derivative.

### On a graded mesh the default load of a microstrip port is weaker than declared, by several times on a narrow strip.

Tracker: #3962

With the default `mode="laplace"` the field that sizes the load is solved as if every cell had the size of the first
cell under the strip. Wider cells beside the strip then make the load too weak. On a line 51 µm wide on 75 µm of eps_r
12.9 with a declared 47.6 ohm, and cells that grow by 1.3 away from the strip up to 44 µm, the resistance is 2.9, 4.6
and 5.7 times the declared one with 12, 24 and 34 cells across the strip. Other graded meshes gave up to 9 times. A
narrow strip is affected on an even mesh too: 2.0 times on this line. On a 50 ohm line, 593 µm on 254 µm of eps_r 3.66,
it is 1.2 times on an even mesh, 1.4 to 1.8 times with 24 cells across and cells that grow away from the strip, and up to 2.0
times on other graded meshes. The end of the line then reflects part of the wave: records ring longer, and fields driven by
the port come from a wrong source resistance. The S-matrix of `compute_msl_s_matrix` does not depend on the load once the records have settled. No
message is given.

What to do: give the port `mode="uniform"` on a graded mesh, or where the strip is narrower than its substrate is thick.
Its load is the declared one on any mesh. Microstrip S on a graded mesh stays experimental in both modes.

### Waveguide S with `normalize=True` or `"flux"` is wrong where the guide's walls are drawn inside the domain.

Tracker: #3957

On a uniform mesh both readings divide by a second run of the empty guide, and that run keeps only the walls of the domain.
Where the guide is closed by metal drawn inside a wider domain, the reference wave spreads past those walls. An empty guide
40 mm wide with 10 mm of domain on each side read |S11| 0.39 to 0.45 for 0 with `"flux"` and 0.10 to 0.22 with `True`; with
other margins `"flux"` read up to 1.7. A slab with loss in this guide read 0.52 for 0.64 with `"flux"` and 0.92 for 0.72 with
`True`. A graded mesh refuses such a port.

What to do: make the domain as wide as the guide and declare its faces PEC. Where the walls must be drawn, use
`normalize=False`, or `normalize="flux"` with `port_reference_sims` that keep the walls (one mode per port, no `eps_override`).

### Above a waveguide port's second cutoff, S of a device that excites the second mode is wrong.

Tracker: #3966, #3288

`normalize="flux"` with one mode takes |S| from the whole power through the port's plane, in every mode that propagates. A
guide 22 mm wide with a block at one side wall gives |S11| 0.57 where 0.35 is right, and |S21| 0.82 for 0.55, at 18 GHz on 1
mm cells (TE20 propagates from 13.6 GHz). The result can be called not passive, without the cause. The same holds for a port
driven in TE20 while TE10 travels.

The other settings, `True`, `False` and `n_modes=2`, have a smaller error: the port launches and reads a little TE20. The
same block gives |S11| 0.32, and its mirror image 0.41; on 0.5 mm cells 0.33 and 0.38.

What to do: use one of the other settings, and compute a device and its mirror image too. Their difference shows the size of
the error, which falls with the cell size. Where only the first mode propagates, neither error is there.

### A conformal wall fills the wider part of a guide beside a narrower port.

Tracker: #1373

With `Boundary(conformal=True)` on side walls rfx closes the domain at the narrowest port aperture, along the whole guide. A
wider part is filled with metal down to the width of the narrow port. On a lossless step from 24 to 18 mm, |S11|^2 + |S21 S12|
reads 1.04 for 1 at 9.5 GHz. Where a port is narrower than another part of the guide, draw the narrow part's walls as PEC boxes
and leave `conformal` off.

### The exported openEMS script can hold other metal than rfx solves.

Tracker: #3967

The script writes metal as it was drawn, and openEMS makes a mesh edge metal when its midpoint lies in the drawn shape. Where a
face lies between mesh lines that differs from rfx: a sheet whose edge lies more than half a cell past a line comes out one cell
wider at that edge, a block whose face stops short of a line by up to about 1 % of a cell one cell shorter, and a round pin
thinner. This follows from openEMS's rule for metal edges; openEMS was not run on these models. Put the edges of metal on mesh
lines before exporting, and compare the metal of both models before the results.

### `topology_optimize` with a filter on a periodic design: the filter stops at the periodic face.

Tracker: #3970

The filter that keeps a minimum feature size does not reach across a periodic face, so a feature smaller than the filter radius
can stay there, and no message says so. A line one cell wide in a period of 12 cells, with a radius of 2.5 cells, keeps a
filtered density of 0.56 at the face and 0.39 in the middle of the period.

What to do: keep the design one filter radius away from the periodic face, or check the cells beside it.

### The gradient of a ratio of two flux powers can be `NaN` in single precision.

Tracker: #3968

Flux powers of a port driven with 1 V lie near 1e-26. `jax.grad` of `out / incident` divides by the square of such a number,
which float32 cannot hold. The gradient of one such power loses digits: 11 % low at 77 GHz on 0.15 mm cells, right at 5.8 and 28
GHz. The powers themselves were right in these cases. Differentiate `jnp.log(out) - jnp.log(incident)` for two planes of one
run (where the wave travels toward the low end of its axis both powers are negative: change their signs first), or divide by
the power of a reference run taken as a constant.

### A flux monitor with a window is a few per cent off on a uniform mesh.

Tracker: #3957

With `dft_window="hann"` or `"tukey"` each sample gets the weight of the next step. A pulse early in the record reads high, by up
to 7 % in our models (a peak at step 46 of 1200); one late in the record reads low, by 1.4 % with `"hann"` at step 946. The
default `"rect"` is right.

### Models built from one reused mesh array all get the last mesh.

Tracker: #3957

`Simulation` keeps the array given as `dx_profile`, `dy_profile` or `dz_profile` and not a copy. A sweep that writes the next
mesh into the same array changes the models built before, also one that has already run. Pass `profile.copy()`.

### With conformal metal, a dielectric drawn up to the metal ends in a layer of air.

Tracker: #1958

With `conformal_pec=True` or a `Boundary(conformal=True)`, both off by default, metal stands at its drawn face, but the
dielectric ends at a mesh line. Where less than half a cell of the dielectric lies between its last mesh line and the metal, a
layer of air that nobody drew stays between them, and resonances whose electric field stands on that face come out too high.
Relative permittivity 38, with 0.2 mm of it past the last line of a 1 mm mesh:

| Model | Lowest resonance |
|---|---:|
| 2-D, metal lid on the dielectric | 15 % high (25 % with 0.4 mm past the line) |
| 3-D, metal lid drawn as a `Box` or as a `Cylinder` | 9 % high |
| 3-D, round metal post 14 mm across standing on the dielectric | about 35 % high |

A finer mesh can hide it: the post gives 1.165 GHz on 1 mm cells and 1.158 GHz on 0.5 mm, where about 0.86 GHz is right.
On 0.333 mm cells more than half a cell lies there, and it gives 0.856 GHz. In `run()` preflight says "All checks passed" for
the post and the `Cylinder` lid; for a `Box` lid, and in `sim.preflight()`, it names the metal's faces. No message names the
dielectric.

What to do: choose `dx` so that the contact lies on a mesh line (a graded mesh refuses conformal metal), or draw the
dielectric on into the metal to the next mesh line.

### One wall named in two `add_wall_loss` calls loses less, not more.

Tracker: #3953

The two metals count as lying in parallel, and no message says so. Loss on the two y walls of a cavity of 30 x 12 x 24 mm
gives Q = 1260, where the closed form gives 1262; the same call twice gives 2520. A second call with a poorer metal lowers the
loss too, and so does a sweep that calls it again on the same model.

What to do: name each wall and each solid once, and build the model anew for each value of a sweep.

### `optimize` and `topology_optimize` return the starting design when the objective is a very small number.

Tracker: #3947

The optimizer has fixed floors in the unit of the objective, and no message says when they hold the design. Thirty steps on
a block of 4 x 8 x 8 mm in a closed box of 20 mm:

| Objective at the start, about | Left of it after 30 steps, `optimize` | `topology_optimize` |
|---|---:|---:|
| 1 | 33 % | 33 % |
| 1e-6 | 48 % | 46 % |
| 1e-9 | 99.6 % | 99.5 % |
| 1e-12 | 100 %, the permittivity moved by 1e-5 | 100 % |

The floor acts on the gradient of each cell, so a design with more cells meets it at a larger objective.

What to do: divide the objective by a fixed reference in its own unit, such as the incident power or the value of the first
design. `minimize` with its default method has the same floor; `"gcmma"` and `"mma"` have [an entry of their
own](#minimize-with-gcmma-or-mma-leaves-a-minimum-when-the-objective-is-a-very-small-number).

### Three wrong results whose message names something else.

Tracker: #3870, #3881, #3859

- A slot of one cell between two sheets of a periodic metal screen is closed: 0 behind the screen instead of 0.13 of the
  field in front. The message says that coupling may be under-resolved. Use two cells in the slot.
- A metal bar from wall to wall on a graded x or y axis ends one cell short when the cells add up to more than the declared
  length: 2.5 instead of 6.0 GHz for a shorted line. Declare the sum of the
  cells as the length. Metal sheets, cylinders and imported solids do so on every axis, on a uniform mesh too.
- A waveguide port with `mode_profile="analytic"` in a guide drawn between mesh lines reads |S11| 0.30 instead of 0.01 near
  cutoff. Keep the default profile.

### The openEMS export leaves out a pinned sheet.

Tracker: #3640

A metal sheet declared with `add_pinned_sheet(...)` is missing from the exported script, so openEMS solves another
structure. Add the sheet to the script by hand.

### The openEMS export writes S between ports of different impedance as a ratio of voltages.

Tracker: #3829

Two ports of 30 and 120 Ω that are connected directly read S21 = 1.6 and S12 = 0.4 instead of 0.8. Reflections, and
ports of equal impedance, are right. Multiply S_ij by sqrt(Z_j / Z_i), where j is the driven port.

### A misspelt key of a film or a body in a YAML model is dropped.

Tracker: #3799

`simulation_from_yaml` and `simulation_from_dict` refuse an unknown key everywhere except in an entry of
`thin_conductors` or `geometry`. A film with `thickness_m` for `thickness` is solved 35 µm thick, with 0.143 Ω per
square instead of 50; a `sigma` written in a `geometry` entry does nothing. A film takes `shape`, `bounds`,
`sigma_bulk`, `thickness`, `eps_r` and `surface_impedance_f0`, a body `shape`, `bounds` and `material`: check the
spelling, and always give a film's `thickness`.

### Half a microstrip model with the magnetic wall at the high end of an axis returns the S-parameters of another line.

Tracker: #3795

A line 2 mm wide with a section 6 mm wide and 8 mm long, on 1 mm of relative permittivity 4.4 and 0.5 mm cells, solved
as its lower half, read |S11| 8 dB too low at 2 GHz and 2.7 dB too high at 4 GHz. Two warnings appear, on the distance
to the side wall and on the line impedance; neither says this. At the low end of the axis the call stops with an
internal error. Run the whole model.

### With subpixel smoothing, the last digit of a coordinate on a mesh plane can move a resonance.

Tracker: #3521, #2441

Where a second dielectric body meets a face that lies on a mesh plane, the cells beside the contact get another
permittivity when the coordinate misses the plane by one digit, as `13*1e-3` misses `0.013`. On 1 mm cells the third
resonance of a plate with a hole read between 10.006 and 10.113 GHz, and the second of a puck on a board -0.5 to +0.9 %
with `True` and -0.55 to +1.4 % with `"full_tensor"`; first resonances moved by 0.2 % or less. That is as large as the
error of that mesh and falls with the cell. The changelog of 2.3.1 calls such faces symmetric: they are only where the
coordinate equals the plane to the last digit. Switch smoothing off, or solve the drawing twice more, with the face
moved by +1e-12 m and by -1e-12 m, and take the spread of the three as the uncertainty. One direction alone can show no
difference.

A round body that ends on such a face shows it with `True`. A puck of permittivity 11.7 on a board of 4.4 in a closed
20 mm metal box, on 1 mm cells, resonates at 8.830 GHz with the face on the plane, at 8.791 GHz with the face 1e-12 m
above it and at 8.899 GHz with the face 1e-12 m below. A `float32` coordinate is enough, and so is a plain number: on
1 mm cells `0.009` and `0.013` miss their planes. On a uniform mesh, write the face as a multiple of the cell, `3 * dx`,
or round it, `round(z / dx) * dx`. Both met the plane at every index from 3 to 14 on cells of 1, 0.7 and 0.5 mm.

### Subpixel smoothing leaves the conductivity of a dielectric on whole cells.

Tracker: #3583

The permittivity follows the drawn face, `sigma` does not, so the Q of a lossy dielectric is off by some per cent in
either direction: 1.3 to 7.8 % too low at 30 cells per wavelength in one cavity, 3 to 4 % too high in another. It falls
more slowly than the cell, and smoothing off is no better. The difference between two meshes is no bound: in one cavity
it was 0.06 % while 1 % of error was left. Such a Q from 2.3.1 is good to some per cent only.

### `subpixel_smoothing=True` on a graded mesh weighs the two sides of a face equally.

Tracker: #3545

Between cells of 0.75 h and 1.25 h with permittivity 2 and 10 the edge gets 6 instead of 7, and resonances converge at
first order: 0.12 to 0.14 % off with 64 cells, 0.03 to 0.05 % with 256. Use `"full_tensor"`, which weighs them right, or
keep the cells beside a face equal.

### Subpixel smoothing treats two mirror-image edges differently where a hole's wall passes through nodes or cell centres beside a face.

Tracker: #3641

In a plate of permittivity 11.7 the two edges differed by 2.7 for a hole of 2 cells radius, whose wall passes through
nodes, and by 8.5 for 1.5 cells, whose wall passes through cell centres. Draw the radius a thousandth of a cell larger.
Moving the centre by that much does not help.

### On a graded mesh the echo time of `forward()` ignores the design region.

Tracker: #3531

`result.settling_echo_bound` takes the largest index from the materials outside `design_box`. For a design region of
permittivity 9 in vacuum the bound is three times too short, and a record can be called long enough while echoes through
the region still arrive. Multiply the bound by the index of the region, or write the region as a whole-grid
`eps_override`.

### `matrix_pencil_from_probe` and `find_resonances` can report growth for a decaying resonance on a short record.

Tracker: #3777

Both subtract the mean of the record before the fit. For a mode at 5 GHz with Q = 50,000 and 208 samples the frequency
is right to a part per million, the decay has the wrong sign and Q reads 91,000. It happens where the record holds only
a small part of the decay; with `max_modes=2` already for Q = 200 and 90 samples. Use `rfx.matrix_pencil` on the record
from the end of the source on, without subtracting its mean, or a longer record.

### Two readings of the far field: polarization of a weak field, and a sweep in batches with `until_decay`.

Tracker: #3755, #3758

`axial_ratio_dB`, `polarization_sense` and `polarization_tilt` read a circular wave as linear when the far field comes
from `compute_far_field_jax` and is below about 4e-19 V s, as in models at 300 GHz and above driven by 1 V/m: use
`compute_far_field`. `ntff_sweep` with `until_decay` in `run_kwargs` integrates each batch of frequencies over another
time; one frequency read in two batches differed by 1 % in the fields: use a fixed `n_steps` and no
`radiated_flux_box`, or one batch.

### On a mesh with traced cell widths, metal that owns no cell is left out without a message.

Tracker: #3981

A `PolylineWire` with `radius=0` and `material="pec"`, and a PEC `Cylinder`, `Sphere` or `Box` that covers no cell centre,
are missing from a run whose cell widths are traced (`jax.jit`, `jax.jvp`, `jax.grad`), with and without
`nominal_profiles`. The record is that of the model without them: in a closed 24 x 14 x 6 mm box on 1 mm cells it was 98 %
of its peak off for a wire across the box. With concrete widths the wire runs, and a body thinner than a cell is refused.
Before you trace the widths, run the model once with concrete ones, and draw a wire with a radius above 0 and give
`nominal_profiles`.

### With `precision="mixed"` a weak drive loses digits without a message.

Tracker: #3696

Half precision keeps all its digits only above 6.1e-5, and the magnetic field of a wave (A/m) is its electric field (V/m)
over 377. Against `precision="float32"`, at 6 GHz on 1 mm cells, the record of a probe 7 cells from a point source was 3 to
5 % of its peak off at 1 to 100 V/m, about 20 % at 0.1 V/m and unusable at 0.01 V/m. A plane wave was 0.6 % off at 1 V/m,
1.8 % at 0.01 V/m and 14 % at 0.001 V/m. Use `precision="float32"`, the default, wherever a weak field is read.

## General constraints

### Small conductivity losses can give biased decay and Q in float32

Tracker: #3184

A low-loss resonator can return a biased decay rate and Q with
`precision="float32"`. The electric update forms and stores
`Ca=(1-x)/(1+x)`, where `x=sigma*dt/(2*epsilon)`. Rounding a coefficient close
to one quantizes the small loss per step. For a dielectric represented by an
equivalent conductivity at frequency `f`, `x=pi*f*dt*tan_delta`.

This was measured on a homogeneous, closed PEC cavity on the uniform,
single-device CPU path. In that cavity the decay-rate errors were +0.027 %,
+0.14 %, -1.65 %, and +19.2 % at `x=1e-4`, `1e-5`, `1e-6`, and `1e-7`,
respectively; Q errors were +1.7 % at `1e-6` and -16.1 % at `1e-7`.
These are measured samples, not a universal boundary below which every result
has the same error. The non-uniform and multi-device paths reach the same
coefficient expression by source tracing; this cavity result has not yet
been measured on those paths. This entry does not establish the behavior of
dispersive damping or every other loss representation.

Use `precision="float64"` with JAX 64-bit mode enabled on a backend that
supports it. It gave much smaller decay errors in this single-device CPU
case. Explicit float64 is currently refused on the multi-device paths and on
the Apple MPS backend, so it is not a workaround available there. It does not
replace the normal mesh and record-length checks for the result being read.

### The settling check's partial SVD can cost more than full SVD when it falls back

Tracker: #3135

The partial SVD is attempted even on records where that attempt does not save work.
If certification is unresolved, a full SVD follows, so both attempts count toward
the settling check's time. On the synthetic noise grid, 454 of 600 calls fell back;
their combined time was 3.14 times full SVD alone, with per-cell ratios from 1.39
to 6.30, against the design's model of at most 2. On the five solver records,
the partial path took 0.057 to 0.32 of full SVD's time. Budget for the fallback
cost on noisy records; a rule for skipping an unprofitable partial attempt is
reserved for design after the 12-07 tag. Direct public `matrix_pencil` calls
retain full SVD. The numerical comparisons passed; cost is reported separately.

### Traced full-tensor CPU builds on older jaxlib issue pieces serially

Tracker: #2095

On CPU with jaxlib < 0.11.1, `forward(subpixel_smoothing="full_tensor")` with traced geometry or permittivity
could hang. When one linear-algebra call holds more than 2^20 matrices (grids above about 1 M nodes), rfx now
issues its pieces one after another. At 1.48 M nodes the measured runs hung 0 of 8 times, against 6 of 11
before, at about 1.5× the build time and about 1.24× host memory. Smaller grids keep the previous code and
cost. This is a stopgap with an
unproven bound: 56 independent `_linalg` sites remain concurrent in one build. If a build still hangs,
set `PJRT_NPROC=1` before JAX starts; that workaround's cost is unmeasured. jaxlib ≥ 0.11.1 keeps full speed.
In a fresh environment, pip selects jaxlib 0.11.1 on Python 3.12 or newer and 0.10.2 on Python 3.11.
An rfx upgrade can leave jaxlib at 0.10.2 even on Python 3.12. This limitation still applies in that case.
Check the version in `rfx-diagnose`.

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

### Graded lumped S: mixed records, periodic run requests and the run() default

Tracker: #1373

Graded `run()` and `forward(port_s11_freqs=...)` use the uniform lumped wave
decomposition for all-lumped records, with at most one driven port, and for
equal bins and step counts return the same S and lumped spectra. `run()` with no
S argument forms lumped S on the 50 default bins, as on a uniform mesh, when the
ports are all lumped with exactly one driven port, no plain source or 0-ohm port
and no periodic axis; with a plain source or 0-ohm port it warns and returns
fields and S=None, as a uniform `run()` does. One row still differs from a
uniform `run()` with no S argument: with two driven lumped ports the graded run
returns fields and S=None with the isolated-drive warning (uniform drives each
port in its own scan). On one device, the uniform and graded `run()` drive scans drive each
port in turn, so a passive port still gets its S column.
`forward(port_s11_freqs=...)` and the single-wire path read one record and,
with every port passive, refuse an explicit S request or warn and return no S
for a default request; the per-port V, I and V_ref spectra stay in
`lumped_port_sparams` / `wire_port_sparams` through `run(compute_s_params=False)`.
Records containing
any wire port, including mixed wire/lumped records, retain the wire
decomposition and the wire default: the remaining exception to one wave
definition per port kind. The periodic `run()` S refusal remains; graded
`forward()` may return S for the same periodic declaration.

### A passive lumped port on a graded mesh split across devices

Tracker: #3271

With one driven lumped port and another declared with `excite=False`,
a single record supplies only the driven column. The passive receiver
still contributes to that column. An explicit `run(compute_s_params=True,
devices=...)` refuses the full matrix because the passive port needs its
own drive. With the default request, `run()` warns and returns
`s_params=None`. On the same devices, `forward(distributed=True,
port_s11_freqs=...)` returns the driven column and fills the undriven
column with NaN. Exclude that column from objectives. To obtain all
columns, use `run()` on one device if the model fits.

### S-parameters from a run with several excited ports

Tracker: none — accepted limitation (refused at default: tests/contracts/test_lumped_wire_s_isolated_drives.py::test_several_excited_ports_refused_before_step)

Before 2.0.0rc1, graded run()/forward() and uniform forward() could return
mixed S-parameters from one record with several excited lumped or wire ports.
Each reported entry b_j/a_k was the sum, over every driven port m, of S_jm
times its incident amplitude a_m divided by the incident amplitude a_k.
Measured on a 50 Ω two-port through line driven at both ports by the same pulse:
every reported entry had magnitude 1.00 ± 0.01 across the band, because the
reported S11 was S11 + S12. At the line's match frequency, where S11 is -48 dB,
the reported S11 was 0 dB: an error of 100 % of max |S|.

Changed in 2.0.0rc1: explicit S requests, including ringdown, on these paths raise
before stepping when two or more impedance ports have excite=True. Graded
forward() with neither port_s11_freqs nor ringdown warns once and returns
s_params=None while the run proceeds.
Set excite=False on every port but the driven one and run once per driven port,
or use run(compute_s_params=True) on one device, which drives one port per run
on the uniform and the graded mesh. Uniform run(), including its multi-device S
driver, is unchanged. One excited port with passive receiver ports is unchanged.

### A partly metal cell edge (metal density between 0 and 1) is an artificial loss; a source on such an edge is scaled by the same weight

At metal density strictly between 0 and 1, the default occupancy model scales the field on an edge every step by a
weight; this is physical only at 0 and 1. (`pec_occupancy_model="kottke"` uses a high permittivity without loss
instead.)
The loss acts as a conductivity -eps0 ln(1 - M)/dt on the edge (M = 1 - (1 - w)^n over its n incident cells), so it grows as the mesh is refined: in a 12 GHz PEC cavity a 2 x 2 mm post at metal density 0.01 lowers the mode Q from above 1e10 to 73 with 1 mm cells and to 36 with 0.5 mm cells. Only densities 0 and 1 are lossless, and a result with intermediate densities does not converge under mesh refinement. A density strictly between 0 and 1 comes only from a relaxed conductor: topology optimisation with PEC as one of its two materials (the projected density becomes the metal density; the default projection `beta_projection=1.0` leaves it gray, so binarise with a large beta before reading a result), or a `pec_occupancy_override` / `design_occupancy_override` array the user passes. A PEC body declared with `add(..., material='pec')` or a PEC sheet is always 0 or 1.
In 2.0 a source on such an edge is scaled by the same weight on single-device forward runs, as on multi-device runs.
A resistive sheet or lumped RLC element on such an edge is NOT scaled: its update replaces the field after the weight.
Tracker: #1373
→ [#1373](https://github.com/bk-squared/rfx/issues/1373)

### Lossy Box film area on a traced mesh is checked only on a concrete grid

Tracker: none — accepted limitation (refused at default: tests/contracts/test_film_drawn_size.py::test_t1_box_area_strict_refusal_and_declared_warning)

Box DC films retain their fold on traced coordinates; the area comparison runs on the concrete realized grid in
preflight. Its drawn rectangle is clipped to the sampled tangential extent, including absorber padding (one period
on periodic axes). Non-Box films retain their existing admission rule. Surface-impedance sheets use the same
`sheet_effective_size` check and solved-edge model as PEC sheets.

### A resistive film acts about 0.4 cell longer than drawn at each edge where its current ends

Tracker: #3678

A resistive film (`add_thin_conductor` below 1e6 S/m) covers its drawn area, and its size check compares that area only.
Where its current ends at an edge, as on a resistive patch, a film of low sheet resistance acts longer than drawn, as a
metal sheet does. No message says so. A square film of 6 mm, one per 10 mm period, on 2 mm of relative permittivity 3
over a metal plate, with its edges on mesh lines, was solved at normal incidence. At 10 and 35 ohm per square its
reflection dip near 11.5 GHz reads 6.9 and 6.6 % low with 12 cells across, 3.6 and 3.5 % with 24, and 1.8 % with 48,
against the value extrapolated to zero cell size. That is 0.42 cell at each edge. At 100 ohm per square the dip is
another, flatter one, and no offset was drawn from it.
Refine the in-plane mesh until the result settles; halving the cell halves the error. A film that the current runs
along conducts over its drawn width when its edges lie on mesh lines.

### A curved lossy film's absorption still changes with the mesh at its rim

Tracker: #1958

A lossy film (`add_thin_conductor` below 1e6 S/m) is now placed where it is drawn (cell-centre footprint), and a film that
fills the whole cross-section converges at second order to the resistive-sheet closed form (absorbed fraction 4/9 at
377 Ω/sq, error 6e-4 / 1.5e-4 / 4.5e-5 at 1 / 0.5 / 0.25 mm). A finite curved film does not yet converge that way: a 377 Ω/sq
disc of radius 3 mm in a 40 × 15 × 30 mm metal cavity changed the cavity's decay rate by −1 % from 1 to 0.5 mm and by −16 %
from 0.5 to 0.25 mm, with its realized area right to 1 % on both meshes. The change comes from the staircased rim; its
mechanism is not measured. Check a curved film's loss on three meshes before using it as a converged number.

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

Tracker: #3676

`add_thin_conductor(..., surface_impedance_f0=...)` gives the sheet the surface resistance of one metal face and no
thickness. A strip carries current on both faces, and its thickness spreads the current at its edges. The sheet carries
both currents together and crowds them at its edges, so the strip's conductor loss reads too high on any mesh.
Against solid copper foils of 17.5 and 35 µm, the strip alone loses 2.1 and 2.3 times as much at 1.016 mm width on
0.508 mm (10 GHz), 1.8 and 1.9 times at 0.4 mm on 0.05 mm (20 GHz), and 2.8 and 3.4 times at 0.1 mm on 0.2 mm (20 GHz)
on a fine mesh. With 8 to 32 cells across it is 1.4 to 3.2 times on an `edge_aware_profiles` mesh and 1.7 to 4.2 times
with the edges on mesh lines. All are calculated from the cross-section at relative permittivity 3.5. No single factor on
the resistance corrects them.
Read the loss of a strip declared this way as an upper estimate, and take the loss of a line from a closed form or a
measurement. On a ground plane with the field on one side, the resistance of one face is the right one.

### `add_wall_loss` on a metal solid gives too little loss, at its outer edges and on cells near the skin depth.

Tracker: #3682, #3695

Two causes, both of `add_wall_loss(shape=...)`. First, a mesh row on an outer edge of the solid is counted for each of
its two faces, so the edge shows half its resistance. A microstrip's current is largest there, and the strip's loss
reads 27 to 39 % too low: 0.61 to 0.63, 0.69 to 0.70 and 0.72 to 0.73 of the reference with 3, 6 and 9 cells through the
substrate. Second, the first cell of the solid stores magnetic field. With a cell of size d normal to the wall and a
skin depth s, the wall shows 0.50, 0.80, 0.94 and 0.97 of its resistance at d/s of 0.5, 1, 2 and 3, and refining makes it
worse. At a fixed resistance the error grows towards low frequency.
Keep the cells normal to the wall three skin depths or larger, and take the loss of a strip from a closed form or a
measurement. Neither affects a lossy face of the domain (`faces=...`); the inside walls of a cavity cut into a solid see
only the second.

### A surface-impedance strip conducts over another width than drawn when its edge or the cell outside it does not fit the mesh

Tracker: #3677

The outermost row of an `add_thin_conductor(..., surface_impedance_f0=...)` strip carries the sheet's conductance over
half of its grid cell when the row lies on the drawn edge, and over the whole cell when the drawn edge lies beyond it.
Neither follows the drawing in general, the loss follows the difference, and no message says so.

Where the drawn edge lies beyond the last mesh line, as `edge_aware_profiles` places it (0.35 cell), a strip with 8
cells between its outermost lines conducts over 9 cells wherever its edges lie between two lines. Against the closed
form of a parallel-plate line, a resistive strip is 12 % wider than drawn at 0.005 cell, 3.5 % wider at 0.35 cell and
6.2 % narrower at 0.8 cell. On metal the current crowds in that row: the loss of a gold strip reads 22 % too low at 8
cells across 70 µm and 20 % too low at 16 cells across 350 µm, against the converged loss of the same sheet (100 µm of
relative permittivity 12.9, 22.4 GHz). With the drawn edges on the same mesh lines it reads 24 % and 8 % too high. So
drawing a strip slightly wider, past a mesh line, can lower its loss by a third with no change of its grid edges. The
size check does not catch this for a strip of about 70 or more cells across, nor for a sheet above 3.77 ohm per square.

Where the drawn edge lies on a mesh line, the first cell outside must be as wide as the strip's own. With 8 cells across
a resistive strip, an outside cell of half a strip cell gives a strip 3.1 % narrower than drawn, and one of two strip
cells a strip 6.2 % wider. The attenuation of a microstrip with 16 cells across moves by +13.2 % and -10.6 %.

The impedance of a strip on the edge-aware mesh is not affected. Take the loss of a line from a closed form or a
measurement; if you compare losses in rfx, keep the mesh and the strip's place on it the same. A strip drawn on mesh
lines with equal cells on both sides of its edge conducts over its drawn width.

### Conductors join by drawn extents pair by pair: three cases a gap can still close

Tracker: #1958

Metal sheets and lossy films (`add_thin_conductor`) on one plane join only where their drawn extents touch, so a gap drawn
between two of them stays open at any width (a sub-cell gap is solved as one empty cell row). The rule decides per pair of
declarations, by bounding intervals, and across shared faces. Three cases are outside it:
- two conductors that touch at one place and are gapped at another along the same axis (two halves of a period meeting
  through a periodic seam; curved or non-convex shapes whose bounding boxes touch) are joined at both places;
- one conductor's gap to its own periodic image (a seam slot) is not a pair, so the rule does not cover it;
- two films whose cells meet only at a diagonal corner node are not separated.
Draw such gaps as separate declarations that do not touch anywhere along the gap's axis, at least one cell wide.

### Conductor thickness is not solved: a metal sheet has zero thickness

Tracker: #1523

`add_thin_conductor` with a metal (`sigma_bulk` at or above 1e6 S/m) builds a PEC
sheet on one node plane; its `thickness` argument is not read
(`rfx/api/__init__.py`, `Simulation.add_thin_conductor` docstring). A declared copper
thickness is therefore not part of the model, and a microstrip line built from such a
sheet reads slightly electrically long against the same line with its real thickness.
Widening the sheet does not correct it.
Preflight now reports declared metal-sheet thickness above 2 % of the nearest overlapping Box dielectric's height, with the expected electrical-length shift.
A PEC `Box` with zero extent along one axis also has zero thickness, and preflight does not report it: the check reads only `add_thin_conductor` thickness.
Against a reference with the real copper thickness, a zero-thickness microstrip reads +0.45, +0.57 and +0.99 % electrically long at thickness 4.5, 8.5 and 17.5 % of the substrate height.

---

### The AD memory estimate reads low with checkpoint levels and with several outputs at once

Tracker: #1739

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

### With `boundary="upml"`, the domain faces return up to 38 % of the wave, on every mesh.

Tracker: #3671

The low z face returns 18 % of a normally incident wave in vacuum, 20 % in a medium of eps_r 2 and 23 % at eps_r 4 (12 layers, worst of 2 to 10 GHz; the same on 1, 0.5 and 0.25 mm cells). The low x and y layers use the same loss profile.
The high face returns 0.04 % or less there, and `boundary="cpml"` 0.01 % or less on both.
At 45 degrees the high face returns 17 %, and the low face 1 to 2 % or 33 to 34 % depending on the polarization. At 50 degrees the low face reaches 38 %. CPML returns 0.01 % or less at both angles (one mode between two metal walls, the same three meshes).
There are two causes. The low layers carry their magnetic loss one cell too deep, and in every layer the field component along the face's normal is not stretched. The wave impedance is then mismatched in every cell of the layer.
More layers help only slowly: a one-dimensional model that matches these runs gives 27, 18 and 9 % at normal incidence with 8, 12 and 24 layers. No warning is given.
Use `boundary="cpml"`, the default.

### With `boundary="upml"` a flat surface inside the box acts half a cell away from where it is drawn.

Tracker: #3741

A field component along the surface takes the permittivity and the conductivity of one of the two cells beside it, not
their mean, everywhere in the box. Two fields that mirror each other across a lossy layer then differ: the first
return read 0.0577 V/m on one side and 0.0681 V/m on the other, where both should read 0.0627. Use `boundary="cpml"`,
the default, which gives 0.0627 on both sides.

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
An rfx-side change, a compiler barrier after each absorber update on CPU, removed the extra copies. With it, the step on 0.11.2 took 0.98 to 1.00 times jax 0.10.2's time, and the fields stayed bit-identical. It is not in 2.2; it is planned together with lifting the install cap.
These step times come from a second CPU node; on it, the unchanged step on 0.11.2 took 1.5 to 1.7 times jax 0.10.2's time, so the size of the slowdown depends on the machine.
No XLA flag found restores the step: `--xla_cpu_experimental_enable_tiling_propagation=false` leaves it 2.4 to 3.0 times slower, and jaxlib 0.11.2 rejects `--xla_cpu_use_fusion_emitters`.
Keep JAX within rfx's install range. JAX 0.11 requires Python 3.12 or newer.
In a fresh environment, pip selects JAX 0.11.1 on Python 3.12 or newer and 0.10.2 on Python 3.11.
When you upgrade rfx, pip can keep an installed version within the range.

### Shape-dependent GPU step rate

Tracker: #2777

On an RTX A6000 with jaxlib 0.10.2, the measured (132,153,329) vacuum grid ran at about 330 steps/s, versus 1025 steps/s for (133,153,329).
The cause of this shape-dependent timing difference is not known.
In this measured case, increasing the x cell count by one restored the rate to about 1025 steps/s.

### Subpixel smoothing makes a curved high-contrast dielectric's resonance converge slowly, and can be worse than no smoothing.

`subpixel_smoothing=True` and `"kottke_pec"` keep only the diagonal of the smoothed inverse-permittivity tensor.
True gives first-order convergence at curved dielectric interfaces, worst at high contrast (eps ~30 and above).
`run()` warns (`CurvedSmoothingWarning`) only for a smoothed `Sphere` or `Cylinder` at 10 times the contrast of the background or of another declared dielectric, or more.
Below that no message is given, and convergence is still first order: a lossless eps-4 sphere's extinction converges first order against Mie over three meshes.
There smoothing is still closer to Mie than the staircase at each mesh.
A measured eps-38 rod resonance was off by 1–2% on practical meshes, and up to 8x further off than without smoothing.
Grid-aligned faces are not affected. Judge such resonances by at least three refinements and compare against
`subpixel_smoothing=False`; disagreement means neither series has converged.

`subpixel_smoothing="full_tensor"` uses full anisotropic averaging (Farjadpour 2006; Oskooi 2009;
Werner–Bauer–Cary 2013 node form) on single-device Yee meshes, uniform or graded. Extinction cross section on a synthetic eps-4
sphere measured second-order convergence over three meshes. This is not a convergence-order claim for high-contrast rods.
Multiple devices, subgrids, UPML and the waveguide S driver refuse this option.
Kerr and declared-shape gradients remain refused for every smoothing option.
The full_tensor diagonal can jump where an interface enters an absorber pad (triplet interior, Kottke midpoint pad); oblique TFSF refuses a noninvariant padded periodic axis; use a closed box (#1632).
Tracker: #1632

### Under a trace, preflight does not judge a traced permittivity, and two traced materials are smoothed as two media.

Tracker: #2436

`jax.grad`, `jax.jit` and `jax.vmap` over a material's `eps_r` now run through `subpixel_smoothing=True` (uniform and graded mesh) and `"kottke_pec"` (uniform mesh); `"full_tensor"` refuses a traced `eps_r` (#2441; see the full-tensor entry on non-Box shapes).
With the default `skip_preflight=False`, `forward()` with a traced `eps_r` runs: each preflight check that reads the traced permittivity warns that it was not judged and names the input, for example `not judged: _validate_mesh_quality reads a traced input (add_material(eps_r))` (`tests/unit/preflight/test_preflight_not_judged_traced.py`), and the gradient equals the one with `skip_preflight=True` (`tests/unit/geometry/test_traced_eps_smoothing.py`).
Those checks judge the model only on a concrete value: run `sim.preflight()` once with a concrete `eps_r`.
Under a trace the curved high-contrast check cannot judge a traced material; it warns (`CurvedSmoothingWarning`) that the check was not judged and names the material.
Two materials given different tracers are smoothed as two media even when their values are equal; a concrete run merges equal values into one medium.

### `subpixel_smoothing="full_tensor"` keeps the one-plane rule next to a sphere, a cylinder or another non-Box shape, and refuses traced coordinates beside a Box.

Tracker: #2441

The full-tensor build gave each node one plane, the nearest face. At a box edge on a grid node, or on the bisector of a box edge, rounding chose the face and the model jumped: on main 5150ed340 a face moved by 1e-12 m changed the 20-step probe loss of an eps_r 10 box by 15 %.
Fixed for axis-aligned Boxes, also overlapping ones: a node within 1.25 times the reach of its edge supports (1.53 cells on a uniform mesh, from the realized cell sizes on a graded one) of a Box takes, on each support, the exact content of the Boxes that meet it, painted in declared order as the assembled model paints them. On the on-node and the bisector box scenes a face moved by 1e-12 m changes no diagonal value by more than one float32 step. Every node farther from all Boxes keeps the one-plane values bit for bit.
Next to a non-Box shape the exact and the one-plane triplets are blended over one cell, with the weight rising from 0 at the reach from the shape's bounding box to 1 one cell farther; within the reach the one-plane rule stays, with its jumps where a box face plane ties. Measured on an eps_r 10 box beside an eps_r 10 sphere of radius 1.5 mm whose bounding box sits at the reach, half a cell and one cell beyond it, the sphere moved by 2e-9 m: no diagonal value changes by more than the one-plane build changes it plus 1.7e-6 of the value (uniform and 1.0 / 0.8 mm graded meshes); 26 to 50 nodes are blended; the 20-step loss does not change in float32.
Within that reach the jump is large. A 12 mm PEC box with εr 10 shapes was measured on 1 mm cells (record kept with the project), uniform and graded in z (1.0 / 0.8 mm). Moving a shape coordinate by 1e-12 m changed the 20-step probe loss by 0.39 % to 39 % at a Cylinder rim on grid nodes, whether the cap was translated or the radius changed, along x, y or z. At a Box edge on a node with a sphere 1 cell away it changed by 10.7 % (uniform) and 24 % (graded); at a Box edge with nodes on its bisector, with those nodes 1.4 mm from the sphere's bounding box, by 7.6 % and 12 %. There the jump is the one-plane face flip at the bisector nodes; the nodes next to it, whose normal comes from the sphere and reaches the Box within one cell, count the Box's content along that normal, and that corrected model responds more to the same flip (measured: main's model with this fix's values at only those nodes gives this fix's losses exactly, on both meshes). The diagonal jumped by up to 6.5×10⁶ float32 steps in 20 to 56 cells. A gradient or a sweep through such a coordinate sees a step. Until one content rule covers every shape, use `subpixel_smoothing=True` near cylinders and spheres (measured for cylinder coordinates and for a Box face beside a sphere; a sphere's own coordinates were not moved; where a round body ends on the face of another body, see the entry on the last digit of a coordinate). On the same scenes and meshes, `True` was measured continuous: at ±1e-12 m no cell moved by a float32 step and the loss did not change, and from 1e-9 to 1e-6 m its changes grow with the move. Its slope can differ on the two sides of a face that lies on a node (a kink, not a step). Its accuracy against `"full_tensor"` near curved shapes was not measured. A non-Box body thinner than a cell keeps the one-plane rule too: a `Cylinder` disc (εr 4) 0.3 of a cell thick reads a diagonal Ez of 1.951 where the series average is 1.290, on uniform and graded meshes, while `True` reads 1.290 there. `OrientedBox` is not reachable under `"full_tensor"`: it raises `NotImplementedError` by name.
Where a later Box of one permittivity sits inside an earlier Box of another, the triplets carry the later Box's value. A later shape whose permittivity repeats an earlier one is painted in declared order with `True`, `"kottke_pec"` and `"full_tensor"` alike: in an εr 4 Box nested in an εr 10.2 Box after another εr 4 shape, every mode reads 4.0 inside the nested Box.
A traced permittivity with `"full_tensor"` is refused by name in any scene. With a Box in the scene a traced shape coordinate or mesh profile is also refused by name: the scope of the exact content is decided on concrete coordinates and realized cell sizes, and under a trace the build runs in float32 (plain and `jax.jit` losses 9.7×10⁻⁴ apart with a traced sphere radius beside a concrete εr 2 box, 8.8×10⁻³ with a traced permittivity on an εr 4 box). This is a capability change: main admitted a traced Box coordinate, and its build equalled the host build in shared-face scenes and moved a plain-versus-jit loss by up to 9.65×10⁻⁴ elsewhere (a traced sphere radius beside a Box); restoring it with the exact content formed on traced coordinates is #2473. More than eight boxes meeting one edge support are refused by name. Use `subpixel_smoothing=True` or `"kottke_pec"` for a gradient over `eps_r`.
→ [#2473](https://github.com/bk-squared/rfx/issues/2473)

### Next to a magnetic wall, subpixel smoothing is wrong in two cases that it does not refuse.

Tracker: #3707, #3708

- `subpixel_smoothing="full_tensor"` with a dielectric less than one cell from the wall. With a sphere 0.55 cells from
  the wall the field was off by 1.7 % of its peak, against a model that has the mirrored half in place of the wall.
  From 1.05 cells on the two agree within 1e-6. Keep a gap of two cells, or use `True`, which agreed at every gap.
- A shape drawn outside the first period of a periodic axis. rfx refuses a shape that ends on a magnetic wall, but not
  when it is drawn one period further. The permittivity on the wall is then the mean with vacuum, 4.5 in place of 8.
  Draw shapes inside the first period, and let them run at least one cell beyond the magnetic wall.

### With `subpixel_smoothing="full_tensor"`, a lumped part at a curved dielectric surface can feed the field, and a port there is not reciprocal.

Tracker: #3773, #3774, #3775

The full tensor couples the cell edges next to a curved surface to each other. A part, a port or a current source on
such an edge acts on its own edge only, or hands its neighbours current that it takes itself. Nothing warns. In a
model with only `Box` shapes the tensor couples no edges, and none of this happens.

- A capacitor or a resistor can make the field grow without a source. In a closed box with an εr 8 rod, 1.5 pF on the
  four edges of a cell face took the field from 0.07 to 1e42 in 1,000 steps. With 100 ohm on one edge it fell first
  and then grew 107 times in 305 ns, which is easy to miss.
- An inductor can too, at single values: 2 nH on one edge grew the field 81,000 times in 30 ns. 1.5 and 2.5 nH left it
  level for 305 ns.
- When a current source at the surface and a receiver in air change places, the record changes: by 27 % on 1 mm cells
  and 4.9 % on 0.5 mm. On 0.25 mm it did not, because the tensor does not couple the edge at that place there. The
  error depends on the edge, so a finer mesh is no remedy. S21 and S12 between a port on a coupled edge and one in air
  then differ.

Use `subpixel_smoothing=True`, which did none of this in the same models, or keep parts, ports and current sources two
cells away from the curved surface.

### With subpixel smoothing the permittivity and the permeability of a magnetic body end at different places.

Tracker: #3792

`subpixel_smoothing=True` and `"full_tensor"` average `eps_r` in a cell that a body fills in part, but leave `mu_r` on
whole cells. The two faces then lie up to half a cell apart, and the layer between them reflects. A plate with `eps_r
= mu_r = 4` has no reflection. With one face 0.4 cell off the mesh it reflected 0.140, 0.061 and 0.028 of the
amplitude at 8 GHz on 1, 0.5 and 0.25 mm with smoothing, and 0.041, 0.010 and 0.003 without. No message says so. Put
the faces of a body with `mu_r` other than 1 on mesh lines: the plate then gave the same reflection with every
setting, the smaller of the two numbers above. Switching smoothing off does not make a face off the mesh right: the
whole body then ends on whole cells, 0.4 cell short here. A curved or tilted body cannot have its faces on mesh lines.
Use `subpixel_smoothing=False` for it, which keeps both faces on the same cells, and judge the result by at least
three meshes: the error then falls only about in proportion to the cell. This was not measured on a curved body. A
reflection that falls four times with each halving of the cell is the grid's own. A slower fall does not name the
cause: this fault and a face off the mesh without smoothing both give it.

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
Conformal PEC was not measured on this sphere, and it cannot be combined with `"kottke_pec"` (next entry).

### Conformal PEC on a curved metal body converges only first order.

Tracker: #1651, #3791

`conformal_pec=True` (and `Boundary(conformal=True)`) gives each cut E edge eps/l̄ (l̄ is its PEC-free length) and each cut H face mu·s̄ (s̄ is its PEC-free area).
A stability clamp (Zagorodnov's SC) keeps the ordinary time step, but not in every geometry: two bodies less than a cell apart across the diagonal of a cell can make the field grow without bound, to NaN (#3791).
Two posts of radius 2, 2.5 or 3 mm on a 1 mm mesh did so at gaps of 0.4, 0.5 and 0.6 mm. No message names the pair: the check for narrow gaps compares bounding boxes, which overlap there.
If a run with conformal PEC becomes NaN or ends in a huge field, run the same model with `conformal_pec=False`; if that run stays bounded, the cut cells are the cause. `forward()` and `compute_waveguide_s_matrix()` do not take that value: declare the boundary without `conformal=True` there. The posts were finite with `conformal_pec=False`, and also with `run(conformal_pec="cut_cell_floor")` on a model built with `Simulation(dt=0.5 * Grid.courant_dt(dx))`.
A flat PEC wall sits at its drawn plane within 0.01 cell.
On a PEC sphere (radius 9 mm, plane wave 8–12 GHz, cells 0.75 / 0.5 / 0.375 mm), the extinction fitted against Mie reads a sphere larger by 0.19 / 0.18 / 0.20 cell; the staircase reads 0.69 / 0.74 / 0.70 cell.
The backscatter errors are 0.56 / 0.34 / 0.28 dB, against 2.35 / 1.75 / 1.19 dB for the staircase.
The offset stays constant in cells, so the error falls only first order in the cell size.
A user gets conformal PEC only on request: `run(conformal_pec=True)`, or any axis declared `Boundary(conformal=True)`, which turns it on for every PEC body in that run. The default is the staircase. A run with conformal PEC warns.
Under conformal PEC these are refused: `conformal_min_weight` other than 0.1; PEC shapes with no signed distance (polyhedra, extrusions, volume wires); a body that holds no grid node strictly inside, except a Box with every face on a node plane or a domain face; a zero-thickness PEC sheet off the node lattice; and `subpixel_smoothing="kottke_pec"`, refused before any time step on every path.
Graded meshes, multiple devices and subgrids refuse conformal PEC. `forward()` has no `conformal_pec=` argument: on a uniform mesh on one device it takes conformal PEC from a `Boundary(conformal=True)` declaration, and it refuses one together with `pec_mask_override`, `pec_occupancy_override` or `design_occupancy_override`. `optimize()`, `topology_optimize()`, `compute_mixed_s_matrix()`, `differentiable_material_fit()`, the fast path of `vmap_material_sweep()` and a traced PEC shape refuse conformal PEC.
Judge a curved body by a mesh series of at least three refinements.
A closed-form check of the conformal update, the TM010 resonance of a hollow PEC cylinder (`tests/oracle/test_conformal_convergence.py`), stays marked as an expected failure until a fix lands.

The v2.1 opt-in `run(conformal_pec="cut_cell_floor")` with an explicit half- or quarter-Courant step reduces the measured sphere offset; the q = 0.5 result remains first order and misses the order >= 1.5 target (see the [support matrix](support_matrix.md#conformal-pec-cut-cell-floor-opt-in-v21)).

### Edge-aware y-axis placement refuses one sheet layout

Tracker: none — accepted limitation (refused at default: tests/unit/nonuniform/test_edge_aware_buildable_gaps.py::test_the_refusal_names_blocked_runs_under_each_refused_axis)

A zero-thickness PEC sheet measuring 12 mm along x and 600 µm along y, placed at z = 254 µm with 177.8 µm between each y end and the corresponding domain boundary, is refused by automatic y-axis mesh placement when the maximum cell width and boundary-cell width are each 84.6666667 µm and the maximum adjacent-cell ratio is 1.3. For this input, the diagnostic proposes setting `dx` and `boundary_cell` to 82.55 µm in the y-axis placement call while keeping `Simulation(dx=...)` unchanged.

```text
edge-aware axis y cannot close under the cell rule.
Axis y:
[0.0, 0.00017779999999999998] m, gap=0.00017779999999999998 m (2.1 dx): this gap closes for no cell sizes at its ends; it closes at nearest_below=0.000139699 m and nearest_above=0.000182359 m.
[0.0007777999999999999, 0.0009555999999999999] m, gap=0.00017779999999999998 m (2.1 dx): this gap closes for no cell sizes at its ends; it closes at nearest_below=0.000139699 m and nearest_above=0.000182359 m.
Rule: max_ratio=1.3, edge_offset=0.35, end cells=8.466666666666666e-05, dx ceiling=8.466666666666666e-05 m (pinned ends exempt), dx/10 floor=8.466666666666666e-06 m.
Use edge_aware_profiles(..., axes='y', dx=0.0000825500, boundary_cell=0.0000825500), the largest dx' found below dx on a 1 % grid (12 bisection steps).
These calls together build every requested axis; keep Simulation(dx=8.466666666666666e-05) unchanged.
```

### Inside a user `jax.jit`, `run()` refuses a single port's S-parameters on a uniform mesh, `until_decay` and `report_every`, and a multi-device closed-box plane wave is refused

Tracker: none — accepted limitation (refused at default: tests/contracts/test_user_jit_drive_and_probe.py::test_refused_under_user_jit)

On one device, a fixed-step `run()` inside a user `jax.jit` stays within the cross-trace bar of plain `run()` on Linux CPU (9 float32 ULP of the probe peak per step, 1e-4 of the peak summed over the record) for a point current source and for a lumped or wire port, on uniform and graded meshes. The same holds for `forward()` with a traced `eps_override` and a point source or a lumped port, and for `run(devices=...)` and `forward(distributed=True)` with a point source or a lumped or wire port, on uniform and graded meshes (`tests/contracts/test_user_jit_drive_and_probe.py`). Four requests are refused under a user `jax.jit`: on a uniform mesh, `run()`'s S-parameters of a single lumped or wire port (use `forward(port_s11_freqs=...)` or a plain `run()`); a closed-box plane wave on several devices; `until_decay`; and `report_every` (`test_host_control_keeps_its_user_jit_behavior`). Call these without an enclosing `jax.jit`.

### One process with several GPUs: GPU 0 builds the material arrays of the whole grid before they are cut into slabs, and on two GPUs that build sets GPU 0's setup peak.

Tracker: #2150

In one process, `sim.run(devices=...)` first builds the material arrays of the whole grid on GPU 0: permittivity,
permeability, the conductivity with wires stamped in, and the port conductivity. Only then does it cut them into the
per-GPU slabs. Those arrays cover the whole grid, not one slab.

The case measured (historical measurement): on RTX A6000 GPUs, a 1024 x 64 x 192-cell box with a 3-cell wire port and a DFT plane, in float32.
- On two GPUs, GPU 0 reaches 0.665 GB while it builds the whole-grid arrays, and the other GPU holds nothing yet.
- The compiled time loop reports 0.923 GB per GPU on two GPUs in the compiler memory-analysis sum.
- On two GPUs the largest per-GPU allocator-observed peak is 0.832 GB, set by the time loop.

What to do: on several GPUs, size GPU 0 for the whole-grid material arrays as well as its own slab.
→ [#2150](https://github.com/bk-squared/rfx/issues/2150)

### A closed PEC box with a TF/SF plane wave runs 11.6 % slower per step on two GPUs than before the shared multi-device time step.

Tracker: #2472

On two RTX A6000 GPUs a 236³-cell (13 M) closed PEC box driven by a TF/SF plane wave takes 2.010 ms per step, against
1.801 ms before the shared multi-device time step (medians of three processes). The same box with CPML is 3.4 %
slower (3.293 to 3.405 ms per step). Field values are unchanged. Two whole-field copies before the PEC wall write take
most of the difference; removing them recovered only 0.043 ms per step, for a reason not yet measured.

### A small Debye, Lorentz or Drude region makes every time step update the dispersion state on the whole grid.

Tracker: #1825

The polarization state of a dispersive material is held and updated on every cell of the grid, not only where the
material is. On the graded path a 16³-cell Debye block in a 160³-cell box (padding included) adds 23.1 ms per step,
69 % of the 33.7 ms bare step; Lorentz and Drude add 5.4 and 6.6 ms. The added time grows with the box, not with the
block: a Debye block adds 2.1 / 6.4 / 23.1 ms at 72³ / 104³ / 160³ cells (uniform path: 1.7 / 4.1 / 21.0 ms). Field
values are unchanged. A gradient run also saves this state at each checkpoint: from the array shapes (not measured as
memory), 12 bytes per grid cell per checkpoint for a one-pole Debye material and 24 for Lorentz or Drude.
What to do: budget step time and gradient memory for the whole grid as soon as a model has any dispersive region.

### A current source on the edge of a series RLC or an inductor does not see the element in the same step.

Tracker: #3697

With `add_source(..., amplitude_kind="current")` on the edge of a series RLC, a series RC or an inductor, source and
probe are not interchangeable, and the derivative with respect to the resistance can have the wrong sign: +0.038 instead
of -0.050 for d ln P / d ln R in a box with 25 ohm, 0.8 nH and 0.4 pF at 2.75 GHz. A finite difference and a longer run
give the same wrong sign. Place the source at least one cell from the element. Exchanging source and probe shows the
error. A driven lumped or wire port on such an edge has the same error. A lone resistor or capacitor is not affected.

### Each lumped RLC element adds its own block to the compiled time step, so compile time grows with the number of elements.

Tracker: #1946

The time per step and the field values do not depend on the number of elements; the compile does. On a 40 x 40 x 49-cell
box run for 200 steps on CPU, a repeat `run()` on the same `Simulation` took 0.72 / 2.91 / 10.78 s with 0 / 100 / 400
series R+C loads, and the first `run()` 4.4 / 6.9 / 17.1 s; the growth is linear in the count (log-log slope 0.93 over
50 to 400 loads). `run()` compiles again on every call.
What to do: with many elements, call the solve inside one `jax.jit` (for example around `value_and_grad` of the
objective) so that the compile is paid once.

### In float32, a large lumped capacitor rounds the permittivity of its own cell on the 12 edges around it.

Tracker: #3406

A lumped load is added to its cell's total permittivity and conductivity, and the total is subtracted again before the
edge mean. In float32 the cell's volume value keeps only the digits above the stamp's float spacing. In a uniform
εr = 4.4 dielectric with one series capacitor on one Ex edge, the largest error in the realized ε on the Ey and Ez edges
of that cell is 4.8e-7 for 1 pF on 1 mm cells, 3.9e-4 for 1 nF on 1 mm cells, 0.025 for 10 nF on 0.2 mm cells and 0.1
(2.3 %) for 10 nF on 0.1 mm cells. On a cubic cell the error is at most about s·2⁻²⁶ with s = C/(ε0 Δx), in steps
of the float spacing at s. Its effect on an S-parameter has not been measured.
What to do: use `precision="float64"` inside a `with jax.enable_x64():` block for nF capacitors on sub-millimetre
cells; the 10 nF case on 0.1 mm cells then errs by 9.3e-11. Float64 is refused on multi-device and subgridded runs,
with `boundary="upml"`, with an oblique Bloch plane wave and on the Apple `mps` backend; there the error stays.

### Under a caller's `jax.jit`, a multi-device run holds more whole-domain setup arrays on every device for dispersive materials and graded meshes

Tracker: #2486

Wrapping a multi-device run in `jax.jit` (`run(devices=...)` or `forward(distributed=True)` inside a caller's jit) puts some of its setup arrays into every device's compiled program as constants of the whole domain, not of the device's slab (#2486). Field values are unchanged; device memory and program size grow. A plain multi-device call, with no enclosing `jax.jit`, holds none.

Each such array costs every device the same number of bytes:

    bytes per array = n_devices × (⌈nx / n_devices⌉ + 2) × ny × nz × 4

where nx is the cell count along x, the axis the run splits; the 2 counts one ghost row on each side of a device's slab, and each cell holds 4 bytes (float32). This cost does not fall as devices are added. The number of such arrays a model holds, measured on a 25 × 13 × 13-cell box:
- a material with one Debye pole: 13 arrays; with one Lorentz or Drude pole: 11 (Drude takes the Lorentz route; not measured). Materials with more poles: not measured.
- a graded mesh: each material array, that is the permittivity (also with a lumped port), or the two arrays of a lossy thin film.

Example, measured: a Debye box of 25 × 13 × 13 cells holds 13 × 20,280 = 263,640 bytes on each of two devices, and 13 × 22,308 = 290,004 bytes on each of three. By the formula, a model of 10⁸ cells with one Debye pole holds about 13 × 0.4 GB ≈ 5.2 GB on every device, whatever the device count.
What to do: if a model fits only when split over devices, call `run(devices=...)` or `forward(distributed=True)` without an enclosing `jax.jit`.
Or set the environment variable `JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=1` before Python imports jax. Then the twelve measured caller-jit cases (uniform and graded boxes with a dielectric, a Debye or Lorentz pole, a lumped port or a thin wire, on two and three devices) compile with no constant as large as one device's slab. Setting it from Python after jax is imported has no effect. The variable is process-wide: it changes how every jax program in the process takes in the arrays its functions close over. What each device then holds as program inputs was not measured.

### `preflight()` and `realized_geometry()` keep the model's whole-domain inspection arrays until a solve or `clear_inspection_cache()`

Tracker: #1432

`preflight()` and `realized_geometry()` keep the model's assembly context, its realized-geometry record and the coax
stamp on the `Simulation`, so repeated inspection calls share them. A solve (`run()`, `forward()`, the S-matrix
calculators, `topology_optimize()`) releases them when it is dispatched; a refused solve keeps them, and
`Simulation.clear_inspection_cache()` frees them for a model you only inspect
(`tests/contracts/test_inspection_release.py`). A `realized_geometry()` record you keep still holds the arrays it
refers to. Measured before the thin-sheet change below, the held arrays took about 21 bytes per cell (21.1 B on
81 x 41 x 17 cells, 21.0 B on 161 x 81 x 33), and 1.43 GiB of device memory stayed reachable from a kept record's
`conductors` on a synthetic model of 161 thin sheets on 3.05 M cells; neither has been measured since. On main after 2.0.0, thin PEC sheets keep only
their plane masks, so the GPU memory these arrays hold no longer grows with the number of sheets (host memory not
measured): a board of 161 sheets on 3.05 M cells, with `preflight()`, `realized_geometry()` and a second model kept in
the same process, completes with the GPU pool capped at about 5.6 GiB at a 0.46 GiB peak, where 2.0.0 ran out of
memory. What to do: call `clear_inspection_cache()` after inspecting a model you will not solve, and drop any
`realized_geometry()` record before a large solve.

### A saved design with a port declared before a source reloads in another order.

Tracker: #3701

`port_power(model, port=n)` counts ports and sources together in the order they were declared. A design document
stores the two in separate lists, and loading adds every source first. The same `n` can then name another port, and
the default columns of `forward().time_series` change places too. Declare the sources before the ports, or look the
port up by its position after loading.

### Reading a double-precision HDF5 checkpoint without JAX x64 gives single precision.

Tracker: #3700

`load_state()` and `load_materials()` round the stored values to single precision and do not say so. The file itself
is intact. Call them inside `with jax.enable_x64():`.

### `rfx-dashboard` shows only the S-parameter plot of a run.

Tracker: #3771

The page stops with an exception at the Smith chart, and the field, time and export tabs stay empty. A port is the
only source the page offers, so this holds for every run with a field in it. The plot starts at a tenth of `f_max`,
whatever `f_min` is. Run the scene from Python with `sim.run(compute_s_params=True, s_param_freqs=...)`, and give
`write_touchstone` the impedance of the ports as `z0`. If they differ, pass `version="2.0"` and `port_z0=[...]` with
one value per port.

### `run_batch_with_manifest` can return the old result after a JAX frequency grid changed.

Tracker: #3685

The runner compares `run_kwargs` with the saved run by their printed form. A JAX array of more than 1,000 values
prints without its middle, and a double-precision one prints with 9 digits, so a changed `s_param_freqs` can look the
same. With `resume=True`, the default, the case is then skipped and the saved metrics come back. One of 1,001
frequencies was moved by 1 MHz: the metric of the old frequency came back. Pass NumPy arrays in `run_kwargs`, which
are compared in full, or set `resume=False` after a change. A sweep that was resumed with a changed JAX array needs a
new run.

### `save_state` and `save_snapshots` fail with the grid of a graded run.

Tracker: #3689

After a run with explicit cell widths, for example `dz_profile`, `save_state(..., grid=result.grid)` and
`save_snapshots(..., grid=result.grid)` raise `AttributeError` and write no file. Leave `grid` out, and pass
`dt=result.dt, axes=result.snapshot_axes` for the snapshots: the fields then read back unchanged. Keep the cell widths
and the time step yourself: the state file holds neither.

### The openEMS export writes a lumped port on a high wall one cell outside the box.

Tracker: #3749

A one-cell port on the wall at the high end of `x`, `y` or `z` drives the last cell inside the box in rfx. The
exported script starts it at the wall, adds a cell and moves the wall out with it, so openEMS solves a port that is
open at one end, in a box one cell larger. Declare the port one cell below the wall: rfx gives the same result and the
export is right.

### `export_geometry_sdf` leaves out a face that lies on a domain wall.

Tracker: #3751

The signed distance is measured to the nearest empty sample, and there is none behind a wall of the domain. A shape
that ends at a metal or magnetic wall therefore has no face there and reads too deep, whatever the pitch. At an
absorbing or periodic wall this is right, because a run continues the shape through it. A substrate of 1.6 mm on the
floor of a metal box read −1.6 mm at the floor instead of −0.8 mm at half its height, on samples of 0.4, 0.2 and 0.1
mm. A box touching a wall read −7 mm instead of −1 mm at 1 mm inside that face. Shapes that end at least one sample
before the walls are right. For the export alone, build a second model in a larger domain and move all shapes by the
same distance, so that each ends at least one sample before every wall; a larger domain alone adds room only at the
high walls. Along an axis of length `L` the samples are `L / (ceil(L / resolution) - 1)` apart: choose the new domain
and `resolution` so that this stays.

### Saved data sets, reports and geometry files call every box without an absorber `pec`.

Tracker: #3748

`save_simulation_dataset`, `save_experiment_report` and `export_geometry_json` write one word for the whole box: the
kind of the absorber, or `pec` where there is none. A box with magnetic walls, a periodic cell and an electric cavity
get the same word, and an electric floor under absorbers is not recorded. The runs use the declared faces. Write the
declared boundary next to the file yourself, and do not use the `boundary` entry of these files as an input.

### `save_optimization_result(include_density=False)` leaves out the raw density of a topology design.

Tracker: #3762

`include_latent=True` is described as saving the latent and density arrays, but for the result of `topology_optimize`
the raw density is written under `include_density` only, and no message says so. It cannot in general be computed back
from the permittivity that is left. Leave `include_density` at its default, and check that
`load_optimization_result(path)` returns `density` before you discard the result. An `OptimizeResult` has no
`density`; its `latent` array is saved as long as `include_latent` stays `True`.

### `save_optimization_trajectory` does not store the iteration numbers it is given.

Tracker: #3763

The groups are named `iter_0000`, `iter_0001` and so on by their place in the file, and the `iter` value of each entry
is dropped without a message. A history that starts later or skips iterations reads as if it began at 0 without gaps.
Losses and designs are stored in the right order. Keep the list of iteration numbers yourself for such a history.

### `fit_debye` can lose a strong, slow pole when you pass `eps_inf`.

Tracker: #3782

For a clean table from 1 to 40 GHz of a liquid with strength 35 at 1.5 GHz it returns a pole of almost no strength, so
the material runs without loss. In most cases there is no message; `fit_error` is then 0.3 to 0.9. Leave `eps_inf`
free. With everything free about 3 of 1,000 clean tables still give a wrong pole; the worst had a `fit_error` of only
0.007 and a loss 55 % off. Before you use the pole, compare `eval_debye(freqs, fit.eps_inf, fit.poles)` with your
table over the whole band, the real part and the loss each by itself. The loss is the negative imaginary part.

### Two solids that overlap in one CAD file leave a hole in a `MeshShape`.

Tracker: #3781

A point in the overlap counts as outside, the file loads, and there is no message about it. Two crossed bars of
permittivity 6 with an empty centre gave a first resonance 9.3 % too high on three meshes. A solid inside another
solid of the same file becomes a hole in the same way. Export the part as one solid (a boolean union), or load each
solid from its own file with the same `scale`, `translate` and material. Keep the surface of an intended cavity in the
file of the body around it: on its own it is loaded as a solid.

### `SimulationDataset.from_results` repeats the last row when `output_fn` reuses its array.

Tracker: #3787

An `output_fn` that writes into the same array on every call (`out=work`) gives a dataset in which every row holds the
response of the last run, beside the right inputs, in memory and in the CSV and HDF5 files. There is no message.
Return a new array, or a copy of the work array. In a dataset that exists, one single row in
`np.unique(dataset.outputs, axis=0)` is the sign; a feature that does not depend on the inputs gives the same, so
compare the first row with `output_fn` of the first result. The last row is always right and shows nothing.

### An imported solid loses walls and slots thinner than a cell, without a message.

Tracker: #3789

`MeshShape` fills the cells whose centre lies in the solid. A thinner wall between two centres gets no cell, and a
slot between two centres closes. The checks see only the outer size of the part. A closed metal housing with side
walls of 0.2 mm had none of them on cells of 0.5 and 1 mm, and 3 % of the field inside came out; on cells of 0.25 and
0.2 mm it was closed. Use cells of at most 0.8 times the thinnest wall and at most half the narrowest slot: a slot
that runs at an angle to the grid can close on larger cells. This keeps the wall or slot, not its exact size: the
realized width can still be off by up to one cell. Before the run, count the cells across each wall and slot with
`shape.mask_on_coords(x, y, z)` at the cell centres. Field outside a closed housing can also come from two solids of
the file that overlap (#3781). `MeshShape.from_file` refuses a surface that is not closed.

### A design saved without `dx=` can be rebuilt on another cell size than it ran on.

Tracker: #3793

Without `dx=` rfx proposes a cell from the wavelength and makes it smaller if the walls or periods do not fit.
`design_to_json` writes the first proposal, and `simulation_from_design` takes it as your own choice. Where the two
differ, the rebuilt model is refused for its size, or with `snap="declared"` it can run on the other mesh: the first
resonance of three cavities came out 1.3 to 1.5 % below the original's. The comparison with the document passes. The
right number is `float(result.grid.dx)` of the original run, also printed in its warning `Automatic dx=... snapped to
dx=...`. It is not the one in the `Auto mesh` message, and the cell a refusal proposes can be another one. Give it as
`dx=` before you save, or set `document["mesh"]["dx"]` to it before you load. Both ways returned the original record
bit for bit on the uniform meshes tried. If the run said `Non-uniform z mesh enabled`, correct the document: `dx=`
alone would make the z cells uniform. A refusal for the size of a wall or a period also appears when a `dx` of your
own does not fit; then the original model is refused as well.

### Traced material values on several devices, a backend without host callbacks or a GPU process without a CPU backend (`JAX_PLATFORMS=cuda`) bypass the cell time-step limit.

Tracker: #2755

A `jax.jit`-traced ε or μr on several devices, or on a backend without host callbacks (including MPS on Apple silicon), or in a GPU process without a CPU backend (`JAX_PLATFORMS=cuda`), is not judged against the cell time-step limit. Below ε·μr = 0.98, such a run goes non-finite with no named refusal ([#2755](https://github.com/bk-squared/rfx/issues/2755)). Concrete values and eager `jax.grad` / `jax.jvp` primals and `jax.vmap` members are still judged on the host.

## Ports and extraction

### A finite coax reflection can have an incorrect automatic derivative.

Tracker: #3491

The traced coax voltage fit uses complex `arccosh` to determine the propagation constant.
On CPU with JAX 0.10.2 and x64 enabled, a complex recurrence input with a negative real part
can give the opposite derivative sign for this operation. Rounding near the imaginary axis
can move a bin into the affected region. The reflection itself can still look correct.
Before using a coax reflection gradient for optimization, check the fit derivative on the
same plane voltages against an independent derivative. Exclude bins whose derivatives disagree.

### A lumped port's S11 gradient is NaN in float32 when the port current is very small.

Tracker: #3655

Reverse-mode gradients through a lumped port's `s_params` come back NaN, with no warning, while S11 and the objective are finite and correct.
It happens in float32 when the magnitude of the port current's spectrum falls below 1.08e-19 at any requested bin.
One such bin makes the gradient NaN in every design cell its field reaches, even if the objective does not use that bin.
S11 is formed by dividing the port voltage by the current, and the derivative of that division needs the squared current, which underflows.
With the default source amplitude this occurs in short records of a few tens of steps on any structure, and in complete records of very small ones:
a synthetic 2.1 µm-cell box driven at 180 GHz gives NaN, and the same box scaled to 9 or 90 GHz does not.
A longer record does not help the small structure. What to do: raise the source amplitude (S does not depend on it), or use
`precision="float64"`. Check that a gradient is finite before using it.

### The staircased coax line can be 40–44 ohm for a drawn 48.6-ohm line.

Tracker: #1958

On these meshes the built coax line is 40–44 ohm for a drawn 48.6 ohm, so the 50-ohm |S11| of a matched coax through-line reads up to about 0.14.
The cause is the staircased line, not the port; `line_impedances` reports the built value.
Setting `impedance=` to that value requests the line's own reference; it does not correct the built geometry.
A finer mesh changes Z_built non-monotonically: 40.55 / 44.08 / 41.29 ohm at
0.4 / 0.3 / 0.2 mm on the SMA line (measured; record kept with the project).

### A coax-fed patch's S11 does not yet converge over three uniform meshes.

Tracker: #1958

A synthetic coax-fed patch (a 15 x 12 mm patch on a 1.5 mm substrate over a finite ground plate, fed by an SMA-size
coax through a hole in the plate, `add_coaxial_port()` on uniform `run()`) was solved at 0.30, 0.25 and 0.1875 mm.
The 50-ohm S11 minimum moves +27.2 MHz from 0.30 to 0.25 mm and +44.8 MHz from 0.25 to 0.1875 mm: the finer pair
moves more. |S11| at 9.90 GHz reads -4.84 / -3.80 / -2.27 dB. The cause is not established. The port's own checks
on the same meshes pass (a shorted line reads |Gamma| within 2.4e-5 of 1 and radiates nothing; doubling the line
moves |S11| by at most 0.091 dB). What to do: solve a coax-fed antenna on at least three meshes and state the trend;
do not read its resonance from one mesh.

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

Tracker: #1373, #3785

`add_port(..., extent=...)`
with `radius=None` acts as a probe of radius approximately `0.20 * dx` on a
square transverse mesh. Refinement therefore changes its series inductance;
it is not a fixed-radius physical pin. Opt in to `radius=` in metres to use
the local thin-probe model, within `radius <= 0.20 * dx` and a locally uniform
square transverse stencil and uniform spacing along the pin. Axial grading
across the port refuses this model. It is carried by 3-D
second-order Yee `run()` and `forward()`, on one device or several; other solvers,
design-box updates and unsupported traced mesh metrics refuse it.
On one device, `subpixel_smoothing=True` and `"full_tensor"` require the
smoothed permittivity on each pin edge and its four parallel neighbours to
agree with the plain edge mean within 4 float32 ULP of that mean. The check
and its diagnostic use both values before adding the quarter-area ε stamps
or any other lumped capacitance. On an active `"full_tensor"` edge, any nonzero
incoming cross coefficient at either endpoint is refused. A planar face with
zero cross coefficients can pass. If the check fails, move the pin at least
one averaging cell from the dielectric face. Smoothing a remote scatterer can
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

Debye, Lorentz and Drude material cells may lie outside its electric stencil.
They are refused when they reach a live pin edge, one of its four parallel
neighbours, or a cell supplying those edges' material means: the electric
stamp is ε∞/4, while the missing dispersive storage scales with ε(ω)
(`tests/contracts/test_wire_radius_poles.py`).
Resolve larger wire ports geometrically with a coax feed or a volume wire.
Each halving of the transverse cell adds `ω·(μ0·ℓ/2π)·ln 2` of series reactance
to a port of length `ℓ` without `radius=`, about 5 Ω per halving at 5.8 GHz for a
1 mm port, so its S does not converge with the mesh. `run()` and `sim.preflight()`
report it (code `wire_port_no_radius`). A YAML lumped port takes `radius:` the
same way, with the same bound and the same refusal.

A `radius` fixes the pin only. Arms drawn as filaments (`PolylineWire(radius=0)`) stay wires of about 0.2 cell and get
thinner with every refinement, and no message names them. For a 30 mm dipole at 4.5 GHz on cells of 3, 1.5 and 1 mm
the reactance moved by 78 Ω with a `radius` and by 42 Ω without it; with bars of 6 x 6 mm as arms, by 5 Ω and 40 Ω
(#3785). To compare meshes, draw the arms as `Box` volumes with their faces on nodes of every mesh, at least two cells
wide on the coarsest, and give the port a `radius` of at most 0.2 of the finest cell. Use the real cross-section of
the arms: a thick bar in place of a thin wire settles too, but to the impedance of another antenna (89 Ω away in this
example). A result with filament arms belongs to its cell size. A drift that remains with solid arms has another
cause, such as the number of cells per wavelength.

### S11 of a wire port depends on which way the antenna is drawn when its gap has an even number of cells.

Tracker: #3730

S11 uses the voltage of the whole gap and the current at one cell, for an even count the upper one of the two middle
cells. A wire with a gap of 4 mm and unequal arms, turned end for end, reads S11 up to 0.03 apart on cells of 1 mm
(1.7 degrees, 0.3 dB) and up to 0.015 apart on cells of 0.5 mm. Fields and fed power are the same. With an odd number
of cells the difference is gone. In a long gap, with an odd number too, 1 − |S11|² is more than the power fed into the
structure: 4 to 6 % more where the gap is 0.15 wavelengths long and 16 to 24 % at 0.3. Give the gap an odd number of
cells on every mesh of a series (halving the cell makes it even), keep it short against the wavelength, and read the
fed power from `port_power`.

### Wire reference planes read a wrong voltage when a conductor lies at the lower end of the port's gap.

Tracker: #3732

With `reference_plane_cells`, `run()` reads voltage and current at planes on the line. Where a metal sheet lies at the
lower end of the gap (the end with the smaller coordinate), the voltage leaves out the first cell above it. With a
sheet under the planes of one port only, S12 and S21 of a passive line differ by 3.2 dB with 3 cells under the strip
and 0.9 dB with 9. Each is off by half of that, and no message says so while |S| stays below 1. With a sheet under the
planes of both ports, the errors cancel in S for equal lines. With the strips 3 and 4 cells above the sheet, S12 and
S21 differ by 1.1 dB. A wire that runs from the strip up to the upper metal reads the voltage with the opposite sign,
and `run()` refuses with the advice to bring the planes closer together, which does not help. With planes more than
half a wavelength apart it does not refuse and the phase of S21 was up to 82 degrees off. Run the wires from the
return conductor up to the strip. Use as return conductor a metal wall or a metal block at least one cell thick, with
no sheet drawn on either. If the return conductor lies only above the strip, turn the model over.

### `reference_plane_cells=N` is right only when the line is plain from the port to the plane at 2N cells.

Tracker: #3746

The option carries the S-parameters of a wire port back to the port with the phase measured between planes at N and 2N
cells. rfx checks that the metal trace is uniform there, not the filling, and gives no message. A 4 mm sample between
the two planes made the line 8 mm longer instead of 4, at 5 GHz a phase error of S21 of 24 degrees. The same sample
between the port and the first plane was missing altogether: one that reflects half of the wave read |S11| = 0.01. The
values are the same on 1, 0.5 and 0.33 mm cells. Keep the line plain from each port to its plane at 2N cells, with the
device beyond it, and keep N at 10 or more: closer planes read the port's own near field. If the line is too short for
that, make it longer.

### `run()` can leave out its passivity warning when a wire port is declared with `excite=False`.

Tracker: #3761

`run(compute_s_params=True)` drives every port in turn, but its warning about an S-matrix that gives out more power
than it takes in reads the columns of the ports with `excite=True` only. In a closed box whose record ended too early
the largest singular value was 1.073, and this warning did not come. If you need S alone, declare every port with the
default `excite=True`; with a fixed `n_steps` S stays the same. Otherwise check the matrix: with `S =
np.asarray(result.s_params)`, `np.linalg.svd(np.moveaxis(S, -1, 0), compute_uv=False).max()` stays at 1 or below for a
passive structure. The warning itself starts at 1.01. On a graded mesh it can also stay silent when lumped and wire
ports are in one model, even with `excite=True` on every port: 1.016 came back without this warning.

### With `reference_plane_cells`, S11 of a short or an open has a wrong phase around certain frequencies.

Tracker: #3766

rfx measures the line impedance from the voltages and currents at two planes, N and 2N cells from the port. For a
total reflection both differences it divides vanish where the middle of the two planes is a whole number of quarter
wavelengths from the short or open. With a short 40 mm from the port and planes at 10 and 20 mm that is 2.998 GHz: the
phase was off by more than 5° from 2.94 to 3.06 GHz, by 86° at 3.00 GHz and by up to 180° within a few MHz of 2.998
GHz, on cells of 1, 1/2 and 1/3 mm and mostly without a message. The more of the wave a load absorbs, the smaller the
error. For a strongly reflecting load run once more with a clearly different `reference_plane_cells` and compare the
complex S11, not its magnitude. Planes at 14 and 28 mm moved the affected frequency from 3.0 to 3.9 GHz. The jump in
phase moves with the planes, the right phase does not: where the two runs differ, do not use the one whose phase jumps
there.

### A resistor, capacitor or inductor on the edge of a lumped port is missing from that port's S-parameters.

Tracker: #3733

S11 of the port, and the transmission from or into it, come back as if the element were not there: a 50 ohm resistor
on the edge of a 50 ohm port still reads |S11| = 1 where the port is matched. With one port no message says so. With a
lone resistor or capacitor the fields in the model are right: the element takes its power there. With an inductor or a
series combination on the edge of a driven port the fields are wrong too, as for a current source on such an element
(#3697). Put the element at least one cell from the port, between the same two conductors; there it is counted.

### S21 and S12 between unlike lumped or wire ports differ on a reciprocal structure.

Tracker: #3720

It happens between single-edge ports of different impedance across a narrow gap, by up to 0.8 dB and 18 degrees in one
example, and between wire ports whose gaps have different lengths, by 1.2 dB. The wave that arrives at the port that
is not driven is taken as zero, and it is not when the gap has a noticeable capacitance or several cells. Do not read
a direction from such a pair. Equal ports hide the difference and do not make the values exact. Read the power that a
port takes from `port_power`.

### `compute_mixed_s_matrix` with two microstrip ports counts the echo of the second line as reflection.

Tracker: #3736

The calculator divides by the incident wave of the driven line only. The share that comes back from the end of a
second microstrip line is added to S11 and S21. The S into the lumped or wire port is wrong too. On a 50 ohm line with
a 50 ohm tap in the middle, 5 to 6 % came back and S11 was off by 0.035 to 0.043 (up to 1.2 dB in size). The error
does not shrink with the cell, and it is larger where the second port absorbs less. A message that S is not passive
appeared there. If the lumped or wire port is only a load, remove it, draw the load with `add_lumped_rlc` and use
`compute_msl_s_matrix`, which solves for the waves of all lines. One element fills one cell only: for a wire port over
N cells, add N resistors of R/N, one in each cell from the ground to the strip. A single one leaves the rest of the
gap open, and no message says so. With one microstrip port in the model this error does not occur; #3724 below still
applies.

### `compute_mixed_s_matrix` reads the wrong power for a port that starts above the ground or has a load beside it.

Tracker: #3724

The power of a lumped or wire port is the flow through a box that reaches 3 cells to each side of it, and from the
ground to the port's own length (`extent`) plus 3 cells, wherever the port starts. A port on a metal post can lie
above the box: |S| from the microstrip to a well coupled port then reads 0. A resistor or another port inside the box
is counted with it: with a resistor 2 cells away |S| was 1.6 times too large. Do not use |S| into such a port. Read
the power from `port_power` in a run with the microstrip drive. S driven at the lumped or wire port is not returned
(NaN, with a message).

### A multi-cell wire port's load-plane reflection misses the 2 dB and 0.1 bars on two loads at 25 µm.

Tracker: #1614

A wire port (`add_port(..., extent=...)`) on a coaxial line closed by a load, read at the load plane
over 1–10 GHz with 25 µm cells, gives a reflection magnitude 2.31 dB off at 8.8 GHz on a 2·Zc load and
`|Γ|` 0.102 at 10 GHz on a matched load. The bars are 2 dB and 0.1. Short, open and Zc/2 loads stay inside them.
The error ripples over frequency, with maxima that grow toward 10 GHz.
No message reports it. Only one mesh was measured, so the trend with the cell and the cause are not known.
Check a wire-port reflection on three meshes before using it as a converged number.

### The coax→microstrip transition reads more power out than in.

Tracker: none — accepted limitation (warns at default: tests/contracts/test_coax_msl_deprecation.py::test_transition_deprecation_precedes_admission_and_warns_once_per_call)

The coax-to-microstrip transition is not supported in rfx.
Its status is **not supported (deprecated); removed after 2.3**. Each call to
`compute_coax_msl_transition(...)` emits `DeprecationWarning` before any work.
Its experimental result and all existing refusals are unchanged. It returns a
matrix whose columns carry more power out than the incident wave brings in,
so it is not passive. The call refuses it by default (`strict_passivity=True`,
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

### The coax→microstrip transition and the mixed coax/microstrip S-matrix keep whole microstrip planes at every step.

Tracker: #3069

`compute_coax_msl_transition` keeps each x-normal Ez plane of its microstrip probes at every
time step, and `compute_mixed_s_matrix` keeps its microstrip Ez and H planes, with
no crop, at every step. Both read those records only to form the microstrip voltage (and, in
the mixed S-matrix, the current) for the record-tail witness. Their memory therefore grows
as each plane's transverse cells × steps.

On one GPU, the transition's device memory grows by 317.8 kB per step from 200 to 800 steps
with its coax plane records off; the coax source waveforms it stores are 1.5 kB per step of
that, so almost all of it is the microstrip planes. The coax planes of the three coax
calculators no longer keep these records.

### The coax port's plane source keeps one waveform per aperture cell and component for the whole record.

Tracker: #3074

Every coax aperture cell with a nonzero TEM profile gets its own float32 electric and magnetic
source waveform of `n_steps` samples, so the stored source grows as (aperture cells ×
components) × steps × 4 B, and the device holds it more than once at its peak. This holds for
the three coax calculators and for `add_coaxial_port()` on `run()` and `forward()`. On one GPU,
the coax one-port of #3069 (256 stored waveforms, 1024 B per step) grows by 2.9 kB of device
memory per step, about 0.21 GB at 74 000 steps (from that slope, an estimate). Its host memory
grows by 12.2 kB per step; the cause of that growth is not known. What to do: nothing for
records that fit; the fix is planned.

### Up to 2.3.0 a coax port's S11 near a resonance could be far off on a fine mesh. The case that showed it has not been run again.

Tracker: #3054

Up to 2.3.0 the port read its voltages on planes 8 to 52 cells from the junction. On a fine mesh those planes stood where
the TE11 mode had not yet decayed. On a closed lossless cavity (coax 1 / 6 mm, εr 2.1, 1.5–4.5 GHz), where |S11| is 1, the
worst |S11| was 1.00063, 5.21 and 695.66 at dx = 1.0, 0.5 and 0.25 mm. 2.3.1 starts the planes where TE11 has decayed to
the port's `layout_tolerance`, and returns NaN at a bin whose fitted wave does not propagate. That cavity has not been
run again. In another closed box (same coax, resonance at 4.76 GHz) 2.3.1 read |S11| within 0.02 % of 1 on 1,
0.5 and 0.25 mm cells. 2.3.0 was within 0.3 % there too, so that box does not show whether the first case is right now. Before you
read a narrow resonance of a closed structure, run the same model without loss and check that |S11| is 1. An antenna
radiates, so check the same port and mesh on a closed lossless box instead. S11 of a coax port on a fine mesh from 2.3.0
or earlier must be computed again.

### `add_coaxial_port` builds its pin and shell half a cell off the given position, toward +x and +y.

Tracker: #3683

A coupling that depends on where the pin stands is wrong by it, and no message says so. In an air-filled metal box two
probes that mirror each other, 5 mm from the left and from the right wall, read a coupling Q of 31.6 and 36.0 on 0.5
mm cells. The offset alone changed that Q by 6.0, 3.2 and 1.7 % on 0.5, 0.25 and 0.125 mm cells. The impedance of the
line does not depend on it. Where the pin position matters, use cells of 0.125 mm or less. Or give the position half a
cell lower in x and in y; the pin and the shell then take other cells, and the line impedance moves with them, from
43.1 to 48.4 ohm on 0.25 mm cells and from 45.2 to 46.0 ohm on 0.125 mm for a line drawn with 48.6 ohm.

### `coaxial_tem_reference_plane_vi_from_cartesian_plane` can lose the field samples on the conductors.

Tracker: #3745

Rounding decides whether the nodes on the two conductor surfaces count for the voltage, so the same line reads another
voltage when it is moved by one cell. A perfect match read |S11| of up to 0.24 on 0.5 mm cells and up to 0.11 on 0.25
mm. Pass `radial_positions_m`, the distances of the nodes from the inner to the outer conductor, both included: a
match then read 0.007 and 0.001. `extract_coaxial_plane_vi_from_dft` has the same fault and does not take that
argument. Call the first function with the same field planes instead, with `current_sign=-1` for a port on the top
face: without it S11 comes out as 1/S11. The coaxial port calculators are not affected.

### The load inside a coax port reflects, so a Q read from ringing changes with the drawn line length.

Tracker: #3680

`add_coaxial_port()` in `run()` and `forward()` ends its line in a ring resistor in front of a metal cap, and that load sends
part of the wave back. An air-filled metal box of 20 x 15 x 5 mm, fed near 12.2 GHz by the default line on 0.5 mm cells,
gives Q = 37, 42 and 83 from `find_resonances` with lines of 33.5, 35.5 and 37.5 mm. A load that returns 0.34 of the
wave (-9.3 dB) explains all three; on 0.25 mm cells it returns 0.23 (-12.6 dB). Behind the resistor the pin ends open,
which acts as a capacitor across it. A finer mesh helps only down to about 0.14 of the wave at 12 GHz. S11 is not
affected, since the port separates the two waves. What to do: read the coupling or the bandwidth of a coax-fed
resonator from S11, not from its decay (near a narrow resonance, see #3054), and give the run longer to settle.

### `polarization_sense()` gives a linearly polarized field a hand set by rounding.

Tracker: #3698

Where the answer is 0 it can read +1 or -1, and change from one frequency to the next. Read the hand only where
`axial_ratio_dB` is clearly below its upper limit of 60 dB.

### In a model with periodic faces, gain and efficiency use the far field of one cell alone.

Tracker: #3740

`compute_far_field` radiates the currents of one cell into free space, while `port_power` gives the power that the
cell accepts inside the infinite array. `antenna_efficiency(ff, p.accepted)` and `antenna_gain(ff, input_power=...)`
divide the two. A lossless array of short feeds read an efficiency of 0.38, 1.04 and 2.05 at a pitch of 0.3, 0.5 and
0.7 wavelengths. No message names it. The accepted power is right. For the efficiency, put a flux monitor across the
whole cell on each open side, between the structure and the absorber. The radiated power is half of `flux_spectrum` at
the high side minus half of it at the low side, since the flux counts positive along the axis. Divide it by the
accepted power. Do not read the gain of the array from `antenna_gain`, with or without `input_power`: the pattern is
that of one cell with its currents in the array.

### A Floquet port in `run()` or `forward()` drives one edge of its plane.

Tracker: #3686

`add_floquet_port` should launch a wave that is uniform over the periodic cell. In time stepping it drives one edge in
the middle of the plane. In an empty cell of 12 mm two receivers 3 mm apart, at the same distance from the plane, read
0.259 and 0.052 V/m. For a uniform wave along the axis of the port, declare the two other axes `"periodic"` and put
one `add_source` on every grid node of the plane, but none at the upper end of a periodic axis: that node is the one
at 0 again and would be driven twice. Both receivers then read the same.

### `front_to_back_ratio()` returns `+inf` for a structure that radiates nothing.

Tracker: #3731

It returns `+inf` where the backward field is zero, before it looks at the forward one. A source closed in by metal,
or a frequency without excitation, therefore passes a rule such as "above 20 dB". Check first that the far field at
the same `freq_idx=i` is not zero: `max(np.abs(ff.E_theta[i]).max(), np.abs(ff.E_phi[i]).max()) > 0`.

### The polar plots of a pattern and of an RCS draw one half of the circle as a copy.

Tracker: #3784

`plot_radiation_pattern` and `plot_rcs(polar=True)` draw the chosen cut from 0 to 180 degrees and the same values
again from 180 to 360 degrees. The second half is the direction phi + 180 degrees, and the figure does not say that
the field there was not read. A front-to-back ratio or a backscatter level read from that half is wrong. Compute the
far field at phi and at phi + 180 degrees and compare the two cuts in the arrays (`E_theta` and `E_phi`, or
`rcs_dbsm`). Do not compare two polar figures: each is drawn relative to its own cut. `plot_rcs(polar=False)` shows
absolute levels. The arrays and `monostatic_rcs` are not affected by this.

### A far-field box that cuts through a dielectric board gives a pattern that depends on the box.

Tracker: #3788

The transform radiates the recorded surface fields into vacuum, so everything but vacuum must lie inside the box. A
box side that passes through a board, for example a substrate drawn to the edges of the domain, leaves the outer part
of it out. No message says so: the checks skip a face through a dielectric. `sim.preflight()` refuses a face through
metal, but `run()` by itself does not. In the example of the issue, moving the sides by 16 mm changed the field at 8
GHz by up to 2.9 dB; with the board ending inside both boxes it changed by less than 0.1 dB. Draw the board with its
real size, and make the domain and the box large enough to hold it. Do not shorten the board to fit: its edges
radiate, and in the example a 40 mm board gives 1.3 dB more at 0 degrees than an endless one. As a check, move the
sides by 0.4 of a wavelength: away from its nulls the pattern should stay within 0.2 dB. A larger change can also come
from a record that is too short or a face inside the absorber.

### `antenna_bandwidth()` returns a negative width when the frequencies fall.

Tracker: #3703

With more than one matched band it then also picks the wrong one. Sort the frequencies and S11 together by rising
frequency before the call.

### `read_touchstone()` takes noise data for S-parameters, and lets a second option line change the whole file.

Tracker: #3702

A version 1.0 `.s2p` file whose noise block has nine lines, or a multiple of nine, returns them as more S-parameter
points. With another number of lines it is refused. A later `#` line, which the format says to ignore, replaces the
units, the format and the reference impedance of the first. `read_touchstone_full()` does the same. Remove the noise
block and every later option line before reading.

### `write_touchstone()` can write two different frequencies as the same number.

Tracker: #3712

Every frequency is rounded to ten digits: in a file in GHz the step of the column is 1 Hz at 1 GHz and 10 Hz at 77
GHz. Two points closer together than that get the same label, or one a step off. The S-parameters are right. Keep the
frequency array beside the file.

### A DFT plane on a high metal wall loses tangential H and normal E.

Tracker: #3709

On the wall at the high end of an axis these components read zero, where the low wall reads the right value. A surface
current or charge taken from the plane is then zero. Place the plane one cell inside the high wall. Interior planes
and the low walls are not affected.

### `half_power_beamwidth()` gives half the width of a beam along z, and counts side lobes.

Tracker: #3688

The function takes one half of the cut, from theta 0 to pi at one azimuth. A beam along z, such as a patch antenna's,
lies on both halves, so its width reads half of what it is: 45 degrees for a cos² pattern whose width is 90. Side lobes
above half power are counted into the width, and `"E"` reads the first azimuth of `phi`, whatever its angle. Read the
width from the pattern itself: join the cuts at phi and phi + 180 degrees and take the two half-power points next to
the peak.

### `compute_coaxial_line_reflection` with `feed_impedance` alone also changes the matched load at the far end.

Tracker: #3721

With `termination="matched"` and no `dut_impedance` the load takes the value of the feed. On a 50 ohm line
`feed_impedance=75` then reads |S11| = 0.20 and status `"passed"`. Give `dut_impedance` whenever you give
`feed_impedance`: for a matched load the impedance of the line, 60 ohm · ln(b/a)/√εr with the radii a of the pin and b
of the shell.

### `compute_coaxial_line_reflection` can exchange the two waves when you set `probe_spacing_cells`.

Tracker: #3726

Where the voltage planes are just over half a wavelength apart on the mesh, |S11| comes back as one over its value and
the phase is wrong: a matched line reads |S11| = 12 with status `"passed"`. A warning says that S is not passive, but
not where the true |S11| is above 0.99; there only the phase is wrong and nothing shows it. The check of the spacing
uses the wavelength of the real line, which is a little longer. At a quarter wavelength a clean line can be marked
`"contaminated"`, with the right reflection. Leave `probe_spacing_cells` unset, here and in
`compute_coaxial_two_port`, or keep the planes clearly less than a quarter wavelength apart at `freq_max`.

### On an open device end, `compute_coaxial_line_reflection`'s S11 changes with the line length by up to 4.9e-3.

Tracker: #2975

`compute_coaxial_line_reflection` drives its line with a one-sided TEM plane source and reads S11
from probe planes between the source and the device. With `termination="open"` the returned S11
changes when the line, and the domain with it, is lengthened behind the probes. On lines long
enough that the source's modelled contribution to the fitted S11 is below 1e-6, doubling the
source's distance from the probes changed S11 by as much as 1.5e-3 to 3.0e-3 (the largest value of
each case) on a coax of radii 1 mm / 6 mm (three meshes, 0.45-4.5 and 1.5-4.5 GHz) and by 4.4e-3 to
4.9e-3 on an SMA-size coax of radii 0.635 / 2.055 mm (two meshes, 1-18 and 1.8-18 GHz), both filled
with eps_r 2.1. That is up to 0.04 dB on |S11| near 1. In nine of the ten cases the largest value
sits at or near the top of the band; below 0.6 of the band's top frequency, where the calculator's
default bins stop, the largest values are 6.4e-4 to 1.9e-3 and 9.3e-4 to 1.4e-3. The change does not fall as the mesh is refined (on the
1 mm / 6 mm line it rises by up to 1.4 times over three meshes) and does not shrink as the source
moves farther away. With `termination="short"` the same doubling changed S11 by at most 2.1e-6 on
all ten cases. With `termination="matched"`, which leaves the line open behind its resistor, it
was 2.8e-5 to 2.5e-4 across the bins of the one case measured (the 1 mm / 6 mm line on 1 mm
cells, 1.5-4.5 GHz).

These runs placed the probes with `probe_start_cells` and `probe_spacing_cells` from a layout rule
that is not in this release (the first probe 25 to 97 cells, 24 to 33 mm, from the device end on
the 1 mm / 6 mm line and 110 or 195 cells on the SMA-size line, spaced 4 to 16 cells, against the
defaults of 8 and 4 cells) and read bins up to the band's top; the default placement was not
measured.

Four changes of one case (the 1 mm / 6 mm line on 1 mm cells, 39 bins at 1.5-4.5 GHz) were run.
The box width ran on the calculator itself; the other three were built in a test copy of it, since
the calculator refuses added geometry:
- The feed end closed by a shielded section and a PEC cap, as the `run()` coax port closes it: the
  change stays, at a median 0.66 of the uncapped line's, but its shape changes: 0.06 to 1.8 times
  the uncapped value per bin, and 0.06 to 0.16 times above 4.2 GHz, where the uncapped line has
  its largest value.
- The matched end closed by a shield (the shell and fill continue past the resistor to a PEC cap):
  the change falls to 2e-9 to 5e-7, below the shorted line's.
- A box 40 mm or 92 mm wide instead of 24 mm: the open line's S11 moves by at most 0.13 % of the
  change, so the box width has no effect.
- A PEC ground plane at the device plane, ending 1 mm short of the absorbing layers, with the
  absorber 4 mm below it: the change stays at 0.32 to 0.70 of the open line's (median 0.61), at
  most 9.26e-4 and under 1e-3 at every bin; its largest value is at the band's top bin and still
  rising there.

On this case the change therefore enters at the open device end, not at the calculator's open
feed end; the other lines were not tested this way. Whether it passes through the 1 mm slot
between the ground plane's rim and the absorbers or arises at the opening itself is not decided.
On the SMA-size line's finest mesh one open line per band reaches |S11| = 1.0003 at one bin near
3.6-3.8 GHz, so at least 3.2e-4 of that line's change there is an extraction or normalization
error; how much of the rest is of that kind is not known. A radiating device such as an antenna was not measured.

On a 40 mm open-ended SMA-size line in a 12 x 12 mm box with 0.5 mm cells, the S11 of
`compute_coaxial_line_reflection` differs from the `run()` coax port's by 1.5e-4 to 2.7e-4 at
4-6 GHz, and shorting the device removes 89-96 % of it. The two models differ in the feed-end cap
and in the source's distance from the probes, and which of them causes the difference is not
decided. Whether the `run()`/`forward()` coax port's S11 changes with the line length on an open
end was not measured.

What to do: on an open or matched end, take the calculator's S11 as uncertain by the change above,
and see its size on your case by running the calculator at two domain lengths along the line and
comparing S11 at the frequencies you read. A shorted end is not affected at this level. `compute_coaxial_two_port` and
`compute_coax_msl_transition` (deprecated) build their lines with the same builder and stamps and
were read only.

### The record-tail witness can report a record settled while a slow mode above `freq_max` holds the tail.

Tracker: #2977
→ [#2977](https://github.com/bk-squared/rfx/issues/2977)

The witness identifies poles after decimating each record toward 4 × `freq_max` sampling. When a
structure keeps a long-lived mode above `freq_max`, as a closed or lightly loaded line or cavity
can, the anti-alias filter passes a small image of it. Once the in-band ringing has decayed, the
witness reads that image as an in-band pole and evaluates the mode's tail at the folded frequency.
In a synthetic reproduction, the witness read a largest share of 1.4e-4 and passed. An
identification that holds the mode read 1.02e-2, above the 1e-2 bar. The per-channel share also
grows just above a channel's DFT null, so the largest share is set by the bin nearest some
channel's null. Until this is fixed, check a settling verdict on such a structure against a run
with a longer record.

### S between two ports whose modes differ is not scaled to power.

Tracker: #2393

This concerns microstrip ports on strips of different width or on different boards, waveguide ports on guides of different
width, and `n_modes` above 1 with the default `normalize=False`. The diagonal of S and entries between equal modes are
right. On a lossless reciprocal structure S21 and S12 then differ, and the column powers lie above and below 1. S21/S12 was
1.006 to 1.03 for a step from 1.9 to 5.1 mm on a 1.27 mm board of permittivity 6.15 (1.5 to 4.5 GHz), and 1.55 to 1.13 for a
step from a 22.86 mm to a 17.78 mm guide (9.5 to 12.8 GHz). With two modes per port a lossless guide returned column powers
of 1.54 and 0.74. A longer record or a finer mesh does not change it, and for guides of different width neither does
`"flux"`. For a reciprocal structure take sqrt(|S21·S12|) as the magnitude of both. With several modes per port on equal
guides `normalize="flux"` is right.

### A microstrip port that looks to -x or -y reads the substrate behind its feed.

Tracker: #2393

Without `eps_r_sub=` such a port takes the permittivity from the cell behind its feed. On a board that ends at that feed the
cell is air, the reference line is computed for air, and every S is wrong: a matched 50 ohm line at relative permittivity 6.15
read |S11| 0.11 to 0.50 from 1 to 6 GHz, where at most 0.024 is right. From a relative permittivity of about 2 up, the warning
about the port's beta scan names a wrong `eps_r_sub` or a substrate that was not found under the port; below that only the
deviation of `Z0` is named. Give `eps_r_sub=`, or draw the board one cell beyond the feed.

### The microstrip S-matrix can come back non-passive, and says so.

Tracker: none — accepted limitation (warns at default: tests/unit/autodiff/test_msl_forward_identity.py::test_a_nonpassive_extraction_is_named_bin_by_bin_in_one_warning)

`compute_msl_s_matrix(...)` returns the S it extracted; it no longer projects it
onto the passive set by default, so that the S a user reads and the S a gradient
differentiates are one function. When a bin's largest singular value exceeds 1
(beyond float32 rounding) the call warns with the bin count and the worst value,
and `result.sigma_max_excess` carries the per-bin amount. A passive structure
cannot do that: read it as a record that ended before ring-down or a mesh too
coarse for the geometry (`settling_db`, `reliable`), or as an absorber too close
above the line (next entry), not as gain.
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

The non-passive warning from this call tells you to suspect a record that ended
early or a coarse mesh. That advice does not fit this case: these records ring
down to −86 to −95 dB, and a finer mesh makes the excess slightly larger. Give
the line more air below the top absorber, or keep the default 16 layers.

### On a microstrip line, 8 CPML layers change S, and |S| can exceed 1 near the side absorbers.

Tracker: #3068

On a microstrip thru line (3 cells per substrate height), S with 8 CPML
layers differs from S with 32 layers by up to 2.8×10⁻³ (the largest entry
difference over the band) when the strip's solved edge is 2.2 cells from the
side absorbers. The difference falls to 1.9×10⁻⁴ at 36 cells. With 16 layers
(the default) it is at most 6.1×10⁻⁵. These numbers are diagnostic, not a
judged threshold.

With 8 layers a passive line can also return |S_ij| above 1. On one line board
(3 cells per substrate height) it reaches 1.0006 when the strip's solved edge
is 0.733 h_sub (2.2 cells) from the side absorbers. It falls as the strip moves
away, to 1.000001 at 27 cells, and is not seen with 16 or 32 layers. Its cause is
not named. The lateral-clearance advisory does not remove it: a board that
meets the advisory can still show it with 8 layers. Keep 16 layers (the
default) or more when |S| or passivity matters.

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

### On a straight microstrip, the MSL port's |S21| exceeds 0 dB near 10–12 GHz and depends on where the first probe sits: the port misreads power within about 10 mm of its plane.

Tracker: #2270

On a synthetic matched straight microstrip (εr 2.2, h 0.8 mm, 60 mm, no discontinuity), `compute_msl_s_matrix(...)` with the first probe plane 5 mm from each feed plane returns `|S21|` up to +0.096 dB above 10 GHz (largest singular value of S up to 1.015), and `|S21|` spreads by 0.19 dB across first-probe positions of 5, 12 and 20 mm.
At default `compute_msl_s_matrix` warns that S is not passive, with the number of such bins and the worst one (`sigma_max_excess` holds the per-bin amounts).
The spread does not fall with the cell (0.186 dB at 0.2 mm, 0.172 dB at 0.1 mm), and doubling the lateral and top air margins and the absorber changes neither number by more than 5 %.
The solved field carries no gain: between the two first-probe planes the real power flux falls by 0.08 to 0.41 dB at those bins.
The excess comes from the port's V·I* reading of power near its plane: at 10–12 GHz it differs from the real flux by up to 10 % within about 10 mm of each feed plane, and by at most 2.5 % below 9 GHz.
The port splits V and I into waves at a constant closed-form Z0, and on matched lines that split moves the reading with the probe position (next entry, #2393).
Workaround on lines like this one: place the first probe plane 12 mm or more from the feed plane (`add_msl_port(..., n_probe_offset=...)`, in cells: 60 cells at 0.2 mm); with it at 12 mm the same line's `|S21|` exceeds 0 dB by at most 0.017 dB (largest singular value up to 1.0034).
This is one line's evidence (record kept with the project); a clearance rule or default waits for a sweep over several lines.
On a one-stub line, moving only the probes changes `|S21|` by up to 0.47 dB on the null's upper shoulder (1.28 dB on a 45 mm feed) and the null depth by 2.8–3.4 dB; at bins where S stays passive no message reports it.
The automatic first-probe offset is at least five substrate heights (4 mm at h = 0.8 mm), inside the zone above.

### On a matched microstrip line, the MSL port's |S11| and |S21| move with where its probes sit.

Tracker: #2393

The MSL port splits the recorded voltage and current into forward and backward waves at one constant impedance, the Hammerstad–Jensen Z0 of the declared strip.
The line's own impedance changes with frequency, so part of the forward wave is counted as reflection, and how much depends on the probe positions.
On three matched lines the test `tests/oracle/test_msl_probe_offset_spread.py` puts the first probe at 5h, 12h and 25h from each port.
The spread of |S11| across those three offsets, largest over the band, is 0.043 (εr 2.2, 0.8 mm substrate, 1–12 GHz), 0.110 (εr 3.66, 0.254 mm, 1–40 GHz) and 0.173 (εr 10.2, 1.27 mm, at 12 GHz).
The spread of |S21| on the same lines is 0.010, 0.009 and 0.023.
These are the numbers on the test's meshes (cells of h/4, h/3 and h/4); other meshes were not measured.
Until a fix lands, read the |S11| of a well-matched microstrip structure as uncertain by about this much, and keep the probe offset fixed when you compare designs.

### The default microstrip drive can stand up to three quarters of a cell to one side of the strip.

Tracker: #3717

It depends on the port's width in cells: 6.60 cells are centred, 6.65 cells stand a quarter of a cell to one side,
6.75 three quarters. A symmetric circuit then gets a one-sided field near the port, which looks like an odd mode.
Check on the first step that the field is the same on both sides of the strip. A port width that differs by a few
hundredths of a cell shows how much a result depends on it. It is a comparison, not a correction.

### A lumped element close to a microstrip feed can lie before the automatic probes and is then missing from S.

Tracker: #3754

`compute_msl_s_matrix()` places the probes of a port by itself, at least five substrate heights from the feed, and
does not look at `add_lumped_rlc` elements. An element nearer to the feed is passed, the S-parameters describe the
line behind it, and `probe_clearance` says "satisfied". A 50 ohm resistor to ground 3 mm from the feed of a 50 ohm
line on a 1 mm substrate gave |S11| = 0.02 instead of 0.33 and |S21| = 0.99 instead of 0.67, on 4, 5 and 6 cells
through the substrate. Compare `first_probe_m` and `deepest_probe_m` in `result.probe_clearance` with the positions of
the elements: all probes of a port must lie between its feed and the first one. If they do not, set `n_probe_offset`
and `n_probe_spacing` (in cells) in `add_msl_port` by hand. The first probe needs at least five substrate heights, and
twelve where you read small losses or reflections: lengthen a shorter feed.

### `deembed_thru` returns a wrong device behind a launch and its mirror image.

Tracker: #3780

There is no message, and the thru removed from itself still gives a perfect connection. The function is right only
when the right side repeats the left one without mirroring it. A mirrored right side does that only if the launch
reads the same from both ends (S11 = S22 of one launch). Two different launches are not removed correctly either.
Behind a mirrored launch every impedance of the device is multiplied by a ratio that belongs to the launch and changes
with frequency. In these cases simulate or measure the launch of each side by itself, with the same reference
impedance, and remove it with transfer matrices: T_device = inv(T_left) · T_whole · inv(T_right). rfx has no public
function for this. For a mirrored launch, T_right belongs to the left launch with ports 1 and 2 exchanged; the same
matrix on both sides is wrong.

### Microstrip first-probe distance at the default 5h offset

Tracker: none — accepted limitation (warns at default: tests/unit/autodiff/test_msl_forward_identity.py::test_the_raw_path_warning_has_a_rounding_floor)

(a) On the stored thru at the default first-probe distance of 5h (h is substrate thickness), the peak of C=|S11|²+|S21|² rises from 1.0202 to 1.0222 to 1.0243 as cell size decreases from 50.8 to 42.33 to 36.29 µm; the band minimum falls, and changes in solved strip width and physical CPML thickness prevent a fixed-geometry convergence claim.
(b) Provisional, on one wider-clearance fixture and one 50.8 µm mesh: placing both first V/I probes at 12h or 16h keeps C within 0.3% of one at all 81 frequencies from 20 to 40 GHz.
(c) For current calculations, set n_probe_offset so the first V/I plane is at least 12 substrate heights from each feed, and check |S11|²+|S21|² against one on a lossless line; this first-column check does not establish full-network passivity.

### A source on a smoothed or conformal edge is injected with a coefficient that differs from the field update's.

Tracker: #1373

The field increment a source adds on its edge is the update's coefficient times the drive. A rectangular-waveguide port and a plane-wave source still compute that coefficient apart from the update; so do lumped, wire and MSL port drives on smoothed and conformal edges (next entry).

- A waveguide port beside a conformal PEC wall (`Boundary(..., conformal=True)`): where the wall cuts a driven aperture edge (the wall-to-wall length rounds up to the next whole cell), the port drives that edge with its own coefficient, 1.5 times the field update's on that edge. On a 40 × 20 mm guide (TE10, 5 to 7 GHz, `snap='declared'`) the launched wave, and with it every absolute field and probe amplitude, reads 2.5 % high with 3 mm cells, 1.0 % with 1.2 mm cells and 0.63 % with 0.75 mm cells; the excess is proportional to the cell size, 0.83 % per millimetre of cell. |S11| and |S21| moved by at most 3e-4 at 1.2 and 0.75 mm, because the port measures its incident wave at its own planes. In general, where the wall leaves a fraction w of a driven edge inside the guide, the port drives that row with 1/w times the update's coefficient; the three cases above have w = 2/3. On an empty guide of broad-wall width a, meshed with a/20 to a/30 cells, with w from 0.55 to 0.9 and `snap='declared'`, |S11| and |S21| changed by at most 8×10⁻⁴ and the phase of S21 by at most 6×10⁻⁴ rad, flat in frequency, growing as w falls and falling as the guide holds more rows. Under the default `snap='strict'` a cut row exists only for w at or above about 0.89 (a guide about 10 cells high), where the change is 4×10⁻⁵ (measured; record kept with the project). With the walls on mesh nodes nothing changes.
- A waveguide port with `subpixel_smoothing` is refused when smoothing changes the permittivity in the port section.
- A plane-wave source (`add_tfsf_source`) refuses a smoothed or conformal edge on its injection planes, on every path (`tests/contracts/test_tfsf_vacuum_planes.py::test_treated_edges_on_injection_planes`).

Until a fix lands, read absolute amplitudes from a port beside a conformal wall as high by these amounts, or put the walls on mesh nodes. Measured 2026-11-03 on the cut-cell conformal model; record kept with the project.

### A current source that lies on a surface-impedance sheet radiates thousands of times too much.

Tracker: #3690

A source with `amplitude_kind="current"` on an edge of a sheet declared with `add_thin_conductor(...,
surface_impedance_f0=...)`, and directed along the sheet, is added with the coefficient of the material around the sheet
instead of the sheet's. On copper at 3 GHz the field is 15 000 times too large, on a film of 1.4e6 S/m 2 300 times, on
every mesh and without a warning. Place such a source at least one cell off the sheet. The next entry covers
loads and ports on a sheet.

### A load or a port on a resistive sheet changes the sheet's own current, and such a sheet reflects at the absorber.

Tracker: #3690

Both have the cause of the entry above. A resistor, a capacitor or a port whose first cell starts on the sheet changes
the current along the sheet as if it lay in it, also when it stands normal to it. On a 377 ohm sheet a 50 ohm element
does this to one cell in both directions; on a copper sheet it is too weak to matter. Where the structure allows it,
put the element on the low side of the sheet, so that its last cell ends there. Drawing it in the other direction does
not help, and there is no remedy for an element that lies in the sheet. A sheet that runs into the absorber reflects
there: a 377 ohm card 1.5 % of the wave at 1 mm cells and 0.8 % at 0.5 mm. Compare with a longer model before you read
a reflection below −35 dB.

### Surface-impedance sheets and the Kerr term read a different permittivity on their edge than the field update.

Tracker: #1961

The field update divides the curl on each electric-field edge by one permittivity: on a plain edge, the mean of the four
cells around the edge; on a smoothed edge (`subpixel_smoothing=True` or `"full_tensor"`), the smoothed value; on an edge
that conformal PEC cuts (`conformal_pec=True` or `Boundary(conformal=True)`), the permittivity divided by the edge's
conformal weight (its free length, limited by the cut faces around it). The operators below act on the same edge every
step but form their own quantity from another permittivity, so they drive, load or correct the field as if the edge held
another material. Each number is |a − b| / |b|, where a is the operator's quantity and b is the same quantity formed
from the update's permittivity, on one edge of one test scene (an εr 4 sphere or a PEC sphere, 1 mm cells, uniform mesh,
one device; `run()` and `forward()` give the same value).

- A surface-impedance sheet (`add_thin_conductor(..., surface_impedance_f0=...)`) and the Kerr term
  (`add_material(..., chi3=...)`) read the permittivity of one cell; no option is needed for this. On an edge with one
  εr 4 cell and three εr 1 cells around it, both read 4 where the update reads 1.75. The sheet's per-step loss exponent
  σ·Δt/(ε0·εr) is then 0.44 of the update's (difference 0.56), and the Kerr term reads 2.29 times the update's
  permittivity (difference 1.29). In a Kerr medium on an edge next to a conformal cut, whose conformal weight a cut face
  beside it limits to 0.93, the Kerr term reads 4 where the update reads 4.30 (difference 0.069). A sheet with smoothing
  or conformal PEC, and the Kerr term with smoothing, are refused.
- A rectangular-waveguide port on a conformal edge has the same fault; the entry above gives its measured effect.

Lumped, wire and MSL port drives and lumped RLC elements (`add_port`, `add_msl_port`, `add_lumped_rlc`) read the
update's own coefficient on every edge: plain, smoothed and conformally cut. The sheet and the Kerr term read the
update's permittivity on a plain edge where the four cells around the edge hold one material. The effect of these differences,
where it was measured: a 377 ohm sheet on a grounded board of εr 4.4 has its frequency of no reflection 6.3, 3.2 and
1.6 % too low on 6, 12 and 24 cells through the board (declared as a film with `sigma_bulk=` and `thickness=` it is
right); in a slab of εr 2.25, 10 mm thick, at 5 GHz, the phase that a weak χ³ adds in transmission is 9.1, 5.1 and 2.7 %
too small on 5, 10 and 20 cells. A good conductor is not affected: its loss does not depend on the permittivity.
Measured 2026-11-15 and 2026-12-25; record kept with the project.

### A waveguide port with `direction="-x"`, `"-y"` or `"-z"`, or a coaxial port on the top face, sends part of its wave backwards.

Tracker: #3725

In an empty TE10 guide at 7 GHz with cells of 2 mm the backward part is 10 % of the wanted wave, and the wanted wave
is 6 degrees late. Both halve on cells of 1 mm. A coaxial port on the top face is 2 to 6 degrees off against the
bottom face at 8 to 16 GHz on cells of 1/3 mm. Absolute fields change: a field map behind the port, or two ports
driven together. S-parameters hardly do: no entry moved by more than 0.0002 in an empty guide and in one with a slab.
For absolute fields, mirror the whole model with its sources so that the driven port launches towards the positive
axis (`face="bottom"` for a coaxial port). Two ports that face each other cannot both do that: refine the cells there.

### A waveguide port with `direction="+y"` or `"-y"` launches the opposite sign to one along x or z.

Tracker: #3716

S-parameters are right. A field map, a time record or the sum of coherent ports on different axes is not. Where such
fields are combined, change the sign of the `amplitude` of the port along y, and remove that change once the defect is
fixed.

### `normalize="flux"` counts a loss in front of a waveguide port's power probe as reflection.

Tracker: #3734

With single-mode ports, `compute_waveguide_s_matrix(normalize="flux")` reads the power at the probe plane, by default
10 cells inside the port, and the phase at 3 cells. Power lost between the two is added to |S11| and is missing from
the transmission into that port. An absorber in front of a metal plate that takes 92 to 99 % of the power reads as a
perfect mirror, and no message names the loss. A long lossy filling reads |S11| 0.461 to 0.495 instead of 0.143 to
0.185. It is not enough that the device starts beyond the reference plane. Give both offsets the same value on every
port, for example `ref_offset=4, probe_offset=4`, and start the device at least 5 cells from the port, or keep the
first `probe_offset` cells free of loss and of side openings. `reference_plane=` does not move the power reading.

### With `normalize="flux"` a waveguide S11 has no slope at an exact match.

Tracker: #3747

`compute_waveguide_s_matrix(normalize="flux")` takes the size of S11 from the reflected power, so for an empty guide
it returns S11 = 0 and a derivative of exactly 0 with respect to every design variable: an optimization that starts
there does not move, and no message says why. Do not rely on the slope at another perfect match either. For a 10 mm
insert in an empty guide the true slope of S11 with permittivity is 0.76 to 1.41 between 9 and 12 GHz. On a uniform
mesh start with `normalize=False`, which gave it within 2 %. On a graded mesh, where `False` is refused, start with a
small insert that is not matched: at a permittivity of 1.02 the slope with `"flux"` was right on a uniform mesh. The
phase of an S11 that is as small as the port's own reflection is not that of the device, with `"flux"` or `False`. Run
the empty guide with `False` on a uniform mesh to see that level; it was 0.003 to 0.004 on 1 mm cells and about 0.001
on 0.5 mm.

### A waveguide port with `direction="-x"`, `"-y"` or `"-z"` refuses `reference_plane` and `probe_plane` in the right order.

Tracker: #3715

The check compares coordinates and not the direction of the wave, so it also accepts the wrong order there. Give only
`reference_plane`.

### `overlap_modal_amplitude` does not separate forward and backward waves, and its sign is reversed in a guide along y.

Tracker: #3735

The function adds an electric moment and a magnetic moment that lacks the wave impedance, so a wave that only travels
forward reads as almost equal forward and backward amplitudes. In a guide along y both have the wrong sign, and
`mode_self_overlap` is negative. Only code that calls these functions itself is affected; no S-parameter calculation
of rfx uses the split. Take S from `compute_waveguide_s_matrix`, or the waves from
`extract_waveguide_port_waves(result.waveguide_ports["name"])` after `run()`. It returns two spectra at the port's
`freqs`: the wave that enters at the port, then the wave that leaves through it. For a port with direction `"-x"`,
`"-y"` or `"-z"` the entering wave travels backward along the axis. A port along y launches its wave with the opposite
sign (#3716); correct that before you add waves of ports on different axes.

### `deembed_thru` returns NaN where the device transmits nothing from port 1 to port 2.

Tracker: #3714

An ideal isolator turned round, or two shorts, are lost in all four entries. Leave out the frequencies with S21 = 0.
Do not replace the zero by a small number.

### S-matrices and impedances in a short integer type wrap around.

Tracker: #3713

`network_quality_metrics` can call an active network passive when S is an array of a type such as `int8`, and
`renormalize_power_waves` under `jax.jit` returns a wrong matrix when the impedances have a type such as `uint8`. Pass
S as `complex128` and the impedances as floating point.

### The minor components of `scattering_response(...).incident_vector` can be one node off in phase.

Tracker: #3723

With a closed-box plane wave at a general angle, a component that the launch weights with zero, such as Ex for s
polarization, keeps the phase of its staggered position. In the example of the tracker it is 0.08 % of the main
component, and the main component and the radar cross-section are right. Do not use the small components for the drive
of a receiver.

### Very small fields change `directivity` under `jax.jit`, its derivative, and the Floquet S-parameters.

Tracker: #3718

The derivative of `directivity` is NaN where the largest far field is 1e-10 or less, and 0 where it is 1e9 or more,
although the value is right. Below about 1e-15 the compiled value is wrong too, and finally −100 dBi. Multiply
`E_theta` and `E_phi` by one number per frequency first, the same for both, so that the largest is near 1.
`compute_floquet_s_params` gives a wrong size and phase of S where the incident amplitude is at most 1e-30: multiply
all accumulated fields by one common factor, and discard frequencies that the pulse does not contain.
`compute_rcs_jax` reads 0, with a gradient that is not 0, where the far field is below about 1e-19: use
`scattering_response`, or multiply the recorded fields and the incident spectrum by one number. `antenna_gain`,
`antenna_efficiency` and `front_to_back_ratio` on a complex64 far field are wrong below about 1e-20: convert the field
to complex128 first.

### On fine cells `flux_spectrum` can lose part of the power at some frequencies.

Tracker: #3757

In single precision the product of E, H and the cell area can fall below the smallest number, and those cells count as
0. The power is then too low at some frequencies, 0 at others, and right at the rest. rfx speaks only when the whole
spectrum is 0. The transmission through a slotted metal screen read 0.22 instead of 0.33 at 60 GHz on 0.2 mm cells and
0.29 instead of 0.39 at 55 GHz on 0.05 mm, with the default source amplitude; finer cells move the error to lower
frequencies. The recorded fields are right. Outside `jit` and `grad` use `flux_spectrum(monitor, exact_f64=True)` on
every monitor and form ratios in NumPy. Inside them raise the source `amplitude`: a plane wave of 1000 V/m was enough
on 0.1 mm cells, and without Kerr materials reflection and transmission do not depend on it. rfx says nothing there,
so compare the two forms once outside. `compute_mixed_s_matrix` and `compute_waveguide_s_matrix(normalize="flux")`
form the same sum and do not take the argument; whether they lose power on fine cells has not been measured.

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

### A traced permittivity override can give a wrong waveguide gradient

When a design parameter changes the permittivity of a vacuum port section,
`compute_waveguide_s_matrix` differentiates the fields while holding the port
medium fixed. The check at the nominal vacuum value succeeds without warning.
The derivative of the S21 phase then counts the distance between the two ports'
probe planes, not the distance between the planes S is reported at, so it is wrong by
the ratio of these two lengths. In an empty guide varied as a whole it was 20 % too small with the
reported planes at the ports and 60 mm apart, and up to 88 % too large with the planes 24 mm
inside the ports. The error does not shrink with the mesh or a longer record.
At a dielectric-filled port, the traced call instead raises a section error.

For vacuum ports, keep the port sections independent of the design parameter.
To vary a homogeneous fill, use concrete solves at the perturbed values and
check convergence with respect to both step size and record length.

Tracker: #3243

### A waveguide port built without a uniform Grid is unchecked in a caller's own loop.

A configuration built with scalar `dx` or a graded grid warns when the aperture exceeds the declared guide size by more than half the last cell on either transverse axis; the walls remain unchecked when stepped through `inject_waveguide_port` and `update_waveguide_port_probe` in the caller's own loop.
A whole node plane there drives and reads the row outside the high electric wall; use the cell span `(0, n - 1)`, as `Simulation` builds it.

Tracker: none — accepted limitation (warns at default: tests/unit/ports/test_waveguide_whole_plane_aperture.py::test_initializers_warn_without_uniform_grid)

### WR-90 S-parameters near cutoff need a record of about 16 000 steps at a/45.

Tracker: none — accepted limitation (warns at default: tests/unit/sparams/test_settling_witness.py::test_settling_populated_and_truncation_warning_fires)

Below f/fc = 1.2 the guide's slow group velocity rings long after the source
ends. At a/45 cells the run's settling check passes from about 16 000 steps
(−51.6 dB); there |S11|²+|S21|² is within 1.8e-3 of a 64 000-step record, inside
the check's own per-bin bound. On 8 000 steps the sum moves by up to 9e-3 per bin
and the settling check fails that record (−39.7 dB against −40 dB). From
32 000 steps on, the remaining 1.2e-3 to 1.3e-3 of |1 − |S11|² − |S21|²| does
not fall with record length: it is the a/45 mesh. Measured on an empty WR-90 at 7.0–7.9 GHz
(f/fc 1.07–1.20) on 2026-10-28; record kept with the project.
Give `n_steps` explicitly when the band starts below 1.2 fc.

### When two modes of a waveguide cross-section share a cutoff (for example TE10 and TE01 on a square guide, or TE20 and TE01 on a guide twice as wide as it is high), `rfx.eigenmode.solve_waveguide_modes` returns that pair in an arbitrary basis chosen by the eigensolver, which can differ between machines.

Tracker: #2725

The waveguide ports' own mode profiles do not have this problem: they take the requested mode within the pair.

### Saved waveguide-port configurations checked in another process can read "cannot judge" for a correct record.

Tracker: #2988

`settling_db_from_port_records` rebuilds each port's incident tables in float64 and requires them to equal the stored
tables bit for bit. The last bit of that rebuild depends on which SIMD path NumPy takes on the machine. Configurations
saved on one machine and checked on another (or under another `NPY_DISABLE_CPU_FEATURES` setting) can therefore be
refused: the settling value is NaN, with status `undetermined` and the reason "… is not the table its configuration
rebuilds …". On one x86 machine with AVX512, tables built with NumPy's AVX512 path enabled and rebuilt with it disabled
differed by one float64 unit in the last place at the table's peak, and the check refused them in both directions.
The check passes in the process that built the record. Run the settling check where the record was built, or on a
machine with the same NumPy build and CPU features.

### MSL S-parameters under `eps_override` refuse an override that varies under a port line, and a call under `jax.jit`

Tracker: none — accepted limitation (refused at default: tests/unit/sparams/test_msl_feed_shift_eps_override.py::test_override_varying_along_the_shifted_length_is_refused_by_port_name)

`compute_msl_s_matrix(eps_override=...)` moves S from the probes to the feed planes along the line the override sets under each port (its beta and Z0; the gradient carries that term). Two cases are refused by name:

- an override whose permittivity varies under a port line between its feed plane and its first probe. The move uses one line over that length; keep the override uniform there or move the probes with `n_probe_offset`.
- a call under `jax.jit`, where the override has no values to check (`::test_override_without_values_is_refused_under_jit`). Call it outside `jax.jit`; `jax.grad` and `jax.jacfwd` work.

### The group delay and the stopband depth of a two-stub microstrip filter are not established

Tracker: #2203

On a two-stub microstrip stopband filter on the edge-aware non-uniform mesh (`rfx.mesh_edges.edge_aware_profiles`), the
passband group delay over 5.0–5.6 GHz still falls with the mesh: by 0.3 % from h/4 to h/8 and by 0.1 % from h/8 to h/12,
where h is the substrate thickness. Its absolute error is not established here. On a uniform mesh it falls by 1.4 and 0.5 %
over the same steps, because a free PEC sheet edge is solved 0.35 cell beyond its last node. The stopband minima, −35 and
−41 dB, move with the feed length: with longer feeds they are 5.8 and 16.6 dB deeper, and the passband `|S21|` moves by at
most 0.68 dB. No message reports it (largest singular value of S 1.001). The MSL port's power reading near its plane (entry
above) probably contributes, because the feed change moves the probes; this is not measured.

### On a lossy line or fill, |S| at the reported reference plane is |S| at the plane where it was measured

Tracker: #2944

A port measures its waves at one plane and moves them to the reported reference plane. The move multiplies them by
exp(∓jβs) with a real propagation constant β. The attenuation α over the shifted length s is left out.

Where the move happens:
- the microstrip calculators move S from probe 0 out to the feed plane;
- the waveguide port moves its waves from the modal record plane to `reference_plane`;
- the opt-in wire reference planes de-embed with phase only.

On a lossless line nothing is lost. On a lossy substrate, a lossy fill or a conductor with loss, the phase is right and
the magnitude is that of the measuring plane:
- a move outward, away from the device (the microstrip feed plane), reports |S11| high by exp(2αs) and |S21| high by
  exp(α(s₁ + s₂));
- a move inward reports them low by the same factors.

For example, a microstrip on h = 1.0 mm, εr 4.4, tan δ 0.02 with probe 0 at 5 mm from the feed has α_d ≈ 2.1 Np/m at
6 GHz. Its feed-plane |S11| reads about 0.18 dB high. This is an estimate from the dielectric-loss formula, not a
measurement.

Until it is fixed, take the reference plane at the measuring plane, or correct |S| by the line's α yourself. The fix
moves S with the complex propagation constant α + jβ for every port kind.

### Long records can lose precision in direct DFT sums

Tracker: #3035

For long port records, use `Simulation.run()` or `Simulation.forward()` where available. Their running port
spectra use compensated summation, including the coax voltage, lumped and wire channels, drive references,
reference planes and ring-down emulation. Field planes, flux monitors and point-probe DFTs also use compensation.
Waveguide extraction replays recorded modal voltage and current with compensation across blocks.

Direct complex64 additions can accumulate rounding error over a long record. The following paths still use them
when working in complex64.

- Explicit calls to `update_floquet_dft` and `update_overlap_dft` sum the tangential fields and modal overlaps
  directly. The simulation drivers do not call these helpers.
- Eager lumped and wire probe updates and their drive references, `extract_s_matrix`, `extract_s_matrix_wire`,
  `probe_loop` and `UniformSlabPorts.update` use direct sums. See the [support matrix](support_matrix.md).
- The adjoint scan sums the local design-region E and H terms directly. Compensation on the ordinary monitor
  planes does not extend to those local sums. The resulting gradient error on long records is unknown.

NTFF time samples already use compensation. The later JAX far-field transform sums spatial blocks.
The ring-down tail routines reduce saved records offline, with complex128 chunk products on the host.
Neither operation is a per-step port accumulator. If a passive port appears to return more power than it
receives, check the power balance before interpreting the result.

## Ring-down completion and the early stop

Ring-down completion (extrapolating the time signal past the end of the run from fitted decaying poles; cf. the CST AR filter).

Ring-down completion, kept amplitude and non-decaying kept content, in `run(ringdown=)`, the settling check and traced `forward(ringdown=)`, read the filtered joint fit when samples are decimated. The joint columns are the guarded kept poles followed by every finite discarded-growing pole from the same extraction. Discarded-growing amplitude and finite-window content read the raw-window joint fit on those same columns. A traced `forward(ringdown=)` report repeats the extraction and both fits on the host in float64 under the same rule, so its poles and values equal `run(ringdown=)`'s exactly; the traced completion uses its own traced record, which can differ from the host record at float32 rounding and is checked by the traced witness. This raw content share is conditional on the identified poles and can include raw projection bias. Conditional coefficient uncertainty and identified flags are diagnostics, not acceptance gates. Joint capacity overflow refuses with `joint-pole-capacity`. Factor 1 preserves its previous completion. Harminv amplitude and phase retain their current fitting window. Pole frequency, decay and Q continue to come from the pole estimator. A small fitted residual does not establish that the pole model contains all of the signal: out-of-band aliases, guard-discarded modes and weak in-band modes omitted by rank selection can still leave an unmodelled tail. The reported tail therefore does not bound missing spectral content.

The settling verdict reads the S entry's record-end error: a channel's tail share can exceed 1e-2 at a band-edge bin while the S error stays below it (shorted line at 38 ns, 13.49 GHz: 1.07e-2 against 0.0048).

### Mode amplitude and phase after decimation

Tracker: #3174

On a ring-down window filtered and decimated for pole identification, the mode amplitudes and phases returned by `matrix_pencil`/`harminv`, `matrix_pencil_from_probe` (including its deprecated alias) and `Result.find_resonances` are still fitted to the original unfiltered samples. Strong content removed before identification can bias them. Kept completion and kept-tail settling shares use the common filtered objective. Discarded-growing content deliberately uses the separate raw joint objective described above.

Filtering only the fitted data without accounting for the same filter on the exponential basis is not a validated workaround. See [issue #3174](https://github.com/bk-squared/rfx/issues/3174).

### A return slower than the echo-delay bound can still arrive after the record ends.

A settling pass or a completion needs 2.05 longest round trips in its identification window, the round trip bounded from the realized domain diagonal, the largest phase index and a waveguide port's group factor; a return outside that bound can still arrive after the record ends and be missed.
The echo-delay bound does not cover a return whose path exceeds the domain diagonal, such as a meander, a slow-wave structure or several bounces.
On dispersive media the echo bound covers the phase index; the group delay near a resonance can exceed it: below a Lorentz pole at 8 GHz (eps_inf 4, κ = ω0², δ = 0.1·ω0) read over 2–4 GHz the group index at 4 GHz is 2.479 against the bound's 2.307, and below a pole at 9 GHz with ω0/δ = 57 (eps_inf 2, mu_r 1.5) over 0–12 GHz it reaches 47.9 at 8.78 GHz against 6.74.
Just above a cutoff frequency fc the group speed is c·√(1 − (fc/f)²), which is zero at fc. A record can pass once it holds 4.1 round trips of the domain at c over the largest index, or 2.05 round trips after the source ends if that is later. A slower return can then be missed: in a plasma, or in a hollow guide driven without a waveguide port, within about 3 % above the plasma frequency or the cutoff for a short pulse at the start of the record, and within up to about 15 % when the pulse comes late.
A plane wave on a plasma slab 3 m thick (plasma frequency 10 GHz, read at 10.3 GHz) got `pass` while 19 to 21 % of the value was missing, on cells of 1.5, 1 and 0.75 mm; the return came 84 ns after the pulse. In a hollow guide 15 m long, read 0.32 % above its cutoff on the mesh, in double precision, records of 491 and 982 ns both got `pass` and agreed within 0.03 %, while a record of 2.14 µs, which holds the first return, changed the value by 68 %, on cells of 3.75 and 2.5 mm; the return came 1.18 µs after the pulse.
What to do: on such a structure, estimate the slowest return at the frequencies you read: 2L over the group speed, with L the full length of the slow section along the path that the wave takes (unfolded for a meander). Above a cutoff, use the read frequency closest to it, and do this for every cutoff below a frequency you read, since each mode of a guide has its own; in a filled guide divide c by the index of the filling. The mesh lowers a cutoff a little: by up to 1.2 % with 6 cells per half wave of the mode across the guide, by up to 0.3 % with 12. TE10 has one half wave across the width, TE20 has two. So treat a read frequency that close below fc as lying just above it. Near a Lorentz pole use the group index there. At fc itself no record is long enough. Run past the slowest return, counted from the end of the pulse. Then keep doubling the record until the complex result, and separately its derivative, stop changing. Without `ringdown=` that comparison does not depend on the pole fit. If the delay is unknown, two records that agree do not show that the result has settled.

Tracker: #2846, #3765

### The pre-run echo-delay helper can return a shorter bound than the run judges with.

`echo_delay_bound(grid, sim=sim)` rebuilds the bound's inputs from the declaration, while `run()` and `forward()` form them after stamping ports and lumped elements and with their own read bins, smoothing and compiled form; with waveguide or coaxial ports, a lumped port beside a Lorentz medium, smoothing over separate dielectric and magnetic blocks, or a large lumped capacitor, the helper's τ_max was measured up to 3.5 times below the run's; a compiled run on a traced cell-width profile, or over any traced value a shape reads, decides with x64 off which cells a shape covers in float32 where the declaration decides in float64, and can realize other cells (#3426): a Box face near a cell centre, or two mu_r 4 cells at the rim of a Sphere whose radius is traced, which doubled that run's τ_max against the helper's and an eager run's (0.600 against 0.300 ns).
A record sized from it is refused by the run's own record-end check; passed as `echo_bound=` to a judgement, it can pass a record before the last echo returns.
A scene with a PEC sheet or wire and any port, lumped RLC element, dispersive medium, or a smoothing shape (not a PEC conductor) whose eps_r is not a positive number, is refused by name; one without them gets a bound at or above every run on the same grid, the smoothing term included. Only a traced material value keeps a run inside that declaration: a `forward()` material override, a design box, a traced cell width, or any traced value a shape reads (a dimension, position, exponent or other parameter) is a run input outside it. With `sim=` the helper is refused inside `jax.jit`.
What to do: for such scenes size the record from the run's `settling_echo_bound`, and do not pass the helper's bound as `echo_bound=`.

Tracker: #3418, #3426

### A completed forward ring-down value can have a failed lazy report without warning.

Tracker: #1961

A `forward(ringdown=...)` completion whose error witness, passivity or traced
witness fails returns finite `s_params` and warns nothing; read
`result.ringdown.report.ok` (the report is `None` while traced) and
`rfx.ringdown.gradient_witness` before trusting a completed value or its gradient.
`run(ringdown=...)` warns on the same failures.

### A pair of modes that no window of the record separates is completed as one mode, and every early-window vs late-window comparison agrees.

Tracker: #1514

`run(ringdown=...)` and
`forward(ringdown=...)` identify the ringing's poles on the record's second
half. Two resonances closer than the record can resolve come back as one
blended pole, and the completion from any window of that record makes the same
blend. The comparison of an early-window and a late-window completion then agrees while the completed S can be several
percent off near the pair. What to do: record longer. In the measured case, a
pair 0.03 % apart was resolved at about a fifth of its decay time.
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

Tracker: #1687

`settling_db` is the share that the tail past the end of the record adds to the in-record transform, extrapolated from
poles fitted to the record after the source ends. A second fit over a check window (the first 90 % of the main
window, or in a long enough record a window that starts earlier) gives the identification-error indicator
`settling_witness["error_per_bin"]`; the check window does not enter the printed level. A rounding-level change of
the record (a code change, or another host's arithmetic) can change which poles the main-window fit returns, and the
printed level follows. Measured on `examples/tutorials/antenna_farfield_pattern.py` (a point source in a
60 mm vacuum cube with a CPML, 400 steps, one probe, read at 8 GHz) across one rfx change that moved the probe's field
by at most 1.1e-5 of its peak (7.5e-3 of the decayed field's peak inside the main window): the fit over the 0.55 ns
main window returned a slow non-oscillating pole (time constant 5.1 ns) before and not after, so the level moved from
-66.8 to -80.2 dB (share 4.6e-4 to 9.8e-5), while the check-window fit returned it on both sides (5.1046e-4 against
5.1053e-4) and the directivity stayed 1.761 dBi. After the change the error indicator read 4.15e-4, 4.2 times the share it qualifies,
and the status stayed "pass"; the same version read -80.2 dB on one host and -79.7 dB on another. At 800 and 1600
steps the two versions' shares agree within 15 % and 8 %. At the −40 dB rule (a share of 1e-2), if the main window
crosses it and the check window does not, the status is "undetermined" with `settling_db` nan, not the opposite
verdict.
The same rounding-level choice of poles reaches a gradient taken through the completion. For a weakly coupled
resonance (a lossy PEC box, eps_r 2.2, Q about 5000, its TM110 resonance at 12.425 GHz seen through a short corner wire
port), dS11/d ln(eps_r) with the poles identified from the port alone was 2.1 % off on one machine, and up to 6.8 % at
another source scale, while the gradient check (the same gradient through the completion from [T/4, T] against
[T/2, T], 1 % per bin) read 0.27 % and passed. With `RingdownSpec(identification_probes=...)` the error was 0.18 to
0.20 % on every run, and the check read it at 0.94 to 0.99 of its size.
What to do: do not read a `settling_db` difference between versions or hosts as a change of the field; read
`settling_witness["error_per_bin"]` beside it, or compare at a longer record. For a gradient at a weakly coupled resonance, pass
`identification_probes`.

### With an automatic mesh, `vmap_material_sweep`'s sequential fallback runs every swept value for the first value's step count.

Tracker: #1293

Without `dx=`, the fallback meshes each swept value on its own grid but runs every value for the first grid's step
count. Measured with `num_periods=2`: eps_r = 2 covers 200 ps and eps_r = 10 covers 80 ps, stacked on one time axis.
Each value's `settling_db`, `settling_witness` and `dt` come back per value and judge that value's own record.
What to do: pass `dx=` so every value shares one grid and time step; or use `parametric_sweep()`, which returns each
value's full `Result`.

### The `radiated_flux_box` stop ends too early or not at all in three kinds of model.

Tracker: #3692, #3693, #3694

`run(until_decay=..., radiated_flux_box=...)` stops when the power through the box has fallen to the given share of
its peak. That share is wrong in three cases:

- On a graded mesh every cell face counts alike, whatever its area. With cells of 0.5, 1 and 2 mm on the three axes, a
  run that asked for 1e-4 stopped at 1.6e-4.
- In a 2-D model the share is NaN, so the run goes on to `decay_max_steps`.
- With `precision="mixed"` a strong field can overflow the sum. The share then reads 0 and the run stops at once: a
  periodic sheet of 9 by 9 cells stopped at step 410, one of 8 by 8 cells at step 720.

In these cases call `run(n_steps=...)` without `until_decay` and `radiated_flux_box`, and repeat the run with 1.5 to 2
times as many steps to see that the result stays.

### `until_decay` can stop while the energy sits in a lumped inductor or in a dispersive material.

Tracker: #3753

The stop reads the energy of E and H every `decay_check_interval` steps (50) and ends the run after two readings below
the threshold. Energy that swings between the electric field and the current of a lumped inductor, or the polarization
current of a Drude or Lorentz material, is absent from E and H at every zero of the voltage. When the time between two
readings is close to a whole number of half periods, both fall on such zeros, and the run ends with the threshold
reported as reached. A tank of 1 pF, 0.9 nH and 3 kohm, tuned to such a frequency (5.2 GHz), stopped too early with
`until_decay=1e-3` in all 24 runs on cells of 3, 2 and 1 mm; in 19 of them 1 % to 44 % of the energy was still there.
With such elements or materials give a fixed `n_steps`, without `until_decay`, and check the result, and any gradient,
on a longer record.

### An open plane-wave scene can run `until_decay` far past its drive end.

Tracker: #1839

The energy stop takes its reference after the drive ends, when the pulse has already left, so the reference is the small
remainder itself. Measured on the slab tutorial's 2-D vacuum reference (drive end at step 406, `until_decay=1e-3`): the
run stops at step 25,500, against a fixed 506-step run. An empty 3-D open box stops at step 550 on the float32 floor.
What to do: on an open plane-wave scene, run a fixed `n_steps` (drive end plus the transit of the domain), or set a
lower `decay_max_steps`.

### `compute_rcs` judges the incident pulse's transit to its NTFF box, not the scatterer's own ringing after it.

Tracker: #2030

`compute_rcs` checks that its record covers the plane-wave pulse, its launch and the trip of the scattered field to the
farthest corner of its NTFF box. A shorter record returns `settling_witness["status"] == "undetermined"` with one
`AccuracyWarning`. After that trip a resonant scatterer can still radiate, and `compute_rcs` does not judge that decay:
`settling_witness["status"]` is `"absent"` and nothing warns. The witness's reason suggests an identification probe,
but `compute_rcs` takes no probe, so that advice cannot be followed here.
What to do: run `compute_rcs` with two record lengths, for example `n_steps` and twice `n_steps`, and use the RCS only
where the two agree.

## Absorbing boundaries

### A Debye material that touches the absorber makes it reflect, and a current source inside one radiates too little.

Tracker: #3687

Water, tissue or a board with a relaxation pole does not store the polarization of what the step adds to the electric
field after the curl: the absorber's correction, a source, a lumped element. With `water_20c` running into 16 CPML
layers of 1 mm the absorber returns -8, -12, -17, -28 and -4 dB at 0.5, 1, 1.5, 2 and 2.5 GHz, where a plain dielectric
of the same static permittivity returns -46 to -66 dB. More layers do not cure it. A current source inside water leaves
39, 45 and 55 % of its charge on 1, 0.75 and 0.5 mm cells, and its field is too weak by as much.
Until this is fixed, keep three or more cells of a plain dielectric with the body's static permittivity between the
body and the absorber, and draw both past the domain's face, through the absorber. With a dielectric of 79 the water
line above then returns -44, -39, -37, -36 and -42 dB. That is the step from water to the dielectric, and more cells do
not lower it.
Do not read an absolute field or power from a current source inside a Debye body. S11 of a lumped port inside water is
not affected, nor are Lorentz and Drude materials.

### A dielectric near a CPML face can hold a field that grows after the source ends

Tracker: #3034

S-parameters from a record of such a structure change with record length without settling. The settling witness reports this
growth, and the warning names the identified growing pole, its e-folding time in steps and its largest share at the read
bins. A passive structure cannot gain energy after its source ends; a longer record carries a larger error from this term.

In a WR-90-size guide with a 22.86 × 2.406 mm cross-section, an eps_r 10 slab 2.406 mm thick and 2.0 mm from the face of a
12-layer CPML holds a TE10 field near 4.76 GHz that grows by a factor e about every 3,050 steps at dt 0.765 ps. The measured TE10 growth
rate falls with distance d close to exp(-2 alpha d), where alpha is the mode's evanescent attenuation constant, so a mode
near its cutoff falls slowly with distance.

A periodic cell under a tilted plane wave does the same without a metal guide, and no message names it. On a sheet of eps_r
2.2, 4 mm thick, under a TE wave at 45 degrees and 10 GHz, on 0.4 mm cells and 8 mm from the default absorber, the reflected
power at 10 GHz, with a pulse of bandwidth 0.10, is 1 % off after 36 ns and 10 % after 47 ns. Use a narrow pulse, end the
record soon after the ring-down, and compare two lengths; a longer record is worse.

### Below about 300 MHz the default absorber reflects, whatever the cell size.

Tracker: #3744

A face with the default 16 layers returns 0.05 % of a normally incident wave at 300 MHz, 6 % at 100 MHz, 44 % at 30
MHz and 81 % at 10 MHz. The values are computed from the absorber's own coefficients and are nearly the same on cells
of 0.1 to 10 mm; on 100 mm cells they are higher. With 32 layers they are 0.01 % at 100 MHz and 4 % at 30 MHz, with 64
layers 0.2 % at 30 MHz and 11 % at 10 MHz. No message is given. At such frequencies raise `cpml_layers`, and repeat
the run with 1.5 times as many layers to see that the result stays.

### Magnetic faces require the single-device second-order Yee image.

Tracker: none — accepted limitation (refused at default: tests/unit/sparams/test_pmc_waveguide_refusal.py::test_pmc_waveguide_mode_solver_refuses)

Uniform and graded run/forward place the wall on the declared E-node face.
The multi-device runners take a magnetic face through the same single-device
image (#1761). There, wire ports and lumped-port S-parameters refuse it, and on
the graded mesh so do every port, DFT planes, flux monitors, snapshots and current moments.
Subgridded paths refuse magnetic faces (the `pmc_face` row of
`tests/contracts/path_disposition.py`; the graded multi-device records:
`tests/contracts/test_distributed_graded_pmc_records.py`).
Waveguide-port execution also refuses magnetic faces: its aperture mode solver
implements PEC walls only. The fourth-order stencil refuses them because
its far neighbors have no magnetic image. Subpixel smoothing refuses a material surface within half
an adjacent cell of a magnetic face when the smoother would need the
material's even extension; extending the material at least a cell beyond
the face is supported. No issue plans these kernels or the smoothing
extension for 2.0; they stay refusals.

### A plane wave requires compatible transverse faces and an invariant absorber replacement.

Tracker: none — accepted limitation (refused at default: tests/contracts/test_tfsf_boundary_admission.py::test_finite_box_is_refused)

At normal incidence on both meshes, and at oblique Bloch incidence on the uniform mesh, dispatch refuses absorbing transverse faces for an open TF/SF plane wave when
materials on the grid, conductors or localized field updates vary along that axis,
including in the pads. The refusal also applies with `skip_preflight=True`.
For an array, declare its axes periodic; for a finite scatterer use
`closed_box=True` or `rfx.rcs.compute_rcs`. For an oblique finite scatterer, use
`add_tfsf_source(closed_box=True, theta_deg=…, phi_deg=…, polarization='s' or 'p')`
in 3-D with CPML on all six faces. On the graded mesh, for propagation along x with E along z, the
admitted wall pairs are PMC on y and PEC on z. Each
transverse axis takes only a matched pair: both faces absorbing, both the wall
that suits the polarization, or both periodic (`rfx/boundaries/tfsf.py::replacement_axes`).
A wall that does not suit the polarization is refused (for E along z, PEC on y or
PMC on z), and so is a pair that mixes a PMC face with an absorbing one. A wall
pair admits only an invariant model; finite transverse
structure with those walls is refused. UPML remains unsupported for TF/SF.
The uniform plane-wave path solves y and z (Method B: z) periodic, including their pads, when no
boundary or `boundary='cpml'` is given, and reports the affected faces in preflight. Its grid and period do not
change. On the uniform mesh it refuses absorbing or wall faces declared explicitly on those axes (a `BoundarySpec`,
`Boundary` or dict), since it would solve them periodic: declare them periodic or omit them. At normal incidence the graded mesh also keeps the declared side faces. Traced material overrides retain the legacy operator
with a warning when invariance cannot be judged. Open oblique Method B keeps its
absorbing y faces; its z faces remain periodic.
The graded mesh keeps its transverse absorbers under a plane wave (no wrap) but
applies the same rule: a laterally invariant structure runs, and on a graded profile with the uniform mesh's cells
its probe record equals the uniform mesh's within 2×10⁻⁶ of its peak
(`tests/contracts/test_plane_wave_admission_both_meshes.py`). Traced overrides keep the existing graded operator
with the same warning. A finite scatterer or an array, also one given to `forward()` as an override or a design
box, is refused there with the uniform mesh named as the remedy, since a closed box and a plane wave with periodic axes are
refused on the graded mesh (an operator that admits them is not planned for 2.0).

### With no declared side faces, a plane wave solves periodic side faces on the uniform mesh and absorbing ones on the graded mesh.

Tracker: #1961

`add_tfsf_source` without `closed_box`, with no boundary or `boundary='cpml'`, is one request that the two meshes
solve as two models: the uniform mesh makes the transverse faces periodic, the graded mesh keeps CPML on them. For
the laterally invariant structures a plane wave admits, both give the same field: on a graded profile with the uniform
mesh's cells the probe record equals the uniform mesh's within 2×10⁻⁶ of its peak
(`tests/contracts/test_plane_wave_admission_both_meshes.py`). A declaration of the side faces gives one model per
request, solved as declared or refused: periodic faces run on the uniform mesh only; CPML or the wall pair that suits
the polarization runs on the graded mesh, and on the uniform mesh only on an axis it does not wrap (Method B's y). One transverse operator for both meshes is planned after 2.0.

### The open oblique plane wave (`add_tfsf_source(method="methodB")`) is not uniform at negative angles.

Tracker: #3699

At -30 degrees the incident amplitude varies by 15 dB across the wave front in an empty domain, at +30 degrees by
0.001 dB. The auxiliary line of the source starts too late for a negative angle. `compute_rcs` with a negative
`theta_inc` uses the same source. Use the positive angle and mirror the model instead.

### A plane-wave source moves inwards when `cpml_layers` is larger than the layers of its faces.

Tracker: #3705

With explicit `lo_thickness` and `hi_thickness`, `cpml_layers` is only a budget, but the planes of the source are
placed with it: with 8 layers on each face and `cpml_layers=24` they stand 19 mm from the ends instead of 3 mm on 1 mm
cells. A body outside them is not lit, and a probe outside them reads the scattered field only. Set `cpml_layers` to
the number of layers on the two faces along the wave. If these differ, no value fits both: read the planes from
`sim.tfsf_box_indices()`, where `sim.freeze_mesh().node_of("x", i)` gives the position of node `i`.

### A graded-mesh plane wave refuses a slab that ends exactly on the walls beside it.

Tracker: #3706

A slab that fills the whole cross-section is refused when it is drawn up to the high walls, because the check also
reads the row of cells outside them. Draw it at least one cell past both high walls.

### `compute_rcs` at oblique incidence is 6 dB too low on exactly four periodic cells.

Tracker: #3704

The result belongs to a strip two cells high along z, so the number of cells along z should not matter. On four cells
the collecting surface is cut to one cell, and the cross section reads a quarter of its value, without a warning. Five
or more cells are right.

### `compute_rcs` leaves out the part of a target that is not lit or not enclosed, without a warning.

Tracker: #3711

The incident wave exists only between the two planes that `tfsf_margin` sets, and a body outside them is not lit. Of
two equal cubes in line with the wave only one then answers. `ntff_offset` moves the x faces of the collecting surface
away from the target, but the y and z faces towards it. A face that cuts the target or passes it gives a plausible
value that is too low, by 6 to 15 dB in the example. Keep `ntff_offset` at 1 or 2, and leave at least `cpml_layers +
tfsf_margin + 1` cells between the target and each end of the grid, along x, y and z.

### An oblique Bloch plane wave rings at its cutoff along the source plane, so a value read at f0 depends on the simulation time.

Tracker: none — accepted limitation (warns at default: tests/unit/sources/test_tfsf_bloch_cutoff_warning.py::test_bloch_cutoff_warning)

With `add_tfsf_source(angle_deg=θ, method="bloch")` (the default method), the part
of the pulse at the cutoff f_c = f0·sinθ does not
leave the source plane: it rings there for the whole record, and a rectangular-window
DFT of a probe's time series picks it up, so a value at f0 changes with the simulation
time. rfx warns when the pulse level at f_c is above −60 dB of its level at f0
(`rfx/api/__init__.py`, `Simulation.add_tfsf_source`); the warning names the angle,
bandwidth, f_c and level. Narrow the bandwidth, or taper the tail of the time series
before the DFT.

### A probe on the upper face of a periodic axis reads the wrong phase under an oblique Bloch plane wave.

Tracker: #3729

With `add_tfsf_source(angle_deg=..., method="bloch")` such a probe returns the record of the lower face, without the
phase across the period. Where that phase is half a turn the sign is wrong, and a derivative of the difference with
respect to the angle reads zero. A probe less than half a cell below the face does the same. Probes further inside are
right. For the field at the upper face, declare two periods along that axis and draw the structure in both: the face
is then an inner plane.

### `scattering_response` counts the field of a second source as scattering.

Tracker: #3739

It divides the whole far field by the incident plane wave. With an `add_source` in the same run the result depends on
the strength of the plane wave: an empty box read -51.9 dBsm, and -57.9 dBsm with twice the plane wave, where the
plane wave alone gives -157. Run the plane wave alone for a cross-section.

### The plane-wave readers of `rfx.probes` misread three kinds of input.

Tracker: #3727, #3728, #3738

- `extract_fresnel_coefficient` reads a frequency-domain plane of a run at the opposite angle. A wave at +30 degrees
  gives 0 at +30 and its amplitude at -30. Pass the angle with the opposite sign.
- `oblique_reflection_coefficient` needs the probes in the order of their positions. With interleaved probes a surface
  that reflects 0.382 of the wave read 0.0001. Sort `probe_index` and both records together.
- `oblique_reflection_magnitude` loses very small fields: with an incident field of 1e-26 V/m it read 2 % too little,
  and at 2e-27 a glass surface read 2.17 instead of 0.24. Divide both records by the peak of the incident one first.

### A design region that ends at the end of a period loses one layer of cells.

Tracker: #3778

This holds for `optimize`, `topology_optimize` and `progressive_optimize` when the upper corner of the region lies on
the end of a periodic axis. The layer at index 0 keeps the background material, and there is no message. Place the
design so that its upper corner lies at least one cell before the end of the period, and move the source, the probe
and the rest of the structure with it. Then check the shape of `eps_design` or `density`: along each axis it must be
the length of the region over the cell, plus one (8 mm on 2 mm cells gives 5, not 4). A region that covers the whole
period is not affected.

### `field_softmax` gives a plane that is exactly dark the worst score.

Tracker: #3783

When the field is zero on every pooled plane, as behind a closed metal wall, the function returns log(count)/beta, a
constant that has nothing to do with the field: 0.55 at `beta=10` in an example where no wall at all gives 1.3e-9. An
optimizer that keeps its best iterate then prefers a leaking design, and there is no message. Compare designs with
`field_energy`, or take the score as zero when the largest `|field|**2` of the planes is exactly zero (inside a traced
objective with `jnp.where`). First check that the same planes are not zero without the wall: a record that ends too
early, or a component that is zero by symmetry, gives zero too.

### In single precision `topology_optimize` loses a small conductivity beside a large one, and small densities.

Tracker: #3790

The conductivity of the design is right only to about 6e-8 of the larger conductivity of its two materials. This also
holds where the density is 1 and selects a weak `material_fg` alone; a weak `material_bg` at density 0 is exact. A
dielectric of 0.02 S/m as `material_fg` was solved with 0.023, 0.031 and 0 S/m beside a `material_bg` of 1e5, 5e5 and
9e5 S/m that the design did not use, on three meshes. At beta 64, the last value of the default schedule, a density
(after the filter) below about 0.37 becomes 0 and one above about 0.63 becomes 1, both with slope 0, for any two
materials: the objective no longer steers the design there. There is no message.

For the loss, use `Simulation(..., precision="float64")` and put the density array and the call inside a `with
jax.enable_x64():` block: this gave the right loss in every case tried. In single precision the loss was right within
1 % beside 1e3 S/m, that is 5e4 times the loss. For the slope, end `beta_schedule` at a lower value such as 16:
between 0 and 0.05 S/m in single precision, start densities from 0.05 to 0.95 then moved in one step, and 0.99 did
not. The design stays less close to two pure materials. Double precision alone does not free every density: at beta 64
the slope is 0 below about 0.2 and above about 0.8 there too. A design that does not move can also start where the
objective is flat, or have an objective so small that its gradient per cell is below about 1e-8 (multiply it by a
constant). Run a few steps with `beta_schedule=[(0, 1.0)]`: if the design moves there and not at beta 64, the
projection is the likely cause.

### `minimize` with `"gcmma"` or `"mma"` leaves a minimum when the objective is a very small number.

Tracker: #3794

Both methods solve each step to a fixed residual of 1e-7 in the unit of the objective. An objective that changes by
far less than 1e-3 between the bounds, such as a reflected power in watts at 1 nW or 1 uW, is lost in it: the design
drifts towards the middle of its bounds, also uphill and also from an exact minimum, and no warning is given. At 1 nW
the thickness of a half-wave plate went from its zero at 7.49 mm to 8.50 mm, where it reflects 8.6 %, in single and
double precision. `worst_case=True` scales its entries and is not affected. Return an objective that changes by about
one between the bounds, for example the reflected power divided by the incident power; adding a constant does not
help. `"gcmma"` then ended at the minimum from both starts tried, for 1 nW as for 1 kW. `best_iterate=True` keeps a
good start but does not find the minimum. Changing to `"projected_adam"` is no remedy: at 1 nW it does not drift but
hardly moves, from 7.30 to 7.34 mm in 50 steps. `"mma"` can also jump uphill for some steps at any scale; there it
came back.

## Gradients and optimization

### The gradient of a Drude or Lorentz pole map is wrong where the density is zero.

Tracker: #3691

With `drude_pole_map` or `LorentzPoleMap` the field is right at zero density, but its derivative is zero when the whole
map is empty, and uses the damping of the strongest cell of the map where only the cells around an edge are empty. An
optimization that starts from an empty profile then sees no direction to go. Start from a small density, for example
1e-7 of the reference: there the derivative is right. The scalar declaration `drude_pole(..., density=)` is right at zero.

### A multi-device `forward()` on a uniform mesh takes no override or design argument

Tracker: #1373

`forward(distributed=True)` on a uniform mesh runs the same solve as `run(devices=...)` and returns its probe records. It refuses `eps_override`, `sigma_override`, `mu_r_override`, the PEC overrides, `design_box` and `rlc_values_override`. It runs inside a user `jax.jit`, where port S-parameters are refused by name. For a gradient with those arguments, run on one device, or use a graded mesh, where `forward(distributed=True)` takes traced permittivity, conductivity and PEC overrides.

### On a graded mesh split across devices, a series RL load breaks the gradient of a material array.

Tracker: #3743

`forward(distributed=True)` takes a whole-grid `eps_override` or `sigma_override` that lies on one device, and its
value is right. With a series RL element in the model, `jax.grad` of it raises an error about incompatible devices.
Place the array first, with `p = sim.shard_distributed_override(array, devices)`, outside `jax.grad` and `jax.jit` and
with the same `devices` as in `forward`, and differentiate with respect to `p`. Along x, `p` and its gradient are
filled up to a multiple of the number of devices; the added entries have gradient 0, so of a gradient `g` use
`g[:array.shape[0]]`.

### Port V/I and DFT plane time records (`sparam_time_records`, `dft_time_records`) carry no gradient, and nothing refuses or warns

Tracker: #2627

Every time step writes the per-step voltage and current records of lumped and wire ports, `sparam_time_records` on the `run()` and `forward()` results, under `jax.lax.stop_gradient`, on the uniform and graded meshes and on one device or several. So `jax.grad` of any quantity built from these records is exactly 0 with respect to every input, with no refusal and no warning, although a driven port's own waveform enters its V and I linearly. For the gradient of a port quantity, differentiate the S-parameters of `forward(port_s11_freqs=...)` (`ForwardResult.s_params`), which are formed from the frequency-domain accumulators, not from these records. That route runs on one device on a uniform or graded mesh, and with `distributed=True` on a graded mesh. Its gradient is refused with `distributed=True` on a uniform mesh, where the plain call runs. The route is refused when the model also has a plain source or a 0-ohm port, when one record has more than one driven port, and for a passive port with `distributed=True` on a uniform mesh. Field probes (`ForwardResult.time_series`) differentiate normally. The per-step DFT plane records, `dft_time_records` on the same results, are written the same way on one device (the multi-device paths refuse them) and carry the same zero gradient; for the gradient of a field quantity on a plane, place field probes at the cells it needs.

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

### With `precision="mixed"` a material gradient can have the wrong sign.

Tracker: #3696

Inside the absorber a small derivative can be rounded to zero in half precision. The derivative of the energy at a
probe inside a slab with respect to the permittivity and permeability of the slab read -0.22 on 1/3 mm cells, where a
centred difference of the same runs gave +0.355; on 1 mm cells it was within 2 %. Compute gradients with
`precision="float32"`, the default: there the derivative and the difference were both +0.363.

### On a symmetric structure the ring-down gradient can be wrong, and `gradient_witness` passes it.

Tracker: #3719

A mode with its node at the probe, or at the source, leaves nothing in the record. A parameter that breaks the
symmetry gives that mode a first-order part, which the completed gradient loses after the end of the record. In the
example of the tracker the gradient reads 11.9 instead of 57.5, and the check passes with 0.006. The completed value
itself is right. Add an identification probe away from every symmetry plane. If the source sits on the node, no probe
can show the mode: use a longer record without the completion.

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

### In single precision a metal density of 0.98 and above loses the weak field inside the metal, with a design box or with `pec_occupancy_model="kottke"`.

Tracker: #3737

Inside a block of nearly full metal a field that is already weak is read too large, and at density 0.99 as zero,
together with its gradient with respect to the density. One cell inside a design box the energy was 25 % and the
gradient 16 % too large at density 0.98, on cells of 2, 1 and 0.5 mm. With the kottke model, 2 mm inside the block,
the energy was 25, 55 and 142 % and the gradient 15, 39 and 116 % too large on the same cells. The field behind the
block and its gradient were right within 0.05 %. No message appears. The default model with the density given over the
whole grid (`pec_occupancy_override`) is right. For an objective inside such a metal keep the model and use
`precision="float64"` inside a `with jax.enable_x64():` block. The default model is no substitute for kottke: it
treats a partial density as a loss, and one cell inside the block its field was 3 to 4 orders of magnitude smaller.

### `topology_optimize` uses only the permittivity and the conductivity of its two materials.

Tracker: #3710

Poles, `mu_r` and `chi3` of `material_bg` and `material_fg` are dropped without a warning: `water_20c` is computed
with its high-frequency permittivity 4.9. The poles and `mu_r` that the model already has in the region stay instead.
Use materials with the constant `eps_r` and `sigma` that they have at the design frequency, leave the region empty in
the model, and check the final design with the full materials. Two materials with different `mu_r` cannot be optimized
this way.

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
result is right. Six tutorials plus `hello_world` are additionally run end to end
with physics assertions. Everything else in `examples/` and `validation/` is
covered only as far as its build.
→ [#737](https://github.com/bk-squared/rfx/issues/737)

### The RT5880 patch-antenna accuracy figure is not claimed for 2.0.

Tracker: #1471

The patch-antenna accuracy figure is not claimed for 2.0 because
its simulation time predates the current decay check. It is re-measured after
2.0, with the MSL notch filter's, on a redesigned record length and mesh ladder
(decided 2026-10-04, recorded on
[#1471](https://github.com/bk-squared/rfx/issues/1471)).

---

## What this page is not

It is not the issue tracker: an entry here exists because a *user* can hit the
thing, not because work is scheduled on it. Internal bookkeeping, campaign
tracking, decisions pending, and research narrative are deliberately absent — for
open work see the
[issue tracker](https://github.com/bk-squared/rfx/issues), and for what is
supported at all see the [support matrix](support_matrix.md).
