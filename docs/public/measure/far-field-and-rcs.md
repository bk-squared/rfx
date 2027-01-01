---
title: "Far-Field & Radar Cross Section"
description: Radiation patterns, directivity, realized gain and radar cross section from a near-to-far-field transform, and which RCS numbers to trust.
sidebar:
  order: 3
---

This page shows how to get radiation patterns and directivity from a
near-to-far-field transform (NTFF), and how to compute radar cross section
(RCS) with a plane wave. It also says which RCS numbers you can trust.

## Radiation pattern

An NTFF box is a closed surface around your radiator. During the run rfx
accumulates the tangential E and H on its six faces at the frequencies you
ask for. Afterwards `compute_far_field` turns those into equivalent currents
and integrates them to the far field. The pattern therefore comes from the
recorded surface, not from probes in the near field.

```python
import numpy as np
from rfx import GaussianPulse, Simulation, compute_far_field, radiation_pattern

sim = Simulation(freq_max=5e9, domain=(0.20, 0.20, 0.20), dx=4e-3,
                 boundary="cpml", cpml_layers=8)
sim.add_source((0.10, 0.10, 0.10), "ez",
               waveform=GaussianPulse(f0=3e9, bandwidth=0.5),
               amplitude_kind="current")

# The box encloses the source with about half a wavelength of clearance.
sim.add_ntff_box(corner_lo=(0.045, 0.045, 0.045),
                 corner_hi=(0.155, 0.155, 0.155),
                 freqs=np.array([3e9]))

# A probe away from the source lets rfx check that the fields rang down.
sim.add_probe((0.12, 0.10, 0.10), "ez")

report = sim.preflight()
if report.by_code("absorber_overlap") or report.by_code("ntff_near_field"):
    raise RuntimeError("move the NTFF box before running:\n" + report.format())

result = sim.run(n_steps=1500)

theta = np.linspace(0, np.pi, 91)            # radians
phi = np.linspace(0, 2 * np.pi, 72, endpoint=False)
ff = compute_far_field(result.ntff_data, result.ntff_box, result.grid, theta, phi)

pattern_db = radiation_pattern(ff)   # (n_freqs, n_theta, n_phi), peak = 0 dB
```

<figure data-rfx="media">
  <img src="/rfx/measure/assets/far-field-and-rcs/structure.png" loading="lazy" alt="Section through a point source and a probe inside a square far-field box, which stays clear of the surrounding absorber." />
  <figcaption>Model as built, cut at y = 100 mm. Blue dashes: the far-field surface, requested from 45 to 155 mm and built from 44 to 156 mm. Dimensions are in millimeters.</figcaption>
</figure>

<figure data-rfx="media">
  <img src="/rfx/measure/assets/far-field-and-rcs/pattern.png" loading="lazy" alt="Two polar plots. In the plane of the source the pattern has two lobes on the closed-form curve; in the plane across it the pattern is a circle." />
  <figcaption>Far field at 3 GHz over the closed form of a short dipole, in dB below the peak; the center is −20 dB. (a) x-z plane, angle θ from z. (b) x-y plane, angle φ. One 4 mm mesh.</figcaption>
</figure>

`compute_far_field` returns a `FarFieldResult` with `E_theta`, `E_phi`,
`theta`, `phi` and `freqs`. Angles are in radians. The mesh here is coarse
for speed; see [Limits](#limits) for what a real pattern needs.

The far field is a Fourier transform of the recorded surface fields, so the
run must last until the fields have died out. rfx judges that from your probe
records: when a run has an NTFF box, it warns if a probe is still ringing at
the end, and warns that the check is missing if you added no probe. Put the
probe where the field is live but not on the source cell. To judge the far field in
the directions you read instead of a probe, declare an `NTFFWitness`
([how it works](/rfx/check/simulation-time/#how-the-checks-work)).

### Placing the box

- Put every face between the radiator and the absorber, with clearance from
  both. Everything that is not vacuum must end inside the box, a dielectric
  board too: a face that passes through a board leaves the outer part of it out
  of the pattern. The run then warns and names the body and the face (see
  [Known limitations](/rfx/support/known-limitations/)).
- Preflight's `ntff_near_field` check warns when a face is closer than
  λ/2 to a source, port or tangentially overlapping geometry, and more
  strongly below λ/4. `absorber_overlap` fires when the box reaches the
  absorber.
- The near-field check does not see plane-wave (TFSF) boundaries or
  microstrip feed positions. Check those clearances yourself.
- A small ground plane gives an `ntff_small_ground_plane` advisory when it is
  under about 1 λ across. Edge diffraction then shapes the pattern (a
  broadside dip, off-axis peaks). That is real physics, not a solver error;
  use a ground plane of about 1.4 λ or more if you want a clean broadside
  pattern.

## Directivity

```python
from rfx import directivity

D = directivity(ff)   # (n_freqs,) in dBi
print(f"Directivity: {D[0]:.2f} dBi")   # a short dipole is about 1.76 dBi
```

`directivity` integrates the radiated power over the whole sphere
(D = 4π U_max / P_rad). Sample `theta` over [0, π] and `phi` over [0, 2π), as
above. A single cut gives the wrong P_rad.

Let `phi` cover a full turn; the spacing may vary, and a sample at 2π that
repeats the one at 0 is counted once. A single φ sample stands for a pattern
that does not change with φ. Realized gain (`antenna_gain(..., input_power=...)`)
does not integrate over the sphere and takes any angles.

For optimization, `compute_far_field_jax(..., max_phase_bytes=4e9)` is the
differentiable version. The byte budget splits the directions into batches to
bound memory; the result is the same to rounding. `compute_far_field` splits them by itself. For a directivity objective use
`maximize_directivity(theta_target, phi_target, log_ratio=True)`, so the
gradient sees changes in total radiated power. See
[Inverse Design](/rfx/design/optimization/).

## Realized gain and efficiency

For a single driven antenna, use the source's available power for realized
gain. Use the power accepted at the feed for radiation efficiency. Both
arrays are in watts with the same time-sum convention as `compute_far_field`,
and both describe the one port you select, not an array of driven ports.

```python
import numpy as np
import rfx

sim = rfx.Simulation(freq_max=5e9, domain=(.20,) * 3, dx=.004,
                     boundary="cpml", cpml_layers=8)
for lo, hi in [(.080, .096), (.104, .120)]:
    sim.add(rfx.PolylineWire(((.10, .10, lo), (.10, .10, hi)), radius=0.), material="pec")
sim.add_port((.10, .10, .096), "ez", extent=.008, impedance=50.,
             waveform=rfx.GaussianPulse(f0=3e9, bandwidth=.5))
sim.add_probe((.12, .10, .10), "ez")
sim.add_ntff_box((.024,) * 3, (.176,) * 3, freqs=np.array([3e9]))
meter = rfx.port_power(sim, port=0)
result = sim.run(n_steps=1500, compute_s_params=False)
theta = np.linspace(0, np.pi, 91)
phi = np.linspace(0, 2 * np.pi, 72, endpoint=False)
ff = rfx.compute_far_field(result.ntff_data, result.ntff_box, result.grid, theta, phi)
p = meter(result, ff.freqs)
gain = rfx.antenna_gain(ff, input_power=p.available)
efficiency = rfx.antenna_efficiency(ff, p.accepted)
```

Attach the meter last, before `run()` or `forward()`. It appends one E probe
per live lumped or wire port cell after your `time_series` columns and sums
the power of those cells. A model without probes first gets one at each
declared port and source, the columns `forward()` records by default. The
example declares a probe away from the feed so that `settling_db` judges the
ring-down there; a record at the feed alone is marked source-dominated. Keep the
structure, mesh, ports and probes fixed: the meter refuses a result when they
changed, or when metal passed to the run covers a cell of a wire port. With
`excite=False`, available power is zero and accepted power is negative
when the port resistor absorbs energy from the structure.

Realized gain contains the mismatch at the feed. A wire port without a
`radius` acts as a wire whose radius is about a fifth of a cell, so its reactance
grows each time you refine the mesh, and realized gain drifts with it. Give the port its
real wire radius (`add_port(..., radius=...)`, at most 0.2 cell) before you
compare meshes, and draw the arms as `Box` bars of their real cross-section, at least
two cells wide and with their faces on nodes of every mesh: filament arms, as in the
example above, get thinner with every refinement. Radiation efficiency and gain on
accepted power leave the mismatch out.

## Arrays: one cell with periodic faces

A model with periodic faces is one cell of an infinite array whose cells are fed
in phase. Such an array radiates only toward broadside and, above one wavelength
of pitch, toward its grating lobes. rfx sums the power of the cell over these
directions, so `antenna_efficiency(ff, p.accepted)` is the efficiency of the array
and not that of one cell alone.

```python
import numpy as np
import rfx

pitch, freqs = 0.018, np.arange(6e9, 12.5e9, 1e9)
sim = rfx.Simulation(freq_max=15e9, domain=(.060, pitch, pitch), dx=1.5e-3, cpml_layers=12,
                     boundary=dict(x="cpml", y="periodic", z="periodic"))
sim.add_material("board", eps_r=2.2, sigma=0.05)
sim.add(rfx.Box((.021, 0, 0), (.024, pitch, pitch)), material="pec")
sim.add(rfx.Box((.024, 0, 0), (.030, pitch, pitch)), material="board")
for lo, hi in ((.003, .006), (.012, .015)):
    sim.add(rfx.Box((.030, .006, lo), (.033, .012, hi)), material="pec")
sim.add_port((.030, .009, .006), "ez", extent=.006, impedance=50., radius=1e-4,
             waveform=rfx.GaussianPulse(f0=10e9, bandwidth=.45))
sim.add_probe((.045, .009, .009), "ez")
sim.add_ntff_box((.012, 0, 0), (.048, pitch, pitch), freqs=freqs)
meter = rfx.port_power(sim, port=0)
result = sim.run(n_steps=5000, compute_s_params=False)
broadside = np.array([np.pi / 2]), np.array([0.0])          # the open side is +x here
ff = rfx.compute_far_field(result.ntff_data, result.ntff_box, result.grid, *broadside)
p = meter(result, freqs)
efficiency = rfx.antenna_efficiency(ff, p.accepted)
realized_gain_per_cell = rfx.antenna_gain(ff, input_power=p.available)[:, 0, 0]
```

- **Let the box span the whole period**, from 0 to the end of the cell, when a board
  or a ground plane runs through the periodic faces. A box inside the cell counts
  only what it encloses; `ntff_cell_cut` names what it leaves out.
- **Gain is per cell**: the gain of the array divided by its number of cells. It holds
  toward broadside and the grating lobes. In other directions `E_theta` and
  `E_phi` are the pattern of one cell with its currents in the array, and the array
  itself does not radiate there.
- `directivity(ff)` is taken toward the strongest lobe. No full sphere of angles is needed.
- `ff.array_lobes` holds the lobes one by one: `direction`, `solid_angle`, `E_theta`
  and `E_phi`. The share of a lobe in the radiated power is
  `intensity * solid_angle / power` of it.
- With one periodic axis the model is a row of feeds, and each lobe is a cone around it.
- A frequency where a grating lobe just appears (pitch equal to the wavelength at
  normal incidence) needs a long record: the wave along the array leaves it slowly.
  The mesh also moves that frequency a little, so judge the efficiency a few
  percent away from it, or refine the cells. At 14 cells per wavelength the new
  lobe's own power reads 5 % high at 5 % above it and 2 % at 15 %.

A lossless array of short feeds, with and without grating lobes, and one on a
grounded board read an efficiency within 2 % of 1 on cells of 1.5, 1 and 0.75 mm
from 6 to 14 GHz (`tests/oracle/test_array_lobes.py`).

## Radar cross section

`compute_rcs` illuminates a target with a plane wave travelling along +x,
records the scattered field on an NTFF box, and returns
RCS(θ, φ) = 4π r² |E_scat|² / |E_inc|². It is a functional API: you pass a
`Grid` and `MaterialArrays` holding the target, not a `Simulation`.
The grid must be uniform: `compute_rcs` refuses a non-uniform (graded) grid
at every incidence.

```python
import jax.numpy as jnp
from rfx import Box, Grid, compute_rcs
from rfx.core.yee import MaterialArrays
from rfx.geometry.csg import rasterize

f0 = 3e9                     # lambda = 0.1 m
dx = 0.01                    # lambda / 10: coarse, for speed
grid = Grid(freq_max=f0 * 1.5, domain=(0.12, 0.12, 0.12), dx=dx, cpml_layers=8)

# A 4 cm square plate, one cell thick, normal to x. compute_rcs takes material
# arrays, so the plate is a high-conductivity fill (1e7 S/m), not a declared
# PEC conductor.
c = 0.06
plate = Box((c - dx / 2, c - 0.02, c - 0.02), (c + dx / 2, c + 0.02, c + 0.02))
eps_r, sigma = rasterize(grid, [(plate, 1.0, 1e7)])
materials = MaterialArrays(eps_r=eps_r, sigma=sigma,
                           mu_r=jnp.ones(grid.shape, dtype=jnp.float32))

rcs = compute_rcs(
    grid, materials, n_steps=400,
    f0=f0, bandwidth=0.5, polarization="ez",
    theta_obs=np.linspace(0.01, np.pi - 0.01, 91),
    phi_obs=np.array([0.0, np.pi / 2]),
    freqs=np.array([f0]),
    subtract_incident_reference=True,   # needed for the bistatic pattern
)

print(f"Monostatic RCS: {rcs.monostatic_rcs[0]:.1f} dBsm")
print(f"Bistatic range: {rcs.rcs_dbsm.min():.1f} to {rcs.rcs_dbsm.max():.1f} dBsm")
```

`RCSResult` holds `rcs_dbsm` and `rcs_linear` with shape
`(n_freqs, n_theta, n_phi)`, the `freqs` / `theta` / `phi` axes, and
`monostatic_rcs` (dBsm, one value per frequency). The monostatic value is
evaluated exactly at the backscatter direction (θ = π/2, φ = π for +x
incidence), so it does not depend on the observation grid you pass.

### Which RCS numbers to trust

**Monostatic (backscatter).** `monostatic_rcs` is the quantity checked
against the exact Mie series for a PEC sphere. Over ka 0.75–1.00 it is within
2 dB of Mie and converges on three meshes whose staircase holds the sphere's
volume (λ/76, λ/118, λ/166, λ at ka 1.00): it reads 0.42, 0.29 and 0.20 dB above Mie at
ka 1.00, and at most 0.36 dB above on λ/166. On meshes chosen without regard
to that volume the staircase volume differs from the body's by up to ±0.3 dB,
which moves the result by about as much,
so a mesh series on such meshes need not converge (λ/40, λ/60, λ/80 did not show it);
choose meshes whose filled-cell volume matches the body's. Above ka 1.00 the
volume-matched meshes were not run. It is taken from the plain run,
whatever you set for `subtract_incident_reference`; only with
`phase_reference` is the run without the target subtracted from it too.

**Bistatic.** With the default `subtract_incident_reference=False`, the
**bistatic pattern is not validated**: off-backscatter angles can be several
dB to about 20 dB wrong, typically as a spurious forward-oblique lobe. The
reason is geometric. The plane wave is injected between two x planes, so the
region carrying the incident field is a slab that is infinite in y and z. The
side faces of any closed NTFF box cut through that slab and record the
incident field at full strength. Moving the box with a larger `ntff_offset`
does not help, because every closed box has side faces in the slab. An empty
run with no target shows the same lobe.

Set `subtract_incident_reference=True` for bistatic work. rfx then repeats
the run without the target and subtracts the two far fields (as complex
values) before forming the RCS, which removes the incident-field
contribution. It doubles the cost. On the Mie sphere above, with subtraction,
the E-plane and H-plane cuts are within 2 dB of Mie at every sampled angle
within 20 dB of the cut's peak and converge on the same three meshes (at most 0.88 dB
on λ/166); that covers one sphere and one polarization, not every target.

After subtraction, the remaining error comes from staircasing of curved
surfaces, sensitivity near deep pattern nulls, box placement and absorber
reflection. For a new target: refine the mesh, lengthen the run, vary
`ntff_offset` and `cpml_layers`, and compare with an analytic or independent
result.

`RCSResult` does not record whether subtraction was used, so keep your call
settings with any saved result.

### Box placement and oblique incidence

`compute_rcs` places the plane-wave boundary `tfsf_margin` cells in from the
absorber and the NTFF box `ntff_offset` cells outside the plane-wave
boundary. The box must enclose the whole injected region, and rfx refuses to
run otherwise, naming the faces that don't clear it.

- **Normal incidence** (`theta_inc=0`, the default): the defaults
  (`tfsf_margin=3`, `ntff_offset=1`) are valid.
- **Oblique incidence** (`theta_inc` in degrees, tilted in the x-y plane):
  this uses an open-domain plane wave for `polarization="ez"` on a uniform
  grid only, with z-invariant targets. Its y faces are inset from the
  absorber, not from the injection planes, so the box encloses the injected
  region only for `1 <= ntff_offset <= tfsf_margin - 2`. Raise `tfsf_margin`
  if you need a larger offset. The pattern and specular direction are validated.
  For the 2.2-wavelength plate at 20° and 40°, four settled meshes from λ/30
  to λ/120 give a specular RCS +0.08 to +0.16 dB from physical optics at 5 GHz,
  converged within 0.006 dB from λ/60 to λ/120.
  The oblique model is 2.5-D (periodic in z), so the returned RCS
  belongs to a strip of height 2 `dx`; scale by (L_z / (2 dx))² for a strip
  of height L_z.

The wave always comes along +x, tilted by `theta_inc`. `phi_inc` is refused
unless it is 0: to light the target from another side, turn the target.

If you build an `NTFFBox` yourself around a plane-wave source, it too must
surround the injected region; rfx refuses a box that doesn't.

### Complex scattered field with a phase reference

For the scattered field's phase as well as its magnitude, pass
`phase_reference=(x, y, z)` together with `subtract_incident_reference=True`.
`compute_rcs` then returns a `ScatteringResponse` instead of an `RCSResult`:
complex far-field amplitudes `F_theta` and `F_phi` in metres, the incident
spectrum, and the physical point the phase is referenced to. For now this
works on a uniform 3-D grid with symmetric CPML and normal incidence along
+x, for either transverse polarization; other layouts are refused. The
reference's x must lie on an E-node plane inside the total-field slab (rfx
refuses rather than snaps it), and only frequencies where the incident
spectrum is nonzero are accepted. The phase
is only as good as the record length, source bandwidth and mesh, so check
convergence as you would for the magnitude.

## Plotting

```python
from rfx import plot_radiation_pattern, plot_rcs

plot_radiation_pattern(ff, freq_idx=0, phi_idx=0)   # E-plane cut at phi = 0
plot_rcs(rcs, freq_idx=0, polar=True)                # polar cut, phi_idx = 0
plot_rcs(rcs, freq_idx=0, polar=False)               # dBsm vs angle
```

Both helpers return a matplotlib figure for one frequency and one φ cut. A
polar plot shows the cut at φ + 180 degrees on its other half when the result
holds that angle; otherwise that half stays empty. See
[Visualization & Result Analysis](/rfx/measure/plots-and-export/)
for the other helpers.

## Accuracy

A current element short against the wavelength has an exact far field. A
current I over a length l radiates the power P = η(kIl)²/(12π), in the
pattern sin²θ: nothing along its own axis, most broadside. Every far-field
number rfx gives, a gain, an efficiency or an RCS, is read from the same DFT
box. The power below checks the level of the fields on that box; the pattern
and the directivity check the shape of the transform. An RCS also rests on the
transform's absolute level, which the comparison with Mie on this page checks.

Two elements in vacuum, each driven by a current pulse, were checked against
the closed form for a uniform current segment of the same length and moment,
and against Meep on the same cells. The power is read as the outward flux
through a closed box of DFT planes. The moment is the one the run actually
carried, read back from the fields, not the one requested.

- A 3 mm filament of three 1 mm edges at 9–11 GHz, in float32: within 0.61 %
  of the closed form at all 21 frequencies, and within 0.21 % of Meep.
- A one-cell edge element of λ/24 at 2.28–2.52 GHz, in float64: within 0.88 %
  of the closed form at all 9 frequencies, and within 0.29 % of Meep.

Both solvers read slightly above the closed form: rfx by 0.41–0.61 % and
0.72–0.88 %, Meep by 0.28–0.41 % and 0.48–0.58 %.

<figure data-rfx="media">
  <img src="/rfx/measure/assets/far-field-and-rcs/element-structure-power.png" loading="lazy" alt="Left: the 3 mm current element inside the box of recording planes. Right: radiated power from 9 to 11 GHz, with rfx and Meep on the closed-form curve." />
  <figcaption>The 3 mm current element. (a) Section through the element, with dimensions in millimeters. (b) Radiated power computed with the closed form, Meep, and rfx.</figcaption>
</figure>

The filament's pattern at 10 GHz, from rfx's far-field transform, follows the
closed form for a uniform segment, sin²θ·[sin(½kl·cosθ)/(½kl·cosθ)]², to
0.30 % of the peak. At this length that closed form differs from sin²θ by
0.82 % of the peak. The directivity rfx integrates from its own pattern is
1.811 dBi, against 1.789 dBi from the closed form.

<figure data-rfx="media">
  <img src="/rfx/measure/assets/far-field-and-rcs/element-pattern.png" loading="lazy" alt="Polar plot with two lobes, zero along the element and largest broadside. rfx's points lie on the closed-form curve." />
  <figcaption>E-plane pattern of the 3 mm element at 10 GHz, normalized to its peak.</figcaption>
</figure>

Each case uses one mesh, and both were measured with scripts that are not
part of this repository.

## Limits

- **Pattern changes when you run longer** → the record was cut. The
  ring-down check reads your probes, not the NTFF surface, so it is a guide,
  not a proof. Repeat with a longer run (or `until_decay=`) and compare the
  patterns.
- **`compute_rcs` warns that the record ends before the drive has passed the
  NTFF box** → raise `n_steps`. The step it names is the drive's end plus a
  light-speed transit to the box, a geometric bound.
- **`compute_rcs` warns that the steps may be too few for `monostatic_rcs`** →
  the target may still ring at the frequencies it names, or the record is too
  short to tell. A number of steps in the warning is the shortest record that
  can be judged, not one that is sure to be settled: raise `n_steps` until the
  warning goes or two record lengths agree. The bound behind the warning is
  conservative, so a value that has already settled can get it too.
  `settling_witness` holds the verdict for each frequency. Only the
  backscatter is judged; for other angles compare two record lengths.
- **Directivity looks wrong** → sample the full sphere; a single cut gives
  the wrong total power.
- **Box too close to the radiator or touching the absorber** → preflight
  warns; move the faces out. It does not check plane-wave boundaries or
  microstrip feeds for you.
- **Bistatic RCS with a strong forward-oblique lobe** → you left
  `subtract_incident_reference=False`; turn it on. A larger `ntff_offset`
  does not fix it.
- **Far-field phase on an electrically long domain** → the far-field
  transform uses the free-space wavenumber k, while the scattered wave
  crosses the grid with the Yee wavenumber k_num, slightly larger
  (along an axis, sin(ωΔt/2)/(cΔt) = sin(k_num·Δx/2)/Δx; the relation
  `tests/oracle/test_numerical_dispersion_oracle.py` measures). The far
  field then carries an extra phase −(k_num − k)·L, L the distance from the
  scatterer to the box along the direction read. Magnitudes, monostatic RCS
  and flux do not change; phase uses do (the optical theorem's forward
  amplitude, coherent sums of far fields from separate runs). With the
  default time step, along an axis, it is 0.35 rad over 20 wavelengths at
  20 cells per wavelength and 0.09 rad at 40, falling as the square of the
  cell size. Keep the box close to the scatterer, refine until the forward
  phase converges, or multiply by exp(+j(k_num − k)·L).
- **RCS of a new target** → the checks against Mie here cover one staircased
  PEC sphere and one polarization, backscatter and the two principal cuts; a conformal PEC sphere off the mesh nodes is on the
  [Conductors](/rfx/model/conductors/#accuracy) page. Run your own
  convergence study and compare with a reference.
- **Oblique incidence refuses your setup** → it needs `polarization="ez"`, a
  uniform grid, a z-invariant target and `ntff_offset <= tfsf_margin - 2`.
- **Reporting an RCS** → state the incident direction, polarization,
  observation angles and frequency band with it.

The [support matrix](https://github.com/bk-squared/rfx/blob/main/docs/guides/support_matrix.md)
lists the current status of each far-field and RCS path.
