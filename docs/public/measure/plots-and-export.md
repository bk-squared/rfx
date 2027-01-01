---
title: "Visualization & Result Analysis"
description: Plot rfx results, record field snapshots with their positions and times, analyse them with NumPy and export results and models.
sidebar:
  order: 5
---

This page shows how to plot rfx results, record field snapshots with correct
positions and times, post-process results with NumPy, and export them to
other tools.

rfx's plotting helpers use matplotlib and return a `Figure`. They take plain
arrays (`result.s_params`, `result.freqs`, `result.time_series`) or the result
objects of the analysis functions (`FarFieldResult`, `RCSResult`).

## A result to work with

The examples below share one small run: two lumped ports, a probe and an NTFF
box. The mesh is coarse so the page runs quickly, and preflight warns that the
six-layer absorber is thin.

```python
import numpy as np
from rfx import GaussianPulse, Simulation

sim = Simulation(freq_max=15e9, domain=(0.06, 0.06, 0.06), dx=1.5e-3,
                 boundary="cpml", cpml_layers=6)
for x_port in (0.028, 0.032):
    sim.add_port((x_port, 0.030, 0.030), "ez", impedance=50.0,
                 waveform=GaussianPulse(f0=8e9, bandwidth=0.8))
sim.add_probe((0.030, 0.036, 0.030), "ez")
sim.add_ntff_box(corner_lo=(0.012, 0.012, 0.012),
                 corner_hi=(0.048, 0.048, 0.048),
                 freqs=np.array([12e9]))

result = sim.run(n_steps=1000, compute_s_params=True)
```

<figure data-rfx="media">
  <img src="/rfx/measure/assets/plots-and-export/structure.png" loading="lazy" alt="Top view of two ports side by side and a probe offset from them in the +y direction, inside a dashed far-field box, inside absorber." />
  <figcaption>Shared model, cut at z = 30.75 mm, where the Ez samples requested at 30 mm lie. The ports requested at x = 28 and 32 mm are built at 28.5 and 31.5 mm. Blue dashes: the far-field surface. Dimensions are in millimeters.</figcaption>
</figure>

## Plots

### S-parameters and Smith chart

```python
from rfx import plot_s_params, plot_smith

fig = plot_s_params(result.s_params, result.freqs, db=True)   # every S_ij in dB
fig = plot_smith(np.asarray(result.s_params[0, 0]), np.asarray(result.freqs),
                 z0=50.0)
```

`result.plot_s_params()`, `result.plot_smith()` and
`result.plot_time_series()` are shortcuts for the same functions.

### Probe time series

```python
from rfx import plot_time_series

fig = plot_time_series(result.time_series, result.dt, labels=["probe"])
```

Each column is drawn at its sampling time, E at (n + 1)·dt and H at (n + ½)·dt; a record holding H probes passes `components=` with one field name per column in registration order.

### Field slice

`plot_field_slice` plots one component of the final field state on a plane.
`index` is a grid index along `axis`, counting the absorber cells:

```python
from rfx import plot_field_slice

grid = result.grid
k_mid = grid.position_to_index((0.030, 0.030, 0.030))[2]
fig = plot_field_slice(result.state, grid, component="ez", axis="z",
                       index=k_mid, title="Ez at z = 30 mm")
```

`result.state` holds the fields after the last step only. To see how the
field evolves, record snapshots (below).

### Radiation pattern and RCS

```python
from rfx import compute_far_field, plot_radiation_pattern

theta = np.linspace(0.0, np.pi, 181)      # radians
phi = np.array([0.0, np.pi])               # the cut and its other half
ff = compute_far_field(result.ntff_data, result.ntff_box, result.grid, theta, phi)
fig = plot_radiation_pattern(ff, freq_idx=0)
```

`plot_rcs(rcs_result, freq_idx=0, polar=True)` plots the `RCSResult` from
`compute_rcs`. Both polar plots draw the cut `phi_idx` from 0 to 180 degrees and
the cut at φ + 180 degrees on the other half; that half stays empty when the
result does not hold this angle. Both are covered on [Far-Field & Radar Cross Section](/rfx/measure/far-field-and-rcs/).

## Field snapshots

Pass a `SnapshotSpec` to `run(snapshot=...)` to record fields during the run.
A slice through one plane keeps memory small:

```python
from rfx import SnapshotSpec

snap_sim = Simulation(freq_max=10e9, domain=(0.04, 0.04, 0.02), dx=1e-3,
                      boundary="cpml", cpml_layers=6)
snap_sim.add_source((0.020, 0.020, 0.010), "ez",
                    waveform=GaussianPulse(f0=5e9, bandwidth=0.8),
                    amplitude_kind="current")

# slice_index counts grid cells from the outer edge of the absorber, which
# lies outside the domain: z = 0 is index cpml_layers.
k = 6 + round(0.010 / 1e-3)
spec = SnapshotSpec(interval=10, components=("ez",), slice_axis=2, slice_index=k)
snap_run = snap_sim.run(n_steps=300, snapshot=spec)

frames = np.asarray(snap_run.snapshots["ez"])     # (n_frames, nx, ny)
axes = snap_run.snapshot_axes["ez"]
print(axes.dims)                                  # ('frame', 'x', 'y')
print(axes.times_s[:3])                           # seconds, one per frame
assert k == snap_run.grid.position_to_index((0.020, 0.020, 0.010))[2]
x_m, y_m = axes.coords["x"], axes.coords["y"]     # sample positions (m)
```

<figure data-rfx="media">
  <img src="/rfx/measure/assets/plots-and-export/snapshot.png" loading="lazy" alt="Three field maps, largest at the source, with a dark ring that moves outwards in the last two, and the same three frames along a line over the closed-form curves." />
  <figcaption>|Ez| of the short pulse in the plane z = 10.5 mm. (a)-(c) Frames 14, 16 and 18. The dark ring in (b) and (c) is where Ez changes sign; it moves outwards. (d) The same frames along x from the source over the closed form.</figcaption>
</figure>

Use `axes.times_s` and `axes.coords` for your plot axes rather than working
them out yourself:

- Frames are `interval` steps apart. With the default `interval=10`, frame
  `k` is the field after step `10 * (k + 1)`, not after step `k`. A run of N
  steps records `N // interval` frames.
- H components are recorded half a time step earlier than E, and each
  component sits at its own staggered position. `times_s` and `coords`
  account for both.
- `slice_index` and the coordinate arrays include the absorber cells.

On a uniform mesh on one device, `run(until_decay=...)` records snapshots too;
the frame count then depends on where the run stopped. A graded mesh and several
devices need a fixed `n_steps`. To see the frame layout before running, call
`rfx.snapshot_axes(grid, spec, n_steps)`.

## Analysis with NumPy

Results are NumPy or JAX arrays, so the usual tools work directly.

### Spectrum of a probe

```python
ts = np.asarray(result.time_series[:, 0])
spectrum = np.fft.rfft(ts)
f_fft = np.fft.rfftfreq(len(ts), d=result.dt)
print(f"spectral peak at {f_fft[np.argmax(np.abs(spectrum[1:])) + 1] / 1e9:.2f} GHz")
```

A plain FFT of a record that has not decayed smears the spectrum. For
resonant frequencies and Q, use `result.find_resonances()`; see
[Resonances](/rfx/measure/resonances/).

### S-parameter quantities

```python
freqs = np.asarray(result.freqs)
s11 = np.asarray(result.s_params[0, 0])
s21 = np.asarray(result.s_params[1, 0])

z_in = 50 * (1 + s11) / (1 - s11)                          # input impedance (ohm)
return_loss_db = -20 * np.log10(np.abs(s11))
vswr = (1 + np.abs(s11)) / (1 - np.abs(s11))
phase = np.unwrap(np.angle(s21))
group_delay = -np.gradient(phase) / np.gradient(2 * np.pi * freqs)   # seconds
```

### Stored energy (rough estimate)

```python
EPS_0 = 8.8541878128e-12
MU_0 = 1.25663706212e-6
st = result.state

u_e = 0.5 * EPS_0 * (st.ex**2 + st.ey**2 + st.ez**2)
u_h = 0.5 * MU_0 * (st.hx**2 + st.hy**2 + st.hz**2)
stored_energy = float(np.sum(u_e + u_h) * grid.dx**3)
```

This uses vacuum permittivity everywhere (it undercounts energy in
dielectrics), treats the staggered components as co-located, and assumes a
uniform cubic grid. On a graded mesh, weight each cell by its own volume.

## Export

```python
import os
import tempfile
from rfx import load_snapshots, save_snapshots, save_state, write_touchstone

out = tempfile.mkdtemp()

# Touchstone for circuit tools. Shape is (n_ports, n_ports, n_freqs).
write_touchstone(os.path.join(out, "device.s2p"), result.s_params, result.freqs,
                 z0=50.0)

# HDF5: the final field state.
save_state(os.path.join(out, "fields.h5"), result.state, grid=result.grid)

# HDF5: snapshots, with their positions and frame times.
save_snapshots(os.path.join(out, "snapshots.h5"), snap_run.snapshots,
               grid=snap_run.grid, dt=snap_run.dt, axes=snap_run.snapshot_axes)
loaded, meta = load_snapshots(os.path.join(out, "snapshots.h5"))
times = meta["axes"]["ez"].times_s
```

Always pass `axes=result.snapshot_axes` to `save_snapshots`. With only `dt=`,
a reader would naturally assume one frame per time step, which is wrong
unless `interval=1`. `load_snapshots` returns the saved axes as
`meta["axes"]`. Touchstone 2.0 options and reading files back are on
[Probes and S-Parameters](/rfx/measure/s-parameters/#touchstone-export).

When you hand a figure or file to someone else, keep the script, the rfx
version and the settings (mesh, run length, calculator options) with it, so
the result can be reproduced.

## Export the model setup

The functions above save results. To save the model itself (geometry,
materials, sources, ports), rfx has eight exports. Only the design document
can rebuild the simulation.

| Function | What it writes | Rebuilds the simulation | Use it for |
|---|---|---|---|
| `rfx.interop.design_to_json(sim)` (or `design_to_dict`) | the design document `rfx-design-ir/v2`: the constructor parameters of every shape, material, source and port, as canonical JSON | yes: `rfx.interop.simulation_from_design(document)` | keeping or sharing a design; comparing two designs |
| `rfx.interop.emit_openems_script(document)` | an openEMS script projected from a design document | no | a cross-check against openEMS |
| `rfx.interop.emit_meep_script(document)` | a Meep script of the same mesh, absorber thickness and time step | no | a cross-check against Meep |
| `rfx.interop.emit_cst_script(document)` | a Python script for CST Studio Suite 2026.0 that builds the model, runs it and exports Touchstone | no | a cross-check against CST |
| `rfx.interop.emit_hfss_script(document)` | a PyAEDT 1.4.0 script that builds and runs the model in an open AEDT 2026 R1 session | no | a cross-check against HFSS |
| `rfx.export_geometry_json(path, sim)` | a geometry index: the shape class and bounding box of each entry, scalar material values, and the design document | from its `design` entry | indexing a dataset; a quick review |
| `rfx.export_artifact_bundle(path, sim, result)` | a folder with `report.json`, `report.md`, the scene summary, the geometry index, the design document `design.json` and, on request, a field VTK file | from `design.json` | a record of one run: setup, versions, results |
| `rfx.export_geometry_sdf(sim, resolution=...)` | a NumPy array: the signed distance to the nearest shape boundary on a regular grid, negative inside | no | input to a geometry-conditioned neural network |

- The design document is provisional. Its shape codec is round-trip tested;
  the wider description and the external-solver emitters are still being
  built. `simulation_from_design` exports the rebuilt simulation again and
  compares it with the document, and a difference raises
  `UnsupportedDesignFeature` instead of returning a different model.
- A guide with an explicit boundary records `boundary.faces_declared: true`.
  On reload a full-aperture guide still refuses an absorbing side wall and
  names the face. A missing or false marker keeps the historical behavior.
  The writer omits a false marker. On the uniform mesh a zero-depth CPML side wall can then act as
  PEC. Rebuild from the original declaration if the distinction matters.
- For a model with six CPML faces, the same marker distinguishes an explicit
  `BoundarySpec.uniform("cpml")` from scalar `boundary="cpml"`. The scalar
  leaves the sides available for periodic wrapping by an open plane wave,
  even one added after import. An older unmarked all-CPML document uses
  the scalar interpretation.
- Compare an openEMS export with another model, or two meshes with each other,
  only with equal cells at the feed. An `add_port(..., extent=...)` without `radius`
  is one line of cell edges, in rfx and in openEMS, so its series inductance follows the
  cell: it changes by (μ₀h/2π)·ln(ratio of the cells) for a port of length h. That
  moves the depth of a matched dip and hardly the resonance. For a patch on a
  3.175 mm substrate, the export with 0.265 mm feed cells and a hand-built openEMS
  model with 0.600 mm cells agree in resonance within 0.12 %, but differ by up to
  5 dB at the bottom of the dip; with the formula's 0.52 nH taken out, by at most 1.4 dB. Declaring
  `radius` does not help here, because the openEMS export refuses it.
- The CST and HFSS scripts carry the model, not rfx's grid: each tool meshes on
  its own. The header of each script lists what that tool does differently, and a
  design with a part neither tool can take raises `UnsupportedDesignFeature`.
  One model has been run in both tools without an edit: a WR-90 guide with two
  metal fins and two waveguide ports, 8.2 to 12.4 GHz. Scripts with lumped or
  microstrip ports, metal sheets or open faces have not been run in either tool.
- `export_geometry_json`, `save_experiment_report` and
  `save_simulation_dataset` write the kind of every face as `boundary_faces`
  (a JSON object), as the run solves it: the side faces of an open plane wave
  read `periodic`, and the z faces of a 2-D model `invariant`. `boundary`
  beside it names the kind all faces share, or says `mixed`.
- `export_artifact_bundle` writes no `design.json` for a model that the design
  document cannot describe, such as one with a waveform of your own. `limitations`
  in `report.json` then names the reason.
- `export_geometry_json`, `save_experiment_report` and `save_simulation_dataset`
  also hold the design document as `design` (in the data set as JSON text in
  `input/design`). The bundle holds it under `scene` too, beside `design.json`.
  If the document cannot hold the model, `design_missing` gives the reason instead.
- The other entries of `export_geometry_json` keep bounding boxes only: a
  cylinder and a box with the same bounds look the same, and dispersive poles
  are dropped. Do not drive another solver from them.
- The artifact bundle is a review record, not a CAD export.
- `export_geometry_sdf` approximates the distance from the sampled shapes. A
  shape that covers no sample point raises `ValueError`; use a finer
  `resolution`.
  A shape that ends at a metal or magnetic wall has a face there. At an
  absorbing or periodic face it goes on, as in a run, and has none.
- To write a setup by hand, use YAML: `rfx.config.simulation_from_yaml(path)`
  builds a `Simulation` from a YAML file. rfx reads this format but does not
  write it.

## Limits

- **Frame times off by a factor of `interval`** → read `times_s` from
  `result.snapshot_axes`; don't assume frame k is step k.
- **Snapshots of full 3-D fields run out of memory** → record a slice
  (`slice_axis`, `slice_index`), fewer components or a larger `interval`.
- **FFT peaks don't match `find_resonances`** → the record hasn't decayed;
  run longer or use `find_resonances`.
- **Energy estimate looks low in a dielectric** → the estimate ignores
  `eps_r`; weight by the per-cell permittivity for a better number.
