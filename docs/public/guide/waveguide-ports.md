---
title: "Waveguide Ports"
description: "Get a rectangular waveguide S-matrix with compute_waveguide_s_matrix, choose its normalization, and handle junctions."
sidebar:
  order: 3
---

A waveguide port launches one TE or TM mode of a rectangular aperture and
splits the fields at its plane into incident and reflected mode amplitudes.
This page shows how to get a rectangular-guide S-matrix, which normalization
to pick, and how to handle junctions.

The port aperture defines the guide. A port that spans the whole domain
cross-section (no `y_range=` / `z_range=`, or ranges equal to it) uses the transverse domain faces as
the guide walls, so those faces must be PEC: declare the absorber on the port
axis only, for an x-directed guide `boundary={"x": "cpml", "y": "pec", "z": "pec"}`.
On a uniform mesh, passing `boundary="cpml"` for all faces is refused before
the first step. If you do not pass `boundary` at all, a uniform mesh solves the
guide's transverse faces as PEC and warns once; a graded mesh refuses until you
declare them. Ports need a 3-D simulation (`mode="3d"`, the default), and cannot
share a model with a lumped or wire port (driven or not, `excite=False`
included), a point source (`add_source`) or a TFSF source; `run()` and
`forward()` refuse that model on both meshes.

## A two-port S-matrix

Place two ports facing each other and call `compute_waveguide_s_matrix()`. It
drives each port in turn and assembles the full matrix.

```python
import jax.numpy as jnp
import numpy as np
from rfx import Simulation

# A 40 x 20 mm guide: TE10 cuts off at 3.75 GHz, the next mode at 7.5 GHz.
freqs = jnp.linspace(5e9, 6.5e9, 7)

sim = Simulation(freq_max=10e9, domain=(0.10, 0.04, 0.02),
                 boundary={"x": "cpml", "y": "pec", "z": "pec"},
                 cpml_layers=16, dx=0.002)
sim.add_waveguide_port(0.01, direction="+x", mode=(1, 0), mode_type="TE",
                       freqs=freqs, f0=6e9, name="left")
sim.add_waveguide_port(0.09, direction="-x", mode=(1, 0), mode_type="TE",
                       freqs=freqs, f0=6e9, name="right")

result = sim.compute_waveguide_s_matrix(num_periods=60, normalize="flux")
S = result.s_params            # (n_ports, n_ports, n_freqs), S[receiver, driven]
print(np.abs(S[1, 0]).round(3))   # |S21| of the empty guide: 1.0 across the band
```

<figure data-rfx="media">
  <img src="/rfx/guide/assets/waveguide-ports/structure.png" loading="lazy" alt="Long empty guide seen from above, with a port line across its width near each end and an absorber beyond each end." />
  <figcaption>Guide this code builds, cut at z = 9 mm. Blue: the two port planes, with their inward directions. The absorber lies only beyond the two ends. Thick lines are metal (PEC) walls. Dimensions are in millimeters.</figcaption>
</figure>

<figure data-rfx="media">
  <img src="/rfx/guide/assets/waveguide-ports/s21.png" loading="lazy" alt="Left: the phase of S21 from 5 to 6.5 GHz, rfx's points on the closed-form line. Right: the size of Ez across the guide, on a half sine that is zero at both walls." />
  <figcaption>Empty 40 × 20 mm guide between two ports 80 mm apart. (a) Phase of S21 over the TE10 value −βL. (b) Magnitude of Ez across the guide at 6 GHz over sin(πy/a). 2 mm cells. The code above prints only |S21|; these two curves were computed separately.</figcaption>
</figure>

The first argument is the port plane's coordinate along its normal axis, the
axis named by `direction` (`"+x"`, `"-x"`, `"+y"`, `"-y"`, and so on). By
default the aperture spans the whole domain cross-section; restrict it with
`y_range=` / `z_range=` (or `x_range=` for a y-normal port).

The 2 mm mesh is coarse, chosen so the example runs in seconds. rfx warns
that the 16-layer absorber is thinner than it recommends at 5 GHz (see
[Absorber depth](#absorber-depth)). Keep the measurement band inside the
single-mode range: preflight warns when `freqs` reach toward the next mode's
cutoff. Place the two ports as mirror images in the domain, as here, so both
see the same grid.

## Choosing `normalize`

| `normalize` | Runs | What it corrects | Use it for |
|---|---|---|---|
| `False` (default) | one per port | nothing | general use on a uniform mesh with one mode per port, gradients included; guides whose walls are drawn as metal inside the domain, as in a junction |
| `True` | two per port | the empty guide's own reflection at the driven port (subtracted from the driven port's diagonal entry), and device reflection leaking into the incident wave (taken from the reference run) | modal S with the empty guide's port reflection removed, when no gradient is needed. Refused for guide walls drawn inside the domain (use `False`) |
| `"flux"` | two per port | magnitude from Poynting flux, phase from the mode | general use where the guide walls are faces of the domain, below the second mode's cutoff (above it, \|S\| of a one-mode port holds the power of every mode: use `n_modes=2`, see [Several modes](#several-modes)). Guide walls drawn inside the domain need `port_reference_sims`, see [Junctions and interior walls](#junctions-and-interior-walls). Recommended on a graded mesh (`normalize=False` is refused there). Power and phase are both read at the reference plane, `ref_offset` cells inside the port |

`normalize=True` divides every entry by the incident wave of an empty-guide
reference run at the driven port, so reflection and transmission share the
declared planes. S21 keeps the one-way grid dispersion between the planes, as
with `normalize=False`. For an insertion ratio, divide S21 by S21 of the same
guide without the device, at the same planes. `normalize=True` cannot be
differentiated; `False` and `"flux"` can, also at an exact match such as an empty
guide.

With `normalize=False`, a passive strong reflector can read slightly above
|S| = 1. Every S-matrix is checked for a largest singular value above 1.01,
which any |S| above 1.01 also exceeds (see
[Probes and S-Parameters](/rfx/measure/s-parameters/)). The waveguide
calculator adds its own limits: with `normalize=False` it warns when any |S|
exceeds 1.5, or when the power of a column (the sum of |S|² over the receiving
ports for one driven port) exceeds 2.25; with `True` or `"flux"`, when any
|S| exceeds 1.05 or a column's power exceeds 1.1. A value above 1 is not
physics, even below 1.01 where no warning fires. Do not report that number:
lengthen the record, refine the mesh, or switch to `"flux"` where the guide walls
are faces of the domain.

rfx also checks every result for reciprocity and warns when an entry of S differs
from its mirror entry (S21 from S12) by more than 0.011 of the largest |S| at that frequency. These warnings almost always
mean the extraction is wrong, not the physics.

## A single port with `run()`

A plain `run()` with one waveguide port gives per-port values in
`result.waveguide_sparams`. Use them as a quick diagnostic. They are not the
driven-in-turn matrix. In `res.waveguide_sparams[name]`, `s11` is the
reflection at the port's reference plane; `s21` is the port's own lead-in
propagation factor, the forward wave at its probe plane over the forward wave
at its reference plane. It is not transmission between ports, which comes from
`compute_waveguide_s_matrix()`.

```python
single = Simulation(freq_max=10e9, domain=(0.12, 0.04, 0.02),
                    boundary={"x": "cpml", "y": "pec", "z": "pec"},
                    cpml_layers=10, dx=0.002)
single.add_waveguide_port(0.01, mode=(1, 0), freqs=freqs, f0=6e9, name="input")

res = single.run(n_steps=2000)
sp = res.waveguide_sparams["input"]      # sp.freqs, sp.s11, sp.s21
```

## Reference planes

Fields are sampled on grid planes, so rfx snaps each port's planes to the
nearest one and reports where they landed. You choose where S is reported:

```python
cal = Simulation(freq_max=10e9, domain=(0.12, 0.04, 0.02),
                 boundary={"x": "cpml", "y": "pec", "z": "pec"},
                 cpml_layers=10, dx=0.002)

# Report at the snapped measurement planes (without a preset, S sits at the port plane).
cal.add_waveguide_port(0.01, calibration_preset="measured", name="a")
# S11 at the source plane, S21 from source to probe plane.
cal.add_waveguide_port(0.01, calibration_preset="source_to_probe", name="b")
# Explicit planes, in metres along the port normal, with de-embedding.
cal.add_waveguide_port(0.01, reference_plane=0.012, probe_plane=0.034, name="c")
```

Three ports on one plane is only to show the options; a real model uses one.
The result's `reference_planes` and each port's `measured_reference_plane`
give the planes actually used.

## More port layouts

Ports can face along any axis, and several can share one boundary:

```python
# A y-directed guide.
ydir = Simulation(freq_max=10e9, domain=(0.04, 0.12, 0.02),
                  boundary={"x": "pec", "y": "cpml", "z": "pec"},
                  cpml_layers=10, dx=0.002)
ydir.add_waveguide_port(0.01, direction="+y", name="bottom")
ydir.add_waveguide_port(0.09, direction="-y", name="top")

# Two parallel guides entering through the same x face.
from rfx import Box

pair = Simulation(freq_max=10e9, domain=(0.12, 0.10, 0.02),
                  boundary={"x": "cpml", "y": "pec", "z": "pec"},
                  cpml_layers=10, dx=0.002)
pair.add(Box((0.0, 0.04, 0.0), (0.12, 0.06, 0.02)), material="pec")
pair.add_waveguide_port(0.01, y_range=(0.0, 0.04), direction="+x", name="lo")
pair.add_waveguide_port(0.01, y_range=(0.06, 0.10), direction="+x", name="hi")
```

The metal between these two guides is drawn inside the domain, so compute their S
with `normalize=False`; see [Junctions and interior walls](#junctions-and-interior-walls).

### Several modes

`n_modes > 1` records several modes per port. Multimode results are assembled
outside the differentiable path.

With `"flux"`, a port with one mode counts the power of every mode that travels as
its own. rfx then warns and names the `n_modes` that gives S of the port's own mode
apart from the others. Modes count from the lowest cutoff up, so for TE10 it is
`n_modes=2`. Ask for more only if you need S of the higher modes too. In a
23 × 10 mm guide at 18 GHz, where five modes travel, |S11| of two dielectric blocks
was the same with two modes, with five, and with one mode and `normalize=False`, to
within 0.002 after 10,000 steps.

With five modes that guide's ports also record TM modes. rfx stops with
`incident table did not converge` when the source spectrum reaches the cutoff of a
recorded TM mode, 16.3 GHz here. Use fewer modes, or a narrower source above
the cutoff.

## Junctions and interior walls

The reference run of `True` and `"flux"` is an empty guide whose walls are the
faces of the domain. It leaves out all metal that you draw. That is right for a
device between the ports, such as an iris, a post or a septum, in a guide whose
walls are domain faces.

It is wrong when the drawn metal is a wall of the guide at a port, as in a
T-junction, a branch or two guides side by side. The reference then has no such
wall, so rfx refuses `True` and `"flux"` there. Two settings are right for drawn
guide walls:

- `normalize=False`, which uses no reference;
- `normalize="flux"` with one reference simulation per port
  (`port_reference_sims`), where the guides at the ports have one width.

Both need a uniform mesh.

```python
from rfx import Box

port_kwargs = dict(mode=(1, 0), mode_type="TE", f0=6e9,
                   freqs=jnp.linspace(4.5e9, 6.5e9, 4),
                   z_range=(0.0, 0.02), ref_offset=3, probe_offset=15)


def three_port(walls):
    """Same domain, mesh and ports each time; only the PEC walls change."""
    s = Simulation(freq_max=10e9, domain=(0.12, 0.12, 0.02),
                   boundary={"x": "cpml", "y": "cpml", "z": "pec"},
                   cpml_layers=10, dx=0.002)
    for lo, hi in walls:
        s.add(Box(lo, hi), material="pec")
    s.add_waveguide_port(0.01, y_range=(0.04, 0.08), direction="+x",
                         name="left", **port_kwargs)
    s.add_waveguide_port(0.11, y_range=(0.04, 0.08), direction="-x",
                         name="right", **port_kwargs)
    s.add_waveguide_port(0.11, x_range=(0.04, 0.08), direction="-y",
                         name="top", **port_kwargs)
    return s


tee_walls = [((0.0, 0.0, 0.0), (0.12, 0.04, 0.02)),
             ((0.0, 0.08, 0.0), (0.04, 0.12, 0.02)),
             ((0.08, 0.08, 0.0), (0.12, 0.12, 0.02))]

tee = three_port(tee_walls)
junction = tee.compute_waveguide_s_matrix(num_periods=60, normalize=False)
```

**A junction needs a longer record than a straight guide.** At 60 periods the power
leaving this T is within 0.2 % of the power entering it, and 100 periods move no
|S| by more than 0.005. At 20 periods it reads 0.24 to 2.3 times the power that
enters. rfx may call the settling check `undetermined` here at 60 and at 100
periods alike, so judge by comparing with a longer record, as here.

For `"flux"`, each reference is the straight continuation of that port's guide,
with no junction. Every port runs on each reference model. A port that the straight
guide would bury in its wall needs a closed air pocket there, because a port inside
a PEC block is refused.

```python
# The main guide runs straight; a 4 mm wall closes the top arm into a pocket.
horizontal = tee_walls + [((0.04, 0.08, 0.0), (0.08, 0.084, 0.02))]
# The top arm runs straight; 4 mm walls close the left and right arms into pockets.
vertical = [((0.0, 0.0, 0.0), (0.04, 0.04, 0.02)),
            ((0.0, 0.08, 0.0), (0.04, 0.12, 0.02)),
            ((0.036, 0.04, 0.0), (0.04, 0.08, 0.02)),
            ((0.08, 0.0, 0.0), (0.12, 0.04, 0.02)),
            ((0.08, 0.08, 0.0), (0.12, 0.12, 0.02)),
            ((0.08, 0.04, 0.0), (0.084, 0.08, 0.02))]

with_references = tee.compute_waveguide_s_matrix(
    num_periods=60, normalize="flux",
    port_reference_sims=[three_port(horizontal), three_port(horizontal),
                         three_port(vertical)])
```

Both settings give the same |S| here within 0.004. With references, rfx warns that the
reference planes, 24 to 26 mm from the junction, are closer than its minimum of 28 mm; it recommends 47 mm.

For your own junction, first lengthen the record until S stops moving. Then refine
the mesh, keep at least 8 graded absorber cells on each port's axis, and move the
reference planes away from the junction until S does not depend on them.

The walls here are PEC volumes, so the guide width the solver sees is the
width you drew. See
[How conductors land on the lattice](/rfx/model/conductors/#how-conductors-land-on-the-lattice).

## Absorber depth

A waveguide port's absorber must swallow the guided wave. rfx warns when the
absorber on a port's axis has fewer than 8 graded cells. For one TE10 mode in
WR-90 from 7 to 12 GHz, empty and filled with εr 2.598, on meshes of at least
10.3 cells per wavelength in the guide's medium, 8 cells kept the absorber's
reflection below −48 dB; 6 cells gave −31.6 to −47.7 dB. A depth counted in
guide wavelengths did not carry from one mesh to another. The measured f/fc
range is each fill's own (1.07-1.83 empty, 1.72-2.95 filled). Outside it, for
another fill, closer to cutoff, for higher modes or on a coarser mesh the depth
is not measured, and the warning says so. End every guide at a port rather than running it into the
absorber.

## Gradients and memory

`compute_waveguide_s_matrix` accepts `eps_override=` / `sigma_override=` for
differentiation with `normalize=False` or `"flux"`, single-mode only. On a
graded mesh, `normalize="flux"` also differentiates S with respect to the widths
of a declared window of x cells, `nominal_profiles={"x": NominalProfile(cells,
traced_cells=(i0, i1))}`: the window's cells grow and the air cells after it
shrink by the same total, so both port planes stay fixed. Pin the time step
with `dt=` and `dt_min_cell=`. This calculator refuses traced y or z widths,
a window touching a port's planes or the absorber, and any change in the
window's total width. For long runs under `jax.grad`, `checkpoint_segments=K`
trades compute for memory. On a uniform mesh `K` must divide the number of
time steps exactly. On a graded mesh it is a target segment count.

### Moving a guide across the mesh

To differentiate a reflection with respect to transverse position, use
`forward(n_steps=...)` on a graded mesh with one device and read
`result.waveguide_sparams[name].s11`. Use `run()` with concrete widths for
the reference reflection and its energy check. To move a z-normal
guide along y, declare `nominal_profiles={"y": NominalProfile(cells,
traced_cells=((i0, i1), (j0, j1)))}` with `NominalProfile` from `rfx.model`.
The half-open ranges count interior cells before padding. In `dy_profile`, add
`d / (i1 - i0)` to each width in the first range and subtract
`d / (j1 - j0)` from each width in the second. Differentiate with respect
to the displacement `d` in metres. The solver checks the combined width at
the evaluation point. Your two width changes must also cancel in the tangent.

Use one traced axis transverse to every guide. The two windows must straddle
every aperture, leaving at least one fixed cell between each aperture edge
and its window. Keep the first and last interior cells fixed. Pin the walls
with `add_pinned_sheet` so they move with the aperture. Other features on
the moving nodes will move too. Keep the load interfaces outside that region
to isolate feed motion.

Pin the step with `dt=` and `dt_min_cell=` and use a fixed record length.
Set the nominal widths to the current profile at each operating point.
A move that keeps every body and port on its nodes runs without that. One that puts a port or a body on other
nodes is refused; a thin metal sheet or wire follows its nodes.
Keep port coordinates concrete and check that the snapped aperture nodes
stay the same. Compare the derivative with a longer record before using it.
The [support matrix](https://github.com/bk-squared/rfx/blob/main/docs/guides/support_matrix.md) reports the measured WR340 errors.

## Limits

- **Every aperture edge needs a conductor on both meshes.** A bare edge is
  refused before a solve or a multi-device hand-off. Draw PEC walls at the
  aperture edges, or make the domain cross-section equal to the aperture and
  declare its transverse faces PEC. A PEC face farther from an edge does not
  close that edge.
- **Tested scope**: single-mode magnitude of straight rectangular guides on a
  uniform mesh, with and without a device in the guide (a WR-90 guide empty,
  shorted and with a dielectric slab, on three meshes; an inductive iris
  against mode matching). Phase is checked on fewer cases than magnitude.
  Junctions (branches, T-junctions, septa) are checked less: the T above, on
  one mesh, does not validate junctions in general.
- **Ports with different cross-sections** are tested on one step of the guide
  width (24 to 18 mm, 9.5 to 12 GHz) with `normalize=False`: S21 equals S12 and
  each column carries the power 1, both within 1 %. S between two modes that
  differ in type, cutoff or medium is the power-wave ratio
  `(b_i / a_j)·√(Z_j / Z_i)`. `normalize=True` and `"flux"` refuse unequal media.
  A step whose walls are drawn is refused with `True` and `"flux"`, and no
  `port_reference_sims` can be built for it.
- **Graded meshes** refuse `normalize=False`; use `"flux"` (or `True`). A guide
  whose walls are drawn inside the domain is therefore refused by
  `compute_waveguide_s_matrix` there in every setting; use a uniform mesh for its
  S-matrix. `run()` and `forward()` still give the reflection of a single port.
  Graded-mesh waveguide results outside the published WR-90 comparisons are experimental.
- **`port_reference_sims`** needs `normalize="flux"`, single-mode ports, a
  uniform mesh and no material override. Each reference's port sections are
  admitted as on a direct entry: a port inside a PEC block is refused (give it a
  closed air pocket instead), and so is a dispersive material or a
  surface-impedance sheet.
- Full scope, with the comparisons behind it, is in the
  [S-parameter section of the support matrix](https://github.com/bk-squared/rfx/blob/main/docs/guides/support_matrix.md#s-parameters).
