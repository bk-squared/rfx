# rfx Examples

The [machine-readable index](index.json) lists builders and output files.

## Start here — the learning path

New to rfx? Run these in order; each teaches one decision a real design needs.

| Step | Script | You learn |
| --- | --- | --- |
| 1 | `quickstart/hello_world.py` | install check, the minimal Simulation -> run -> probe loop |
| 2 | `tutorials/boundary_spec_demo.py` | choosing boundaries: CPML=open, PEC=closed (never mix roles), PMC symmetry, periodic cells — and the rule that a boundary is not a body: metal drawn inside the domain is a sheet (foil), a volume (a plate) or a wire |
| 3 | `tutorials/slab_rt_flux_monitor.py` | R(f)/T(f) the right way: `add_flux_monitor` + two-run reference (why probe-FFT lies) |
| 4 | `tutorials/nonuniform_patch_demo.py` | graded z-mesh for thin substrates + verifying where your layers actually landed; the fine band carries the substrate only, because the foils are sheets |
| 5 | `tutorials/materials_and_dispersion.py` | library + custom materials, why loss matters (the infinite-Q trap), Debye/Lorentz dispersion |
| 6 | `tutorials/run_control_and_fields.py` | `n_steps` vs `num_periods` vs `until_decay`, reading the truncation warning, extracting field slices |
| 7 | `tutorials/ports_and_sparams_101.py` | which port for which structure (all five), S11 basics, real-world pitfalls |
| 8 | `tutorials/resonance_harminv.py` | ring-down resonance extraction, picking modes by physics (not loudness), record-length vs resolution |
| 9 | `tutorials/antenna_farfield_pattern.py` | far-field boxes done right (half-wavelength rule), directivity vs the textbook dipole; writes an E-plane CSV to its output directory |
| 10 | `tutorials/patch_antenna_demo.py` | a real antenna end to end: mesh-registered stack with the ground and patch declared as sheets, picking the radiating mode by its far field (not loudness), settling witness, error budget vs openEMS |
| 11 | `tutorials/rcs_scattering.py` | radar cross-section with incident-reference subtraction |
| 12 | `inverse_design/differentiable_s11_design.py` | end-to-end `jax.grad` through the public `compute_waveguide_s_matrix`, cross-checked against central finite differences |
| 13 | `tutorials/artifact_report_demo.py` | exporting a shareable scene/mesh/report bundle |

`tutorials/cad_mesh_import_demo.py` exposes `build_simulation()` for CAD import
with `MeshShape` (requires the CAD extra).

`config/microstrip_thru.yaml` shows the declarative YAML front-end for the same
Simulation API, including the `thin_conductors:` block that declares a sheet
(the YAML spelling of `add_thin_conductor`).

Other examples in `inverse_design/`:

- `inverse_design/field_observable_shielding.py` pools leaked-field monitors for a shielding objective.
- `inverse_design/multilayer_ar_coating.py` optimizes a dielectric matching stack against a transfer-matrix reference.
- `inverse_design/pareto_front_sweep.py` compares a material sweep with Pareto and epsilon-constraint selection.
- `inverse_design/progressive_demo.py` demonstrates optimization over successive mesh resolutions.

`visualization/README.md` describes field movies; `crossval/README.md` redirects to solver tests.

Every conductor in this repository is declared as exactly one of three things,
and the declaration — not the mesh — decides which: a **sheet** for foil
(`add_thin_conductor`, one node plane, no cell), a **volume** for a plate, iris
or post (`add(..., material="pec")`, walls on both drawn faces, interior
shorted), or a **wire** for a filament. `tutorials/boundary_spec_demo.py` (step
2) teaches the choice with two worked contrasts.

Read the preflight output every time. Its advisories name conditions that
invalidate a result: lossless-dielectric Q traps, graded-mesh rasterization
errors, incomplete ring-down.


---

## Validation scripts

Solver checks are under `tests/crossval/`; they are not tutorials. Start
with the learning path above. Use `validation/README.md` when you need to
reproduce a comparison with an analytic result or another solver.
