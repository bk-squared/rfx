# X-Band Inset-Fed Patch — Four-Solver Cross-Validation (rfx / openEMS / Palace / CST)

This document is the complete, self-contained record of the four-solver patch
cross-validation summarized in Sec. III-A of the T-MTT paper *"rfx: An
End-to-End Differentiable 3-D FDTD Simulator for RF and Microwave
Engineering"* (Fig. 2 and the X-band rows of Table II there). The paper keeps
only the conclusions; this record gives what each solver was set up with and
what it found.

> **rfx re-measured, December 2026.** The rfx rows below, except the one
> marked December 2026, were computed with rfx as of July 2026. rfx's
> sheet-conductor model has changed since, so those rows are a dated record.
> On the shielded tier, current rfx gives the fundamental at 9.2668, 9.2758
> and 9.2785 GHz on meshes with 4, 6 and 8 cells across the substrate (cells
> up to 197, 131 and 98 µm). Each mesh has a node 0.35 of a cell inside every
> free metal edge (`rfx.mesh_edges.edge_aware_profiles`), so the sheets'
> effective edges lie close to the drawn edges and the three meshes solve
> nearly the same board. The values rise monotonically as the step shrinks,
> by 9.0 and then 2.6 MHz: an observed order of 2.5 with the largest cell as
> the step (2.4 to 3.3 with the smallest cell along x, y or z), at or above
> the scheme's second order, extrapolating to 9.281 GHz (9.2807 to 9.2813 GHz
> over those step measures). The finest mesh is 0.1 % above
> Palace's finest (December 2026, Section 3), 0.9 % above openEMS and 0.6 %
> above CST; extrapolated, rfx and Palace differ by 0.03 %.
> The second mode reads 10.799, 10.800 and 10.801 GHz, beside the lower of
> Palace's 10.800 and 10.817 GHz and within 0.02 % of openEMS. It is weakly
> excited and not cleanly identified (a fitted Q of about 500 in a lossless
> box), and it may be the pair Palace finds 17 MHz apart, which this census
> cannot report as two modes because it merges poles closer than 0.2 %
> (about 22 MHz); this agreement is diagnostic. Script:
> `validation/crossval/patch_xband/rfx_tier1_shielded.py`. The radiating
> (Tier-2) rfx rows have not been re-measured.

Campaigns: 2026-07-04 → 2026-07-07 (rfx / openEMS / Palace), 2026-07-12 (CST,
run independently within REMI Lab from the dimensional specification below,
without access to the other solvers' setups).

## 1. Geometry (all dimensions mm)

![Geometry and port models of the cross-validation patch (dimensions in mm). Panel (b) marks the two feed models exercised in the Tier-2 port swap (§4): the guided waveguide/MSL port at the board edge and the lumped V-I discrete port across the substrate gap.](figures/patch_xband_geometry_ports.png)

Substrate: Rogers **RO4003C**, thickness **h = 0.787** (31 mil), nominal
εr = 3.38, tan δ ≈ 0.0027 @ 10 GHz. 1-oz (35 µm) copper both sides; the
entire bottom face is ground (no etching).

Top metal (single layer):

| Parameter | Value | Note |
|---|---|---|
| Patch length L (resonant, x) | **8.595** | feed direction |
| Patch width W (y) | **10.129** | |
| 50-Ω feed-line width w | **1.80** | |
| Inset depth d | **2.40** | feed line penetrates into the patch |
| Notch gap g | **0.90** (each side) | etched slots flanking the feed line |
| Feed-line length | ≥ 12 (board edge → patch) | straight run |
| Board size | ≥ 31 × 31 (35 × 35 recommended) | ≥ 10 clearance around the patch |

## 2. Two-tier protocol

The study deliberately separates **geometry fidelity** from **feed modeling**:

- **Tier 1 — shielded eigenmode.** The identical structure enclosed in an
  all-PEC box, x 30.595 × y 30.129 × z 10.787 mm (ground = bottom face; the
  feed line shorted to the x = 0 wall). No ports, no absorbing boundaries —
  a check of geometry and material across solvers, apart from Palace's loss
  tangent of 0.001.
- **Tier 2 — radiating |S11|.** Open boundaries, each solver's native feed
  model. Because feed models differ, Tier-2 comparisons are made **within a
  common feed type** (see §4).

## 3. Tier-1 results — shielded fundamental resonance

| Solver | Method | f0 (GHz) | 2nd mode (GHz) |
|---|---|---|---|
| rfx | FDTD + harmonic inversion (Harminv) | 9.131 | 10.764 |
| openEMS | FDTD ring-down | 9.194 | 10.799 |
| Palace, wall open under the feed's end (see below) | FEM eigenmode | 9.199 | 10.797 / 10.806 |
| CST | eigenmode solver | 9.221 | 10.777 |
| rfx, December 2026 (98 µm, edge-offset mesh) | FDTD + matrix pencil | 9.278 | 10.801 |
| Palace, December 2026 (box closed, 0.0625 mm at the metal edges) | FEM eigenmode | 9.269 | 10.800 / 10.817 |

**Correction, December 2026: July's Palace box was not closed.** The face under
the feed's end (1.80 × 0.787 mm, attribute 5 of the mesh) was missing from the
metal list, and Palace treats an outer face without a condition as a perfect
magnetic wall. With the same mesh and Palace 0.16.0, the open wall gives 9.200 GHz
again and the closed wall 9.229 GHz: the opening lowered the resonance by 29 MHz
(0.3 %). With the box closed, finer elements at the metal edges raise it further:

| Element size at the metal edges | Tetrahedra | f0 (GHz) | Change |
|---|---|---|---|
| 0.25 mm (July's mesh) | 53,580 | 9.2288 | |
| 0.125 mm | 118,301 | 9.2555 | +26.7 MHz |
| 0.0625 mm | 252,237 | 9.2691 | +13.6 MHz |

The change halves with the element size, as the field singularity at a thin
metal edge predicts, and extrapolates to 9.283 GHz. Halving the elements
elsewhere at 0.125 mm moves the value by 0.4 MHz.

**Four-solver spread.** July 2026 rows as first published: 1.0 %. With July's
Palace value replaced by the closed box on the same mesh (9.229 GHz): 1.1 %.
With the December rows of rfx and Palace: 0.9 %, from openEMS at 9.194 GHz to
rfx at 9.278 GHz. This last figure sets two refined values beside July's openEMS and
CST values, which are not shown to be converged, so the spread of four converged
solvers is not known. rfx and Palace, both refined, agree within 0.1 %.

**Known systematic residuals.** CST's value was still rising by about 0.6 % per
mesh pass at pass 5, so its converged value lies above 9.221 GHz. CST alone
modeled the metal at its physical t = 35 µm; the others use sheet or one-cell
metal.

**Lower modes.** Two of July's rfx lines, 6.627 and 6.791 GHz, are real modes:
CST finds them at 6.73 and 6.81 GHz. The lowest mode was not compared then; rfx
gives 6.13 GHz for it. July's CST value for it, 6.45 GHz, has not been reproduced,
and its project file is not kept. Palace was asked for modes near 8 GHz and above
only.

## 4. Tier-2 results — radiating |S11|

| Solver / feed model | Feed type | Dip (GHz) | Depth (dB) |
|---|---|---|---|
| rfx, MSL port (dx = 197 µm) | guided | 9.250 | −7.0 |
| openEMS, MSL port | guided | 9.2625 | −9.5 |
| CST, waveguide port (t = 35 µm, tan δ = 0.0027) | guided | 9.33 | −12.1 |
| CST, discrete port (same model, port swapped) | lumped | 9.12 | −20.2 |
| Palace, lumped port (driven) | lumped | 9.05* | −13.0* |

**Headline finding — feed-model dominance.** The responses cluster by *feed
model*, not by solver: the guided-feed models agree at 9.25–9.33 GHz with a
mean absolute |S11| deviation of 0.5–0.9 dB between curves over 8–11.5 GHz,
while a **controlled port swap within CST alone** — geometry, mesh, and
boundaries identical — moves the dip 210 MHz lower and 8 dB deeper. The feed
model, not the field solver, is the dominant residual between packages, and
dip depth is comparable only within a common feed type (depths are further
non-comparable across solvers wherever loss models differ).

\* **Palace-driven caveat.** Excluded from radiating-tier comparisons (and from
the paper's Fig. 2) for a **configuration** reason that is clean: its record was
produced with a pre-correction `LossTan = 1e-3` setting. Palace corroborates the
study at the shielded tier, where the same mesh's eigenmode, with the box closed, is
9.229 GHz (Section 3).

The Palace run also used a tight (~10 mm) radiation box with a first-order absorbing
boundary, and an earlier reading of this campaign made that the explanation for
its low dip. **The CST port swap demoted it**: the same downshift-and-deepen is
produced inside CST alone by changing only the feed model, so the ABC is at most
a secondary term, not the cause. The exclusion stands on the loss-model setting;
do not cite the ABC as the reason.

**Excluded rfx run.** An rfx dx = 98.5 µm refinement run exists but shows
max\|S11\| = 1.3579 — an unresolved fine-mesh passivity violation. Recorded, not
hidden, and must not be used in comparisons.

## 5. Data and reproduction

- **Campaign scripts and raw results** of rfx, openEMS and Palace (July 2026) are on
  the branch [`research/calibration-inverse`](https://github.com/bk-squared/rfx/tree/research/calibration-inverse/scripts/research/calibration/crossval),
  with the commands in its `REPRODUCE.md`. The CST result files are not included there.
- **The current rfx Tier-1 numbers** reproduce from
  `validation/crossval/patch_xband/rfx_tier1_shielded.py`.
- **Figure-source copies** used by the paper's Fig. 2 ship with the paper's
  figure script (`figures/generate_patch4solver_figure.py` +
  `figures/data/patch4solver/` in the paper repository).
- CST runs: CST Studio Suite (FIT time-domain for S11; eigenmode solver for
  Tier 1), performed in REMI Lab, 2026-07-12.
- **Not measured.** The comparison is between solvers only: no measurement of
  this board is available. A measured |S11| would belong with the guided-feed
  results (an SMA end-launch is a physically guided feed).

## 6. Documented limits (do not un-learn)

1. The patch |S11| **dip frequency is mesh-limited and an unstable argmin** —
   never use it as a pass/fail gate; gate on band-integrated curves or
   recovered material parameters.
2. **Dip depth is not comparable across feed models or loss models** (see §4).
3. The shielded tier is the only solver-pure comparison; every radiating
   number carries its feed model with it.
