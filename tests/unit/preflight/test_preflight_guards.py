"""Preflight — configuration guards and thresholds: physics-based mesh
thresholds, false-positive refinements, structured records + setup guards,
TFSF + lumped RLC.

One file per preflight stage (tier 3b of the 2026-09 test-corpus
reorganisation).
This file replaces three entries of the ``guards-and-preflight`` PR lane
(``.github/workflows/pr-tests.yml``). Sections, each formerly its own file:

1. **Issue #37: thresholds must be physics-based, not cell-count** — was
   ``test_preflight_physics_thresholds.py``. Validated configurations (e.g.
   the former cv05 patch case) must produce no false under-resolved warnings; only
   genuine under-resolution warns (thin PEC sheet silent, partial PEC
   volume warns, dielectric cells-per-lambda_eff thresholds 15 / 20 when
   S-parameter extraction is active, NU dispatch of
   ``compute_waveguide_s_matrix``, waveguide-port evanescent margin on the
   REALIZED guide, #738).
2. **False-positive refinements (2026-05-06)** — was
   ``test_preflight_false_positives.py``. The Y2 MSL stub-notch demo exposed
   three checks firing on canonical transmission-line geometry: FP1 the
   PEC-volume warning on thin microstrip strips, FP3 the CPML-extension
   warning on full-domain substrates (issue #61), FP4 the inside-PEC warning
   on H-component probes at a 1-cell trace centre. Both halves of each
   refinement are pinned (the FP case goes silent, the original footgun
   still warns), plus the R2-STOP lock on ``pec_boundary_open`` (NTFF is
   the sole radiation-intent signal; valid closed structures must stay
   silent).
3. **Tier-2 structured preflight records + two setup guards** — was
   ``test_preflight_structured_and_guards.py``: (a) ``preflight()`` returns
   ``PreflightIssue`` (a str subclass carrying ``.severity`` / ``.code``) in
   a ``PreflightReport`` list with the canonical report API, codes set at
   the check site; (b) conformal-PEC + fine dx (<=2mm) surfaces at setup;
   (c) all-lossless dielectric in an open domain warns of the artificial-Q
   trap; plus the Phase A meta-coverage (every emitted issue coded),
   strict aggregate raise, ``raise_for_failure``, validator crashes
   propagate, run() advisory tier vs forward() error tier, the issue #166
   2D collapsed-z and unit-adaptive formatting locks.
4. **TFSF plane-wave + lumped RLC** — was ``test_preflight_tfsf_lumped.py``,
   the guard of an advisory that called the pairing unstable. #1163 deleted
   the advisory with the series-RLC edge coupling that made it diverge; the
   section now checks, on the same fixture, that the pairing decays.

Every assertion, tolerance, fixture value and parametrisation of the
absorbed files is kept verbatim (the identical ``_issues`` / ``_has`` /
``_codes`` helpers are defined once).
The domain lengths written as 23*dx_coarse, 10*dx_coarse, 11*1e-3 and 14 * (299792458.0 / 10e9 / 20.0) are whole numbers of cells, so their solved lengths equal their declared lengths.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from rfx import Simulation, Box
from rfx.api._preflight import (
    _PreflightMixin,
    PreflightErrorWarning,
    PreflightIssue,
    PreflightReport,
)



def _issues(sim):
    return sim.preflight()


def _has(issues, substring):
    return any(substring in i for i in issues)


def test_one_cell_pec_box_is_a_slab_not_under_resolved():
    """1-cell PEC on dx=0.5mm: no 'volume under-resolved' warning (a 1-2
    cell slab is realized as drawn, #931 §1.2) — what fires instead is
    ``pec_box_one_cell``, which says it is a slab with walls on both faces
    and names the sheet declaration for a foil."""
    sim = Simulation(freq_max=10e9, domain=(0.01, 0.01, 0.01), dx=0.5e-3,
                     cpml_layers=4)
    sim.add_source((0.005, 0.005, 0.002), "ez")
    sim.add_probe((0.005, 0.005, 0.005), "ez")
    sim.add(Box((0.003, 0.003, 0.005), (0.007, 0.007, 0.0055)), material="pec")
    issues = _issues(sim)
    assert not _has(issues, "volume under-resolved"), (
        f"1-cell PEC should not trigger a volume under-resolved warning; "
        f"issues: {issues!r}"
    )
    assert any(getattr(i, "code", None) == "pec_box_one_cell" for i in issues), (
        f"1-cell PEC Box must be reported as a one-cell slab; issues: {issues!r}"
    )


def test_zero_thickness_pec_box_is_a_sheet_and_draws_no_thickness_advice():
    """A zero-thickness PEC Box IS the sheet declaration (#931 §1.5): the
    mesh-quality check must not tell the user to give it a cell of
    thickness (that would turn a foil into a two-wall slab)."""
    sim = Simulation(freq_max=10e9, domain=(0.01, 0.01, 0.01), dx=0.5e-3,
                     cpml_layers=4)
    sim.add_source((0.005, 0.005, 0.002), "ez")
    sim.add(Box(((6 - .35) * .5e-3, (6 - .35) * .5e-3, 0.005),
                ((14 + .35) * .5e-3, (14 + .35) * .5e-3, 0.005)), material="pec")
    from tests._realized_geometry import realized, node_index

    issues = _issues(sim)
    assert not issues.by_code("mesh_resolution"), issues
    assert not issues.by_code("sheet_plane_realized"), issues
    rz = realized(sim)
    assert rz.sheet_planes == {2: [node_index(rz.grid, 2, 0.005)]}
    assert not np.any(rz.pec_mask)
    mx, my, mz = rz.edge_masks
    assert np.any(mx) and np.any(my)
    assert not np.any(mz), "a sheet must leave normal E live"


def test_sub_cell_pec_box_advisory_documents_the_refusal():
    """A 0.2 mm PEC Box on a 0.5 mm cell: the mesh-resolution advisory
    names the §1.5 rule (a Box is a volume; declare a sheet) instead of
    the pre-#931 'modelled as a one-cell surface' story, and the
    realization finding is the ERROR that run() will raise."""
    sim = Simulation(freq_max=10e9, domain=(0.01, 0.01, 0.01), dx=0.5e-3,
                     cpml_layers=4)
    sim.add_source((0.005, 0.005, 0.002), "ez")
    sim.add(Box((0.003, 0.003, 0.005), (0.007, 0.007, 0.0052)), material="pec")
    issues = _issues(sim)
    assert _has(issues, "declare a SHEET"), issues
    assert not _has(issues, "would not change it"), issues
    assert any(getattr(i, "code", None) == "pec_box_subcell" for i in issues)


def test_partial_pec_volume_warns():
    """3-cell PEC extent is the partial-volume case — should warn."""
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3,
                     cpml_layers=4)
    sim.add_source((0.01, 0.01, 0.002), "ez")
    sim.add(Box((0.005, 0.005, 0.005), (0.010, 0.010, 0.008)),
            material="pec")
    issues = _issues(sim)
    assert _has(issues, "PEC volume"), (
        f"3-cell PEC volume should warn; issues: {issues!r}"
    )


def test_fine_dielectric_is_silent():
    """Dielectric with ≥10 cells per λ_eff should not warn."""
    sim = Simulation(freq_max=2.4e9, domain=(0.08, 0.08, 0.04), dx=1e-3,
                     cpml_layers=4)
    sim.add_material("fr4", eps_r=4.3)
    assert np.isclose(299792458.0 / (sim._freq_max * np.sqrt(sim._resolve_material("fr4").eps_r) * sim._dx), 60, rtol=.01), "The substrate has approximately 60 cells per effective wavelength."
    sim.add(Box((0.010, 0.010, 0.012),
                (0.070, 0.070, 0.0135)), material="fr4")
    sim.add_source((0.04, 0.04, 0.013), "ez")
    issues = _issues(sim)
    assert not _has(issues, "cells per λ_eff"), (
        f"FR4 at 2.4 GHz with dx=1mm should be silent; issues: {issues!r}"
    )


def test_coarse_dielectric_warns():
    """Dielectric with dx near λ_eff should warn."""
    sim = Simulation(freq_max=30e9, domain=(0.02, 0.02, 0.02), dx=2e-3,
                     cpml_layers=4)
    sim.add_material("fr4", eps_r=4.3)
    sim.add(Box((0.005, 0.005, 0.005), (0.015, 0.015, 0.015)),
            material="fr4")
    sim.add_source((0.010, 0.010, 0.003), "ez")
    issues = _issues(sim)
    assert _has(issues, "cells per λ_eff"), (
        f"Coarse FR4 should warn; issues: {issues!r}"
    )


def test_dielectric_near_old_threshold_now_warns():
    """~12 cells/λ_eff — above old threshold (10) but below new (15).

    rfx's Yee update without subpixel smoothing degrades to 1st-order
    at ε discontinuities (Meep ships subpixel ON to stay 2nd-order).
    The pre-2026-04-24 threshold of 10 cells/λ_eff was borrowed from
    subpixel-smoothed codes and is too loose for raw Yee. Raised to 15.
    """
    sim = Simulation(freq_max=17.5e9, domain=(0.04, 0.02, 0.02), dx=1e-3,
                     cpml_layers=4)
    sim.add_material("eps2", eps_r=2.0)
    sim.add(Box((0.010, 0.005, 0.005), (0.030, 0.015, 0.015)),
            material="eps2")
    sim.add_source((0.020, 0.010, 0.005), "ez")
    issues = _issues(sim)
    assert _has(issues, "cells per λ_eff"), (
        f"12 cells/λ_eff should warn under the tightened threshold; "
        f"issues: {issues!r}"
    )


def _build_wr90_slab_nu_sim(dx_fine):
    """Shared WR-90 εr=2 slab with a refined interior band along x."""
    import numpy as _np
    import jax.numpy as _jnp
    from rfx.api import Simulation
    from rfx.boundaries.spec import BoundarySpec, Boundary
    from rfx.geometry.csg import Box as _Box
    from rfx.auto_config import smooth_grading

    a_wg, b_wg = 0.02286, 0.01016
    dom_x = 0.200
    slab_lo, slab_hi = 0.095, 0.105
    dx_coarse = 1e-3
    n_pre = int(round(slab_lo / dx_coarse))
    n_slab = int(round((slab_hi - slab_lo) / dx_fine))
    n_post = int(round((dom_x - slab_hi) / dx_coarse))
    raw = _np.concatenate([
        _np.full(n_pre, dx_coarse),
        _np.full(n_slab, dx_fine),
        _np.full(n_post, dx_coarse),
    ])
    dx_profile = smooth_grading(raw, max_ratio=1.3)

    sim = Simulation(
        freq_max=12e9, domain=(float(_np.sum(dx_profile)), 23 * dx_coarse, 10 * dx_coarse),
        boundary=BoundarySpec(
            x=Boundary(lo="cpml", hi="cpml"),
            y=Boundary(lo="pec", hi="pec"),
            z=Boundary(lo="pec", hi="pec"),
        ),
        cpml_layers=20, dx=dx_coarse, dx_profile=dx_profile,
    )
    sim.add_material("slab", eps_r=2.0)
    sim.add(_Box((slab_lo, 0, 0), (slab_hi, a_wg, b_wg)),
            material="slab")
    port_freqs = _jnp.linspace(8.2e9, 12.4e9, 5)
    sim.add_waveguide_port(
        0.040, direction="+x", mode=(1, 0), mode_type="TE",
        freqs=port_freqs, f0=10.3e9, bandwidth=0.5,
        reference_plane=0.050, name="left",
    )
    sim.add_waveguide_port(
        0.160, direction="-x", mode=(1, 0), mode_type="TE",
        freqs=port_freqs, f0=10.3e9, bandwidth=0.5,
        reference_plane=0.150, name="right",
    )
    return sim


def test_compute_waveguide_s_matrix_rejects_unnormalized_nu():
    """``normalize=False`` on a NU mesh must raise — the dispersion-
    cancellation two-run is the only validated NU lane today.
    """
    sim = _build_wr90_slab_nu_sim(dx_fine=0.25e-3)
    try:
        sim.compute_waveguide_s_matrix(num_periods=2, normalize=False)
    except NotImplementedError as exc:
        assert "non-uniform" in str(exc).lower()
        assert "normalize=true" in str(exc).lower()
    else:
        raise AssertionError(
            "compute_waveguide_s_matrix on a dx_profile grid with "
            "normalize=False should raise NotImplementedError."
        )


def test_compute_waveguide_s_matrix_dispatches_nu_when_normalized():
    """With ``normalize=True`` and single-mode ports, the NU lane runs
    end-to-end (CPML-on-PEC-axis fix lands).  This is the regression
    that locks in the dispatch wiring; numeric accuracy is not checked
    here.
    """
    sim = _build_wr90_slab_nu_sim(dx_fine=0.5e-3)
    res = sim.compute_waveguide_s_matrix(num_periods=2, normalize=True)
    assert res.s_params.shape[0] == 2
    assert res.s_params.shape[1] == 2
    assert res.s_params.shape[2] == 5


def test_dielectric_sparam_active_raises_threshold_to_20():
    """17 cells/λ_eff silent without S-param extraction; warns with one.

    S-parameter extraction (waveguide port or flux monitor) amplifies
    ε-interface phase error into |S| magnitude error — the WR-90 εr=2
    case at dx=1mm, f_max=12 GHz sits at 17.7 cells/λ_eff and shows
    ~5% |S21| deficit at Fabry-Perot peaks vs analytic Airy. The
    preflight tightens to 20 cells/λ_eff when any port or flux
    monitor is present.
    """
    common = dict(freq_max=12e9, domain=(0.05, 0.02286, 11 * 1e-3),
                  dx=1e-3, cpml_layers=4)

    sim_a = Simulation(**common)
    sim_a.add_material("eps2", eps_r=2.0)
    sim_a.add(Box((0.020, 0.0, 0.0), (0.030, 0.02286, 0.01016)),
              material="eps2")
    sim_a.add_source((0.025, 0.01143, 0.00508), "ez")
    issues_a = _issues(sim_a)
    assert not _has(issues_a, "cells per λ_eff"), (
        f"17.7 cells/λ_eff without S-param should stay silent; "
        f"issues: {issues_a!r}"
    )

    sim_b = Simulation(**common)
    sim_b.add_material("eps2", eps_r=2.0)
    sim_b.add(Box((0.020, 0.0, 0.0), (0.030, 0.02286, 0.01016)),
              material="eps2")
    sim_b.add_waveguide_port(
        0.005, direction="+x", mode=(1, 0), mode_type="TE",
        freqs=np.linspace(8e9, 12e9, 11), f0=10e9, bandwidth=0.4,
    )
    issues_b = _issues(sim_b)
    assert _has(issues_b, "cells per λ_eff"), (
        f"17.7 cells/λ_eff WITH waveguide port should warn (threshold "
        f"raised to 20 when S-param extraction is active); "
        f"issues: {issues_b!r}"
    )
    assert any("S-parameter extraction" in i for i in issues_b), (
        f"S-param-specific suffix missing; issues: {issues_b!r}"
    )


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_wg_default_bins_below_cutoff_are_advised(graded, record_property):
    sim = Simulation(
        freq_max=12e9, domain=(0.08, 0.024, 0.012), dx=0.002,
        dx_profile=np.full(40, 0.002) if graded else None,
        boundary={"x": "cpml", "y": "pec", "z": "pec"}, cpml_layers=4,
    )
    sim.add_waveguide_port(0.012, f0=10e9, ref_offset=3, probe_offset=10)
    result = sim.run(n_steps=16, compute_s_params=False)
    bins = np.asarray(result.waveguide_ports["waveguide_0"].freqs)
    record_property("default_bin_count", len(bins))
    record_property("default_min_hz", float(bins.min()))
    findings = [issue for issue in _issues(sim)
                if getattr(issue, "code", None) == "port_freqs_below_cutoff"]
    assert len(findings) == 1
    assert f"minimum measurement frequency {bins.min() / 1e9:.3f} GHz" in findings[0]
    assert bins.min() < float(result.waveguide_ports["waveguide_0"].f_cutoff)


def test_wg_port_evanescent_no_warning_below_threshold():
    """freqs up to 6.5 GHz in a 40×20 mm guide: fc_TE20=7.5 GHz,
    threshold=0.90×7.5=6.75 GHz → 6.5 < 6.75, no evanescent warning.

    dx=0.002 (not the original 0.003): issue #738 made the 0.90×fc_next
    margin heuristic read the REALIZED guide, and dx=0.003 divides
    neither 40 mm nor 20 mm. Measured on this fixture at dx=0.003 (both
    y and z closed by PEC domain faces, so guide_source=domain_faces):
    the guide rasterizes to 42.0000 × 21.0000 mm, the next cutoff lands
    at 7.138 GHz (TE20 on 42 mm and TE01 on 21 mm are degenerate there)
    and the threshold at 6.424 GHz — which 6.5 GHz then exceeds. So the
    docstring above described a guide the fixture did not have. This is
    a fixture repair, not a gate move: at dx=0.002 the same measurement
    gives 40.0000 × 20.0000 mm with declared == rasterized on both axes,
    and the checker reproduces the original 7.5/6.75 GHz verdict
    unchanged (measured: preflight emits no findings at all).
    """
    import jax.numpy as jnp
    from rfx.boundaries.spec import BoundarySpec, Boundary

    sim = Simulation(
        freq_max=10e9,
        domain=(0.12, 0.04, 0.02),
        dx=0.002,
        boundary=BoundarySpec(
            x="cpml",
            y=Boundary(lo="pec", hi="pec"),
            z=Boundary(lo="pec", hi="pec"),
        ),
        cpml_layers=4,
    )
    sim.add_waveguide_port(
        0.020, direction="+x", mode=(1, 0), mode_type="TE",
        freqs=jnp.linspace(5e9, 6.5e9, 4), f0=6e9, bandwidth=0.5,
    )
    issues = _issues(sim)
    assert not any(getattr(i, "code", None) == "port_evanescent" for i in issues), (
        f"6.5 GHz < 0.90×fc_TE20=6.75 GHz should not warn; issues: {issues!r}"
    )


def test_wg_port_evanescent_warns_above_threshold():
    """freqs up to 7.0 GHz in a 40×20 mm guide: fc_TE20=7.5 GHz,
    threshold=0.90×7.5=6.75 GHz → 7.0 > 6.75, evanescent warning must fire.

    dx=0.002, see the sibling test above for the measurement (issue #738
    fixture repair, not a gate move)."""
    import jax.numpy as jnp
    from rfx.boundaries.spec import BoundarySpec, Boundary

    sim = Simulation(
        freq_max=10e9,
        domain=(0.12, 0.04, 0.02),
        dx=0.002,
        boundary=BoundarySpec(
            x="cpml",
            y=Boundary(lo="pec", hi="pec"),
            z=Boundary(lo="pec", hi="pec"),
        ),
        cpml_layers=4,
    )
    sim.add_waveguide_port(
        0.020, direction="+x", mode=(1, 0), mode_type="TE",
        freqs=jnp.linspace(5e9, 7.0e9, 4), f0=6e9, bandwidth=0.5,
    )
    issues = _issues(sim)
    assert any(getattr(i, "code", None) == "port_evanescent" for i in issues), (
        f"7.0 GHz > 0.90×fc_next must trigger a port_evanescent finding; "
        f"issues: {issues!r}"
    )



def _codes(sim):
    return {getattr(i, "code", None) for i in sim.preflight()}


def test_thin_pec_strip_with_4_cell_y_silent_on_volume_warning():
    """Strip-shape PEC with z = 1 cell is a one-cell slab (realized as
    drawn); the 4-cells-along-y signal must not fire the partial-volume
    warning."""
    DX = 0.5e-3
    LX, LY, LZ = 0.030, 0.005, 0.002
    sim = Simulation(freq_max=10e9, domain=(LX, LY, LZ), dx=DX,
                     cpml_layers=4)
    sim.add_source((LX/2, LY/2, 0.0005), "ez")
    sim.add(Box((0.0, 0.0015, 0.001), (LX, 0.0035, 0.0015)),
            material="pec")
    grid = sim._build_grid()
    strip = sim._geometry[-1].shape
    lo = grid.position_to_index(strip.corner_lo)
    hi = grid.position_to_index(strip.corner_hi)
    assert tuple(b - a for a, b in zip(lo, hi)) == (60, 4, 1), "The strip occupies 60 by 4 by 1 cells."
    issues = _issues(sim)
    assert not _has(issues, "volume under-resolved"), (
        f"thin PEC strip (1 cell in z) must not fire volume warning; "
        f"issues: {issues!r}"
    )


def test_pec_volume_partial_in_all_axes_still_warns():
    """A PEC that is 3-5 cells in EVERY axis is the original target of
    the volume warning — must still fire."""
    DX = 1e-3
    sim = Simulation(freq_max=10e9, domain=(0.020, 0.020, 0.020), dx=DX,
                     cpml_layers=4)
    sim.add_source((0.010, 0.010, 0.002), "ez")
    sim.add(Box((0.005, 0.005, 0.005), (0.009, 0.009, 0.009)),
            material="pec")
    assert np.allclose([(hi - lo) / DX for lo, hi in zip(sim._geometry[0].shape.corner_lo, sim._geometry[0].shape.corner_hi)], (4, 4, 4)), "The PEC cube occupies four cells on every axis."
    issues = _issues(sim)
    assert _has(issues, "PEC volume"), (
        f"true 4-cell PEC volume must still warn; issues: {issues!r}"
    )


@pytest.mark.parametrize("dtype", [float, np.float32])
@pytest.mark.parametrize("cells, warned", [(3, True), (5, False)])
def test_pec_volume_advice_is_the_same_at_every_place(cells, warned, dtype):
    """The subtraction of two drawn corners rounds, and the count of cells must not follow it."""
    found = []
    for start in range(1, 14):
        lo, hi = dtype(f"{start}e-3"), dtype(f"{start + cells}e-3")
        sim = Simulation(freq_max=10e9, domain=(.020, .020, .020), dx=1e-3, boundary="pec", cpml_layers=0)
        sim.add(Box((.004, lo, .004), (.014, hi, .014)), material="pec")
        found.append(_has(_issues(sim), "volume under-resolved"))
    assert found == [warned] * 13


@pytest.mark.parametrize("dx", [1e-3, .5e-3])
@pytest.mark.parametrize("gap_cells, warned", [(3, False), (2.99, True), (0, False)])
def test_pec_gap_advice_at_every_whole_cell_position(dx, gap_cells, warned):
    found = []
    for shift in range(24):
        x = .002 + shift * dx
        end = x + .005
        start = end + gap_cells * dx if gap_cells else np.nextafter(end, np.inf)
        sim = Simulation(5e9, (.04, .01, .01), dx=dx, boundary="pec", snap="declared")
        for lo, hi in ((x, end), (start, start + .005)):
            sim.add(Box((lo, .002, .002), (hi, .008, .008)), material="pec")
        with warnings.catch_warnings(record=True) as issues:
            warnings.simplefilter("always")
            sim._validate_mesh_quality()
        found.append(any("Gap between PEC structures" in str(i.message) for i in issues))
    assert found == [warned] * 24


@pytest.mark.parametrize("axis", "xyz")
@pytest.mark.parametrize("sizes, gap_mm, count", [
    ([2., 2.], 4., 2.), ([.5] * 4, 2., 4.),
    ([1., 1.5, 1.], 3.5, 3.), ([1., 1.5, 1.], 3.2, 2.7),
])
def test_pec_gap_counts_the_cells_inside_each_gap(axis, sizes, gap_mm, count):
    profile = np.array([1.] * 6 + sizes + [1.] * 6) * 1e-3
    a = "xyz".index(axis)
    domain = [.014] * 3
    domain[a] = profile.sum()
    sim = Simulation(5e9, tuple(domain), dx=.001, boundary="pec", snap="declared",
                     **{f"d{axis}_profile": profile})
    for start, end in ((.001, .006), (.006 + gap_mm * .001, domain[a] - .001)):
        lo, hi = [.002] * 3, [.012] * 3
        lo[a], hi[a] = start, end
        sim.add(Box(tuple(lo), tuple(hi)), material="pec")
    with warnings.catch_warnings(record=True) as issues:
        warnings.simplefilter("always")
        sim._validate_mesh_quality()
    gaps = [str(i.message) for i in issues if "Gap between PEC structures" in str(i.message)]
    if count < 3:
        assert len(gaps) == 1 and f"{count:.1f} cells along {axis}" in gaps[0]
    else:
        assert not gaps


def test_full_domain_dielectric_silent_on_cpml_extension():
    """Box((0, 0, 0), (LX, LY, ...)) is the canonical MSL substrate
    pattern — must not trigger the issue #61 CPML-extension warning."""
    LX, LY, LZ = 0.030, 0.005, 0.002
    sim = Simulation(freq_max=10e9, domain=(LX, LY, LZ), dx=0.5e-3,
                     cpml_layers=4)
    sim.add_material("fr4", eps_r=4.3)
    sim.add(Box((0, 0, 0), (LX, LY, 0.0005)), material="fr4")
    sim.add_source((LX/2, LY/2, 0.0002), "ez")
    issues = _issues(sim)
    assert not _has(issues, "extends into CPML"), (
        f"full-domain Box must not fire CPML-extension warning; "
        f"issues: {issues!r}"
    )


def test_inset_box_leaking_into_cpml_still_warns():
    """A Box that genuinely crosses the domain edge into the exterior
    absorber must still warn — this is the original issue #61
    leak-into-absorber case.

    Issue #500: CPML pads EXTERIOR to the requested domain, so
    ``[0, LZ]`` is absorber-free by construction — a Box inset short of
    the edge but still nominally within ``[0, LZ]`` (the pre-#500
    fixture here) can never touch the absorber, no matter how close to
    the edge it sits. The only genuine leak is a bounding-box coordinate
    that is literally negative (or past ``domain_extent``) — the box
    below is inset in x (unaffected, no leak there) but straddles z=0.
    """
    LX, LY, LZ = 0.030, 0.005, 0.002
    DX = 0.5e-3
    sim = Simulation(freq_max=10e9, domain=(LX, LY, LZ), dx=DX,
                     cpml_layers=4)
    sim.add_material("fr4", eps_r=4.3)
    sim.add(Box((0.0005, 0, -0.0003), (LX - 0.0005, LY, 0.0002)),
            material="fr4")
    sim.add_source((LX/2, LY/2, 0.0002), "ez")
    assert np.isclose(sim._cpml_layers * DX, 2e-3) and sim._geometry[0].shape.corner_lo[0] > 0 and -2e-3 < sim._geometry[0].shape.corner_lo[2] < 0, "The inset box crosses into the exterior z-low absorber with 2 mm of CPML."
    issues = _issues(sim)
    assert _has(issues, "extends into CPML"), (
        f"Box straddling the z=0 edge and leaking into CPML must still warn; "
        f"issues: {issues!r}"
    )


def _msl_sim_with_probe(component: str, trace: str = "sheet",
                        probe_on_plane: bool = False) -> Simulation:
    """Tiny MSL geometry with one diagnostic probe half a cell above the
    substrate top, where the trace sits.

    ``trace="sheet"``: the trace is a zero-thickness PEC Box on z = H_SUB —
    one node plane, normal E through it live, tangential H beside it live.
    ``trace="volume"``: the trace is a 1-cell PEC Box [H_SUB, H_SUB + DX]
    — a slab that shorts every edge between its faces, so H at its centre
    is frozen (all four curl-loop edges are PEC).
    """
    EPS_R = 3.66
    H_SUB = 254e-6
    W_TRACE = 600e-6
    DX = 127e-6
    LX, LY, LZ = 0.010, 0.005, H_SUB + 1.0e-3
    sim = Simulation(freq_max=9e9, domain=(LX, LY, LZ), dx=DX,
                     cpml_layers=4)
    sim.add_material("ro4350b", eps_r=EPS_R)
    sim.add(Box((0, 0, 0), (LX, LY, H_SUB)), material="ro4350b")
    y_trace = LY / 2.0
    z_hi = H_SUB if trace == "sheet" else H_SUB + DX
    sim.add(
        Box((0, y_trace - W_TRACE / 2, H_SUB), (LX, y_trace + W_TRACE / 2, z_hi)) if trace == "sheet" else
        Box((0, 17 * DX, 2 * DX), (79 * DX, 22 * DX, 3 * DX)),
        material="pec",
    )
    sim.add_source((0.5e-3, y_trace, 0.5 * H_SUB), "ez")
    z_probe = H_SUB if probe_on_plane else H_SUB + 0.5 * DX
    sim.add_probe((LX / 2, y_trace, z_probe), component)
    return sim


def _in_pec(issues):
    return [i for i in issues if getattr(i, "code", None) == "port_in_pec"]


def test_hy_probe_beside_a_sheet_trace_is_live():
    """Tangential H half a cell above a SHEET is live (only one of its
    four curl-loop edges is PEC): an Hy diagnostic probe there measures
    the trace surface current and must not warn."""
    issues = _issues(_msl_sim_with_probe("hy", trace="sheet"))
    assert _in_pec(issues) == [], (
        f"Hy probe beside a sheet trace must not warn; issues: {issues!r}"
    )


def test_ez_probe_through_a_sheet_trace_is_live():
    """The normal E edge THROUGH a sheet plane stays live (#931 §1.3) —
    an Ez probe whose edge crosses the trace plane must not warn."""
    issues = _issues(_msl_sim_with_probe("ez", trace="sheet"))
    assert _in_pec(issues) == [], (
        f"Ez probe through a sheet trace must not warn; issues: {issues!r}"
    )


def test_ey_probe_on_a_sheet_trace_plane_warns():
    """Tangential E ON the sheet plane is PEC: an Ey probe at the trace
    plane is frozen and must warn (the #929 rule: dead iff its OWN edge
    is PEC)."""
    issues = _issues(_msl_sim_with_probe("ey", trace="sheet",
                                         probe_on_plane=True))
    hits = _in_pec(issues)
    assert hits, f"Ey probe on the sheet plane must warn; issues: {issues!r}"
    assert "its own E edge is a realized PEC edge" in str(hits[0])


def test_hy_probe_inside_a_one_cell_volume_trace_warns():
    """Inside a one-cell VOLUME all four curl-loop edges are PEC, so H at
    the trace centre never moves: the warning is CORRECT there (the
    pre-#931 '<= 1.5 dx is a thin sheet' exemption inferred sheet-ness
    from a bounding box and silenced this case)."""
    issues = _issues(_msl_sim_with_probe("hy", trace="volume"))
    hits = _in_pec(issues)
    assert hits, f"Hy probe inside a one-cell volume must warn; issues: {issues!r}"
    assert "all four E edges of its curl loop" in str(hits[0])


def test_ez_probe_inside_a_one_cell_volume_trace_warns():
    """An Ez edge between the two faces of a volume is shorted — warns."""
    issues = _issues(_msl_sim_with_probe("ez", trace="volume"))
    assert _in_pec(issues), "Ez probe inside a volume trace must warn"


def test_hy_probe_inside_thick_pec_volume_still_warns():
    """H decays to zero deep inside a thick PEC volume.  An Hy probe
    placed at the centre of a 5-cell PEC cube must still warn."""
    DX = 1.0e-3
    LX, LY, LZ = 0.020, 0.020, 0.020
    sim = Simulation(freq_max=10e9, domain=(LX, LY, LZ), dx=DX,
                     cpml_layers=4)
    sim.add_source((0.002, 0.002, 0.002), "ez")
    sim.add(Box((0.005, 0.005, 0.005), (0.010, 0.010, 0.010)),
            material="pec")
    sim.add_probe((0.0075, 0.0075, 0.0075), "hy")
    issues = _issues(sim)
    assert _in_pec(issues), (
        f"Hy probe in thick PEC volume must warn; "
        f"issues: {issues!r}"
    )


def test_pec_boundary_open_still_warns_when_ntff_declared():
    """Radiation intent (an NTFF box) + boundary='pec' must still warn —
    the existing, principled gate is preserved by the R2-STOP."""
    sim = Simulation(freq_max=10e9, domain=(0.06, 0.06, 0.06), dx=2e-3,
                     boundary="pec")
    sim.add_source((0.03, 0.03, 0.03), "ez")
    sim.add(Box((0.028, 0.028, 0.020), (0.032, 0.032, 0.024)), material="pec")
    sim.add_ntff_box((0.01, 0.01, 0.01), (0.05, 0.05, 0.05))
    assert "pec_boundary_open" in _codes(sim), (
        "NTFF-declared open radiator on a PEC boundary must still warn"
    )


def test_pec_cavity_with_internal_pec_object_stays_silent():
    """Shared checks for the supported solver paths."""
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3,
                     boundary="pec")
    sim.add(Box((0.008, 0.008, 0.0), (0.012, 0.012, 0.01)), material="pec")
    sim.add_source((0.01, 0.01, 0.0), "ez")
    sim.add_probe((0.01, 0.01, 0.0), "ez")
    assert "pec_boundary_open" not in _codes(sim), (
        "internal-PEC-object closed cavity must not warn (R2-STOP rationale)"
    )


def test_pec_empty_cavity_with_source_stays_silent():
    """FALSE-POSITIVE lock: a bare source in a pec box (empty resonant cavity)
    is config-identical to an open radiator and must NOT warn — there is no
    discriminator, hence the R2-STOP."""
    sim = Simulation(freq_max=12e9, domain=(0.03, 0.03, 0.03), dx=1.5e-3,
                     boundary="pec")
    sim.add_source((0.015, 0.015, 0.015), "ez")
    assert "pec_boundary_open" not in _codes(sim), (
        "empty PEC cavity with a source must not warn (R2-STOP rationale)"
    )



def test_preflight_returns_back_compatible_structured_issues():
    sim = Simulation(domain=(0.02,) * 3, freq_max=10e9, boundary="cpml")
    sim.add_source((0.01, 0.01, 0.0225), component="ez", allow_in_absorber=True)
    assert sim._build_grid().position_to_index(sim._ports[0].position)[2] == sim._build_grid().nz - sim._build_grid().pad_z_hi, "The source maps to the first exterior CPML node."
    sim.add_probe((0.01, 0.01, 0.022), component="ez", allow_in_absorber=True)
    report = sim.preflight()
    assert len(report), "expected a preflight finding for a source/probe in CPML"
    for issue in report:
        assert isinstance(issue, PreflightIssue)
        assert isinstance(issue, str)
        assert issue.severity in ("warning", "error", "info")
        assert isinstance(issue.code, str) and issue.code
    assert isinstance("\n".join(report), str)


def test_preflight_issue_is_a_real_string():
    pi = PreflightIssue("ERROR: x", severity="error", code="conformal_nan")
    assert pi == "ERROR: x" and pi.startswith("ERROR") and pi.severity == "error"


def test_preflight_report_is_a_list_with_canonical_api():
    """PreflightReport IS a list (back-compat) AND mirrors the in-repo report
    idiom (.issues/.errors/.warnings/.infos/.ok/.format()/.to_dict()/
    .to_json())."""
    sim = Simulation(domain=(0.02,) * 3, freq_max=10e9, boundary="cpml")
    sim.add_source((0.01, 0.01, 0.0225), component="ez", allow_in_absorber=True)
    assert sim._build_grid().position_to_index(sim._ports[0].position)[2] == sim._build_grid().nz - sim._build_grid().pad_z_hi, "The source maps to the first exterior CPML node."
    sim.add_probe((0.01, 0.01, 0.022), component="ez", allow_in_absorber=True)
    report = sim.preflight()
    assert isinstance(report, PreflightReport) and isinstance(report, list)
    assert isinstance("\n".join(report), str)
    assert len(report) == len(list(report)) and len(report) > 0
    assert report.issues == list(report)
    assert report.ok == (not report.errors)
    assert (set(report.warnings) | set(report.errors)
            | set(report.infos)) == set(report)
    assert not (set(report.warnings) & set(report.infos))
    assert "preflight:" in report.format()


def test_codes_set_at_check_site():
    """Codes come from the checks themselves (PreflightWarning instance /
    PreflightConfigError), NOT from text inference of the message.

    Confirms the deleted ``_preflight_code_for`` is not relied on: a probe in
    CPML carries the absorber_overlap slug set in
    ``_validate_cfg_absorber_placement`` and the source object identifies the
    emitting check.
    """
    sim = Simulation(domain=(0.02,) * 3, freq_max=10e9, boundary="cpml")
    sim.add_source((0.01, 0.01, 0.0225), component="ez", allow_in_absorber=True)
    assert sim._build_grid().position_to_index(sim._ports[0].position)[2] == sim._build_grid().nz - sim._build_grid().pad_z_hi, "The source maps to the first exterior CPML node."
    sim.add_probe((0.01, 0.01, 0.022), component="ez", allow_in_absorber=True)
    report = sim.preflight()
    absorber = report.by_code("absorber_overlap")
    assert absorber, f"expected absorber_overlap code, got {[i.code for i in report]}"
    for issue in absorber:
        assert issue.code == "absorber_overlap"
        assert issue.source == "_validate_cfg_absorber_placement"


def test_error_severity_mapping_end_to_end():
    """A PreflightErrorWarning emitted by any validator must surface as a
    severity='error' PreflightIssue (not masking other checks)."""
    sim = Simulation(domain=(0.02,) * 3, freq_max=10e9, boundary="cpml")
    sim.add_source((0.01, 0.01, 0.01), component="ez")
    sim._validate_ntff_inverse_design = lambda **kw: warnings.warn(
        "forced known-bad config", PreflightErrorWarning
    )
    report = sim.preflight()
    errs = [i for i in report if i.severity == "error"]
    assert any("forced known-bad" in i for i in errs)




def test_conformal_fine_dx_guard_is_gone():
    """The deleted guard must stay deleted, and say why if it comes back.

    A resurrected ``conformal_nan`` advisory would send users to staircase PEC
    for a NaN that no longer happens. If this ever goes red, the question is
    not "re-add the test" -- it is why the check came back, and whether the
    conformal path regressed (in which case
    ``test_mesh_convergence_s21_with_conformal_pec`` is red too and that is
    the one to read first).
    """
    assert not hasattr(_PreflightMixin, "_validate_cfg_conformal_fine_dx"), (
        "_validate_cfg_conformal_fine_dx is back on _PreflightMixin. It was "
        "deleted by #1043 / PR #1047 because the fine-dx conformal NaN it "
        "warned about was the CPML psi-coefficient defect and is fixed; see "
        "the note at the top of rfx/preflight/pec_geometry.py's check section."
    )
    from rfx.preflight import _registry
    names = [c.name for c in _registry.CORE_CONFIG_CHECKS]
    assert "_validate_cfg_conformal_fine_dx" not in names, (
        f"the deleted check is registered again in CORE_CONFIG_CHECKS: {names}"
    )


def _box_sim(material):
    sim = Simulation(domain=(0.02,) * 3, freq_max=10e9, boundary="cpml")
    sim.add(Box((0.005,) * 3, (0.015,) * 3), material=material)
    sim.add_source((0.01, 0.01, 0.01), component="ez")
    sim.add_probe((0.01, 0.01, 0.012), component="ez")
    return sim


def _lossless_warnings(sim):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _PreflightMixin._validate_cfg_lossless_resonator_in_absorber(sim, warnings)
    return [w for w in rec if "artificially" in str(w.message).lower()]


def test_lossless_dielectric_in_cpml_warns():
    LOSSLESS_MATERIAL_NAME = "alumina"
    assert _box_sim(LOSSLESS_MATERIAL_NAME)._resolve_material(LOSSLESS_MATERIAL_NAME).eps_r == 9.8 and _box_sim(LOSSLESS_MATERIAL_NAME)._resolve_material(LOSSLESS_MATERIAL_NAME).sigma == 0, "The alumina fixture has relative permittivity 9.8 and zero conductivity."
    assert len(_lossless_warnings(_box_sim(LOSSLESS_MATERIAL_NAME))) == 1


def test_lossy_dielectric_silent():
    LOSSY_MATERIAL_NAME = "fr4"
    assert _box_sim(LOSSY_MATERIAL_NAME)._resolve_material(LOSSY_MATERIAL_NAME).sigma == 0.025, "The FR4 fixture has conductivity 0.025 S/m."
    assert len(_lossless_warnings(_box_sim(LOSSY_MATERIAL_NAME))) == 0


def _bad_sim_probe_in_cpml():
    sim = Simulation(domain=(0.02,) * 3, freq_max=10e9, boundary="cpml")
    sim.add_source((0.01, 0.01, 0.0225), component="ez", allow_in_absorber=True)
    assert sim._build_grid().position_to_index(sim._ports[0].position)[2] == sim._build_grid().nz - sim._build_grid().pad_z_hi, "The source maps to the first exterior CPML node."
    sim.add_probe((0.01, 0.01, 0.022), component="ez", allow_in_absorber=True)
    return sim


def _bad_sim_no_sources():
    return Simulation(domain=(14 * (299792458.0 / 10e9 / 20.0),) * 3, freq_max=10e9, dx=299792458.0 / 10e9 / 20.0, boundary="pec")


def _bad_sim_lossless_q():
    sim = Simulation(domain=(0.02,) * 3, freq_max=10e9, boundary="cpml")
    sim.add(Box((0.005,) * 3, (0.015,) * 3), material="alumina")
    sim.add_source((0.01, 0.01, 0.01), component="ez")
    sim.add_probe((0.01, 0.01, 0.012), component="ez")
    return sim


def _bad_sim_under_resolved_dielectric():
    sim = Simulation(domain=(0.04, 0.04, 0.04), freq_max=20e9, dx=2e-3,
                     boundary="pec")
    sim.add_material("hi", eps_r=12.0)
    sim.add(Box((0.005, 0.005, 0.005), (0.035, 0.035, 0.035)), material="hi")
    sim.add_source((0.02, 0.02, 0.02), component="ez")
    sim.add_probe((0.025, 0.025, 0.025), component="ez")
    return sim


def _bad_sim_oblique_tfsf_on_a_graded_mesh():
    dz = np.array([0.4e-3] * 4 + [0.5e-3] * 5)
    sim = Simulation(freq_max=8e9, domain=(0.08, 0.006, float(np.sum(dz))),
                     boundary="cpml", cpml_layers=8, dx=0.001, dz_profile=dz)
    sim.add_tfsf_source(f0=4e9, bandwidth=0.5, amplitude=1.0, margin=3,
                        angle_deg=30.0)
    return sim


def _all_emitted_issues(report):
    return list(report)


def test_every_emitted_issue_carries_a_check_site_code():
    """Phase A meta-test: across a battery of deliberately-bad sims, EVERY
    emitted preflight issue must carry a non-empty code != 'uncoded' (codes are
    set at the check site, not inferred)."""
    builders = (
        _bad_sim_probe_in_cpml,
        _bad_sim_no_sources,
        _bad_sim_lossless_q,
        _bad_sim_under_resolved_dielectric,
        _bad_sim_oblique_tfsf_on_a_graded_mesh,
    )
    total = 0
    for build in builders:
        report = build().preflight()
        for issue in _all_emitted_issues(report):
            total += 1
            assert isinstance(issue, PreflightIssue)
            assert issue.code and issue.code != "uncoded", (
                f"{build.__name__}: uncoded issue {str(issue)!r}"
            )
            assert issue.severity in ("warning", "error", "info")
    assert total > 0, "battery emitted no issues — meta-test is vacuous"


def test_error_severity_config_issue_is_coded():
    """A configuration no lane can run surfaces as an
    error-severity issue with its check-site slug (not 'uncoded')."""
    report = _bad_sim_oblique_tfsf_on_a_graded_mesh().preflight()
    errs = report.errors
    assert errs, "expected an error-severity issue for the oblique plane wave"
    assert any(i.code == "nonuniform_tfsf" for i in errs), (
        f"codes: {[i.code for i in errs]}"
    )
    assert not report.ok


def test_to_dict_and_to_json_roundtrip_carry_code_and_severity():
    """Real serialization: to_dict()/to_json() carry code + severity per issue
    (the str subclass alone is NOT json-dumpable with its attrs)."""
    import json

    report = _bad_sim_probe_in_cpml().preflight()
    assert len(report), "expected at least one issue to serialize"
    d = report.to_dict()
    assert d["n_issues"] == len(report)
    for src, rec in zip(report, d["issues"]):
        assert rec["code"] == src.code
        assert rec["severity"] == src.severity
        assert rec["message"] == str(src)
    back = json.loads(report.to_json())
    assert back["issues"][0]["code"] == report[0].code
    assert back["issues"][0]["severity"] == report[0].severity


def test_strict_aggregates_all_issues_in_one_raise():
    """strict=True escalates EVERY finding in ONE ValueError (aggregate-then-
    raise), not fail-on-first — preserving the historical 'strict escalates any
    issue' contract while reporting all problems at once."""
    sim = Simulation(domain=(0.02,) * 3, freq_max=10e9, boundary="cpml")
    sim.add_source((0.01, 0.01, 0.0225), component="ez", allow_in_absorber=True)
    sim.add_probe((0.01, 0.01, 0.022), component="ez", allow_in_absorber=True)
    assert all(sim._build_grid().position_to_index(entry.position)[2] == sim._build_grid().nz - sim._build_grid().pad_z_hi for entry in (*sim._ports, *sim._probes)), "The source and probe map to the first exterior CPML node."
    report = sim.preflight()
    assert len(report) >= 2, f"need a multi-issue config; got {list(report)}"
    with pytest.raises(ValueError) as exc:
        sim.preflight(strict=True)
    text = str(exc.value)
    assert text.count("\n  - ") >= 2, f"expected aggregated list, got: {text}"


def test_raise_for_failure_is_errors_only_gate():
    """report.raise_for_failure() is the SOFTER pre-launch gate: it raises only
    on error-severity, letting advisory warnings through (unlike strict=True)."""
    report = _bad_sim_probe_in_cpml().preflight()
    assert len(report) and report.ok
    report.raise_for_failure()


def test_validator_crash_propagates_not_swallowed():
    """A validator raising a NON-ValueError is a bug, not a finding — it must
    propagate (loud), not degrade to a soft advisory that hides it."""
    sim = Simulation(domain=(0.02,) * 3, freq_max=10e9, boundary="cpml")
    sim.add_source((0.01, 0.01, 0.01), component="ez")
    sim.add_probe((0.01, 0.01, 0.012), component="ez")

    def _boom():
        raise RuntimeError("validator bug")
    sim._validate_simulation_config = _boom

    with pytest.raises(RuntimeError, match="validator bug"):
        sim.run(n_steps=5)


def test_run_uses_ntff_advisory_tier_but_forward_gets_the_error():
    """run() must NOT hard-fail on the NTFF PEC-overlap error, while
    forward()/optimize (the inverse-design entry points) still do.

    Issue #303 changed the MECHANISM (run() now uses check_ntff="advisory"
    — the validator IS invoked, with include_pec_overlap_error=False — so
    λ/4 advisories reach run() users) but the CONTRACT locked here is
    unchanged: the error tier stays off run() and on forward(). The mock
    respects the kwarg the way the real validator does."""
    def _sim():
        s = Simulation(domain=(0.02,) * 3, freq_max=10e9, boundary="cpml")
        s.add_source((0.01, 0.01, 0.01), component="ez")
        s.add_probe((0.01, 0.01, 0.012), component="ez")

        def _fake_ntff(*, include_pec_overlap_error: bool = True):
            if include_pec_overlap_error:
                raise ValueError("NTFF box face crosses PEC")

        s._validate_ntff_inverse_design = _fake_ntff
        return s

    _sim().run(n_steps=5)
    with pytest.raises(ValueError, match="NTFF box face crosses PEC"):
        _sim().forward(n_steps=5)


def test_run_hard_fails_on_error_severity_and_skip_bypasses():
    """run() re-raises on a structurally-impossible (error-severity) config, and
    skip_preflight=True is the documented escape hatch."""
    sim = Simulation(domain=(0.02,) * 3, freq_max=10e9, boundary="cpml")
    sim.add_source((0.01, 0.01, 0.01), component="ez")
    sim.add_probe((0.01, 0.01, 0.012), component="ez")
    sim._validate_simulation_config = lambda: (_ for _ in ()).throw(
        ValueError("structurally impossible config")
    )
    with pytest.raises(ValueError, match="structurally impossible config"):
        sim.run(n_steps=5)
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("error")
        sim.run(n_steps=5, skip_preflight=True)


def test_absorber_overlap_no_false_positive_on_2d_collapsed_z():
    """2D modes collapse z to a single cell with NO absorber (Grid strips z
    from cpml_axes and sets pad_z=0). Every 2D source/probe necessarily sits
    at z=0, so the z-axis proximity check must not fire (issue #166: cv03
    emitted one absorber_overlap line per line-source point)."""
    sim = Simulation(domain=(16e-6, 9e-6, 1e-7), freq_max=7.5e13, dx=1e-7,
                     boundary="cpml", cpml_layers=20, mode="2d_tmz")
    sim.add_source((8e-6, 4.5e-6, 0), component="ez")
    sim.add_probe((9e-6, 4.5e-6, 0), component="ez")
    report = sim.preflight()
    overlap = report.by_code("absorber_overlap")
    assert not overlap, f"false positive on collapsed z axis: {list(overlap)}"


def test_absorber_overlap_still_fires_on_2d_xy():
    """The 2D-z exemption must not silence real x/y absorber overlap.

    Issue #500: CPML pads EXTERIOR to the requested domain, so a source has to sit at a genuinely
    negative x (past the x=0 domain edge, inside the 2e-6m-thick x_lo
    absorber: cpml_layers=20 * dx=1e-7) to be "in" it — x=1e-7 (interior,
    just past the edge) used to false-fire under the pre-#500
    interior-frame bug but is not actually in the absorber.
    """
    sim = Simulation(domain=(16e-6, 9e-6, 1e-7), freq_max=7.5e13, dx=1e-7,
                     boundary="cpml", cpml_layers=20, mode="2d_tmz")
    sim.add_source((-5e-7, 4.5e-6, 0), component="ez")
    report = sim.preflight()
    overlap = report.by_code("absorber_overlap")
    assert overlap, "expected absorber_overlap for a source in the x_lo absorber"
    assert any("x-thickness" in str(i) for i in overlap)


def test_unit_adaptive_formatting_helpers():
    """_fmt_len/_fmt_freq pick units that keep digits visible at any scale
    (issue #166: fixed mm/GHz rendered 0.1µm as 0.000mm and 74.95THz as
    74950.00GHz)."""
    from rfx.api._preflight import _fmt_len, _fmt_freq
    assert _fmt_len(1e-7) == "100nm"
    assert _fmt_len(2e-6) == "2µm"
    assert _fmt_len(0.002) == "2mm"
    assert _fmt_len(0.02286) == "22.86mm"
    assert _fmt_len(1.5) == "1.5m"
    assert _fmt_len(5e-10) == "0.5nm"
    assert _fmt_len(0.0) == "0mm"
    assert _fmt_freq(7.495e13) == "74.95THz"
    assert _fmt_freq(10e9) == "10GHz"
    assert _fmt_freq(9.322e9) == "9.322GHz"
    assert _fmt_freq(2.45e6) == "2.45MHz"


def test_mesh_warning_uses_adaptive_units_at_optical_scale():
    """The cv03-class mesh-resolution warning must print THz/µm, not
    0.000mm / five-digit GHz, at optical scale."""
    sim = Simulation(domain=(16e-6, 9e-6, 1e-7), freq_max=7.495e13, dx=1e-7,
                     boundary="cpml", cpml_layers=20, mode="2d_tmz")
    sim.add_material("wg", eps_r=12.0)
    sim.add(Box((0, 4e-6, 0), (16e-6, 5e-6, 1e-7)), material="wg")
    sim.add_source((8e-6, 4.5e-6, 0), component="ez")
    report = sim.preflight()
    mesh = [str(i) for i in report.by_code("mesh_resolution")
            if "cells per λ_eff" in str(i)]
    assert mesh, "expected the cells-per-λ_eff warning at 11.5 cells/λ_eff"
    assert any("74.95THz" in m for m in mesh), mesh
    assert any("100nm" in m for m in mesh), mesh
    assert not any("0.000mm" in m for m in mesh), mesh



_TFSF_RLC_STEPS = 1200
_TFSF_RLC_DECAY = 1e-3


@pytest.mark.parametrize("l_h,topology", [
    (0.0, "series"), (1e-9, "series"), (0.0, "parallel"),
], ids=["series-RC", "series-RLC", "parallel-RC"])
def test_tfsf_plane_wave_on_a_lumped_rlc_decays(l_h, topology):
    """An earlier 1200-step measurement gave last-400-step/peak ratios of 2.0e-4 for series RC, 2.4e-4 for series RLC and 4.9e-4 for parallel RC, below the 1e-3 decay bar."""
    sim = Simulation(freq_max=16e9, domain=(0.02, 0.037, 0.037), dx=0.02 / 20,
                     boundary={"x": "cpml", "y": "periodic", "z": "periodic"},
                     cpml_layers=8, mode="3d")
    sim.add_tfsf_source(f0=8e9, bandwidth=0.6, polarization="ez", direction="+x",
                        waveform="modulated_gaussian")
    sim.add_lumped_rlc(position=(0.010, 0.018, 0.018), component="ez",
                       R=50.0, L=l_h, C=0.20e-12, topology=topology)
    sim.add_vector_probe((0.010, 0.018, 0.018))
    ts = np.abs(np.asarray(
        sim.run(n_steps=_TFSF_RLC_STEPS, skip_preflight=True).time_series))
    assert np.all(np.isfinite(ts)), (
        f"TFSF + {topology} 50 ohm, L={l_h}, 0.2 pF: non-finite field at step "
        f"{int(np.argmax(~np.isfinite(ts).all(axis=1)))}")
    peak = float(ts.max())
    tail = float(ts[-400:].max())
    assert peak > 1e-3, "the plane wave never reached the element"
    assert tail <= _TFSF_RLC_DECAY * peak, (
        f"TFSF + {topology} 50 ohm, L={l_h}, 0.2 pF: last 400 steps reach "
        f"{tail:.3e} against a peak of {peak:.3e}")


@pytest.mark.parametrize("rotation,component", [(0, "hx"), (1, "hy"), (2, "hz")])
def test_h_curl_loop_requires_each_physical_edge(rotation, component):
    from rfx import PolylineWire
    from rfx.model.conductors import realized_conductors
    from rfx.preflight._common import _component_is_dead

    dx = 1 / 1024
    edges = [((6, 4, 4), (6, 5, 4)), ((6, 4, 5), (6, 5, 5)),
             ((6, 4, 4), (6, 4, 5)), ((6, 5, 4), (6, 5, 5))]

    def rotate(p):
        return tuple(p[(i - rotation) % 3] for i in range(3))

    for omitted in (None, 0, 1, 2, 3):
        sim = Simulation(freq_max=15e9, domain=(12 * dx,) * 3, dx=dx,
                         boundary="pec")
        for n, (start, end) in enumerate(edges):
            if n != omitted:
                sim.add(PolylineWire(tuple(tuple(v * dx for v in rotate(p))
                                           for p in (start, end)), radius=0),
                        material="pec")
        grid = sim._build_grid()
        conductors = realized_conductors(sim, grid)
        assert _component_is_dead(conductors.pec_edges, component, rotate((6, 4, 4))) == (omitted is None)


def test_numerical_dispersion_uses_discrete_vacuum_relation():
    import math

    c = 299792458.0
    dx = 1e-3
    widths = (dx, 2 * dx, 3 * dx)
    for frequency in (5e9, 25e9):
        sim = Simulation(freq_max=frequency, domain=tuple(12 * d for d in widths),
                         dx=dx, dy_profile=np.full(12, widths[1]),
                         dz_profile=np.full(12, widths[2]), boundary="pec")
        dt = 0.99 / (c * math.sqrt(sum(1 / d**2 for d in widths)))
        omega = 2 * math.pi * frequency
        errors = [abs(omega * d / (2 * math.asin(d * math.sin(omega * dt / 2) / (c * dt))) / c - 1)
                  for d in widths]
        hits = sim.preflight().by_code("numerical_dispersion")
        assert bool(hits) is (max(errors) > 0.02)
        if hits:
            for axis, error in zip("xyz", errors):
                assert f"{axis}={100 * error:.1f}%" in str(hits[0])
