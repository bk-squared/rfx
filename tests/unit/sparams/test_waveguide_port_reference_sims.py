"""Tests for the public ``port_reference_sims`` plumbing on
``compute_waveguide_s_matrix`` — per-port matched-straight-guide references
for interior-PEC multi-port junctions (T-junctions / branches / septa).

Coverage
--------
* Guard raises (milliseconds — they fire BEFORE any FDTD): normalize must be
  ``'flux'``; one reference Simulation per waveguide port; each reference grid
  must match the device grid (shape + dx); multimode and eps/sigma-override
  combinations are unsupported.
* Advisory warning: a compact T-junction whose measured sections lie near the
  junction must fire the clearance advisory (band kept below the TE20 cutoff so
  the advisory is not skipped).
* Power balance: below the second mode of its arms, the compact T-junction
  returns all the power with matched references and not with the vacuum
  reference. Companion committed evidence lives at
  ``tests/fixtures/waveguide_tjunction_e4/`` /
  ``tests/crossval/test_waveguide_tjunction_e4e5_gates.py``.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import jax.numpy as jnp
import pytest

from rfx.api import Simulation
from rfx.errors import RfxRefusal
from rfx.geometry.csg import Box
from tests._realized_geometry import assert_wall_planes, realized



def _tiny_two_port(*, dx=0.004, n_modes=1):
    s = Simulation(
        freq_max=10e9, domain=(0.12, 0.04, 0.02),
        boundary={"x": "cpml", "y": "pec", "z": "pec"}, cpml_layers=10, dx=dx,
    )
    common = dict(
        mode=(1, 0), mode_type="TE", freqs=jnp.linspace(4.5e9, 8e9, 3),
        f0=6e9, ref_offset=3, probe_offset=8, n_modes=n_modes,
    )
    s.add_waveguide_port(0.01, direction="+x", name="a", **common)
    s.add_waveguide_port(0.11, direction="-x", name="b", **common)
    return s


@pytest.mark.parametrize("normalize", [False, True])
def test_port_reference_sims_requires_flux(normalize):
    s = _tiny_two_port()
    refs = [_tiny_two_port(), _tiny_two_port()]
    with pytest.raises(ValueError, match="requires normalize='flux'"):
        s.compute_waveguide_s_matrix(
            n_steps=10, normalize=normalize, port_reference_sims=refs,
        )


def test_port_reference_sims_wrong_length_raises():
    s = _tiny_two_port()
    with pytest.raises(ValueError, match="one Simulation per waveguide port"):
        s.compute_waveguide_s_matrix(
            n_steps=10, normalize="flux", port_reference_sims=[_tiny_two_port()],
        )


def test_port_reference_sims_mismatched_grid_raises():
    s = _tiny_two_port(dx=0.004)
    bad = _tiny_two_port(dx=0.002)
    assert s._build_grid().shape != bad._build_grid().shape, "The reference cell size must produce a different grid shape"
    with pytest.raises(ValueError, match="must match the device grid"):
        s.compute_waveguide_s_matrix(
            n_steps=10, normalize="flux",
            port_reference_sims=[bad, _tiny_two_port()],
        )


def test_port_reference_sims_multimode_raises():
    s = _tiny_two_port(n_modes=2)
    refs = [_tiny_two_port(), _tiny_two_port()]
    with pytest.raises(NotImplementedError, match="multimode"):
        s.compute_waveguide_s_matrix(
            n_steps=10, normalize="flux", port_reference_sims=refs,
        )


def test_port_reference_sims_eps_override_combo_raises():
    s = _tiny_two_port()
    grid = s._build_grid()
    with pytest.raises(NotImplementedError, match="eps_override"):
        s.compute_waveguide_s_matrix(
            n_steps=10, normalize="flux",
            eps_override=jnp.ones(grid.shape),
            port_reference_sims=[_tiny_two_port(), _tiny_two_port()],
        )


def test_periodic_reference_is_refused_before_conductor_realization(monkeypatch):
    """Eleven periodic y cells have the same array shape as ten PEC cells plus their terminal node."""
    from rfx.boundaries import pec
    device = _tiny_two_port()
    ref = Simulation(freq_max=10e9, domain=(.12, .044, .02), dx=.004,
        boundary={'x': 'cpml', 'y': 'periodic', 'z': 'pec'}, cpml_layers=10)
    ref.add(Box((.04, .04, .004), (.06, .044, .008)), material='pec')
    grid = ref._build_grid()
    assert grid.shape == device._build_grid().shape
    reference_cells = np.asarray(ref._assemble_materials(grid, pec_sheets=[], pec_wires=[])[3])
    original = pec.realized_pec_edge_masks
    class ReachedReference(Exception):
        pass
    def check(cells, **kwargs):
        if cells is not None and np.array_equal(np.asarray(cells), reference_cells):
            raise ReachedReference
        return original(cells, **kwargs)
    monkeypatch.setattr(pec, 'realized_pec_edge_masks', check)
    with pytest.raises(NotImplementedError, match='a periodic axis'):
        device.compute_waveguide_s_matrix(n_steps=10, normalize='flux',
            port_reference_sims=[ref, ref])



def _tj_common(freqs, f0):
    return dict(
        mode=(1, 0), mode_type="TE", freqs=freqs, f0=f0,
        ref_offset=3, probe_offset=15, z_range=(0.00, 0.02),
    )


def _tj_sim():
    return Simulation(
        freq_max=10e9, domain=(0.12, 0.12, 0.02),
        boundary={"x": "cpml", "y": "cpml", "z": "pec"}, cpml_layers=10, dx=0.002,
    )


def _tj_device(freqs, f0):
    s = _tj_sim()
    s.add(Box((0.0, 0.0, 0.0), (0.12, 0.04, 0.02)), material="pec")
    s.add(Box((0.0, 0.08, 0.0), (0.04, 0.12, 0.02)), material="pec")
    s.add(Box((0.08, 0.08, 0.0), (0.12, 0.12, 0.02)), material="pec")
    common = _tj_common(freqs, f0)
    s.add_waveguide_port(0.01, y_range=(0.04, 0.08), direction="+x", name="left", **common)
    s.add_waveguide_port(0.11, y_range=(0.04, 0.08), direction="-x", name="right", **common)
    s.add_waveguide_port(0.11, x_range=(0.04, 0.08), direction="-y", name="top", **common)
    return s


def _tj_ref_horizontal(freqs, f0):
    """Straight horizontal guide (walls y in [0,0.04] and [0.08,0.12], full x)
    — the matched continuation for the left and right ports (no top arm)."""
    s = _tj_sim()
    s.add(Box((0.0, 0.0, 0.0), (0.12, 0.04, 0.02)), material="pec")
    s.add(Box((0.0, 0.08, 0.0), (0.12, 0.12, 0.02)), material="pec")
    common = _tj_common(freqs, f0)
    s.add_waveguide_port(0.01, y_range=(0.04, 0.08), direction="+x", name="left", **common)
    s.add_waveguide_port(0.11, y_range=(0.04, 0.08), direction="-x", name="right", **common)
    s.add_waveguide_port(0.11, x_range=(0.04, 0.08), direction="-y", name="top", **common)
    return s


def _tj_ref_vertical(freqs, f0):
    """Straight vertical guide (walls x in [0,0.04] and [0.08,0.12], full y)
    — the matched continuation for the top port (no horizontal arm)."""
    s = _tj_sim()
    s.add(Box((0.0, 0.0, 0.0), (0.04, 0.12, 0.02)), material="pec")
    s.add(Box((0.08, 0.0, 0.0), (0.12, 0.12, 0.02)), material="pec")
    common = _tj_common(freqs, f0)
    s.add_waveguide_port(0.01, y_range=(0.04, 0.08), direction="+x", name="left", **common)
    s.add_waveguide_port(0.11, y_range=(0.04, 0.08), direction="-x", name="right", **common)
    s.add_waveguide_port(0.11, x_range=(0.04, 0.08), direction="-y", name="top", **common)
    return s


def _tj_pocket_horizontal(freqs, f0):
    """The horizontal reference with the top port in a closed air pocket
    (x 40..80 mm, y 84..120 mm) behind a 4 mm PEC floor: the main guide is the
    straight horizontal guide, and the undriven top port terminates a stub
    instead of sitting inside the block. A reference port's section is
    admitted on the reference's own model, as on a direct entry (#2058)."""
    s = _tj_sim()
    s.add(Box((0.0, 0.0, 0.0), (0.12, 0.04, 0.02)), material="pec")
    s.add(Box((0.0, 0.08, 0.0), (0.04, 0.12, 0.02)), material="pec")
    s.add(Box((0.08, 0.08, 0.0), (0.12, 0.12, 0.02)), material="pec")
    s.add(Box((0.04, 0.08, 0.0), (0.08, 0.084, 0.02)), material="pec")
    common = _tj_common(freqs, f0)
    s.add_waveguide_port(0.01, y_range=(0.04, 0.08), direction="+x", name="left", **common)
    s.add_waveguide_port(0.11, y_range=(0.04, 0.08), direction="-x", name="right", **common)
    s.add_waveguide_port(0.11, x_range=(0.04, 0.08), direction="-y", name="top", **common)
    return s


def _tj_pocket_vertical(freqs, f0):
    """The vertical reference with the left and right ports in closed air
    pockets (y 40..80 mm, x 0..36 and 84..120 mm) behind 4 mm PEC walls."""
    s = _tj_sim()
    s.add(Box((0.0, 0.0, 0.0), (0.04, 0.04, 0.02)), material="pec")
    s.add(Box((0.0, 0.08, 0.0), (0.04, 0.12, 0.02)), material="pec")
    s.add(Box((0.036, 0.04, 0.0), (0.04, 0.08, 0.02)), material="pec")
    s.add(Box((0.08, 0.0, 0.0), (0.12, 0.04, 0.02)), material="pec")
    s.add(Box((0.08, 0.08, 0.0), (0.12, 0.12, 0.02)), material="pec")
    s.add(Box((0.08, 0.04, 0.0), (0.084, 0.08, 0.02)), material="pec")
    common = _tj_common(freqs, f0)
    s.add_waveguide_port(0.01, y_range=(0.04, 0.08), direction="+x", name="left", **common)
    s.add_waveguide_port(0.11, y_range=(0.04, 0.08), direction="-x", name="right", **common)
    s.add_waveguide_port(0.11, x_range=(0.04, 0.08), direction="-y", name="top", **common)
    return s


def _tj_refs(freqs, f0):
    return [
        _tj_pocket_horizontal(freqs, f0),
        _tj_pocket_horizontal(freqs, f0),
        _tj_pocket_vertical(freqs, f0),
    ]


def test_port_reference_sims_clearance_advisory_fires(monkeypatch):
    """Measured reference planes near the junction must fire the clearance
    advisory. The band is kept below the TE20 cutoff (fc2 = C0/a = 7.5 GHz for
    a = 0.04 m) so the advisory is not skipped for an in-band higher mode.
    Patch ``rfx.sparams.waveguide.extract_waveguide_s_matrix_flux`` because the waveguide function resolves its own module global rather than the ``rfx.api._sparams`` re-export.
    """
    freqs = jnp.linspace(4.5e9, 6.5e9, 3)
    f0 = 5.5e9

    class ReachedExtractor(Exception):
        pass

    def stop_before_solve(*args, **kwargs):
        raise ReachedExtractor

    monkeypatch.setattr(
        "rfx.sparams.waveguide.extract_waveguide_s_matrix_flux",
        stop_before_solve,
    )
    with pytest.warns(UserWarning) as record, pytest.raises(ReachedExtractor):
        _tj_device(freqs, f0).compute_waveguide_s_matrix(
            num_periods=8, normalize="flux", port_reference_sims=_tj_refs(freqs, f0),
        )
    findings = [w.message for w in record
                if getattr(w.message, "code", None) == "port_junction_probe_clearance"]
    assert [finding.loc for finding in findings] == ["port:0", "port:1", "port:2"]
    assert all(finding.severity == "warning" for finding in findings)


@pytest.mark.parametrize("subpixel_smoothing", [None, "kottke_pec"])
def test_identical_port_references_have_no_junction_clearance_advisory(
    monkeypatch, subpixel_smoothing,
):
    """Kottke clearing solver edge masks must not erase advisory geometry.
    Patch ``rfx.sparams.waveguide.extract_waveguide_s_matrix_flux`` because the waveguide function resolves its own module global rather than the ``rfx.api._sparams`` re-export."""
    freqs = jnp.linspace(4.5e9, 6.5e9, 3)

    class ReachedExtractor(Exception):
        pass

    def stop_before_solve(*args, **kwargs):
        """Kottke must not acquire an additional staircase PEC mask because it owns its inverse-eps tensor."""
        assert (kwargs["pec_edge_masks"] is None) == (
            subpixel_smoothing == "kottke_pec"
        )
        assert all(edges is not None
                   for edges in kwargs["ref_pec_edge_masks_per_port"])
        raise ReachedExtractor

    monkeypatch.setattr(
        "rfx.sparams.waveguide.extract_waveguide_s_matrix_flux",
        stop_before_solve,
    )
    device = _tj_ref_horizontal(freqs, 5.5e9)
    device._waveguide_ports = device._waveguide_ports[:2]
    references = [_tj_ref_horizontal(freqs, 5.5e9) for _ in range(2)]
    for reference in references:
        reference._waveguide_ports = reference._waveguide_ports[:2]
    with warnings.catch_warnings(record=True) as record, pytest.raises(ReachedExtractor):
        warnings.simplefilter("always")
        device.compute_waveguide_s_matrix(
            num_periods=8, normalize="flux", subpixel_smoothing=subpixel_smoothing,
            port_reference_sims=references,
        )
    assert not any(getattr(w.message, "code", None) == "port_junction_probe_clearance"
                   for w in record)


@pytest.mark.parametrize("difference,expected", [
    ("none", False), ("near_sheet", True), ("far_sheet", False),
    ("edge_component", True), ("sigma", True),
    ("device_only", True), ("reference_only", True),
])
def test_junction_clearance_reads_material_and_component_edges(difference, expected):
    """PEC sheets carry no sigma; identical or distant guides stay silent.

    Component changes must remain visible even if the union of PEC edge
    locations is unchanged (different conductor orientations).
    """
    from rfx.api._sparams import _warn_junction_probe_clearance
    from rfx.model.waveguide_modes import PortMedium

    shape = (8, 2, 2)
    dev_sigma = np.zeros(shape)
    ref_sigma = np.zeros(shape)
    dev_edges = [np.zeros(shape, dtype=bool) for _ in range(3)]
    ref_edges = [np.zeros(shape, dtype=bool) for _ in range(3)]
    if difference in ("near_sheet", "far_sheet", "edge_component"):
        plane = 7 if difference == "far_sheet" else 3
        dev_edges[1][plane] = True
    if difference == "edge_component":
        ref_edges[2][3] = True
        np.testing.assert_array_equal(
            np.logical_or.reduce(dev_edges), np.logical_or.reduce(ref_edges),
        )
    if difference == "sigma":
        dev_sigma[3] = 1.0
    if difference == "device_only":
        dev_edges[1][3] = True
        ref_edges = None
    if difference == "reference_only":
        ref_edges[1][3] = True
        dev_edges = None
    cfg = SimpleNamespace(a=0.04, normal_axis="x", ref_x=3, probe_x=7, medium=PortMedium())
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _warn_junction_probe_clearance(
            SimpleNamespace(is_constant=lambda axis: True,
                            boundary_cell=lambda axis, side: 0.02),
            [cfg], dev_sigma, [ref_sigma],
            np.array([4.5e9, 6.5e9]),
            device_pec_edges=dev_edges, ref_pec_edges=[ref_edges],
        )
    findings = [w.message for w in record]
    assert [finding.code for finding in findings] == (
        ["port_junction_probe_clearance"] if expected else []
    )


def test_compact_junction_balances_power_with_matched_references():
    """A lossless T-junction returns all the power below the second mode of its
    arms (7.49 GHz for 40 x 20 mm). The matched reference gives that balance;
    the empty reference lacks the guide walls and is refused. 8 GHz is left
    out: three modes propagate there. After 30 periods 5.2 GHz is still 2.5 % off."""
    freqs = jnp.linspace(5.2e9, 6.6e9, 3)

    def imbalance(**kwargs):
        s = np.asarray(_tj_device(freqs, 6e9).compute_waveguide_s_matrix(
            num_periods=60, normalize="flux", **kwargs).s_params)
        return float(np.max(np.abs(np.sum(np.abs(s) ** 2, axis=0) - 1)))

    assert imbalance(port_reference_sims=_tj_refs(freqs, 6e9)) < 0.02
    with pytest.raises(RfxRefusal, match="'left' is closed by metal drawn inside the domain.*port_reference_sims"):
        imbalance()


def _lossy_slab_guide(walls_drawn, slab=True, **mesh):
    """A 40 x 20 mm guide with a lossy slab, its side walls on the domain faces or drawn inside a wider domain."""
    side = 0.02 if walls_drawn else 0.0
    s = Simulation(freq_max=10e9, domain=(0.12, 0.04 + 2 * side, 0.02), dx=0.004, cpml_layers=8,
                   boundary={"x": "cpml", "y": "cpml" if walls_drawn else "pec", "z": "pec"}, **mesh)
    if walls_drawn:
        s.add(Box((0, 0, 0), (0.12, side, 0.02)), material="pec")
        s.add(Box((0, side + 0.04, 0), (0.12, 2 * side + 0.04, 0.02)), material="pec")
    if slab:
        s.add_material("lossy", eps_r=4.0, sigma=0.2)
        s.add(Box((0.052, side, 0), (0.068, side + 0.04, 0.02)), material="lossy")
    common = dict(mode=(1, 0), mode_type="TE", freqs=jnp.linspace(4.5e9, 6.5e9, 3), f0=5.5e9,
                  y_range=(side, side + 0.04), z_range=(0, 0.02), ref_offset=2, probe_offset=5)
    s.add_waveguide_port(0.012, direction="+x", name="left", **common)
    s.add_waveguide_port(0.108, direction="-x", name="right", **common)
    return s


@pytest.mark.parametrize("normalize", [True, "flux"])
def test_drawn_side_walls_are_refused_without_a_reference_that_keeps_them(normalize, before_step):
    with pytest.raises(RfxRefusal, match=r"'left' is closed by metal drawn inside the domain \(y_lo node plane 20 mm; "
                                         r"y_hi node plane 60 mm\).*normalize=False"):
        _lossy_slab_guide(True).compute_waveguide_s_matrix(n_steps=20, normalize=normalize, skip_preflight=True)


@pytest.mark.parametrize("normalize", [True, "flux"])
def test_a_graded_mesh_names_the_way_that_it_offers(normalize, monkeypatch):
    """``normalize=False`` and ``port_reference_sims`` do not exist there, so the text names neither as a setting."""
    from rfx.runners import nonuniform

    monkeypatch.setattr(nonuniform, "run_nonuniform_path", lambda *a, **k: pytest.fail("the device ran first"))
    sim = _lossy_slab_guide(True, dy_profile=np.full(20, 0.004))
    with pytest.raises(RfxRefusal, match="'left' is closed by metal drawn inside the domain.*domain as wide as the guide "
                                         "and declare its faces PEC, or use a uniform mesh with normalize=False") as told:
        sim.compute_waveguide_s_matrix(n_steps=20, normalize=normalize, skip_preflight=True)
    assert "port_reference_sims" not in str(told.value)


def test_drawn_side_walls_are_refused_for_ports_with_two_modes(before_step):
    sim = Simulation(freq_max=10e9, domain=(0.12, 0.08, 0.02), dx=0.004, cpml_layers=8,
                     boundary={"x": "cpml", "y": "cpml", "z": "pec"})
    for low in (0.0, 0.06):
        sim.add(Box((0, low, 0), (0.12, low + 0.02, 0.02)), material="pec")
    for x, direction in ((0.012, "+x"), (0.108, "-x")):
        sim.add_waveguide_port(x, direction=direction, name=direction, n_modes=2, freqs=np.array([8e9, 9e9]), f0=8.5e9,
                               y_range=(0.02, 0.06), z_range=(0, 0.02), ref_offset=2, probe_offset=5)
    with pytest.raises(RfxRefusal, match="is closed by metal drawn inside the domain.*normalize=False"):
        sim.compute_waveguide_s_matrix(n_steps=20, normalize="flux", skip_preflight=True)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("mode, top, height, named, modes", [
    ((1, 0), 18e9, 0.004, "TE20 travels as well as TE10, from 13.6", 2),
    ((2, 0), 18e9, 0.004, "TE10 travels as well as TE20, from 6.8", 2),
    ((1, 0), 18e9, 0.010, "TE20 travels as well as TE10, from 13.6", 2),
    ((0, 1), 18e9, 0.010, "TE10 travels as well as TE01, from 6.8", 3),
    ((1, 0), 13e9, 0.004, None, None)])
def test_flux_with_one_mode_names_another_mode_that_travels(graded, mode, top, height, named, modes, monkeypatch):
    import jax

    class Stepped(Exception):
        pass

    def scan(*args, **kwargs):
        raise Stepped

    monkeypatch.setattr(jax.lax, "scan", scan)
    kwargs = dict(dy_profile=np.full(22, 1e-3)) if graded else {}
    sim = Simulation(freq_max=20e9, domain=(0.080, 0.022, height), dx=1e-3, cpml_layers=10,
                     boundary={"x": "cpml", "y": "pec", "z": "pec"}, **kwargs)
    for x, direction in ((0.020, "+x"), (0.060, "-x")):
        sim.add_waveguide_port(x, direction=direction, mode=mode, name=direction, freqs=np.array([12.9e9, top]), f0=13e9)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with pytest.raises(Stepped):
            sim.compute_waveguide_s_matrix(n_steps=20, normalize="flux", skip_preflight=True)
    said = [str(w.message) for w in seen if "whole power" in str(w.message)]
    assert len(said) == (2 if named else 0)
    assert all(named in text and f"n_modes={modes} " in text for text in said)


def test_the_two_ways_out_give_the_guide_with_its_walls_on_the_domain():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        def solve(walls_drawn, **kwargs):
            return np.asarray(_lossy_slab_guide(walls_drawn).compute_waveguide_s_matrix(
                n_steps=600, skip_preflight=True, **kwargs).s_params)
        empty = _lossy_slab_guide(True, slab=False)
        np.testing.assert_allclose(solve(True, normalize=False), solve(False, normalize=False), atol=1e-3)
        np.testing.assert_allclose(solve(True, normalize="flux", port_reference_sims=[empty, empty]),
                                   solve(False, normalize="flux"), atol=1e-3)


def _stub_the_solve(monkeypatch):
    import jax
    monkeypatch.setattr(jax.lax, "scan", lambda *a, **k: pytest.fail("stepped a refused reference"))


def test_a_reference_port_inside_pec_is_refused_like_a_direct_entry(monkeypatch):
    """#2058: the straight horizontal guide keeps the top port inside its upper
    block. As a direct entry its section is refused (#1994); as
    ``port_reference_sims[0]`` it used to run, normalizing the device by a mode
    launched inside a conductor. Both now refuse with the same reason."""
    _stub_the_solve(monkeypatch)
    freqs = jnp.linspace(4.5e9, 8.0e9, 6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=r"'top'.*PEC volume.*one homogeneous"):
            _tj_ref_horizontal(freqs, 6e9).compute_waveguide_s_matrix(
                num_periods=30, normalize="flux")
        refs = [_tj_ref_horizontal(freqs, 6e9)] + _tj_refs(freqs, 6e9)[1:]
        with pytest.raises(ValueError, match=r"port_reference_sims\[0\]: .*'top'.*PEC volume.*one homogeneous"):
            _tj_device(freqs, 6e9).compute_waveguide_s_matrix(
                num_periods=30, normalize="flux", port_reference_sims=refs)


def test_a_dispersive_reference_is_refused_not_run_without_its_poles(monkeypatch):
    """The reference run carries no Debye or Lorentz poles; a dispersive
    material in a reference is refused instead of run as a constant (#2058)."""
    from rfx import DebyePole
    _stub_the_solve(monkeypatch)
    freqs = jnp.linspace(4.5e9, 8.0e9, 6)
    refs = _tj_refs(freqs, 6e9)
    refs[2].add_material("debye", eps_r=2.0, debye_poles=[DebyePole(delta_eps=1.5, tau=1e-11)])
    refs[2].add(Box((0.05, 0.02, 0.0), (0.07, 0.03, 0.02)), material="debye")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(NotImplementedError, match=r"port_reference_sims\[2\] declares a dispersive"):
            _tj_device(freqs, 6e9).compute_waveguide_s_matrix(
                num_periods=30, normalize="flux", port_reference_sims=refs)


def test_a_reference_impedance_sheet_is_refused_not_run_without_it(monkeypatch):
    """A surface-impedance sheet reaches assembly only through its collector,
    and the reference run carries no sheet context (#677); a reference that
    declares one is refused instead of run without it (#2058)."""
    _stub_the_solve(monkeypatch)
    freqs = jnp.linspace(4.5e9, 8.0e9, 6)
    refs = _tj_refs(freqs, 6e9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refs[0].add_thin_conductor(Box(((25 - .35) * .002, .06, 0.),
                                      ((35 + .35) * .002, .06, .02)),
                                   sigma_bulk=1e4, surface_impedance_f0=6e9)
        with pytest.raises(NotImplementedError,
                           match=r"port_reference_sims\[0\] declares a surface-impedance sheet"):
            _tj_device(freqs, 6e9).compute_waveguide_s_matrix(
                num_periods=30, normalize="flux", port_reference_sims=refs)


def test_tj_walls_are_realized_where_they_are_drawn():
    """Build-time witness (no solve) for the T-junction's guide width.

    The two horizontal wall blocks are drawn to y = 0.04 m and from
    y = 0.08 m at dx = 2 mm, both on node lines. A volume owns the cells
    its centres fall in and walls both drawn faces, so the realized guide
    runs from node 0.04 m to node 0.08 m — 20 cells, 40.0 mm, the drawn
    gap exactly. This is the same geometry
    ``tests/unit/ports/test_port_aperture_rasterization.py`` measures
    through preflight, asserted here at the source.
    """
    freqs = jnp.linspace(4.5e9, 6.5e9, 3)
    sim = _tj_ref_horizontal(freqs, 5.5e9)
    rz = realized(sim)
    pad = rz.grid.axis_pads[1]
    expected = list(range(pad + 21)) + list(range(pad + 40, rz.grid.shape[1]))
    assert_wall_planes(sim, 1, expected_planes=expected,
                       what="T-junction guide walls")
    inner_lo, inner_hi = pad + 20, pad + 40
    assert (inner_hi - inner_lo) * rz.grid.dx == pytest.approx(0.040, rel=1e-12)


@pytest.mark.parametrize('normalize', [True, 'flux'])
def test_waveguide_vacuum_reference_omits_device_sheet(monkeypatch, normalize):
    from dataclasses import replace
    from rfx.stepping import uniform_loop
    from tests.unit.materials.test_sheet_impedance import _wr90

    sim = _wr90(solved_domain=True)
    sim._thin_conductors = [replace(tc, shape=Box((0.02, 0, 0.005), (0.036, 0.02286, 0.005)))
                            for tc in sim._thin_conductors]
    calls = []
    original = uniform_loop.run

    def observe(*args, **kwargs):
        calls.append(kwargs.get('sheet_impedance'))
        return original(*args, **kwargs)

    monkeypatch.setattr(uniform_loop, 'run', observe)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sim.compute_waveguide_s_matrix(n_steps=16, normalize=normalize, skip_preflight=True)
    assert len(calls) == 4
    assert calls[0] is None and calls[2] is None
    assert calls[1] is not None and calls[3] is not None
