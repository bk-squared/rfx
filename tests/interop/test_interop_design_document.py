"""Contract tests for the ``rfx-design-ir/v2`` design document.

These tests build ``Simulation`` objects with the real public API, serialise
them, rebuild them, and compare builder state. The current-drive meaning
witness also compares probe traces after reconstruction.

The load-bearing test is :func:`test_round_trip_is_structurally_identical`,
which compares the rebuilt simulation to the original **attribute by
attribute** rather than comparing JSON text — a document can round-trip
through itself while describing a different simulation, which is exactly the
failure mode this feature exists to prevent.  ``_canonical`` records array
dtype and namespace, set membership, and every dataclass / NamedTuple field it
can reach, with one deliberate lenience: a coordinate ``list`` and the
equivalent ``tuple`` compare equal, because the builders accept either and the
choice is not part of the design.

:func:`test_every_simulation_attribute_is_classified` is the anti-drift gate: a
new ``Simulation`` builder field reds it until someone decides whether the
field is design state or not.
The equivalence check skips _boundary_scalar_spec because it is read only with a Floquet port or open TF/SF, whose documents rebuild from the scalar.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx import Simulation
from rfx.api._spec import MATERIAL_LIBRARY, _GeometryEntry, _PortEntry
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.geometry.csg import Box, Cylinder, PolylineWire, Sphere
from rfx.interop import (
    DESIGN_SCHEMA_VERSION,
    SUPPORTED_WAVEFORM_KINDS,
    UnsupportedDesignFeature,
    design_to_dict,
    design_to_json,
    simulation_from_design,
)
from rfx.interop._design import (
    EXCLUDED_SIMULATION_ATTRS,
    EXPORTED_SIMULATION_ATTRS,
    EXPORTED_LAZY_SIMULATION_ATTRS,
    REFUSED_SIMULATION_ATTRS,
    TRACED_ONLY_SIMULATION_ATTRS,
    _PINNED_RECORDS,
    _WAVEFORM_CODECS,
    _predict_legacy_spec,
    live_field_names,
)
from rfx.materials.debye import DebyePole
from rfx.materials.lorentz import LorentzPole
from rfx.sources.sources import (
    CustomWaveform,
    CWSource,
    GaussianPulse,
    ModulatedGaussian,
)



def _graded_microstrip() -> Simulation:
    """Graded z-mesh microstrip with a cylindrical via and a probe."""
    dz = rfx.smooth_grading(
        np.concatenate(
            [np.full(8, 5e-4), np.full(6, 1.5e-4), np.full(16, 5e-4)]
        )
    )
    sim = Simulation(
        freq_max=20e9,
        domain=(0.020, 0.012, 0.0),
        dx=5e-4,
        boundary="cpml",
        cpml_layers=8,
        dz_profile=dz,
    )
    sim.add_material("fr4", eps_r=4.3, sigma=0.01)
    sim.add(Box(corner_lo=(0.0, 0.0, 0.0), corner_hi=(0.020, 0.012, 0.0015)), material="fr4")
    sim.add(
        Cylinder(center=(0.010, 0.006, 0.0008), radius=3e-4, height=0.0015, axis="z"),
        material="pec",
    )
    sim.add_source((0.004, 0.006, 0.002), "ez")
    sim.add_probe((0.014, 0.006, 0.002), "ez")
    return sim


def _waveguide_with_dispersive_slab() -> Simulation:
    """Two-port WR-90-like guide loaded with Debye and Lorentz materials."""
    sim = Simulation(
        freq_max=12e9,
        domain=(0.10, 0.02286, 0.011),
        dx=1e-3,
        boundary="cpml",
        cpml_layers=4,
        cpml_kappa_max=2.0,
    )
    sim.add_material(
        "water_like",
        eps_r=4.9,
        debye_poles=[DebyePole(delta_eps=75.0, tau=9.4e-12)],
    )
    sim.add_material(
        "kerr_lorentz",
        eps_r=2.0,
        lorentz_poles=[LorentzPole(omega_0=1e11, delta=2.0, kappa=1e9)],
        chi3=1e-20,
    )
    sim.add(
        Box(corner_lo=(0.040, 0.0, 0.0), corner_hi=(0.050, 0.02286, 0.01016)),
        material="water_like",
    )
    sim.add(
        Box(corner_lo=(0.050, 0.0, 0.0), corner_hi=(0.055, 0.02286, 0.01016)),
        material="kerr_lorentz",
    )
    sim.add_waveguide_port(
        x_position=0.010,
        y_range=(0.0, 0.02286),
        z_range=(0.0, 0.01016),
        direction="+x",
        f0=10e9,
        name="p1",
        probe_offset=12,
        ref_offset=4,
        freqs=jnp.linspace(8e9, 12e9, 11),
        waveform="modulated_gaussian",
    )
    sim.add_waveguide_port(
        x_position=0.090,
        y_range=(0.0, 0.02286),
        z_range=(0.0, 0.01016),
        direction="-x",
        f0=10e9,
        name="p2",
        calibration_preset="source_to_probe",
        mode=(2, 0),
        n_modes=2,
    )
    sim.add_flux_monitor(
        axis="x",
        coordinate=0.060,
        n_freqs=7,
        size=(0.020, 0.010),
        center=(0.011, 0.005),
        dft_window="tukey",
        dft_window_alpha=0.3,
    )
    sim.add_dft_plane_probe(axis="z", coordinate=0.005, component="ey", freqs=[9e9, 10e9])
    sim.add_ntff_box((0.005, 0.001, 0.001), (0.095, 0.021, 0.009), n_freqs=5)
    return sim


def _coax_cavity() -> Simulation:
    """PEC cavity with a coaxial port (its termination builders left in #1212)."""
    sim = Simulation(freq_max=6e9, domain=(0.040, 0.040, 0.020), dx=5e-4, boundary="pec")
    sim.add_coaxial_port(
        (0.020, 0.020, 0.020),
        "top",
        pin_length=4e-3,
        pin_radius=0.6e-3,
        outer_radius=2.0e-3,
        impedance=50.0,
        waveform=ModulatedGaussian(f0=3e9, bandwidth=0.6, amplitude=2.0, cutoff=4.0),
    )
    sim.add_lumped_rlc((0.010, 0.010, 0.010), "ez", R=50.0, L=1e-9, C=1e-12, topology="series")
    sim.add_thin_conductor(
        Box(corner_lo=(0.005, 0.005, 0.005), corner_hi=(0.015, 0.015, 0.005)),
        sigma_bulk=5.8e4,
        thickness=35e-6,
        eps_r=1.2,
    )
    sim.add_vector_probe((0.020, 0.020, 0.010))
    return sim


def _msl_pair_with_wire_port() -> Simulation:
    """MSL ports with explicit cell-counted probe placement plus a wire port."""
    sim = Simulation(freq_max=10e9, domain=(0.020, 0.006, 0.002), dx=0.5e-3, boundary="pec")
    sim.add_material("sub", eps_r=4.3)
    sim.add(Box(corner_lo=(0.0, 0.0, 0.0), corner_hi=(0.020, 0.006, 0.0005)), material="sub")
    sim.add_msl_port(
        (0.004, 0.003, 0.0),
        width=0.5e-3,
        height=0.5e-3,
        direction="+x",
        n_probe_offset=7,
        n_probe_spacing=3,
        n_probes=4,
        mode="laplace",
        eps_r_sub=4.3,
        name="in",
    )
    sim.add_msl_port(
        (0.016, 0.003, 0.0),
        width=0.5e-3,
        height=0.5e-3,
        direction="-x",
        excite=False,
        name="out",
    )
    sim.add_port(
        (0.010, 0.003, 0.0),
        "ez",
        impedance=75.0,
        extent=0.0005,
        direction="+x",
        reference_plane_cells=3,
        waveform=CWSource(f0=5e9, amplitude=0.5, ramp_steps=20),
    )
    return sim


def _floquet_unit_cell() -> Simulation:
    """Periodic unit cell driven by a Floquet port at a scan angle."""
    spec = BoundarySpec(x="periodic", y="periodic", z="cpml")
    sim = Simulation(
        freq_max=10e9, domain=(0.015, 0.015, 0.030), dx=1e-3, boundary=spec, cpml_layers=8
    )
    sim.add(Sphere(center=(0.0075, 0.0075, 0.015), radius=0.003), material="copper")
    sim.add_floquet_port(0.005, axis="z", scan_theta=20.0, scan_phi=30.0, n_freqs=9, f0=6e9)
    return sim


def _tfsf_scatterer() -> Simulation:
    """Oblique TFSF plane wave on a PEC sphere."""
    sim = Simulation(
        freq_max=10e9, domain=(0.020, 0.020, 0.020), dx=1e-3, boundary="cpml", cpml_layers=6
    )
    sim.add(Sphere(center=(0.010, 0.010, 0.010), radius=0.003), material="pec")
    sim.add_tfsf_source(
        f0=5e9,
        bandwidth=0.7,
        amplitude=2.0,
        margin=4,
        polarization="ey",
        direction="-x",
        angle_deg=15.0,
        waveform="modulated_gaussian",
    )
    return sim


def _subgrid_research_design() -> Simulation:
    """rfx-only SBP-SAT refinement plus a polyline wire."""
    sim = Simulation(freq_max=10e9, domain=(0.020, 0.020, 0.020), dx=1e-3, boundary="pec")
    sim.add_refinement(
        (0.008, 0.012),
        ratio=2,
        xy_margin=0.002,
        tau=0.4,
        validation="research",
        topology="overlap_z_slab",
    )
    sim.add(
        PolylineWire(
            points=((0.005, 0.005, 0.005), (0.015, 0.005, 0.005), (0.015, 0.015, 0.010)),
            radius=3e-4,
        ),
        material="copper",
    )
    return sim


def _mixed_face_boundaries() -> Simulation:
    """PMC face, conformal PEC axis, per-face CPML thickness."""
    spec = BoundarySpec(
        x=Boundary(lo="pec", hi="pec", conformal=True),
        y="pmc",
        z=Boundary(lo="cpml", hi="cpml", lo_thickness=12, hi_thickness=20),
    )
    return Simulation(
        freq_max=10e9, domain=(0.020, 0.020, 0.020), dx=1e-3, boundary=spec, cpml_layers=8
    )


def _legacy_pec_faces() -> Simulation:
    """PEC-face design expressed with the supported constructor."""
    return Simulation(freq_max=10e9, domain=(.020, .020, .020), dx=1e-3,
                      boundary=BoundarySpec(x="cpml", y="cpml",
                                            z=Boundary(lo="pec", hi="cpml")), cpml_layers=6)


def _legacy_periodic_axes() -> Simulation:
    return Simulation(freq_max=10e9, domain=(.020, .020, .020), dx=1e-3,
                      boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"), cpml_layers=6)


def _legacy_all_periodic() -> Simulation:
    """Historical serialized state: preserve old scalar views without the removed API."""
    sim = Simulation(freq_max=10e9, domain=(.020, .020, .020), dx=1e-3,
                     boundary=BoundarySpec.uniform("periodic"))
    sim._boundary = "cpml"
    sim._cpml_layers = 16
    return sim


def _auto_mesh_design() -> Simulation:
    """``dx=None``: the mesh choice is deferred to auto_configure at run time."""
    sim = Simulation(freq_max=10e9, domain=(0.020, 0.020, 0.020), boundary="cpml")
    sim.add_source(
        (0.010, 0.010, 0.010),
        "ez",
        waveform=GaussianPulse(f0=4e9, bandwidth=1.1, amplitude=0.7, cutoff=4.5),
    )
    return sim


def _nonuniform_xy_design() -> Simulation:
    """Explicit per-axis x/y profiles; the constructor synthesises the extent."""
    return Simulation(
        freq_max=10e9,
        domain=(0.030, 0.020, 0.020),
        dx=1e-3,
        boundary="cpml",
        cpml_layers=6,
        dx_profile=np.full(30, 1e-3),
        dy_profile=np.full(20, 1e-3),
    )




def _fourth_order_2d() -> Simulation:
    return Simulation(
        freq_max=10e9,
        domain=(0.020, 0.020, 0.020),
        dx=1e-3,
        boundary="pec",
        mode="2d_tmz",
        stencil_order=4,
    )


def _pec_sheet_and_volume() -> Simulation:
    """Both conductor OWNERSHIP kinds in one document (#931 §1.2/§1.3).

    The corpus already carried a LOSSY thin conductor (``_coax_cavity``'s
    ``sigma_bulk=5.8e4`` foil), so the codec was exercised on the sheet
    operator but never on a PEC SHEET, and never on the sheet-vs-volume
    distinction the lattice ownership contract makes load-bearing. A
    document that cannot tell the two apart round-trips a patch antenna
    into a filled slab.

    Three declarations of metal at nominally the same place:

    * ``add_thin_conductor(..., sigma_bulk=5.8e7)`` — a PEC sheet, one
      node plane, normal E live;
    * a ZERO-EXTENT PEC ``Box`` through ``add()`` — the same sheet, the
      other spelling (§1.5);
    * a one-cell PEC ``Box`` — a VOLUME, walls on both bounding planes and
      the interior shorted.
    """
    sim = Simulation(freq_max=10e9, domain=(0.020, 0.020, 0.020), dx=1e-3,
                     boundary="pec")
    sim.add_thin_conductor(
        Box(corner_lo=(0.004, 0.004, 0.005), corner_hi=(0.016, 0.016, 0.005)),
        sigma_bulk=5.8e7,
    )
    sim.add(Box(corner_lo=(0.004, 0.004, 0.008), corner_hi=(0.016, 0.016, 0.008)),
            material="pec")
    sim.add(Box(corner_lo=(0.004, 0.004, 0.012), corner_hi=(0.016, 0.016, 0.013)),
            material="pec")
    sim.add_source(position=(0.010, 0.010, 0.003), component="ez",
                   amplitude_kind="current")
    sim.add_probe(position=(0.010, 0.010, 0.017), component="ez")
    return sim


def _current_moment_monitor_design() -> Simulation:
    """A soft source and the in-loop block current-moment monitor around it."""
    sim = Simulation(freq_max=12e9, domain=(0.024, 0.024, 0.024), dx=1e-3,
                     boundary="cpml", cpml_layers=6)
    sim.add_source(position=(0.012, 0.012, 0.012), component="ez",
                   amplitude_kind="current")
    sim.add_current_moment_monitor(
        (0.006, 0.006, 0.010), (0.018, 0.018, 0.014), block_size=4e-3,
        freqs=[5e9, 7e9], margin_cells=(2, 1, 0), off_cells=2)
    return sim


def _source_between_ports():
    """One driven and one passive port, a soft source, then a third port."""
    sim = Simulation(freq_max=10e9, domain=(0.024, 0.016, 0.012), dx=2e-3, boundary="pec")
    sim.add_port((0.006, 0.008, 0.006), "ez", impedance=50.0, waveform=GaussianPulse(f0=5e9))
    sim.add_port((0.018, 0.008, 0.006), "ez", impedance=75.0, excite=False)
    sim.add_source((0.012, 0.006, 0.006), "ex", waveform=GaussianPulse(f0=4e9), amplitude_kind="current")
    sim.add_port((0.012, 0.010, 0.006), "ez", impedance=100.0, excite=False)
    return sim


DESIGN_BUILDERS = {
    "graded_microstrip": _graded_microstrip,
    "waveguide_dispersive": _waveguide_with_dispersive_slab,
    "coax_cavity": _coax_cavity,
    "msl_pair_wire_port": _msl_pair_with_wire_port,
    "floquet_unit_cell": _floquet_unit_cell,
    "tfsf_scatterer": _tfsf_scatterer,
    "subgrid_research": _subgrid_research_design,
    "mixed_face_boundaries": _mixed_face_boundaries,
    "legacy_pec_faces": _legacy_pec_faces,
    "legacy_periodic_axes": _legacy_periodic_axes,
    "legacy_all_periodic": _legacy_all_periodic,
    "auto_mesh": _auto_mesh_design,
    "nonuniform_xy": _nonuniform_xy_design,

    "fourth_order_2d": _fourth_order_2d,
    "pec_sheet_and_volume": _pec_sheet_and_volume,
    "current_moment_monitor": _current_moment_monitor_design,
    "source_between_ports": _source_between_ports,
}



def _canonical(value):
    """Reduce builder state to a comparable structure.

    Arrays carry their namespace and dtype, sets compare by membership, and
    every dataclass / NamedTuple / plain-attribute record is walked field by
    field.  ``list`` and ``tuple`` are deliberately conflated: the builders
    accept either for a coordinate and the choice is not design state.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.generic):
        return ("scalar", value.item())
    if isinstance(value, (int, float)):
        return ("scalar", value)
    if isinstance(value, (set, frozenset)):
        return ("set", sorted(repr(_canonical(v)) for v in value))
    if isinstance(value, np.ndarray):
        return ("array", "numpy", str(value.dtype), np.asarray(value).tolist())
    if isinstance(value, jax.Array):
        return ("array", "jax", str(value.dtype), np.asarray(value).tolist())
    if hasattr(value, "_fields"):
        return (
            "record",
            type(value).__name__,
            {name: _canonical(getattr(value, name)) for name in value._fields},
        )
    if isinstance(value, (list, tuple)):
        return ("seq", [_canonical(v) for v in value])
    if isinstance(value, dict):
        return ("map", {k: _canonical(v) for k, v in sorted(value.items())})
    if dataclasses.is_dataclass(value):
        return (
            "record",
            type(value).__name__,
            {f.name: _canonical(getattr(value, f.name)) for f in dataclasses.fields(value)},
        )
    if hasattr(value, "__dict__"):
        return (
            "object",
            type(value).__name__,
            {k: _canonical(v) for k, v in sorted(vars(value).items())},
        )
    return ("repr", repr(value))


def assert_designs_equivalent(original: Simulation, rebuilt: Simulation) -> None:
    """Diff two simulations attribute by attribute over the census inventory.
    The document records each AUTO port's resolved n_probe_offset and n_probe_spacing as explicit, frozen values for reproducibility."""
    diagnostic_attrs = {"_amplitude_kind_warned", "_realization_early_outcomes"}
    assert set(vars(original)) - diagnostic_attrs == set(vars(rebuilt)) - diagnostic_attrs, (
        "the rebuilt simulation carries a different attribute set: "
        f"only in original={sorted(set(vars(original)) - set(vars(rebuilt)))}, "
        f"only in rebuilt={sorted(set(vars(rebuilt)) - set(vars(original)))}"
    )
    mismatched = {}
    skip_attrs = {"_msl_auto_offset_min", "_msl_auto_probe_spacing",
                  "_msl_auto_probe_lengths", "_msl_ports",
                  "_boundary_scalar_spec"} | diagnostic_attrs
    for name in sorted(set(vars(original)) - skip_attrs):
        left = _canonical(getattr(original, name))
        right = _canonical(getattr(rebuilt, name))
        if left != right:
            mismatched[name] = (left, right)
    from rfx.interop._design import _msl_ports_with_resolved_offsets
    left = _canonical(_msl_ports_with_resolved_offsets(original))
    right = _canonical(list(rebuilt._msl_ports))
    if left != right:
        mismatched["_msl_ports (original RESOLVED vs rebuilt)"] = (
            left, right,
        )
    assert not mismatched, "design attributes differ after round trip: " + "; ".join(
        f"{name}: original={left!r} rebuilt={right!r}"
        for name, (left, right) in mismatched.items()
    )



def test_pec_occupancy_model_round_trip_and_legacy_default():
    sim = Simulation(freq_max=10e9, domain=(0.008,) * 3, dx=0.001,
                     boundary="pec", pec_occupancy_model="kottke")
    payload = design_to_json(sim)
    document = json.loads(payload)
    assert document["solver"]["pec_occupancy_model"] == "kottke"
    rebuilt = simulation_from_design(document)
    assert rebuilt._pec_occupancy_model == "kottke"
    assert_designs_equivalent(sim, rebuilt)

    del document["solver"]["pec_occupancy_model"]
    legacy = simulation_from_design(document)
    assert legacy._pec_occupancy_model == "edge_keep"
    assert design_to_dict(legacy)["solver"]["pec_occupancy_model"] == "edge_keep"


def test_every_simulation_attribute_is_classified():
    """Every builder attribute is either exported or explicitly excluded.

    A new ``self._*`` field in ``Simulation.__init__`` reds this test until a
    decision is recorded in ``rfx/interop/_design.py``.
    """
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="cpml")
    live = set(vars(sim))
    constructor = set(EXPORTED_SIMULATION_ATTRS) | set(TRACED_ONLY_SIMULATION_ATTRS)
    classified = constructor | set(EXCLUDED_SIMULATION_ATTRS)

    assert not live - classified, (
        f"Simulation carries unclassified design state {sorted(live - classified)}; "
        f"add each name to EXPORTED_SIMULATION_ATTRS or "
        f"TRACED_ONLY_SIMULATION_ATTRS in rfx/interop/_design.py"
    )
    assert constructor == live, (
        "the constructor-state inventory has drifted: "
        f"stale={sorted(constructor - live)}, "
        f"missing={sorted(live - constructor)}"
    )
    assert not set(EXCLUDED_SIMULATION_ATTRS) & live, (
        "an attribute listed as excluded is set by the constructor: "
        f"{sorted(set(EXCLUDED_SIMULATION_ATTRS) & live)}"
    )
    assert not set(EXPORTED_LAZY_SIMULATION_ATTRS) & live, (
        "a lazy exported declaration is set by the constructor: "
        f"{sorted(set(EXPORTED_LAZY_SIMULATION_ATTRS) & live)}"
    )
    assert not set(EXPORTED_SIMULATION_ATTRS) & set(TRACED_ONLY_SIMULATION_ATTRS)


def test_every_declaration_has_exactly_one_document_disposition():
    from rfx import _declarations
    from rfx.interop import _design

    declarations = set(dict(_declarations.DECLARATIONS))
    excluded = set(_design.EXCLUDED_SIMULATION_ATTRS)
    inventories = (
        _design.EXPORTED_SIMULATION_ATTRS,
        _design.EXPORTED_LAZY_SIMULATION_ATTRS,
        _design.TRACED_ONLY_SIMULATION_ATTRS,
        _design.REFUSED_SIMULATION_ATTRS,
    )
    counts = {name: sum(name in inventory for inventory in inventories)
              for name in declarations}
    wrong = {name: count for name, count in counts.items() if count != 1}
    assert not wrong, f"declarations need exactly one document disposition: {wrong}"
    assert not declarations & excluded, f"silently excluded declarations: {declarations & excluded}"
    assert excluded <= set(dict(_declarations.NOT_DECLARATIONS)), (
        f"excluded state is not NOT_DECLARATIONS: {excluded - set(dict(_declarations.NOT_DECLARATIONS))}"
    )


def _dft_region_design():
    sim = Simulation(freq_max=10e9, domain=(0.012, 0.010, 0.008), dx=0.001, boundary="pec")
    sim.add_dft_plane_probe(axis="z", coordinate=0.006, component="ez",
                            n_freqs=2, name="cropped", region=(1, 7, 2, 5))
    sim.add_dft_plane_probe(axis="z", coordinate=0.006, component="ez",
                            n_freqs=2, name="full")
    return sim


def test_dft_plane_region_round_trip_preserves_built_window():
    from rfx.measurement.setup import build_planes

    original = _dft_region_design()
    document = json.loads(design_to_json(original))
    rebuilt = simulation_from_design(document)
    assert getattr(rebuilt, "_dft_plane_regions", {}) == original._dft_plane_regions == {"cropped": (1, 7, 2, 5)}
    assert "full" not in rebuilt._dft_plane_regions
    assert document["observables"]["dft_planes"][0]["region"] == [1, 7, 2, 5]
    assert document["observables"]["dft_planes"][1]["region"] is None
    source_probes = build_planes(original, original._build_grid(), 1)
    rebuilt_probes = build_planes(rebuilt, rebuilt._build_grid(), 1)
    assert source_probes[0].region == rebuilt_probes[0].region == (1, 7, 2, 5)
    assert source_probes[0].accumulator.shape == rebuilt_probes[0].accumulator.shape == (2, 6, 3)
    assert source_probes[1].region is rebuilt_probes[1].region is None
    assert source_probes[1].accumulator.shape == rebuilt_probes[1].accumulator.shape


def test_time_recorded_dft_plane_selection_is_refused():
    sim = _dft_region_design()
    sim._time_recorded_dft_planes = {"full"}
    with pytest.raises(UnsupportedDesignFeature, match="time-recorded DFT plane"):
        design_to_dict(sim)


def test_legacy_dft_planes_without_region_load_as_full_planes():
    from rfx.measurement.setup import build_planes

    document = design_to_dict(_dft_region_design())
    for entry in document["observables"]["dft_planes"]:
        del entry["region"]
    rebuilt = simulation_from_design(document)
    assert getattr(rebuilt, "_dft_plane_regions", {}) == {}
    assert all(probe.region is None for probe in build_planes(rebuilt, rebuilt._build_grid(), 1))
    assert all(entry["region"] is None for entry in design_to_dict(rebuilt)["observables"]["dft_planes"])
    assert all("region" not in entry for entry in document["observables"]["dft_planes"])


def test_every_builder_method_is_covered_by_the_document():
    """Each public builder is exported, desugared, or explicitly refused."""
    builders = {
        name
        for name in dir(Simulation)
        if name == "add" or name.startswith("add_")
    }
    refused = {"add_wall_loss": "_wall_losses", "add_energy_windows": "_energy_windows"}
    assert all(REFUSED_SIMULATION_ATTRS[attr] == "refused" for attr in refused.values())
    desugaring = {
        "add_polarized_source",
        "add_vector_probe",
    }
    expected = {
        "add",
        "add_coaxial_port",
        "add_dft_plane_probe",
        "add_floquet_port",
        "add_flux_monitor",
        "add_lumped_rlc",
        "add_material",
        "add_msl_port",
        "add_ntff_box",
        "add_current_moment_monitor",
        "add_pinned_sheet",
        "add_port",
        "add_probe",
        "add_refinement",
        "add_source",
        "add_thin_conductor",
        "add_tfsf_source",
        "add_waveguide_port",
    } | desugaring | refused.keys()
    assert builders == expected, (
        "the Simulation builder surface has changed; confirm the new method's "
        "state is exported or refused and update this list: "
        f"new={sorted(builders - expected)}, gone={sorted(expected - builders)}"
    )


@pytest.mark.parametrize("cls,fields", _PINNED_RECORDS, ids=lambda v: getattr(v, "__name__", ""))
def test_record_field_registry_is_pinned(cls, fields):
    """The per-entry field registry matches the live record class exactly."""
    assert set(live_field_names(cls)) == set(fields), (
        f"{cls.__name__} fields drifted from rfx/interop/_design.py: "
        f"live={sorted(live_field_names(cls))}, recorded={sorted(fields)}"
    )


def test_port_entry_registry_is_pinned():
    """``_PortEntry`` splits across two sections, so it is pinned separately.

    Every live field must be recorded by at least one family's registry.
    ``amplitude_kind`` is the one soft-source-only field (add_port cannot set
    it; the exporter refuses a lumped entry carrying a non-None value) — any
    new asymmetry between the registries must be a deliberate decision here.
    """
    from rfx.interop._design import _LUMPED_PORT_FIELDS, _SOFT_SOURCE_FIELDS

    assert set(live_field_names(_PortEntry)) == (
        set(_LUMPED_PORT_FIELDS) | set(_SOFT_SOURCE_FIELDS)
    )
    assert set(_SOFT_SOURCE_FIELDS) - set(_LUMPED_PORT_FIELDS) == {"amplitude_kind"}


def test_waveform_registry_is_pinned():
    for kind, codec in _WAVEFORM_CODECS.items():
        live = tuple(f.name for f in dataclasses.fields(codec.cls))
        assert live == codec.fields, (
            f"{codec.cls.__name__} (kind {kind!r}) fields drifted: live={live}, "
            f"recorded={codec.fields}"
        )
    assert SUPPORTED_WAVEFORM_KINDS == tuple(sorted(_WAVEFORM_CODECS))
    assert CustomWaveform not in {c.cls for c in _WAVEFORM_CODECS.values()}


def test_both_boundary_construction_paths_are_reproduced():
    """The same ``BoundarySpec`` reached two ways is not the same builder state.

    ``boundary="pec"`` and ``BoundarySpec.uniform("pec")`` produce an identical
    ``_boundary_spec`` but different ``_pec_faces`` (empty vs all six faces), so
    an importer that always hands the spec to the constructor would silently
    change every legacy PEC cavity.  Both paths must round-trip.
    """
    legacy = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    spec = Simulation(
        freq_max=10e9,
        domain=(0.02, 0.02, 0.02),
        dx=1e-3,
        boundary=BoundarySpec.uniform("pec"),
    )

    assert legacy._boundary_spec == spec._boundary_spec
    assert legacy._pec_faces == set()
    assert spec._pec_faces == {"x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi"}

    for original in (legacy, spec):
        assert_designs_equivalent(original, simulation_from_design(design_to_dict(original)))


def test_non_floquet_tmz_explicit_cpml_keeps_main_boundary_model():
    from rfx.boundaries.model import Axis, BoundaryModel, Face, Features, Kind

    original = Simulation(
        freq_max=10e9, domain=(.012, .013, .001), dx=.001, mode="2d_tmz",
        boundary=BoundarySpec.uniform("cpml"), cpml_layers=4,
    )
    rebuilt = simulation_from_design(json.loads(json.dumps(design_to_dict(original))))
    expected = BoundaryModel(
        faces=tuple(Face(f"{axis}_{side}", Kind.ABSORBER, "declared", 4)
                    for axis in "xy" for side in ("lo", "hi"))
        + (Face("z_lo", Kind.PEC, "declared"), Face("z_hi", Kind.PEC, "declared")),
        axes=(Axis("x", False, None, False), Axis("y", False, None, False),
              Axis("z", True, None, False)),
        absorber_type="cpml",
        absorber_parameters=(("R_asymptotic", 1e-15), ("alpha_max", 0.05000000074505806),
                             ("kappa_max", 1.0), ("order", 3)),
        requirements=(),
        departures=("z_lo: declared ABSORBER; 2d_tmz equivalent PEC; fixed in B5",
                    "z_hi: declared ABSORBER; 2d_tmz equivalent PEC; fixed in B5"),
        mode="2d_tmz",
        declaration=Features(layers=4, absorber_parameters=(("kappa_max", 1.0),),
                             explicit_faces=True, origin="declared",
                             domain=(.012, .013, .001)),
    )
    assert original._floquet_ports == rebuilt._floquet_ports == []
    assert original.boundary_model() == expected
    assert rebuilt.boundary_model() == expected


def test_all_periodic_legacy_design_keeps_its_absorber_fields():
    """The legacy fallback branch: the spec alone would derive pec/0 layers."""
    original = _legacy_all_periodic()
    assert (original._boundary, original._cpml_layers) == ("cpml", 16)
    assert original._boundary_spec.absorber_type is None

    rebuilt = simulation_from_design(design_to_dict(original))
    assert_designs_equivalent(original, rebuilt)


def test_legacy_spec_mirror_matches_the_builder():
    """``_predict_legacy_spec`` mirrors ``Simulation._build_spec_from_legacy``."""
    cases = [
        ("cpml", set(), ""),
        ("pec", set(), ""),
        ("cpml", {"z_lo"}, ""),
        ("cpml", {"x_lo", "y_hi"}, ""),
        ("cpml", set(), "xy"),
        ("pec", set(), "xyz"),
        ("cpml", {"z_lo"}, "x"),
    ]
    for boundary, pec_faces, periodic in cases:
        sim = Simulation(
            freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="cpml"
        )
        sim._boundary = boundary
        sim._pec_faces = set(pec_faces)
        sim._periodic_axes = periodic
        assert sim._build_spec_from_legacy() == _predict_legacy_spec(
            boundary, pec_faces, periodic
        ), f"mirror diverged for {(boundary, sorted(pec_faces), periodic)}"



@pytest.mark.parametrize("name", sorted(DESIGN_BUILDERS))
def test_round_trip_is_structurally_identical(name):
    original = DESIGN_BUILDERS[name]()
    document = design_to_dict(original)
    rebuilt = simulation_from_design(document)
    assert_designs_equivalent(original, rebuilt)


def _mutate_waveform_cutoff(sim):
    entry = sim._ports[0]
    sim._ports[0] = dataclasses.replace(
        entry, waveform=dataclasses.replace(entry.waveform, cutoff=4.5)
    )


def _mutate_profile_dtype(sim):
    sim._dz_profile = np.asarray(sim._dz_profile, dtype=np.float32)


def _mutate_profile_values(sim):
    profile = np.array(sim._dz_profile, copy=True)
    profile[0] *= 1.0000001
    sim._dz_profile = profile


def _mutate_shape_parameter(sim):
    entry = sim._geometry[1]
    sim._geometry[1] = dataclasses.replace(
        entry, shape=dataclasses.replace(entry.shape, radius=4e-4)
    )


def _mutate_pec_faces(sim):
    sim._pec_faces = {"z_lo"}


def _mutate_dispersion_pole(sim):
    sim.add_material("fr4", eps_r=4.3, sigma=0.01, debye_poles=[DebyePole(delta_eps=1.0, tau=1e-12)])


def _mutate_probe_component(sim):
    sim._probes[0] = dataclasses.replace(sim._probes[0], component="hx")


@pytest.mark.parametrize(
    "mutate",
    [
        _mutate_waveform_cutoff,
        _mutate_profile_dtype,
        _mutate_profile_values,
        _mutate_shape_parameter,
        _mutate_pec_faces,
        _mutate_dispersion_pole,
        _mutate_probe_component,
    ],
    ids=lambda fn: fn.__name__,
)
def test_the_equivalence_witness_detects_a_difference(mutate):
    """The attribute diff is not vacuous.

    Each mutation is a difference the JSON text would also show, but the point
    is that ``assert_designs_equivalent`` — the helper every round-trip test
    relies on — actually fails when the two simulations differ, including in a
    dtype, a single profile cell, a nested shape parameter and a dispersion
    pole.
    """
    original = _graded_microstrip()
    other = _graded_microstrip()
    mutate(other)

    with pytest.raises(AssertionError, match="design attributes differ"):
        assert_designs_equivalent(original, other)


@pytest.mark.parametrize("name", sorted(DESIGN_BUILDERS))
def test_round_trip_document_is_a_fixed_point(name):
    """Export → import → export reproduces the document byte for byte."""
    original = DESIGN_BUILDERS[name]()
    first = design_to_json(original)
    rebuilt = simulation_from_design(json.loads(first))
    assert design_to_json(rebuilt) == first


@pytest.mark.parametrize("name", sorted(DESIGN_BUILDERS))
def test_design_to_dict_is_byte_stable(name):
    """Two exports of the same simulation produce identical canonical JSON."""
    sim = DESIGN_BUILDERS[name]()
    assert design_to_json(sim) == design_to_json(sim)


@pytest.mark.parametrize("name", sorted(DESIGN_BUILDERS))
def test_document_is_strict_json(name):
    """No NaN/Infinity, and no object needed a ``default=`` fallback."""
    document = design_to_dict(DESIGN_BUILDERS[name]())
    text = json.dumps(document, sort_keys=True, allow_nan=False)
    assert "Traced" not in text, (
        "a traced value leaked into the document as a string — the "
        "export_geometry_json default=str failure mode"
    )
    assert document["schema"] == DESIGN_SCHEMA_VERSION
    assert document["rfx_version"] == rfx.__version__


def test_mesh_profile_is_emitted_value_by_value():
    """A graded profile appears in full, with its dtype, not as a summary."""
    sim = _graded_microstrip()
    document = design_to_dict(sim)
    profile = document["mesh"]["dz_profile"]

    assert profile["container"] == "numpy"
    assert profile["dtype"] == str(sim._dz_profile.dtype)
    assert profile["values"] == list(np.asarray(sim._dz_profile).tolist())
    assert len(profile["values"]) == len(sim._dz_profile)
    assert not {"min", "max", "sum", "present", "shape"} & set(profile)


def test_design_refuses_a_witness_until_the_box_is_replaced():
    sim = Simulation(freq_max=10e9, domain=(0.03,) * 3, dx=0.003, cpml_layers=3)
    box = ((0.006,) * 3, (0.024,) * 3)
    sim.add_ntff_box(*box, freqs=[3e9], witness=rfx.NTFFWitness((0,), ((0.7, 0.2),)))
    for export in (design_to_dict, design_to_json):
        with pytest.raises(UnsupportedDesignFeature, match="NTFFWitness"):
            export(sim)

    sim.add_ntff_box(*box, freqs=[4e9])
    rebuilt = simulation_from_design(json.loads(design_to_json(sim)))
    np.testing.assert_array_equal(rebuilt._ntff[2], [4e9])
    assert getattr(rebuilt, "_ntff_witness", None) is None


def test_ntff_frequencies_are_emitted_in_full():
    """``n_freqs`` is unrecoverable from ``_ntff``, so the array is authoritative."""
    sim = _waveguide_with_dispersive_slab()
    document = design_to_dict(sim)
    freqs = document["observables"]["ntff"]["freqs"]

    assert freqs["container"] == "jax"
    assert freqs["values"] == list(np.asarray(sim._ntff[2]).tolist())
    assert len(freqs["values"]) == 5


def test_current_moment_monitor_round_trips_and_is_absent_when_undeclared():
    """The monitor declaration survives the document; a design without one
    carries no ``observables.current_moments`` key at all, so documents
    written before the monitor existed read back unchanged."""
    from rfx.interop import simulation_from_design
    sim = _current_moment_monitor_design()
    document = design_to_dict(sim)
    cm = document["observables"]["current_moments"]
    assert cm["margin_cells"] == [2, 1, 0] and cm["off_cells"] == 2
    assert cm["order"] == 2 and cm["block_size"] == 4e-3
    assert "observables.current_moments" in [n["path"] for n in document["non_portable"]]
    rebuilt = simulation_from_design(document)
    assert rebuilt._current_moments is not None
    assert design_to_dict(rebuilt) == document
    assert "current_moments" not in design_to_dict(_coax_cavity())["observables"]


def test_source_and_lumped_port_are_separate_sections():
    """``_ports`` holds two objects; the document never asks a reader to guess."""
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim.add_source((0.005, 0.010, 0.010), "ez")
    sim.add_port((0.015, 0.010, 0.010), "ez", impedance=50.0)

    excitations = design_to_dict(sim)["excitations"]

    assert len(excitations["soft_sources"]) == 1
    assert len(excitations["lumped_ports"]) == 1
    assert "impedance" not in excitations["soft_sources"][0]
    assert excitations["lumped_ports"][0]["impedance"] == 50.0



def test_declaration_order_of_ports_and_sources_survives():
    """``port_power(port=...)`` counts both families in declaration order."""
    document = json.loads(design_to_json(_source_between_ports()))
    rebuilt = simulation_from_design(document)
    assert document["excitations"]["port_and_source_order"] == [
        "lumped_ports", "lumped_ports", "soft_sources", "lumped_ports"]
    assert [(p.impedance, p.excite) for p in rebuilt._ports] == [
        (50.0, True), (75.0, False), (0.0, True), (100.0, False)]


def test_a_design_with_its_sources_first_names_no_order():
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim.add_source((0.005, 0.010, 0.010), "ez")
    sim.add_port((0.015, 0.010, 0.010), "ez", impedance=50.0)
    document = design_to_dict(sim)
    assert "port_and_source_order" not in document["excitations"]
    document["excitations"]["port_and_source_order"] = ["soft_sources", "lumped_ports"]
    assert [p.impedance for p in simulation_from_design(document)._ports] == [0.0, 50.0]


@pytest.mark.parametrize("order", [
    ["lumped_ports"], ["lumped_ports", "soft_sources", "lumped_ports"],
    ["lumped_ports", "lumped_ports", "lumped_ports", "lumped_ports"], ["ports"] * 4, "soft_sources", None])
def test_an_order_that_does_not_fit_the_entries_is_refused(order):
    document = design_to_dict(_source_between_ports())
    document["excitations"]["port_and_source_order"] = order
    with pytest.raises(UnsupportedDesignFeature, match="port_and_source_order"):
        simulation_from_design(document)


_FORBIDDEN_KEYS = frozenset(
    {
        "dt",
        "grid",
        "grid_shape",
        "axis_pads",
        "face_layers",
        "inv_dx",
        "inv_dy",
        "inv_dz",
        "nx",
        "ny",
        "nz",
        "results",
        "result",
        "s_params",
        "time_series",
        "fields",
        "energy",
        "preflight",
        "n_steps",
        "num_periods",
        "until_decay",
        "decay_by",
        "compute_s_params",
        "s_param_freqs",
        "s_param_n_steps",
        "snapshot",
        "checkpoint",
        "devices",
        "exchange_interval",
        "skip_preflight",
        "subpixel_smoothing",
        "conformal_pec",
        "conformal_min_weight",
        "radiated_flux_box",
        "flux_env_checks",
        "eps_override",
        "sigma_override",
        "pec_mask_override",
        "rlc_values_override",
        "execution",
    }
)


def _all_keys(value, out=None):
    out = set() if out is None else out
    if isinstance(value, dict):
        out |= set(value)
        for item in value.values():
            _all_keys(item, out)
    elif isinstance(value, list):
        for item in value:
            _all_keys(item, out)
    return out


@pytest.mark.parametrize("name", sorted(DESIGN_BUILDERS))
def test_document_carries_no_derived_or_run_control_state(name):
    keys = _all_keys(design_to_dict(DESIGN_BUILDERS[name]()))
    leaked = keys & _FORBIDDEN_KEYS
    assert not leaked, (
        f"derived/transient/run-control keys leaked into the design document: "
        f"{sorted(leaked)}"
    )


def test_running_a_design_does_not_add_state_the_document_records():
    """Preflight scratch stays out of the document."""
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=2e-3, boundary="pec")
    sim.add_source((0.010, 0.010, 0.010), "ez")
    before = design_to_json(sim)
    sim.preflight()
    assert design_to_json(sim) == before



def test_refuses_traced_mesh_profile():
    """A JAX tracer has no concrete mesh; exporting it would record a placeholder."""

    def export_under_trace(scale):
        profile = jnp.full(20, 1e-3) * scale
        sim = Simulation(
            freq_max=10e9,
            domain=(0.020, 0.020, 0.020),
            dx=1e-3,
            boundary="cpml",
            cpml_layers=4,
            dz_profile=profile,
        )
        return design_to_dict(sim)

    with pytest.raises(UnsupportedDesignFeature, match="tracer"):
        jax.jit(export_under_trace)(1.0)


def test_refuses_mesh_shape_geometry():
    """CAD meshes discard path/scale/translate, so they cannot be described."""
    trimesh = pytest.importorskip("trimesh")
    from rfx.geometry.mesh_import import MeshShape

    mesh = trimesh.creation.box(extents=(0.002, 0.002, 0.002))
    mesh.apply_translation((0.010, 0.010, 0.010))
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim.add(MeshShape(mesh), material="pec")

    with pytest.raises(UnsupportedDesignFeature, match="MeshShape"):
        design_to_dict(sim)


def test_refuses_user_defined_shape():
    """``Shape`` is a Protocol, so an arbitrary class is a legal geometry entry."""

    class WedgeShape:
        def bounding_box(self):
            return ((0.0, 0.0, 0.0), (0.01, 0.01, 0.01))

        def mask(self, grid):  # pragma: no cover
            raise NotImplementedError

        def mask_on_coords(self, *args, **kwargs):  # pragma: no cover
            raise NotImplementedError

    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim.add(WedgeShape(), material="pec")

    with pytest.raises(UnsupportedDesignFeature, match="WedgeShape"):
        design_to_dict(sim)


def test_refuses_custom_waveform():
    """A closure has no serialisable form (add_polarized_source builds these)."""
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim.add_source((0.010, 0.010, 0.010), "ez", waveform=CustomWaveform(func=lambda t: 0.0))

    with pytest.raises(UnsupportedDesignFeature, match="CustomWaveform"):
        design_to_dict(sim)


def test_refuses_circularly_polarized_source():
    """The complex-Jones desugaring stores a CustomWaveform closure."""
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim.add_polarized_source((0.010, 0.010, 0.010), polarization=(1.0, 1.0j))

    with pytest.raises(UnsupportedDesignFeature, match="CustomWaveform"):
        design_to_dict(sim)


def test_refuses_non_finite_number():
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim.add_probe((math.inf, 0.010, 0.010), "ez")

    with pytest.raises(UnsupportedDesignFeature, match="not a finite number"):
        design_to_dict(sim)


def test_refuses_a_one_shot_iterator_shape_parameter():
    """A generator in a shape parameter must not silently vanish on re-export.

    The failure this pins is a whole document, not a message: the first export
    consumed the iterator, so the SECOND export emitted ``points: []`` and
    produced a complete, schema-valid ``rfx-design-ir/v2`` document with the
    wire simply absent — which then survived re-import. ``_SHAPE`` delegates to
    the shape codec and does not re-validate, so the document inherited the
    hole; it is closed in ``rfx/interop/_validate.check_sequence``. This test
    lives at the document level because that is where the consequence was.
    """
    wire = PolylineWire(
        points=(p for p in ((0.0, 0.0, 1e-3), (5e-3, 0.0, 1e-3))), radius=1e-4
    )
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim.add(wire, material="pec")

    with pytest.raises(UnsupportedDesignFeature, match="no length|one-shot"):
        design_to_dict(sim)


def test_a_second_export_never_loses_geometry():
    """Export idempotence over every fixture, as a property.

    A shape parameter that is consumed, cached, or lazily evaluated shows up
    here as a document that shrinks on the second read.
    """
    for name, build in sorted(DESIGN_BUILDERS.items()):
        sim = build()
        first = design_to_dict(sim)
        second = design_to_dict(sim)
        assert len(second["geometry"]) == len(first["geometry"]), name
        assert first == second, name


def test_refuses_soft_source_that_no_builder_could_have_created():
    """``impedance == 0`` with a wire extent is not reachable through add_source."""
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim._ports.append(
        _PortEntry(
            position=(0.010, 0.010, 0.010),
            component="ez",
            impedance=0.0,
            waveform=GaussianPulse(f0=5e9),
            extent=0.002,
        )
    )

    with pytest.raises(UnsupportedDesignFeature, match="soft source"):
        design_to_dict(sim)


def test_refuses_geometry_referencing_an_unknown_material():
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim._geometry.append(
        _GeometryEntry(
            shape=Box(corner_lo=(0.0, 0.0, 0.0), corner_hi=(0.01, 0.01, 0.01)),
            material_name="unobtainium",
        )
    )

    with pytest.raises(UnsupportedDesignFeature, match="unobtainium"):
        design_to_dict(sim)


def test_refuses_a_record_class_that_grew_a_field(monkeypatch):
    """A field added upstream must red the export, not vanish from the document."""
    from rfx.interop import _design

    monkeypatch.setattr(
        _design, "_PROBE_FIELDS", {"position": _design._PROBE_FIELDS["position"]}
    )

    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim.add_probe((0.010, 0.010, 0.010), "ez")

    with pytest.raises(UnsupportedDesignFeature, match="does not record"):
        design_to_dict(sim)



def test_refuses_unknown_top_level_key():
    document = design_to_dict(_graded_microstrip())
    document["execution"] = {"n_steps": 100}

    with pytest.raises(UnsupportedDesignFeature, match="unknown=\\['execution'\\]"):
        simulation_from_design(document)


def test_refuses_missing_top_level_key():
    document = design_to_dict(_graded_microstrip())
    del document["observables"]

    with pytest.raises(UnsupportedDesignFeature, match="missing=\\['observables'\\]"):
        simulation_from_design(document)


def test_refuses_unknown_nested_key():
    document = design_to_dict(_graded_microstrip())
    document["mesh"]["resolution"] = 20

    with pytest.raises(UnsupportedDesignFeature, match="mesh key mismatch"):
        simulation_from_design(document)


def test_refuses_unknown_shape_kind():
    document = design_to_dict(_graded_microstrip())
    document["geometry"][0]["shape"]["kind"] = "torus"

    with pytest.raises(UnsupportedDesignFeature, match="torus"):
        simulation_from_design(document)


def test_refuses_foreign_schema():
    document = design_to_dict(_graded_microstrip())
    document["schema"] = "rfx-scene-artifact-v1"

    with pytest.raises(UnsupportedDesignFeature, match="does not translate"):
        simulation_from_design(document)


def test_refuses_drifted_material_library_value():
    """Library values are version-dependent; a silent substitution is refused."""
    document = design_to_dict(_graded_microstrip())
    assert "pec" in document["material_library"]
    document["material_library"]["pec"]["sigma"] *= 2.0

    with pytest.raises(UnsupportedDesignFeature, match="does not match this rfx version"):
        simulation_from_design(document)


def test_refuses_material_library_name_that_shadows_a_registered_material():
    document = design_to_dict(_graded_microstrip())
    document["material_library"]["fr4"] = document["material_library"]["pec"]

    with pytest.raises(UnsupportedDesignFeature, match="shadows"):
        simulation_from_design(document)


def test_refuses_a_document_the_builders_cannot_reproduce():
    """A recorded extent the constructor overrides is refused, not corrected.

    ``Simulation.__init__`` synthesises ``domain[2]`` from ``sum(dz_profile)``
    when the given extent is non-positive.  A document that records a different
    extent alongside the profile therefore cannot be rebuilt exactly, and the
    importer says so instead of handing back a silently adjusted simulation.
    """
    document = design_to_dict(_graded_microstrip())
    document["domain"]["extent"][2] = 0.0

    with pytest.raises(UnsupportedDesignFeature, match="could not be rebuilt exactly"):
        simulation_from_design(document)


def test_refuses_inconsistent_boundary_sections():
    document = design_to_dict(_graded_microstrip())
    document["boundary"]["legacy"]["boundary"] = "pec"

    with pytest.raises(UnsupportedDesignFeature, match="cannot both be reproduced"):
        simulation_from_design(document)


@pytest.mark.parametrize(
    "path,value",
    [
        (("domain", "freq_max"), "20000000000.0"),
        (("mesh", "dx"), "0.0005"),
        (("boundary", "legacy", "cpml_layers"), "8"),
        (("solver", "stencil_order"), "2"),
    ],
)
def test_refuses_a_quoted_numeric(path, value):
    """``float("1.2e10")`` succeeds, so a quoted numeric must be refused by name.

    The round-trip self-check does catch these, but only with a message showing
    two identical-looking numbers ('rebuilt 2e10 vs document "2e10"'), which
    points the reader at the wrong thing. The coercion names the real cause.
    """
    document = design_to_dict(_graded_microstrip())
    node = document
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value

    with pytest.raises(UnsupportedDesignFeature, match="not a numb|not an integer"):
        simulation_from_design(document)


def test_refuses_a_non_mapping_document():
    with pytest.raises(UnsupportedDesignFeature, match="must be a mapping"):
        simulation_from_design([1, 2, 3])


def test_refuses_summarised_array_payload():
    """The artifacts.py array summary is not a valid mesh profile."""
    document = design_to_dict(_graded_microstrip())
    document["mesh"]["dz_profile"] = {
        "present": True,
        "shape": [30],
        "min": 1.5e-4,
        "max": 5e-4,
        "sum": 0.0159,
    }

    with pytest.raises(UnsupportedDesignFeature, match="container"):
        simulation_from_design(document)



def test_import_does_not_widen_the_floquet_mode_fence():
    document = design_to_dict(_floquet_unit_cell())
    document["excitations"]["floquet_ports"][0]["n_modes"] = 2

    with pytest.raises(NotImplementedError, match="specular"):
        simulation_from_design(document)


def test_import_does_not_widen_the_floquet_polarization_fence():
    document = design_to_dict(_floquet_unit_cell())
    document["excitations"]["floquet_ports"][0]["polarization"] = "tm"

    with pytest.raises(NotImplementedError, match="TM Floquet"):
        simulation_from_design(document)


def test_import_does_not_widen_the_reference_plane_fence():
    """``reference_plane_cells`` needs a wire port; a lumped port is rejected."""
    document = design_to_dict(_msl_pair_with_wire_port())
    document["excitations"]["lumped_ports"][0]["extent"] = None

    with pytest.raises(NotImplementedError, match="wire ports"):
        simulation_from_design(document)


def test_round_trip_preserves_the_tfsf_method_lane():
    """The bloch/methodB lane selects the transverse boundary value problem
    (infinite periodic array vs compact isolated scatterer) — the IR must
    preserve it through a round trip. Pinned on the NON-default value: a codec
    that ever defaulted `method` away would still round-trip 'bloch' cleanly
    while silently importing an oblique isolated-scatterer design as a
    periodic array (PR #461 x #463 drift, PR #472)."""
    sim = Simulation(
        freq_max=10e9, domain=(0.020, 0.020, 0.020), dx=1e-3, boundary="cpml", cpml_layers=6
    )
    sim.add(Sphere(center=(0.010, 0.010, 0.010), radius=0.003), material="pec")
    sim.add_tfsf_source(f0=5e9, polarization="ez", direction="+x", angle_deg=30.0, method="methodB")

    document = design_to_dict(sim)
    assert document["excitations"]["tfsf"]["method"] == "methodB"
    restored = simulation_from_design(document)
    assert restored._tfsf.method == "methodB"
    assert restored._tfsf.angle_deg == 30.0


@pytest.mark.parametrize("closed_box", (False, True))
def test_round_trip_preserves_the_finite_tfsf_box(closed_box):
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3,
                     boundary="cpml", cpml_layers=6)
    sim.add_tfsf_source(closed_box=closed_box)
    document = design_to_dict(sim)
    assert document["excitations"]["tfsf"]["closed_box"] is closed_box
    restored = simulation_from_design(document)
    assert restored._tfsf.closed_box is closed_box
    assert restored.tfsf_box_indices() == sim.tfsf_box_indices()


def test_tfsf_document_requires_explicit_box_semantics():
    """An omitted boundary selector is a missing field even in a document exported before its addition."""
    document = design_to_dict(_tfsf_scatterer())
    del document["excitations"]["tfsf"]["closed_box"]
    with pytest.raises(UnsupportedDesignFeature, match="missing=.*closed_box"):
        simulation_from_design(document)


@pytest.mark.parametrize("value", (0, "false", None))
def test_tfsf_box_selector_must_be_boolean(value):
    document = design_to_dict(_tfsf_scatterer())
    document["excitations"]["tfsf"]["closed_box"] = value
    with pytest.raises(UnsupportedDesignFeature, match="closed_box"):
        simulation_from_design(document)


@pytest.mark.parametrize("closed_box", (False, True))
def test_custom_tfsf_waveform_cannot_be_serialized(closed_box):
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3,
                     boundary="cpml", cpml_layers=6)
    sim.add_tfsf_source(closed_box=closed_box, waveform=CustomWaveform(lambda t: t))
    with pytest.raises(UnsupportedDesignFeature, match="_tfsf.waveform.*CustomWaveform"):
        design_to_dict(sim)


def test_round_trip_preserves_soft_source_amplitude_kind():
    """``amplitude_kind`` is design state (issue #571): 'current' means the
    waveform amplitude is amperes with resolution-independent injected power;
    null means the deprecated per-path legacy meaning. Pinned on the
    NON-default value: a codec that defaulted the field away would still
    round-trip a legacy design cleanly while silently importing a
    current-normalized design with resolution-dependent injected power."""
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim.add_source(
        (0.010, 0.010, 0.010), "ez",
        waveform=GaussianPulse(f0=5e9), amplitude_kind="current",
    )

    document = design_to_dict(sim)
    assert document["excitations"]["soft_sources"][0]["amplitude_kind"] == "current"
    restored = simulation_from_design(document)
    assert restored._ports[0].amplitude_kind == "current"


@pytest.mark.parametrize("kind", [None, "current"])
def test_document_soft_source_preserves_current_meaning(kind):
    sim = Simulation(freq_max=10e9, domain=(0.01, 0.01, 0.01), dx=1e-3, boundary="pec")
    sim.add_source((0.005, 0.005, 0.005), "ez",
                   waveform=GaussianPulse(f0=5e9), amplitude_kind="current")
    sim.add_probe((0.006, 0.005, 0.005), "ez")
    document = design_to_dict(sim)
    document["excitations"]["soft_sources"][0]["amplitude_kind"] = kind
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        restored = simulation_from_design(document)
    assert len(caught) == (1 if kind is None else 0)
    assert document["excitations"]["soft_sources"][0]["amplitude_kind"] is kind
    assert restored._ports[0].amplitude_kind == "current"
    expected = sim.run(n_steps=100, compute_s_params=False, skip_preflight=True)
    actual = restored.run(n_steps=100, compute_s_params=False, skip_preflight=True)
    assert np.max(np.abs(expected.time_series)) > 0
    np.testing.assert_array_equal(actual.time_series, expected.time_series)


def test_refuses_lumped_port_carrying_amplitude_kind():
    """``add_port`` cannot set ``amplitude_kind``, so a lumped entry carrying
    one was not built through the public API and cannot be rebuilt through it."""
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim._ports.append(
        _PortEntry(
            position=(0.010, 0.010, 0.010),
            component="ez",
            impedance=50.0,
            waveform=GaussianPulse(f0=5e9),
            amplitude_kind="current",
        )
    )

    with pytest.raises(UnsupportedDesignFeature, match="amplitude_kind"):
        design_to_dict(sim)


def test_import_does_not_widen_the_tfsf_boundary_fence():
    document = design_to_dict(_tfsf_scatterer())
    document["boundary"]["spec"] = BoundarySpec.uniform("pec").to_dict()
    document["boundary"]["legacy"]["boundary"] = "pec"
    document["boundary"]["legacy"]["cpml_layers"] = 0

    with pytest.raises(ValueError, match="requires cpml_layers > 0"):
        simulation_from_design(document)



_REMOVED_COAXIAL_TERMINATIONS = {
    "coaxial_matched_loads": {
        "port_index": 0, "target_impedance": 50.0, "axial_offset_cells": 2},
    "coaxial_open_terminations": {"port_index": 0, "pin_retract_cells": 2},
    "coaxial_pec_end_caps": {"port_index": 0, "axial_offset_cells": 1},
}


def test_removed_coaxial_termination_keys_export_empty_and_load_empty():
    """The v2 keys stay so a pre-#1212 document without entries still loads."""
    document = design_to_dict(_coax_cavity())
    for key in _REMOVED_COAXIAL_TERMINATIONS:
        assert document["excitations"][key] == []
    simulation_from_design(json.loads(json.dumps(document)))


@pytest.mark.parametrize("key", sorted(_REMOVED_COAXIAL_TERMINATIONS))
def test_removed_coaxial_termination_entry_is_refused_naming_1212(key):
    """A document carrying an entry for a builder removed in #1212 is refused."""
    document = design_to_dict(_coax_cavity())
    document["excitations"][key] = [dict(_REMOVED_COAXIAL_TERMINATIONS[key])]
    with pytest.raises(UnsupportedDesignFeature, match=r"removed") as exc:
        simulation_from_design(document)
    assert f"excitations.{key}" in str(exc.value)
    assert "compute_coaxial_line_reflection" in str(exc.value)


def test_non_portable_annotation_flags_msl_probe_cell_counts():
    paths = {note["path"] for note in design_to_dict(_msl_pair_with_wire_port())["non_portable"]}
    assert "excitations.msl_ports" in paths
    assert "excitations.lumped_ports" in paths


def test_non_portable_annotation_flags_subgridding():
    notes = design_to_dict(_subgrid_research_design())["non_portable"]
    refinement = [note for note in notes if note["path"] == "refinement"]
    assert refinement, f"refinement not annotated: {notes}"
    assert "falsified in 3D" in refinement[0]["reason"]


def test_non_portable_annotation_flags_graded_mesh_and_absorber():
    """An absorber can be defined either by legacy.cpml_layers or by per-face lo_thickness/hi_thickness on a BoundarySpec."""
    paths = {note["path"] for note in design_to_dict(_graded_microstrip())["non_portable"]}
    assert "mesh" in paths
    assert "boundary" in paths


def test_non_portable_annotation_flags_a_per_face_absorber():
    """An absorber defined only by per-face thickness must still be annotated."""
    sim = Simulation(
        freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, cpml_layers=0,
        boundary=BoundarySpec(
            x="pec", y="pec",
            z=Boundary(lo="cpml", hi="cpml", lo_thickness=12, hi_thickness=12)),
    )
    sim.add(Box(corner_lo=(0.005, 0.005, 0.005),
                corner_hi=(0.015, 0.015, 0.015)), material="pec")

    document = design_to_dict(sim)
    assert document["boundary"]["legacy"]["cpml_layers"] == 0, (
        "fixture premise: the legacy scalar must be 0 so only the per-face "
        "thickness defines the absorber"
    )
    notes = {note["path"]: note["reason"] for note in document["non_portable"]}
    assert "boundary" in notes
    assert "z_lo" in notes["boundary"] and "z_hi" in notes["boundary"]


def test_non_portable_annotation_flags_conformal_pec_faces():
    """rfx-only state the branch's own openEMS emitter refuses outright."""
    sim = Simulation(
        freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3,
        boundary=BoundarySpec(
            x=Boundary(lo="pec", hi="pec", conformal=True), y="pmc", z="pmc"),
    )
    sim.add(Box(corner_lo=(0.005, 0.005, 0.005),
                corner_hi=(0.015, 0.015, 0.015)), material="pec")

    paths = {note["path"] for note in design_to_dict(sim)["non_portable"]}
    assert "boundary.spec.x.conformal" in paths


def test_non_portable_annotation_is_empty_for_a_plain_pec_design():
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim.add(Box(corner_lo=(0.0, 0.0, 0.0), corner_hi=(0.01, 0.01, 0.01)), material="fr4")
    sim.add_material("fr4", eps_r=4.3)
    assert design_to_dict(sim)["non_portable"] == []


def test_non_portable_annotation_is_sorted():
    document = design_to_dict(_msl_pair_with_wire_port())
    paths = [note["path"] for note in document["non_portable"]]
    assert paths == sorted(paths)


def test_non_portable_annotation_cannot_be_stripped():
    """Editing the annotation away is refused, not silently accepted.

    Nothing is *applied* from ``non_portable`` on import, but because the
    importer re-exports and compares, a downstream tool cannot delete the
    annotation to make rfx-only state look portable.
    """
    document = design_to_dict(_msl_pair_with_wire_port())
    assert document["non_portable"]
    document["non_portable"] = []

    with pytest.raises(UnsupportedDesignFeature, match="non_portable"):
        simulation_from_design(document)



SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "tests/data/rfx-design-ir-v2.schema.json"
)


@pytest.fixture(scope="module")
def published_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text())


def _schema_at(schema: dict, path: str) -> dict:
    """Resolve a dotted document path to its schema node, stepping into arrays."""
    node = schema
    for part in path.split("."):
        node = node["properties"][part]
        if node.get("type") == "array":
            node = node["items"]
    return node


_SCHEMA_ENTRY_REGISTRIES = [
    ("geometry", "_GEOMETRY_FIELDS"),
    ("thin_conductors", "_THIN_CONDUCTOR_FIELDS"),
    ("excitations.soft_sources", "_SOFT_SOURCE_FIELDS"),
    ("excitations.lumped_ports", "_LUMPED_PORT_FIELDS"),
    ("excitations.msl_ports", "_MSL_PORT_FIELDS"),
    ("excitations.waveguide_ports", "_WAVEGUIDE_PORT_FIELDS"),
    ("excitations.coaxial_ports", "_COAXIAL_PORT_FIELDS"),
    ("excitations.floquet_ports", "_FLOQUET_PORT_FIELDS"),
    ("excitations.lumped_rlc", "_LUMPED_RLC_FIELDS"),
    ("excitations.tfsf", "_TFSF_FIELDS"),
    ("observables.probes", "_PROBE_DOCUMENT_FIELDS"),
    ("observables.dft_planes", "_DFT_PLANE_DOCUMENT_FIELDS"),
    ("observables.flux_monitors", "_FLUX_MONITOR_FIELDS"),
    ("observables.ntff", "_NTFF_FIELDS"),
    ("observables.current_moments", "_CURRENT_MOMENT_FIELDS"),
    ("refinement", "_REFINEMENT_FIELDS"),
]


@pytest.mark.parametrize("path,registry_name", _SCHEMA_ENTRY_REGISTRIES)
def test_schema_entry_fields_match_the_emitter_registry(
    published_schema, path, registry_name
):
    """Every entry family's field set is pinned, not just the section names.

    Runs without ``jsonschema``: it compares the schema document's own
    ``required`` / ``properties`` against the exporter's field registries.
    Older documents omit radius and the absorber opt-in keyword; only a port meter's probe names its edge voltage.
    """
    from rfx.interop import _design

    registry = getattr(_design, registry_name)
    node = _schema_at(published_schema, path)

    optional = {"radius"} if path == "excitations.lumped_ports" else set()
    if path in {"excitations.soft_sources", "excitations.lumped_ports", "observables.probes"}:
        optional.add("allow_in_absorber")
    if path == "observables.probes":
        optional.add("edge_voltage")
    if path == "excitations.coaxial_ports":
        optional.update({"freq_min", "layout_tolerance"})
    if path == "excitations.waveguide_ports":
        optional.add("incident_table_tol")
    if path == "observables.dft_planes":
        optional.add("region")
    assert set(node["required"]) == set(registry) - optional, (
        f"{path}: schema required={sorted(node['required'])} but the emitter "
        f"records {sorted(registry)}"
    )
    assert set(node["properties"]) == set(registry), (
        f"{path}: schema properties={sorted(node['properties'])} but the "
        f"emitter records {sorted(registry)}"
    )
    assert node["additionalProperties"] is False, (
        f"{path}: the document is a closed world; the schema must say so"
    )


def test_schema_vocabularies_are_pinned_to_the_implementation(published_schema):
    """The three closed vocabularies the codecs enforce.

    If one of these grows upstream, this fails rather than the schema silently
    rejecting a document the emitter legitimately produces.
    """
    from rfx.boundaries.spec import BOUNDARY_TOKENS
    from rfx.interop import SUPPORTED_SHAPE_KINDS
    from rfx.interop._design import _ARRAY_CONTAINERS

    defs = published_schema["$defs"]
    assert sorted(defs["shape"]["properties"]["kind"]["enum"]) == sorted(
        SUPPORTED_SHAPE_KINDS
    )
    assert sorted(defs["waveform"]["properties"]["kind"]["enum"]) == sorted(
        SUPPORTED_WAVEFORM_KINDS
    )
    assert sorted(defs["boundary_token"]["enum"]) == sorted(BOUNDARY_TOKENS)
    assert sorted(defs["array_payload"]["properties"]["container"]["enum"]) == sorted(
        _ARRAY_CONTAINERS
    )


@pytest.mark.parametrize("kind", sorted(_WAVEFORM_CODECS))
def test_schema_waveform_params_match_the_codec(published_schema, kind):
    branches = published_schema["$defs"]["waveform"]["allOf"]
    branch = next(
        b for b in branches if b["if"]["properties"]["kind"]["const"] == kind
    )
    node = branch["then"]["properties"]["params"]
    if "$ref" in node:
        ref = node["$ref"].removeprefix("#/$defs/")
        node = published_schema["$defs"][ref]
    assert set(node["required"]) == set(_WAVEFORM_CODECS[kind].fields)
    assert node["additionalProperties"] is False


def test_schema_shape_params_match_the_shape_codec(published_schema):
    from rfx.interop import SUPPORTED_SHAPE_KINDS
    from rfx.interop._shapes import shape_field_names

    branches = published_schema["$defs"]["shape"]["allOf"]
    by_kind = {b["if"]["properties"]["kind"]["const"]: b for b in branches}
    assert set(by_kind) == set(SUPPORTED_SHAPE_KINDS), (
        "the schema pins parameters for a different set of shape kinds than the "
        f"codec supports: schema={sorted(by_kind)}, "
        f"codec={sorted(SUPPORTED_SHAPE_KINDS)}"
    )
    for kind, branch in by_kind.items():
        node = branch["then"]["properties"]["params"]
        assert set(node["required"]) == set(shape_field_names(kind)), (
            f"shape {kind!r}: schema required={sorted(node['required'])} but the "
            f"codec records {sorted(shape_field_names(kind))}"
        )
        assert node["additionalProperties"] is False


@pytest.mark.parametrize("name", sorted(DESIGN_BUILDERS))
def test_emitted_document_validates_against_the_published_schema(
    published_schema, name
):
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(
        instance=design_to_dict(DESIGN_BUILDERS[name]()), schema=published_schema
    )


def test_schema_is_not_vacuous(published_schema):
    """Tamper a valid document; the schema must reject each case.

    A schema whose sections are bare ``{"type": "array"}`` validates anything
    and cannot catch emitter drift, so the strictness itself is worth pinning.
    """
    jsonschema = pytest.importorskip("jsonschema")

    def rejects(mutate, label):
        document = design_to_dict(_waveguide_with_dispersive_slab())
        mutate(document)
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(instance=document, schema=published_schema)

    def unknown_nested_key(d):
        d["mesh"]["resolution"] = 20

    def unknown_entry_field(d):
        d["observables"]["probes"].append(
            {"position": [0.0, 0.0, 0.0], "component": "ez", "gain": 1.0}
        )

    def summarised_profile(d):
        d["mesh"]["dz_profile"] = {
            "present": True,
            "shape": [75],
            "min": 0.000381,
            "max": 0.002,
            "sum": 0.1278,
        }

    def dtype_free_numpy_array(d):
        d["observables"]["ntff"]["freqs"] = {
            "container": "numpy",
            "values": [1e9, 2e9],
        }

    def dtype_on_a_plain_list(d):
        d["observables"]["ntff"]["freqs"] = {
            "container": "list",
            "dtype": "float64",
            "values": [1e9, 2e9],
        }

    def wrong_vector_width(d):
        d["geometry"][0]["shape"]["params"]["corner_lo"] = [0.0, 0.0]

    def unknown_shape_param(d):
        d["geometry"][0]["shape"]["params"]["thickness"] = 1e-3

    def unknown_waveform_kind(d):
        d["excitations"]["soft_sources"] = [
            {
                "position": [0.0, 0.0, 0.0],
                "component": "ez",
                "waveform": {"kind": "custom_waveform", "params": {}},
            }
        ]

    def stringified_number(d):
        d["domain"]["freq_max"] = "1.2e10"

    for mutate in (
        unknown_nested_key,
        unknown_entry_field,
        summarised_profile,
        dtype_free_numpy_array,
        dtype_on_a_plain_list,
        wrong_vector_width,
        unknown_shape_param,
        unknown_waveform_kind,
        stringified_number,
    ):
        rejects(mutate, mutate.__name__)


def test_schema_polyline_cardinality_matches_the_codec(published_schema):
    """Whether an empty point list is legal is the codec's call, not the schema's.

    Pinned as a property rather than a constant so the two cannot drift: the
    codec is the authority, and the schema must agree with whatever it does.
    """
    from rfx.interop import shape_from_dict

    payload = {"kind": "polyline_wire", "params": {"points": [], "radius": 1e-4}}
    try:
        shape_from_dict(payload)
        codec_accepts_empty = True
    except UnsupportedDesignFeature:
        codec_accepts_empty = False

    branch = next(
        b
        for b in published_schema["$defs"]["shape"]["allOf"]
        if b["if"]["properties"]["kind"]["const"] == "polyline_wire"
    )
    declared_min = (
        branch["then"]["properties"]["params"]["properties"]["points"].get("minItems", 0)
    )
    assert (declared_min == 0) is codec_accepts_empty, (
        f"schema minItems={declared_min} but the codec "
        f"{'accepts' if codec_accepts_empty else 'refuses'} an empty point list"
    )


def test_geometry_order_is_semantic_state():
    """Entry order is a last-write-wins paint order, not presentation.

    ``rfx/geometry/csg.py`` applies geometry in order with later shapes
    overwriting earlier ones, so a document that reorders ``geometry``
    describes a different structure. Canonical JSON sorts object keys but must
    never sort this array.
    """
    sub = Box(corner_lo=(0.0, 0.0, 0.0), corner_hi=(0.010, 0.010, 0.002))
    trace = Box(corner_lo=(0.002, 0.002, 0.001), corner_hi=(0.008, 0.008, 0.002))

    first = Simulation(freq_max=10e9, domain=(0.01, 0.01, 0.01), dx=5e-4, boundary="pec")
    first.add_material("fr4", eps_r=4.3)
    first.add(sub, material="fr4")
    first.add(trace, material="pec")

    second = Simulation(freq_max=10e9, domain=(0.01, 0.01, 0.01), dx=5e-4, boundary="pec")
    second.add_material("fr4", eps_r=4.3)
    second.add(trace, material="pec")
    second.add(sub, material="fr4")

    doc_first = design_to_dict(first)
    doc_second = design_to_dict(second)
    assert [e["material_name"] for e in doc_first["geometry"]] == ["fr4", "pec"]
    assert [e["material_name"] for e in doc_second["geometry"]] == ["pec", "fr4"]
    assert design_to_json(first) != design_to_json(second), (
        "the two paint orders produced the same document; geometry order was lost"
    )

    for original in (first, second):
        assert_designs_equivalent(
            original, simulation_from_design(design_to_dict(original))
        )


def test_design_helpers_are_not_added_to_the_pinned_rfx_surface():
    """``rfx.interop`` is the import path; ``rfx.__all__`` stays unchanged."""
    for name in ("design_to_dict", "design_to_json", "simulation_from_design"):
        assert name not in getattr(rfx, "__all__", ()), (
            f"{name} was added to rfx.__all__, which trips the pinned API "
            f"inventory in scripts/check_api_reference.py"
        )
        assert not hasattr(rfx, name)


def test_geometry_and_material_sections_share_the_existing_vocabulary():
    """Shapes and materials use the vocabulary the other layers already use.

    A future ``rfx-experiment/v2`` should be able to fold these sections in
    mechanically rather than growing a fifth shape decoder.
    The config CLI's box spelling is the same token, so a box-only consumer can filter on it without translation.
    """
    from rfx.config._shapes import _SUPPORTED_SHAPES
    from rfx.interop import SUPPORTED_SHAPE_KINDS, material_from_dict

    document = design_to_dict(_graded_microstrip())
    kinds = {entry["shape"]["kind"] for entry in document["geometry"]}
    assert kinds <= set(SUPPORTED_SHAPE_KINDS)
    assert set(_SUPPORTED_SHAPES) <= set(SUPPORTED_SHAPE_KINDS)
    assert "box" in kinds

    for payload in document["materials"].values():
        assert material_from_dict(payload) is not None
    assert set(document["material_library"]) <= set(MATERIAL_LIBRARY)


def test_auto_msl_offset_is_frozen_resolved_in_the_document():
    """Issue #469 representational contract, pinned positively: the document
    records an AUTO port's RESOLVED n_probe_offset (the value the original
    would measure with after the driver-time interval solve), NOT the
    stored lower edge — so a rebuilt design reproduces the original's probe
    placement with an explicit frozen value, and re-export is stable. The
    corresponding census exemption lives in assert_designs_equivalent.

    Geometry = the #469 Sheen-parameter case: stored lower edge 20 cells,
    compliant interval [20, 33] -> resolved midpoint 26 (hand arithmetic in
    tests/unit/sparams/test_msl_probe_offset_interval.py)."""
    sim = Simulation(freq_max=20e9, domain=(0.020, 0.02632, 0.0038), dx=2e-4,
                     boundary="cpml", cpml_layers=8)
    sim.add_material("sub", eps_r=2.2)
    sim.add(Box((0, 0, 0), (0.020, 0.02632, 0.000794)), material="sub")
    sim.add(Box((0.001, 0.01316 - 0.0012065, 0.000794),
                (0.012466, 0.01316 + 0.0012065, 0.000994)), material="pec")
    sim.add(Box((0.012466, 0.003, 0.000794),
                (0.015006, 0.02332, 0.000994)), material="pec")
    sim.add_msl_port(position=(0.0025, 0.01316, 0.0), width=0.002413,
                     height=0.000794, direction="+x", impedance=50.0,
                     eps_r_sub=2.2, name="p1")

    assert sim._msl_ports[0].n_probe_offset == 20
    document = design_to_dict(sim)
    (port_doc,) = document["excitations"]["msl_ports"]
    assert port_doc["n_probe_offset"] == 26
    assert sim._msl_ports[0].n_probe_offset == 20
    assert sim._msl_auto_offset_min == {"p1": 20}

    rebuilt = simulation_from_design(document)
    assert rebuilt._msl_ports[0].n_probe_offset == 26
    assert rebuilt._msl_auto_offset_min == {}
    document2 = design_to_dict(rebuilt)
    assert document2["excitations"]["msl_ports"][0]["n_probe_offset"] == 26


def test_auto_msl_spacing_is_frozen_resolved_in_the_document():
    """Issue #681 sibling of the #469 contract above: the document records
    an AUTO port's RESOLVED (span-widened) n_probe_spacing, not the
    conservative registration default. Geometry = the open-thru case of
    tests/unit/sparams/test_msl_probe_offset_interval.py: registration default 2 cells,
    driver-time span solve widens to 12 (hand arithmetic there)."""
    sim = Simulation(freq_max=20e9, domain=(0.020, 0.02632, 0.0038), dx=2e-4,
                     boundary="cpml", cpml_layers=8)
    sim.add_material("sub", eps_r=2.2)
    sim.add(Box((0, 0, 0), (0.020, 0.02632, 0.000794)), material="sub")
    sim.add(Box((0.001, 0.01316 - 0.0012065, 0.000794),
                (0.019, 0.01316 + 0.0012065, 0.000994)), material="pec")
    sim.add_msl_port(position=(0.0025, 0.01316, 0.0), width=0.002413,
                     height=0.000794, direction="+x", impedance=50.0,
                     eps_r_sub=2.2, name="p1")

    assert sim._msl_ports[0].n_probe_spacing == 2
    document = design_to_dict(sim)
    (port_doc,) = document["excitations"]["msl_ports"]
    assert port_doc["n_probe_spacing"] == 12
    assert sim._msl_ports[0].n_probe_spacing == 2
    assert set(sim._msl_auto_probe_spacing) == {"p1"}

    rebuilt = simulation_from_design(document)
    assert rebuilt._msl_ports[0].n_probe_spacing == 12
    assert rebuilt._msl_auto_probe_spacing == {}
    document2 = design_to_dict(rebuilt)
    assert document2["excitations"]["msl_ports"][0]["n_probe_spacing"] == 12


def _nu_offset_fixture(**profiles):
    DX = 2e-4
    sim = Simulation(freq_max=20e9, domain=(0.020, 0.02632, float(np.sum(profiles["dz_profile"])) if "dz_profile" in profiles else 0.0038), dx=DX,
                     boundary="cpml", cpml_layers=8, **profiles)
    sim.add_material("sub", eps_r=2.2)
    sim.add(Box((0, 0, 0), (0.020, 0.02632, 0.000794)), material="sub")
    sim.add(Box((0.001, 0.01316 - 0.0012065, 0.000794),
                (0.012466, 0.01316 + 0.0012065, 0.000994)), material="pec")
    sim.add(Box((0.012466, 0.003, 0.000794),
                (0.015006, 0.02332, 0.000994)), material="pec")
    sim.add_msl_port(position=(0.0025, 0.01316, 0.0), width=0.002413,
                     height=0.000794, direction="+x", impedance=50.0,
                     eps_r_sub=2.2, name="p1")
    return sim


def _driver_offset(sim):
    """What compute_msl_s_matrix would actually use for this sim."""
    from rfx.api._sparams import _resolve_msl_auto_offsets
    is_nu = any(getattr(sim, n, None) is not None
                for n in ("_dx_profile", "_dy_profile", "_dz_profile"))
    grid = sim._build_nonuniform_grid() if is_nu else sim._build_grid()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (pe,) = _resolve_msl_auto_offsets(sim, list(sim._msl_ports), grid)
    return pe.n_probe_offset


def test_auto_offset_dump_matches_driver_on_dx_profile_nu():
    """PR #478 review MAJOR regression lock: the dumped offset must be the
    one the DRIVER uses, on a non-uniform mesh too.

    The invariant is document == driver; the NUMBER moved 20 -> 26 with
    issue #686. This fixture's ``dx_profile`` is ``np.full(nx, DX)`` — a
    UNIFORM-VALUED profile, which takes the NU code path without grading
    any axis. The old blanket bail-out ("any NU grid -> keep the stored
    lower edge") therefore skipped the #469 interval solve here even
    though the propagation axis has one single cell size to count in.
    Since #686 the solve runs and returns the same 26 the uniform grid
    returns (``test_auto_offset_dump_freezes_the_resolved_value``), and
    the document follows it, which is what this test locks."""
    DX = 2e-4
    nx = int(round(0.020 / DX))
    sim = _nu_offset_fixture(dx_profile=np.full(nx, DX))
    assert sim._msl_auto_offset_min == {"p1": 20}

    document = design_to_dict(sim)
    (port_doc,) = document["excitations"]["msl_ports"]
    assert port_doc["n_probe_offset"] == _driver_offset(sim)
    assert port_doc["n_probe_offset"] == 26


def test_auto_offset_dump_keeps_stored_edge_when_propagation_axis_is_graded():
    """Issue #686 other direction: a GRADED propagation axis still bails.

    The port is '+x' and dx really varies here, so a cell-counted probe
    interval has no single cell size to count in — the stored upstream
    lower edge is kept, and the document freezes that same value."""
    DX = 2e-4
    nx = int(round(0.020 / DX))
    dxp = np.full(nx, DX)
    dxp[nx // 4:3 * nx // 4] = DX * 1.5
    sim = _nu_offset_fixture(dx_profile=dxp)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        document = design_to_dict(sim)
    (port_doc,) = document["excitations"]["msl_ports"]
    assert port_doc["n_probe_offset"] == 20
    assert port_doc["n_probe_offset"] == _driver_offset(sim)
    assert any("interval solve SKIPPED" in str(w.message)
               for w in caught), [str(w.message) for w in caught]


def test_auto_offset_dump_solves_on_a_z_graded_stackup():
    """Issue #686 headline: a dz_profile does not grade x.

    A boundary-fitted z stackup with an x-propagating microstrip used to
    skip the solve silently; the interval is well defined there."""
    dz = 0.2e-3 * 1.07 ** np.arange(14, dtype=float)
    sim = _nu_offset_fixture(dz_profile=dz)
    document = design_to_dict(sim)
    (port_doc,) = document["excitations"]["msl_ports"]
    assert port_doc["n_probe_offset"] == _driver_offset(sim)
    assert port_doc["n_probe_offset"] == 26



def test_a_pec_sheet_and_a_one_cell_volume_round_trip_as_different_objects():
    """§1.2 vs §1.3 survives export and re-import.

    The IR is where a conductor's KIND can be lost without anything
    erroring: a sheet and a one-cell Box differ only in one coordinate,
    and both are schema-valid geometry. Before the contract there was a
    per-entry ``two_plane`` boolean that carried the difference; it is
    gone, and the difference now lives in the declaration itself — a
    zero-extent Box or a ``thin_conductors`` entry is a sheet, anything
    else is a volume. This pins that the document says so and the
    rebuilt Simulation realizes so.
    """
    from rfx.boundaries.pec import realized_wall_planes
    from tests._realized_geometry import realized

    sim = DESIGN_BUILDERS["pec_sheet_and_volume"]()
    doc = design_to_dict(sim)

    thin = doc["thin_conductors"]
    assert len(thin) == 1, thin
    lo = thin[0]["shape"]["params"]["corner_lo"]
    hi = thin[0]["shape"]["params"]["corner_hi"]
    assert lo[2] == hi[2], ("the PEC sheet must round-trip as a ZERO-EXTENT "
                            f"box on its normal axis, got {lo} -> {hi}")
    assert thin[0]["sigma_bulk"] >= 1e6

    boxes = [g["shape"]["params"] for g in doc["geometry"]]
    zero = [b for b in boxes if b["corner_lo"][2] == b["corner_hi"][2]]
    thick = [b for b in boxes if b["corner_lo"][2] != b["corner_hi"][2]]
    assert len(zero) == 1 and len(thick) == 1, boxes

    rebuilt = simulation_from_design(doc)
    rz = realized(rebuilt)
    assert rz.sheet_planes == {2: [5, 8]}, rz.sheet_planes
    cells = sorted(set(np.where(np.asarray(rz.pec_mask))[2]))
    assert cells == [12], cells
    assert realized_wall_planes(rz.edge_masks, 2) == [5, 8, 12, 13], \
        realized_wall_planes(rz.edge_masks, 2)


def test_a_v1_document_is_refused_by_name_not_silently_migrated():
    """A legacy document is a DIFFERENT physics statement, and says so.

    ``two_plane`` was a REQUIRED field of every v1 geometry entry, and its
    two values named two different realizations of the same Box. A reader
    that quietly dropped the key would turn every v1 ``two_plane=False``
    document — the historical default, one wall at the lower node plane —
    into a two-wall volume without a word. The refusal must name the
    field and the change, so a user reading the message knows which of
    their documents moved.
    """
    doc = design_to_dict(DESIGN_BUILDERS["pec_sheet_and_volume"]())
    doc["schema"] = "rfx-design-ir/v1"
    with pytest.raises(UnsupportedDesignFeature) as exc:
        simulation_from_design(doc)
    msg = str(exc.value)
    assert "rfx-design-ir/v1" in msg and "rfx-design-ir/v2" in msg, msg
    assert "two" in msg and "one-cell PEC Box is a volume with both faces now" in msg, msg


def test_a_stray_two_plane_key_is_refused_rather_than_ignored():
    """§1.5: passing the deleted flag is an error, not a deprecation."""
    doc = design_to_dict(DESIGN_BUILDERS["pec_sheet_and_volume"]())
    doc["geometry"][0]["two_plane"] = False
    with pytest.raises(UnsupportedDesignFeature, match="two_plane"):
        simulation_from_design(doc)


@pytest.mark.parametrize("thin", (False, True))
def test_terminated_conductor_references_survive_the_design_round_trip(thin):
    sim = Simulation(domain=(8., 8., 8.), dx=1., freq_max=1e6,
                     boundary="cpml", cpml_layers=2)
    ground = Box((0., 0., 1.), (8., 8., 1.))
    strip = Box((0., 3., 4.), (8., 5., 4.))
    sim.add(ground, material="pec")
    if thin:
        sim.add_thin_conductor(strip, sigma_bulk=5.8e7, thickness=.01)
    else:
        sim.add(strip, material="pec")
    sim.add_port((4., 4., 1.), extent=3., terminates=strip)
    sim.add_coaxial_port((4., 4., 1.), face="bottom", terminates=strip)
    sim.add_msl_port((4., 4., 1.), width=2., height=3., terminates=[])
    document = design_to_dict(sim)
    expected = (("_thin_conductors", 0),) if thin else (("_geometry", 1),)
    for kind in ("lumped_ports", "coaxial_ports"):
        assert document["excitations"][kind][0]["terminates"] == [list(ref) for ref in expected]
    rebuilt = simulation_from_design(document)
    entry = rebuilt._thin_conductors[0] if thin else rebuilt._geometry[1]
    for port in (rebuilt._ports[0], rebuilt._coaxial_ports[0]):
        assert len(port.terminates) == 1 and port.terminates[0].entry is entry
    assert rebuilt._msl_ports[0].terminates == ()
    sheets = []
    rebuilt._assemble_materials(rebuilt._build_grid(), pec_sheets=sheets, pec_wires=[])
    assert np.asarray(sheets[0].footprint)[:, :, 3].all()
    assert not np.asarray(sheets[1].footprint)[:2].any()
    assert not np.asarray(sheets[1].footprint)[-2:].any()


@pytest.mark.parametrize("explicit_empty", (False, True))
def test_msl_default_remains_lazy_through_design_round_trip(explicit_empty):
    sim = Simulation(domain=(8., 8., 8.), dx=1., freq_max=1e6,
                     boundary="cpml", cpml_layers=2)
    sim.add_msl_port((4., 4., 1.), width=2., height=3.,
                     terminates=() if explicit_empty else None)
    document = design_to_dict(sim)
    assert document["excitations"]["msl_ports"][0]["terminates"] == (
        [] if explicit_empty else None)
    rebuilt = simulation_from_design(document)
    rebuilt.add(Box((0., 3., 4.), (8., 5., 4.)), material="pec")
    sheets = []
    rebuilt._assemble_materials(rebuilt._build_grid(), pec_sheets=sheets, pec_wires=[])
    assert int(np.asarray(sheets[0].footprint).sum()) == (39 if explicit_empty else 27)


def test_design_export_uses_current_entry_positions_for_terminations():
    sim = Simulation(domain=(8., 8., 8.), dx=1., freq_max=1e6,
                     boundary="cpml", cpml_layers=2)
    sim.add(Box((.1, .1, 7.), (.2, .2, 7.)), material="pec")
    ground = Box((0., 0., 1.), (8., 8., 1.))
    strip = Box((0., 3., 4.), (8., 5., 4.))
    sim.add(ground, material="pec")
    sim.add(strip, material="pec")
    sim.add_port((4., 4., 1.), extent=3., terminates=strip)
    import copy
    audit = copy.copy(sim)
    audit._geometry = sim._geometry[1:]
    document = design_to_dict(audit)
    assert document["excitations"]["lumped_ports"][0]["terminates"] == [["_geometry", 1]]
    rebuilt = simulation_from_design(document)
    assert rebuilt._ports[0].terminates[0].entry is rebuilt._geometry[1]
    sheets = []
    rebuilt._assemble_materials(rebuilt._build_grid(), pec_sheets=sheets, pec_wires=[])
    assert int(np.asarray(sheets[0].footprint).sum()) == 169
    assert int(np.asarray(sheets[1].footprint).sum()) == 27


def test_older_v2_document_defaults_absorber_opt_in_to_false(published_schema):
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3, boundary="pec")
    sim.add_probe((0.010, 0.010, 0.010), "ez", allow_in_absorber=True)
    sim.add_source((0.005, 0.010, 0.010), "ez", allow_in_absorber=True)
    sim.add_port((0.015, 0.010, 0.010), "ez", impedance=50.0, allow_in_absorber=True)
    document = design_to_dict(sim)
    del document["observables"]["probes"][0]["allow_in_absorber"]
    del document["excitations"]["soft_sources"][0]["allow_in_absorber"]
    del document["excitations"]["lumped_ports"][0]["allow_in_absorber"]

    rebuilt = simulation_from_design(document)
    assert rebuilt._probes[0].allow_in_absorber is False
    assert rebuilt._ports[0].allow_in_absorber is False
    assert rebuilt._ports[1].allow_in_absorber is False

    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(instance=document, schema=published_schema)


@pytest.mark.parametrize("kind", ["probe", "source", "lumped", "wire"])
def test_absorber_opt_in_survives_design_round_trip(kind):
    sim = Simulation(freq_max=25e9, domain=(.01,) * 3, dx=.001, cpml_layers=8)
    position = (-.001, .005, .005)
    if kind == "probe":
        sim.add_probe(position, allow_in_absorber=True)
    elif kind == "source":
        sim.add_source(position, amplitude_kind="field", allow_in_absorber=True)
    else:
        sim.add_port(position, extent=.002 if kind == "wire" else None,
                     allow_in_absorber=True)
    rebuilt = simulation_from_design(design_to_dict(sim))
    entry = (rebuilt._probes if kind == "probe" else rebuilt._ports)[0]
    assert entry.allow_in_absorber is True


@pytest.mark.parametrize("array_type,container", [(np.asarray, "numpy"), (jnp.asarray, "jax")])
def test_float32_profile_round_trip_keeps_domain_and_array_namespace(array_type, container):
    profile = array_type([0.001] * 11, dtype=np.float32)
    sim = Simulation(freq_max=1e9, domain=(0.02, 0.02, 0), dx=0.001,
                     dz_profile=profile, boundary="pec", cpml_layers=0)
    document = design_to_dict(sim)
    recorded = document["mesh"]["dz_profile"]
    assert recorded["container"] == container
    assert recorded["dtype"] == "float32"
    rebuilt = simulation_from_design(document)
    assert isinstance(rebuilt._dz_profile, np.ndarray if container == "numpy" else jax.Array)
    assert rebuilt._dz_profile.dtype == np.dtype("float32")
    expected_extent = float(np.sum(np.asarray(profile)))
    assert rebuilt._domain[2] == expected_extent
    assert np.array_equal(np.asarray(rebuilt._dz_profile), np.asarray(profile))


def test_via_and_paint_materials_round_trip_separately():
    from rfx.geometry.via import Via

    sim = Simulation(freq_max=1e9, domain=(0.02, 0.02, 0.02), dx=0.001,
                     boundary="pec", cpml_layers=0)
    sim.add_material("substrate", eps_r=4.0)
    sim.add(Via(center=(0.01, 0.01), drill_radius=0.001, pad_radius=0.002,
                layers=[(0.005, 0.015)], material="pec"), material="substrate")
    document = design_to_dict(sim)
    entry, = document["geometry"]
    assert entry["material_name"] == "substrate"
    assert entry["shape"]["params"]["material"] == "pec"
    rebuilt = simulation_from_design(document)
    entry, = rebuilt._geometry
    assert entry.material_name == "substrate"
    assert entry.shape.material == "pec"


@pytest.mark.parametrize("frequency", [None, 8.5e9])
def test_thin_conductor_fit_frequency_round_trips(frequency):
    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=0.001,
                     boundary="pec", cpml_layers=0)
    sim.add_thin_conductor(Box((0.004, 0.004, 0.005), (0.016, 0.016, 0.005)),
                           sigma_bulk=5.8e7, surface_impedance_f0=frequency)
    document = design_to_dict(sim)
    assert document["thin_conductors"][0]["surface_impedance_f0"] == frequency
    rebuilt = simulation_from_design(document)
    assert rebuilt._thin_conductors[0].surface_impedance_f0 == frequency


@pytest.mark.parametrize("margin,expected", [(2, (2, 2, 2)), ((1, 2, 3), (1, 2, 3))])
def test_current_moment_scalar_and_triple_margin_export(margin, expected):
    sim = Simulation(freq_max=12e9, domain=(0.024, 0.024, 0.024), dx=0.001,
                     boundary="cpml", cpml_layers=6)
    sim.add_current_moment_monitor((0.006, 0.006, 0.010), (0.018, 0.018, 0.014),
                                   block_size=0.004, freqs=[5e9, 7e9],
                                   margin_cells=margin)
    doc = design_to_dict(sim)
    assert doc["observables"]["current_moments"]["margin_cells"] == list(expected)
    rebuilt = simulation_from_design(doc)
    assert rebuilt._current_moments[5]["margin_cells"] == expected


@pytest.mark.parametrize("interface_eps", ["sampled", "dual_average"])
def test_pinned_timestep_and_interface_rule_round_trip(interface_eps):
    sim = Simulation(freq_max=1e9, domain=(0.01, 0.01, 0.01), dx=0.001,
                     boundary="pec", cpml_layers=0, dt=1e-12,
                     dt_min_cell=0.0008, interface_eps=interface_eps)
    doc = design_to_dict(sim)
    assert doc["solver"]["dt_pin"] == 1e-12
    assert doc["solver"]["dt_min_cell"] == 0.0008
    assert doc["solver"]["interface_eps"] == interface_eps
    rebuilt = simulation_from_design(doc)
    assert rebuilt._dt_pin == 1e-12
    assert rebuilt._dt_min_cell == 0.0008
    assert rebuilt._interface_eps == interface_eps


@pytest.mark.parametrize("omitted", [("freq_min",), ("layout_tolerance",),
                                      ("freq_min", "layout_tolerance")])
def test_coax_layout_declarations_roundtrip_and_legacy_defaults(omitted):
    """Either omitted coax declaration rebuilds at its default without input edits."""
    sim=Simulation(freq_max=4.5e9,domain=(.024,.024,.2),dx=.001,boundary='cpml')
    sim.add_coaxial_port((.012,.012,.004),pin_length=0.,pin_radius=.001,outer_radius=.006,
        freq_min=1.5e9,layout_tolerance=1e-3)
    document=design_to_dict(sim)
    entry=document['excitations']['coaxial_ports'][0]
    assert entry['freq_min']==1.5e9
    assert entry['layout_tolerance']==1e-3
    port=simulation_from_design(document)._coaxial_ports[0]
    assert port.freq_min==1.5e9 and port.layout_tolerance==1e-3
    for field in omitted:
        entry.pop(field)
    before=copy.deepcopy(document)
    legacy=simulation_from_design(document)._coaxial_ports[0]
    assert legacy.freq_min==(None if 'freq_min' in omitted else 1.5e9)
    assert legacy.layout_tolerance==(1e-2 if 'layout_tolerance' in omitted else 1e-3)
    assert document==before
