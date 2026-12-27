"""Public entry refusals outside test_cell and the dedicated calculator tests."""

import jax
import numpy as np
import pytest

from rfx import NTFFWitness
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.differentiable_material_fit import differentiable_material_fit
from rfx.runners import _admission as A
from rfx.topology import TopologyDesignRegion, topology_optimize
from tests.contracts import path_disposition as T
from tests.contracts.test_support_table import EXEMPTIONS, SETTINGS
from tests.unit.runners.test_path_disposition_cells import (
    FEATURES, WAVEFORM, _base, _run, _simulation, mm,
)
from tests.unit.sparams.test_waveguide_solver_precision import _guide

_PINS = {"_dt_pin", "_dt_min_cell"}
_SETTINGS = _PINS | {"_interface_eps/dual_average"}
_KERR = "_materials/kerr"
_SHEET = "_thin_conductors/surface_impedance"
_SLAB = "_refinement/slab"
_COAX = "_coaxial_ports/coax_port"
_MSL = "_msl_ports/msl_port"
_GUIDE = "_waveguide_ports/waveguide_port"
_FLOQUET = "_floquet_ports/floquet_port"
_CONFORMAL = "_boundary_spec/conformal"
_CONFORMAL_S = "_boundary_spec/conformal_s_matrix"
_PMC = "_boundary_spec/pmc_face"
_PROFILES = {f"_d{axis}_profile/graded" for axis in "xyz"}

_COVERED_ELSEWHERE = {
    "run_uniform": _PINS,
    "fwd_uniform": _PINS,
    "run_nonuniform": {"_stencil_order"},
    "s_matrix_scan": {_KERR, _COAX},
    "mixed_s_matrix": _SETTINGS | {
        _KERR, _SHEET, "_ports/source", _GUIDE, _CONFORMAL, "_dz_profile/graded",
    },
    "topology_optimize": _SETTINGS | {
        _KERR, _SHEET, "_waveguide_ports/n_modes", _COAX, "_floquet_ports/scan_angle",
        _SLAB, _CONFORMAL,
    },
    "waveguide_s_matrix": _SETTINGS | {
        "_stencil_order", _KERR, "_ports/source", _MSL, _COAX, _FLOQUET, _SLAB,
        _PMC,
    },
    "material_fit": _SETTINGS | {
        "_precision", "_stencil_order", _KERR, _SHEET, "_ports/source",
        "_ports/amplitude_kind", "_ports/passive_port", "_ports/wire_port",
        _MSL, _GUIDE, _COAX, _FLOQUET, "_tfsf/plane_wave", _SLAB, _CONFORMAL, _CONFORMAL_S,
    },
    "vmap_sweep_batched": _SETTINGS | {
        "_precision", "_stencil_order", _KERR, _SLAB, _PMC, _CONFORMAL,
        "_current_moments/block_moments",
    },
}


_MIXED_MODAL = "waveguide/Floquet ports are not part of the validated mixed method"
_WAVEGUIDE_DRIVES = "not supported together with a lumped or wire port, or a soft source (add_source) or TFSF"
_PERIODIC = "not supported with manual periodic-axis overrides"
_EARLIER_REFUSALS = {
    "s_matrix_scan": {
        **{key: 'a uniform dt= pin requires run(conformal_pec="cut_cell_floor")' for key in _PINS},
        "_waveguide_ports/n_modes": "add_waveguide_port(...) uses compute_waveguide_s_matrix()",
        "_floquet_ports/scan_angle": "add_floquet_port(...): Floquet ports are experimental",
        _SLAB: "The subgridded lane is unstable and unverified",
    },
    "mixed_s_matrix": {
        "_ports/amplitude_kind": "does not support bare sources / 0-ohm ports",
        "_waveguide_ports/n_modes": _MIXED_MODAL,
        _FLOQUET: _MIXED_MODAL,
        "_floquet_ports/scan_angle": _MIXED_MODAL,
        _COAX: "coaxial ports need a separate calibration contract",
        "_tfsf/plane_wave": "not supported together with TFSF",
        "_tfsf/closed_box": "not supported together with TFSF",
        _SLAB: "not supported with SBP-SAT subgridding",
        **{key: "non-uniform meshes are outside the validated scope"
           for key in _PROFILES - {"_dz_profile/graded"}},
    },
    "topology_optimize": {
        key: "topology_optimize does not support the resolved non-uniform mesh" for key in _PROFILES
    },
    "waveguide_s_matrix": {
        **{key: _WAVEGUIDE_DRIVES for key in (
            "_ports/amplitude_kind", "_ports/lumped_port", "_ports/passive_port",
            "_ports/wire_port", "_tfsf/plane_wave", "_tfsf/closed_box", _CONFORMAL_S,
        )},
        "_periodic_axes/periodic": _PERIODIC,
        "_floquet_ports/scan_angle": _PERIODIC,
    },
}


def _refusals():
    """test_cell covers executable lanes. Port sweeps fall back to sequential run()."""
    for attr, features in T.TABLE.items():
        if not (T.executable(attr) or attr in SETTINGS):
            continue
        for feature in features:
            key = f"{attr}/{feature}".rstrip("/")
            if key in EXEMPTIONS:
                continue
            for path in T.CALCULATORS if T.executable(attr) else T.PATHS:
                if path in EXEMPTIONS or key in _COVERED_ELSEWHERE.get(path, ()):
                    continue
                if path == "s_matrix_scan" and key in _PROFILES:
                    continue
                if path == "vmap_sweep_batched" and key == _CONFORMAL_S:
                    continue
                cell = T.cell(attr, feature, path)
                if cell.kind != T.REFUSES:
                    continue
                earlier = _EARLIER_REFUSALS.get(path, {}).get(key)
                yield pytest.param(attr, feature, path, earlier, id=f"{key}-{path}")


def _model(attr, feature, path):
    """Register the calculator ports first. Reuse a stored TF/SF declaration
    because add_port and add_tfsf_source reject one another at registration.
    Waveguide registration likewise precedes the periodic-axis override.
    """
    options = {}
    if attr in _PINS:
        options["dt"] = 8e-13
        if attr == "_dt_min_cell":
            options["dt_min_cell"] = .001
    if attr == "_stencil_order":
        options["stencil_order"] = 4
    if path in T.LANES:
        return _base(path, **options)

    domain = (30, 12, 14)
    if feature == "graded":
        profile = np.full(domain["xyz".index(attr[2])], .001)
        profile[5:7] = (.0009, .0011)
        options[attr.removeprefix("_")] = profile
    if attr == "_interface_eps":
        options["interface_eps"] = feature
    boundary = "cpml"
    if feature == "conformal_s_matrix":
        boundary = BoundarySpec(x="cpml", y=Boundary(lo="pec", hi="pec", conformal=True), z="pec")
    sim = _simulation("run_uniform", domain, boundary=boundary, **options)
    sim.add_probe(mm(18, 6, 6), "ez")
    if path == "waveguide_s_matrix" or feature == "n_modes":
        for x, direction in ((.006, "+x"), (.024, "-x")):
            sim.add_waveguide_port(x, direction=direction, n_modes=2 if feature == "n_modes" else 1,
                                   f0=5e9, probe_offset=4, ref_offset=2)
    if (path in ("mixed_s_matrix", "s_matrix_scan", "topology_optimize")
            or feature == "conformal_s_matrix"
            or (path == "material_fit" and (feature == "graded" or attr == "_lumped_rlc"))):
        sim.add_port(mm(4, 6, 6), "ez", impedance=50., waveform=WAVEFORM)
    if path == "mixed_s_matrix":
        sim.add_msl_port(mm(24, 6, 6), width=.002, height=.001, direction="-x",
                         eps_r_sub=2., waveform=WAVEFORM)
    if feature == "amplitude_kind":
        sim.add_source(mm(8, 6, 6), "ez", waveform=WAVEFORM, amplitude_kind="current")
    elif attr == "_ports":
        sim.add_port(mm(8, 6, 6), "ez", impedance=50., excite=feature != "passive_port",
                     extent=.002 if feature == "wire_port" else None)
    elif attr == "_coaxial_ports":
        sim.add_coaxial_port(mm(15, 6, 6), pin_length=.002)
    elif attr == "_floquet_ports":
        sim.add_floquet_port(.004, scan_theta=30. if feature == "scan_angle" else 0.)
    elif attr == "_lumped_rlc":
        element = {"L": 1e-9} if feature == "series_RL" else {"topology": "parallel"}
        sim.add_lumped_rlc(mm(15, 6, 6), "ez", R=10., **element)
    elif attr == "_ntff_witness":
        sim.add_ntff_box(mm(2, 2, 2), mm(24, 10, 12), [5e9],
                         witness=NTFFWitness((0,), ((.7, .2),)))
    elif attr == "_tfsf":
        if path == "mixed_s_matrix":
            sim._tfsf = FEATURES[attr, feature].build("run_uniform", True)._tfsf
        else:
            sim.add_tfsf_source(f0=5e9, margin=3, closed_box=feature == "closed_box")
    elif attr == "_periodic_axes":
        sim._periodic_axes = "y"
    elif attr == "_refinement":
        sim.add_refinement(z_range=(.004, .008), ratio=2)
    elif attr == "_energy_windows":
        sim.add_energy_windows("w", [(1, 3, None)])
    return sim


def _call(sim, path):
    if path in T.LANES:
        return _run(sim, path, FEATURES["_ports", "source"])
    if path == "s_matrix_scan":
        return sim.run(n_steps=4, skip_preflight=True, compute_s_params=True,
                       s_param_freqs=np.array([4e9, 5e9, 6e9]))
    if path == "mixed_s_matrix":
        return sim.compute_mixed_s_matrix(n_steps=4, skip_preflight=True, magnitude_channel="wave")
    if path == "waveguide_s_matrix":
        return sim.compute_waveguide_s_matrix(n_steps=4, skip_preflight=True, normalize=True)
    if path == "topology_optimize":
        region = TopologyDesignRegion(corner_lo=mm(10, 4, 4), corner_hi=mm(12, 6, 6))
        return topology_optimize(sim, region, lambda result: 0., n_iterations=1,
                                 verbose=False, skip_preflight=True)
    if path == "material_fit":
        return differentiable_material_fit(lambda *args: sim, np.zeros((1, 1, 3), complex),
                                           np.array([2e9, 3e9, 4e9]), n_iterations=1, verbose=False)
    pytest.fail(f"Missing public call for {path}")


@pytest.fixture
def no_scan(monkeypatch):
    """Fail on any time-loop entry or scan, including the slab driver's scan
    that ``run_steps`` binds at import."""
    from rfx.stepping import prepared, slab_wrap

    def forbidden(*args, **kwargs):
        pytest.fail("the time loop started before the refusal")

    monkeypatch.setattr(jax.lax, "scan", forbidden)
    monkeypatch.setattr(prepared, "advance", forbidden)
    monkeypatch.setitem(slab_wrap.run_steps.__kwdefaults__, "scan_loop", forbidden)


@pytest.mark.parametrize("attr,feature,path,earlier", list(_refusals()))
def test_public_refusal(attr, feature, path, earlier, no_scan):
    """The public entry must refuse the declared input by name before any scan.

    Where a public guard runs before admission, its named refusal in
    ``_EARLIER_REFUSALS`` stands for the table's words on that cell.
    """
    sim = _model(attr, feature, path)
    assert A.DETECTORS[attr, feature](sim)
    if path in T.CALCULATORS:
        assert (attr, feature) in A.refused(sim, path)
    with pytest.raises((ValueError, NotImplementedError)) as caught:
        _call(sim, path)
    expected = T.cell(attr, feature, path).raises or A.ROW_WORDS[attr, feature]
    message = str(caught.value)
    assert expected in message or (earlier is not None and earlier in message), message
    if path == "mixed_s_matrix" and feature == "conformal_s_matrix":
        assert "refuses conformal PEC" in message


def test_graded_waveguide_refuses_multiple_modes(no_scan):
    """The uniform multimode calculator's graded branch requires single-mode ports."""
    sim = _guide(nonuniform=True, n_modes=2)
    with pytest.raises(NotImplementedError, match="multi-mode ports .* are not supported"):
        _call(sim, "waveguide_s_matrix")
