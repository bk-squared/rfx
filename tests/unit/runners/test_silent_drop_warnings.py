"""A ``Simulation.run`` argument a lane does not implement is refused.

``report_every`` only prints progress, so it stays a warning.

The file keeps its old name because other files cite it. It also carries
the P2.7 preflight checks (PMC/PEC face plus CPML on one axis).
Without a PEC block, conformal_pec=True is a no-op on every lane and passes.
"""

from __future__ import annotations

from tests._wall_axis_declaration import assert_declared_wall_warning
import re
import sys
import warnings

import jax
import numpy as np
import pytest

from rfx import Box, Cylinder, DebyePole, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.simulation import SnapshotSpec


ASKS = {
    "subpixel_smoothing": True,
    "checkpoint": True,
    "snapshot": SnapshotSpec(interval=2, components=("ez",)),
    "until_decay": 1e-3,
    "conformal_pec": True,
}


def _quiet(build):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build()


def _nu_sim(pec=False):
    """Closed (PEC) cavity with a 4-cell graded dz.
    A closed boundary has no decay stop.
    """
    def build():
        sim = Simulation(freq_max=10e9, domain=(2e-3, 2e-3, 4e-3),
                         dx=1e-3, boundary="pec", cpml_layers=0)
        sim._dz_profile = np.full(4, 1e-3)
        if pec:
            sim.add(Box((0.0, 0.0, 2e-3), (1e-3, 1e-3, 3e-3)), material="pec")
        sim.add_source((1e-3, 1e-3, 1e-3), "ex")
        sim.add_probe((1e-3, 1e-3, 3e-3), "ex")
        return sim
    return _quiet(build)


def _distributed_sim(pec=False):
    def build():
        sim = Simulation(freq_max=15e9, domain=(24e-3, 12e-3, 12e-3),
                         dx=1e-3, boundary="pec")
        if pec:
            sim.add(Box((16e-3, 2e-3, 2e-3), (20e-3, 6e-3, 6e-3)),
                    material="pec")
        sim.add_source((6e-3, 6e-3, 6e-3), "ez", amplitude_kind="field")
        sim.add_probe((12e-3, 6e-3, 6e-3), "ez")
        return sim
    return _quiet(build)


def _subgrid_sim(pec=False):
    def build():
        sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02),
                         dx=1e-3, boundary="pec")
        sim.add_refinement((0.012, 0.02), ratio=2, validation="research")
        if pec:
            sim.add(Box((0.002, 0.002, 0.002), (0.005, 0.005, 0.005)),
                    material="pec")
        sim.add_source((0.01, 0.01, 0.017), "ez")
        sim.add_probe((0.012, 0.01, 0.017), "ez")
        return sim
    return _quiet(build)


def _devices():
    devices = jax.devices("cpu")
    assert len(devices) >= 2, "requires the root conftest's two CPU devices"
    return devices[:2]


LANES = {
    "non-uniform": (_nu_sim, "non-uniform mesh", {}),
    "distributed": (_distributed_sim, "distributed multi-device", None),
    "subgridded": (_subgrid_sim, "subgridded (SBP-SAT)", {}),

}

REFUSED = [
    ("non-uniform", "until_decay"),
    ("non-uniform", "conformal_pec"),
    *[(lane, kw) for lane in ("distributed", "subgridded")
      for kw in ASKS if (lane, kw) != ("distributed", "snapshot")],
]


def _refusal(label, kw):
    return rf"(?s)refuses .*the {re.escape(label)} lane.*\b{kw}="


@pytest.mark.parametrize("lane,kw", REFUSED, ids=[f"{a}-{b}" for a, b in REFUSED])
def test_lane_refuses_an_argument_it_does_not_implement(lane, kw):
    build, label, extra = LANES[lane]
    sim = build(pec=(kw == "conformal_pec"))
    kwargs = {"n_steps": 4, "skip_preflight": True, kw: ASKS[kw]}
    if extra is None:
        kwargs["devices"] = _devices()
    with pytest.raises(NotImplementedError, match=_refusal(label, kw)) as info:
        sim.run(**kwargs)
    print(f"[{lane} x {kw}] {info.value}", file=sys.stderr)
    assert "Instead:" in str(info.value)


def test_closed_nu_until_decay_refusal_states_the_absorber_reason():
    """#383: the closed-boundary NU refusal says why, and what works."""
    with pytest.raises(NotImplementedError) as info:
        _nu_sim().run(n_steps=4, until_decay=1e-3, skip_preflight=True)
    msg = str(info.value)
    assert "absorbing" in msg and "point-field fallback" in msg, msg
    assert "set n_steps or num_periods" in msg, msg


def test_conformal_boundary_declaration_is_refused_on_the_nu_lane():
    """``Boundary(conformal=True)`` turns conformal_pec on by itself."""
    def build():
        spec = BoundarySpec(x="pec", y=Boundary(lo="pec", hi="pec",
                                                conformal=True), z="pec")
        sim = Simulation(freq_max=10e9, domain=(2e-3, 2e-3, 4e-3), dx=1e-3,
                         boundary=spec, cpml_layers=0)
        sim._dz_profile = np.full(4, 1e-3)
        sim.add_source((1e-3, 1e-3, 1e-3), "ex")
        sim.add_probe((1e-3, 1e-3, 3e-3), "ex")
        return sim
    sim = _quiet(build)
    with pytest.raises(NotImplementedError,
                       match=_refusal("non-uniform mesh", "conformal_pec")):
        sim.run(n_steps=4, skip_preflight=True)


def test_every_refused_argument_is_named_in_one_error():
    sim = _subgrid_sim(pec=True)
    with pytest.raises(NotImplementedError) as info:
        sim.run(n_steps=4, skip_preflight=True, **ASKS)
    msg = str(info.value)
    assert f"refuses {len(ASKS)} argument(s)" in msg, msg
    for kw in ASKS:
        assert f"  {kw}=" in msg, (kw, msg)


def _wire_sim(nonuniform):
    def build():
        sim = Simulation(freq_max=5e9, domain=(0.02, 0.02, 0.01), dx=1e-3,
                         boundary="pec", cpml_layers=0,
                         **({"dz_profile": np.full(10, 1e-3)}
                            if nonuniform else {}))
        sim.add_port((0.01, 0.01, 0.002), "ez", impedance=50.0, extent=0.006)
        sim.add_probe((0.01, 0.01, 0.005), "ez")
        return sim
    return _quiet(build)


@pytest.mark.parametrize("nonuniform,label", [
    (True, "non-uniform mesh"),
    (False, "uniform single-wire-port S-parameter"),
])
@pytest.mark.parametrize("compute_s_params", [True, None],
                         ids=["asked", "default"])
def test_one_record_lanes_refuse_a_different_s_param_n_steps(
        nonuniform, label, compute_s_params):
    """A lane that reads S from the main run's own port record cannot honour an s_param_n_steps other than that record."""
    sim = _wire_sim(nonuniform)
    with pytest.raises(NotImplementedError,
                       match=_refusal(label, "s_param_n_steps")) as info:
        sim.run(n_steps=20, compute_s_params=compute_s_params,
                s_param_freqs=np.array([2e9, 3e9]), s_param_n_steps=40,
                skip_preflight=True)
    assert "run on a uniform mesh" not in str(info.value)


def test_one_record_remedy_runs():
    """Follow the remedy: drop s_param_n_steps and set n_steps.
    One wire port reads S from the main record, so the only way out of a conflicting s_param_n_steps is the record length itself.
    """
    res = _quiet(lambda: _wire_sim(True).run(
        n_steps=40, compute_s_params=True,
        s_param_freqs=np.array([2e9, 3e9]), skip_preflight=True))
    assert res.s_params is not None and res.s_params.shape[-1] == 2


def _two_wire_sim(nonuniform):
    """S from one record needs isolated drives."""
    def build():
        sim = Simulation(freq_max=5e9, domain=(0.02, 0.02, 0.01), dx=1e-3,
                         boundary="pec", cpml_layers=0,
                         **({"dz_profile": np.full(10, 1e-3)}
                            if nonuniform else {}))
        for index, x in enumerate((0.006, 0.014)):
            sim.add_port((x, 0.01, 0.002), "ez", impedance=50.0,
                         extent=0.006, excite=index == 0)
        return sim
    return _quiet(build)


def test_two_wire_port_nu_remedy_points_to_the_uniform_driver():
    """Two wire ports: the uniform lane drives the S-matrix in its own
    runs, so the uniform-mesh remedy is true, and following it runs."""
    with pytest.raises(NotImplementedError) as info:
        _two_wire_sim(True).run(n_steps=20, compute_s_params=True,
                                s_param_freqs=np.array([2e9, 3e9]),
                                s_param_n_steps=30, skip_preflight=True)
    assert "or run on a uniform mesh" in str(info.value)
    res = _quiet(lambda: _two_wire_sim(False).run(
        n_steps=20, compute_s_params=True, s_param_freqs=np.array([2e9, 3e9]),
        s_param_n_steps=30, skip_preflight=True))
    assert res.s_params is not None and res.s_params.shape == (2, 2, 2)


@pytest.mark.parametrize("nonuniform", [True, False],
                         ids=["non-uniform", "uniform"])
def test_s_param_n_steps_equal_to_the_record_still_runs(nonuniform):
    sim = _wire_sim(nonuniform)
    res = _quiet(lambda: sim.run(
        n_steps=20, compute_s_params=True,
        s_param_freqs=np.array([2e9, 3e9]), s_param_n_steps=20,
        skip_preflight=True))
    assert res.s_params is not None and res.s_params.shape[-1] == 2


def _debye_sim(nonuniform, pec_cylinder=False):
    def build():
        sim = Simulation(freq_max=5e9, domain=(0.02, 0.02, 0.02), dx=2e-3,
                         boundary="pec", cpml_layers=0,
                         **({"dz_profile": np.full(10, 2e-3)}
                            if nonuniform else {}))
        sim.add_material("disp", eps_r=4.0,
                         debye_poles=[DebyePole(delta_eps=1.0, tau=1e-11)])
        sim.add(Box((0.004, 0.004, 0.004), (0.012, 0.012, 0.012)),
                material="disp")
        if pec_cylinder:
            sim.add(Cylinder((0.014, 0.014, 0.01), 0.003, 0.012, axis="z"),
                    material="pec")
        sim.add_source((0.006, 0.006, 0.01), "ez")
        sim.add_probe((0.016, 0.006, 0.01), "ez")
        return sim
    return _quiet(build)


@pytest.mark.parametrize("nonuniform,kw,val,pec", [
    (False, "subpixel_smoothing", True, False),
    (False, "subpixel_smoothing", "kottke_pec", False),
    (False, "conformal_pec", True, True),
    (True, "subpixel_smoothing", True, False),
], ids=["uniform-subpixel", "uniform-kottke", "uniform-conformal",
        "nonuniform-subpixel"])
def test_dispersive_lanes_refuse_smoothing_and_conformal(nonuniform, kw, val, pec):
    """The dispersive E update reads neither the smoothed tensor nor the Dey-Mittra eps correction."""
    sim = _debye_sim(nonuniform, pec_cylinder=pec)
    label = ("non-uniform" if nonuniform else "uniform") + (
        " mesh with Debye/Lorentz materials")
    with pytest.raises(NotImplementedError, match=_refusal(label, kw)):
        sim.run(n_steps=4, skip_preflight=True, **{kw: val})


def _wr90_sim(debye, conformal=False, dz=None, *, solved_domain=False):
    """A short WR-90 section, optionally with a Debye slab inside.
    With solved_domain=True and no dz profile, the solved domain equals the declared domain because its lengths are whole numbers of cells of dx.
    """
    def build():
        walls = Boundary(lo="pec", hi="pec", conformal=conformal)
        sim = Simulation(freq_max=8e9, domain=(0.06, 0.02286, 0.01016) if not solved_domain else (0.06, 8 * 3e-3, 4 * 3e-3),
                         dx=3e-3, cpml_layers=6,
                         boundary=BoundarySpec(x="cpml", y=walls, z=walls),
                         **({"dz_profile": dz} if dz is not None else {}), snap="declared")
        assert_declared_wall_warning(sim)
        if debye:
            sim.add_material("disp", eps_r=2.0, debye_poles=[
                DebyePole(delta_eps=1.0, tau=1e-11)])
            sim.add(Box((0.024, 0.0, 0.0), (0.036, 0.02286, 0.01016)),
                    material="disp")
        freqs = np.linspace(6e9, 7e9, 3)
        for x, d, name in ((0.009, "+x", "l"), (0.051, "-x", "r")):
            sim.add_waveguide_port(x, direction=d, mode=(1, 0),
                                   mode_type="TE", freqs=freqs, f0=6.5e9,
                                   bandwidth=0.4, name=name)
        return sim
    return _quiet(build)


@pytest.mark.parametrize("kw,val,conformal", [
    ("subpixel_smoothing", True, False),
    ("subpixel_smoothing", "kottke_pec", False),
    ("conformal_pec", None, True),
], ids=["subpixel", "kottke", "conformal-boundary"])
def test_waveguide_s_matrix_refuses_smoothing_and_conformal_with_debye(
        kw, val, conformal):
    """compute_waveguide_s_matrix() shares the uniform lane's dispersive
    E update, so it refuses the same two requests."""
    sim = _wr90_sim(debye=True, conformal=conformal)
    kwargs = {} if val is None else {kw: val}
    with pytest.raises(NotImplementedError, match=_refusal(
            "waveguide S-matrix with Debye/Lorentz materials", kw)) as info:
        sim.compute_waveguide_s_matrix(n_steps=20, normalize=True, **kwargs)
    msg = str(info.value)
    assert msg.startswith("compute_waveguide_s_matrix() refuses"), msg
    if conformal:
        assert "Boundary(conformal=True)" in msg, msg


def test_waveguide_s_matrix_still_smooths_without_dispersion():
    """Control: the same call with a plain dielectric slab runs."""
    def build():
        sim = _wr90_sim(debye=False, solved_domain=True)
        sim.add(Box((0.024, 0.0, 0.0), (0.036, 0.02286, 0.01016)),
                material="fr4")
        return sim
    sim = _quiet(build)
    res = _quiet(lambda: sim.compute_waveguide_s_matrix(
        n_steps=20, normalize=True, subpixel_smoothing=True))
    assert np.asarray(res.s_params).shape[:2] == (2, 2)


def _conformal_cavity(conformal, nonuniform=False):
    def build():
        walls = Boundary(lo="pec", hi="pec", conformal=conformal)
        sim = Simulation(freq_max=10e9, domain=(0.012, 0.0125, 0.012),
                         dx=1e-3, cpml_layers=0,
                         boundary=BoundarySpec(x="pec", y=walls, z="pec"),
                         **({"dz_profile": np.full(12, 1e-3)}
                            if nonuniform else {}), snap="declared")
        assert_declared_wall_warning(sim)
        sim.add(Cylinder((0.0085, 0.0085, 0.006), 0.0017, 0.008, axis="z"),
                material="pec")
        sim.add_source((0.004, 0.009, 0.006), "ez", amplitude_kind="field")
        sim.add_probe((0.008, 0.004, 0.006), "ez")
        return sim
    return _quiet(build)


def _optimize(sim, **kw):
    import jax.numpy as jnp
    from rfx.optimize import DesignRegion, optimize
    region = DesignRegion(corner_lo=(0.002, 0.002, 0.004),
                          corner_hi=(0.005, 0.005, 0.007), eps_range=(1.0, 4.0))
    return optimize(sim, region, lambda r: jnp.sum(r.time_series ** 2),
                    n_iters=1, n_steps=8, verbose=False, **kw)


CONFORMAL_PATHS = {
    "forward-nonuniform": (
        lambda: _conformal_cavity(True, nonuniform=True).forward(
            n_steps=8, checkpoint=False, skip_preflight=True),
        "the differentiable forward solve (forward/optimize or an S-matrix override)", "non-uniform forward"),
    "forward-distributed-nonuniform": (
        lambda: _conformal_cavity(True, nonuniform=True).forward(
            n_steps=8, checkpoint=False, skip_preflight=True,
            distributed=True, devices=_devices()),
        "the differentiable forward solve (forward/optimize or an S-matrix override)", "distributed non-uniform forward"),
    "waveguide-nonuniform": (
        lambda: _wr90_sim(debye=False, conformal=True,
                          dz=np.full(4, 0.00254)).compute_waveguide_s_matrix(
            n_steps=20, normalize=True),
        "compute_waveguide_s_matrix()", "non-uniform waveguide S-matrix"),
}


@pytest.mark.parametrize("path", list(CONFORMAL_PATHS))
def test_paths_without_dey_mittra_refuse_a_conformal_boundary(path):
    """Non-uniform forward and waveguide S-matrix paths have no Dey-Mittra update."""
    call, entry, label = CONFORMAL_PATHS[path]
    with pytest.raises(NotImplementedError,
                       match=_refusal(label, "conformal_pec")) as info:
        call()
    msg = str(info.value)
    assert msg.startswith(f"{entry} refuses"), msg
    assert msg.count("drop Boundary(conformal=True)") == 1, msg
    if path != "waveguide-nonuniform":
        assert ("use run() or forward() on a uniform mesh and one device "
                "to keep default conformal PEC") in msg, msg


@pytest.mark.parametrize("nonuniform", [False, True],
                         ids=["uniform", "non-uniform"])
def test_forward_without_a_conformal_boundary_still_runs(nonuniform):
    res = _quiet(lambda: _conformal_cavity(False, nonuniform).forward(
        n_steps=8, checkpoint=False, skip_preflight=True))
    assert np.all(np.isfinite(np.asarray(res.time_series)))


def _wr90_probe_sim(conformal):
    """Guide with both conformal walls strictly inside their last solved cells."""
    def build():
        walls = Boundary(lo="pec", hi="pec", conformal=conformal)
        sim = Simulation(freq_max=8e9, domain=(0.06, 0.02286, 3.75 * 3e-3),
                         dx=3e-3, cpml_layers=6,
                         boundary=BoundarySpec(x="cpml", y=walls, z=walls), snap="declared")
        assert_declared_wall_warning(sim)
        sim.add_waveguide_port(0.009, direction="+x", mode=(1, 0),
                               mode_type="TE",
                               freqs=np.linspace(6e9, 7e9, 3), f0=6.5e9,
                               bandwidth=0.4, name="l")
        sim.add_probe((0.03, 0.011, 0.005), "ez")
        return sim
    return _quiet(build)


def test_distributed_waveguide_refuses_conformal_walls():
    with pytest.raises(NotImplementedError, match="waveguide ports"):
        _quiet(lambda: _wr90_probe_sim(True).run(
            n_steps=40, devices=_devices(), skip_preflight=True))


def _wr90_post_sim():
    """WR-90 section with plain (non-conformal) PEC walls and a PEC post."""
    def build():
        sim = Simulation(freq_max=8e9, domain=(0.06, 0.02286, 0.01016),
                         dx=3e-3, cpml_layers=6,
                         boundary=BoundarySpec(x="cpml", y="pec", z="pec"), snap="declared")
        assert_declared_wall_warning(sim)
        sim.add(Cylinder((0.03, 0.0114, 0.00508), 0.0026, 0.01016, axis="z"),
                material="pec")
        sim.add_waveguide_port(0.009, direction="+x", mode=(1, 0),
                               mode_type="TE",
                               freqs=np.linspace(6e9, 7e9, 3), f0=6.5e9,
                               bandwidth=0.4, name="l")
        sim.add_probe((0.042, 0.011, 0.005), "ez")
        return sim
    return _quiet(build)


def test_distributed_waveguide_refuses_conformal_request():
    with pytest.raises(NotImplementedError, match="waveguide ports"):
        _quiet(lambda: _wr90_post_sim().run(n_steps=60, conformal_pec=True,
            devices=_devices(), skip_preflight=True))


def _copper_sheet_sim(nonuniform, corners=((0.0033, 0.0033, 0.0063), (0.0087, 0.0087, 0.0063))):
    """The only metal is one add_thin_conductor sheet (copper by default,
    which is PEC)."""
    def build():
        kw = ({"dz_profile": np.array([1e-3] * 4 + [0.7e-3] * 6 + [1e-3] * 4)}
              if nonuniform else {})
        sim = Simulation(freq_max=10e9,
                         domain=(0.012, 0.012, 0.0 if nonuniform else 0.0122),
                         dx=1e-3, boundary="pec", cpml_layers=0, **kw, snap="declared")
        assert_declared_wall_warning(sim)
        sim.add_thin_conductor(Box(*corners))
        sim.add_source((0.002, 0.006, 0.003), "ez", amplitude_kind="field")
        sim.add_probe((0.006, 0.010, 0.009), "ez")
        return sim
    return _quiet(build)


def test_a_copper_thin_conductor_is_pec_to_conform():
    """A PEC thin conductor is one of the shapes conformal_pec reaches, so a
    graded mesh with only such a sheet is refused. The cut-cell model places
    PEC volumes; a sheet has none, so on a uniform mesh a sheet off the node
    lattice is refused (it would stay at its staircase plane, #1651) and a
    sheet on node planes, exact already, gives the staircase answer (to the
    1e-4 of the peak by which main's conformal and staircase paths already
    differ on an uncut scene, test_conformal_sc's bit patterns)."""
    with pytest.raises(NotImplementedError,
                       match=_refusal("non-uniform mesh", "conformal_pec")):
        _copper_sheet_sim(True).run(n_steps=8, conformal_pec=True,
                                    skip_preflight=True)
    with pytest.raises(NotImplementedError, match="0.3 cell off the node lattice"):
        _quiet(lambda: _copper_sheet_sim(False).run(
            n_steps=8, conformal_pec=True, skip_preflight=True))
    on_nodes = ((0.003, 0.003, 0.006), (0.009, 0.009, 0.006))
    on, off = (np.asarray(_quiet(lambda: _copper_sheet_sim(False, on_nodes).run(
        n_steps=200, conformal_pec=flag, skip_preflight=True)).time_series)
        for flag in (True, False))
    assert np.max(np.abs(off)) > 0
    assert np.max(np.abs(on - off)) < 1e-3 * np.max(np.abs(off))


@pytest.mark.parametrize("lane", list(LANES))
def test_conformal_pec_with_no_pec_is_not_refused(lane):
    """With no PEC shape the conformal weights have nothing to act on."""
    build, _, extra = LANES[lane]
    kwargs = {"n_steps": 4, "skip_preflight": True, "conformal_pec": True}
    if extra is None:
        kwargs["devices"] = _devices()
    res = _quiet(lambda: build().run(**kwargs))
    assert np.all(np.isfinite(np.asarray(res.time_series)))


def _graded_pec_sim(nonuniform=True, pec=False):
    def build():
        kw = ({"dz_profile": np.array([1e-3] * 4 + [0.8e-3] * 5 + [1e-3] * 4)}
              if nonuniform else {})
        sim = Simulation(freq_max=10e9, domain=(0.012, 0.012, 0.012),
                         dx=1e-3, boundary="pec", cpml_layers=0, **kw)
        if pec:
            sim.add(Box((8 * 1e-3, 8 * 1e-3, 3 * 1e-3), (10 * 1e-3, 10 * 1e-3, 9 * 1e-3)),
                    material="pec")
        sim.add_source((0.004, 0.006, 0.004), "ez", amplitude_kind="field")
        sim.add_probe((0.008, 0.006, 0.008), "ez")
        return sim
    return _quiet(build)


@pytest.mark.parametrize("kw", [kw for kw in ASKS if kw != "snapshot"])
def test_distributed_nu_remedies_lead_to_a_lane_that_runs(kw):
    """devices= on a graded mesh: the remedy for each argument names a lane
    that carries it, and following it runs.
    Graded multi-device runs carry snapshots.
    """
    with pytest.raises(NotImplementedError) as info:
        _graded_pec_sim(pec=True).run(n_steps=4, devices=_devices(),
                                      skip_preflight=True, **{kw: ASKS[kw]})
    line = next(ln for ln in str(info.value).splitlines()
                if ln.strip().startswith(f"{kw}="))
    uniform = "run on a uniform mesh" in line
    assert uniform == (kw in ("snapshot", "until_decay", "conformal_pec")), line
    extra = ({"decay_max_steps": 40, "decay_min_steps": 10,
              "decay_check_interval": 10} if kw == "until_decay" else {})
    res = _quiet(lambda: _graded_pec_sim(nonuniform=not uniform, pec=True).run(
        n_steps=8, skip_preflight=True, **{kw: ASKS[kw]}, **extra))
    assert np.all(np.isfinite(np.asarray(res.time_series)))


class _MaskOnlyOnCoords:
    """A user shape with occupancy and a bounding box but no mask() and no
    signed distance function: the NU smoothing builder cannot place it."""

    def __init__(self, lo, hi):
        self._b = Box(lo, hi)

    def mask_on_coords(self, x, y, z):
        return self._b.mask_on_coords(x, y, z)

    def bounding_box(self):
        return self._b.bounding_box()


def _nu_mask_only_sim(slab=True):
    def build():
        sim = Simulation(freq_max=10e9, domain=(0.008, 0.008, 0.0), dx=1e-3,
                         dz_profile=np.array([1e-3] * 4 + [0.5e-3] * 4
                                             + [1e-3] * 4),
                         boundary="pec", cpml_layers=0)
        sim.add_material("diel", eps_r=6.0)
        if slab:
            sim.add(_MaskOnlyOnCoords((0.002, 0.002, 0.004),
                                      (0.006, 0.006, 0.008)), material="diel")
        sim.add_source((0.002, 0.004, 0.003), "ez")
        sim.add_probe((0.006, 0.004, 0.007), "ez")
        return sim
    return _quiet(build)


def test_nu_smoothing_refuses_a_shape_without_mask_or_sdf():
    """Before 2.0 the slab vanished from the smoothed solve (the probe
    matched the vacuum run). Until #3633 smoothing painted it at primal cell
    centres, half a cell off on each E component. Smoothing now refuses it
    by name, and the staircase keeps the slab in the solve."""
    from rfx.errors import RfxUnsupported
    with pytest.raises(RfxUnsupported, match="no signed distance function"):
        _nu_mask_only_sim().run(n_steps=20, subpixel_smoothing=True, skip_preflight=True)
    smoothed = _quiet(lambda: _nu_mask_only_sim().run(
        n_steps=20, subpixel_smoothing=False, skip_preflight=True))
    vacuum = _quiet(lambda: _nu_mask_only_sim(slab=False).run(
        n_steps=20, subpixel_smoothing=False, skip_preflight=True))
    smoothed, vacuum = np.asarray(smoothed.time_series), np.asarray(vacuum.time_series)
    assert np.all(np.isfinite(smoothed))
    assert np.max(np.abs(smoothed - vacuum)) > 1e-3 * np.max(np.abs(vacuum))


@pytest.mark.parametrize("fault", [TimeoutError, RuntimeError])
def test_nu_smoothing_mask_failure(monkeypatch, fault):
    """The bare graded builder reports a failed mask; a Simulation refuses
    the shape before sampling it (#3633)."""
    from rfx.geometry import smoothing

    failure = fault("interrupted material sampling")

    def fail_mask(shape, grid):
        raise failure

    grid = _nu_mask_only_sim()._build_nonuniform_grid()
    shape = _MaskOnlyOnCoords((0.002, 0.002, 0.004), (0.006, 0.006, 0.008))
    monkeypatch.setattr(smoothing, "_material_fallback_mask", fail_mask)
    expected = TimeoutError if fault is TimeoutError else NotImplementedError
    with pytest.raises(expected) as caught:
        smoothing.compute_smoothed_eps_nonuniform(grid, [(shape, 6.0)], dtype="float32")
    if fault is TimeoutError:
        assert caught.value is failure
    else:
        assert caught.value.__cause__ is failure
        assert "cannot place _MaskOnlyOnCoords" in str(caught.value)


def _upml_sim(boundary):
    def build():
        cell = 1e-3
        sim = Simulation(freq_max=10e9, domain=(0.014, 0.014, 0.014),
                         dx=1e-3, boundary=boundary, cpml_layers=4)
        sim.add(Box((0.0035, 0.0035, 0.0035), (0.0075, 0.0075, 0.0075)),
                material="fr4")
        sim.add(Cylinder((9.5 * cell, 9.5 * cell, 7 * cell), 1.5 * cell, 8 * cell, axis="z"),
                material="pec")
        sim.add_source((0.004, 0.010, 0.007), "ez", amplitude_kind="field")
        sim.add_probe((0.009, 0.004, 0.007), "ez")
        return sim
    return _quiet(build)


def test_upml_refuses_kottke_pec_and_its_remedies_run():
    """The UPML E update never reads the Stage-2 tensor kottke_pec builds."""
    with pytest.raises(NotImplementedError, match=_refusal(
            "uniform mesh with boundary='upml'", "subpixel_smoothing")):
        _upml_sim("upml").run(n_steps=8, subpixel_smoothing="kottke_pec",
                              skip_preflight=True)
    for boundary, sp in (("upml", True), ("cpml", "kottke_pec")):
        res = _quiet(lambda: _upml_sim(boundary).run(
            n_steps=8, subpixel_smoothing=sp, skip_preflight=True))
        assert np.all(np.isfinite(np.asarray(res.time_series))), boundary


def test_fidelity_report_names_the_nu_thin_conductor_refusal():
    """The DC admission declaration replaces blanket NU refusal with the area bar."""
    def build():
        sim = Simulation(freq_max=10e9, domain=(0.012, 0.012, 0.0), dx=1e-3,
                         dz_profile=np.array([1e-3] * 4 + [0.5e-3] * 4
                                             + [1e-3] * 4),
                         boundary="pec", cpml_layers=0)
        LOSSY_SHEET_SIGMA = 1e4
        assert LOSSY_SHEET_SIGMA < sim._PEC_SIGMA_THRESHOLD, "The lossy sheet must stay below the PEC cut"
        sim.add_thin_conductor(
            Cylinder((0.006, 0.006, 0.006), 0.003, 1e-4, axis="z"),
            sigma_bulk=LOSSY_SHEET_SIGMA, thickness=35e-6)
        sim.add_source((0.003, 0.006, 0.003), "ez")
        sim.add_probe((0.009, 0.006, 0.009), "ez")
        return sim
    sim = _quiet(build)
    with pytest.raises(ValueError, match="Cylinder.*A_d=.*A_r="):
        sim.run(n_steps=4, skip_preflight=True)
    report = _quiet(lambda: sim.fidelity_report(print_report=False))
    found = [f for row in report for f in row.get("findings", ())
             if f.get("kind") == "refused-by-run"]
    assert len(found) == 1 and "run() would refuse" in found[0]["detail"]


def _uniform_sim(boundary="pec"):
    def build():
        cell = 1e-3
        sim = Simulation(freq_max=10e9, domain=(0.012, 0.012, 0.012),
                         dx=1e-3, boundary=boundary,
                         cpml_layers=4 if boundary == "cpml" else 0)
        sim.add(Box((0.003, 0.003, 0.003), (0.006, 0.006, 0.006)),
                material="fr4")
        sim.add(Cylinder((9 * cell, 9 * cell, 6 * cell), cell, 8 * cell, axis="z"),
                material="pec")
        sim.add_source((0.004, 0.009, 0.006), "ez")
        sim.add_probe((0.008, 0.004, 0.006), "ez")
        return sim
    return _quiet(build)


@pytest.mark.parametrize("kw", list(ASKS))
def test_uniform_lane_still_runs_each_argument(kw):
    boundary = "cpml" if kw == "until_decay" else "pec"
    sim = _uniform_sim(boundary)
    extra = ({"decay_check_interval": 10, "decay_min_steps": 10,
              "decay_max_steps": 40} if kw == "until_decay" else {})
    res = _quiet(lambda: sim.run(n_steps=8, skip_preflight=True,
                                 **{kw: ASKS[kw]}, **extra))
    assert np.all(np.isfinite(np.asarray(res.time_series)))
    if kw == "snapshot":
        assert res.snapshots is not None and "ez" in res.snapshots


def test_uniform_lane_still_runs_a_separate_s_parameter_record():
    """Two lumped ports: the S-matrix is driven in its own runs, so a
    different s_param_n_steps is honoured there.
    The solved domain equals the declared domain because its lengths are whole numbers of cells of dx.
    """
    def build():
        sim = Simulation(freq_max=5e9, domain=(4 * (299792458.0 / 5e9 / 20.0), 4 * (299792458.0 / 5e9 / 20.0), 4 * (299792458.0 / 5e9 / 20.0)), dx=(299792458.0 / 5e9 / 20.0),
                         boundary="pec")
        sim.add_port((0.002, 0.005, 0.005), "ez")
        sim.add_port((0.008, 0.005, 0.005), "ez")
        return sim
    sim = _quiet(build)
    res = _quiet(lambda: sim.run(n_steps=10, compute_s_params=True,
                                 s_param_freqs=np.array([2e9, 3e9, 4e9]),
                                 s_param_n_steps=12, skip_preflight=True))
    assert res.s_params is not None and res.s_params.shape == (2, 2, 3)


def test_nu_path_until_decay_runs_on_absorbing_boundary():
    """#383: until_decay is honoured on a CPML NU sim, with no refusal.
    A higher cutoff lengthens the onset and makes truncation worse.
    """
    dz = np.full(8, 1e-3)
    sim = _quiet(lambda: Simulation(
        freq_max=10e9, domain=(4e-3, 4e-3, 8e-3), dx=1e-3, dz_profile=dz,
        boundary="cpml", cpml_layers=4))
    sim.add_source((2e-3, 2e-3, 2e-3), "ez")
    sim.add_probe((2e-3, 2e-3, 5e-3), "ez")
    DECAY_TABLE_STEPS = 200
    assert DECAY_TABLE_STEPS * sim._build_nonuniform_grid().dt < sim._ports[0].waveform.t0 + 3 * sim._ports[0].waveform.tau, "The planned decay table must end inside the source pulse"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim.run(
            until_decay=1e-3,
            decay_check_interval=20,
            decay_min_steps=20,
            decay_max_steps=DECAY_TABLE_STEPS,
        )
    msgs = [str(w.message) for w in caught]
    dc_msgs = [m for m in msgs if "relative DC" in m]
    assert dc_msgs, "the #388 advisory should fire on this fixture"
    assert "truncation-dominated" in dc_msgs[0], (
        f"table-truncated rel_DC must take the truncation branch, "
        f"got: {dc_msgs[0]}"
    )
    assert "higher GaussianPulse cutoff" not in dc_msgs[0]


def test_nu_lane_still_runs_checkpoint():
    """checkpoint is carried by the NU runner."""
    res = _quiet(lambda: _nu_sim().run(n_steps=16, checkpoint=True))
    assert np.all(np.isfinite(np.asarray(res.time_series)))


def _nu_dielectric_sim():
    """Graded PEC cavity with a dielectric block off the cell planes."""
    def build():
        dz = np.array([1e-3] * 3 + [0.5e-3] * 4 + [1e-3] * 3)
        sim = Simulation(freq_max=10e9, domain=(0.008, 0.008, float(dz.sum())),
                         dx=1e-3, dz_profile=dz, boundary="pec",
                         cpml_layers=0)
        sim.add(Box((0.0023, 0.0023, 0.0031), (0.0057, 0.0057, 0.0057)),
                material="fr4")
        sim.add_source((0.002, 0.004, 0.002), "ez")
        sim.add_probe((0.006, 0.004, 0.006), "ez")
        return sim
    return _quiet(build)


def test_nu_lane_still_smooths_a_dielectric():
    """subpixel_smoothing is carried by the NU runner: with a dielectric
    block whose faces fall inside cells, the smoothed run differs."""
    on = _quiet(lambda: _nu_dielectric_sim().run(
        n_steps=60, subpixel_smoothing=True, skip_preflight=True))
    off = _quiet(lambda: _nu_dielectric_sim().run(
        n_steps=60, skip_preflight=True))
    a, b = np.asarray(on.time_series), np.asarray(off.time_series)
    assert np.all(np.isfinite(a))
    assert np.max(np.abs(a - b)) > 1e-3 * np.max(np.abs(b))


@pytest.mark.parametrize("lane", [ "subgridded"])
def test_report_every_stays_a_warning(lane):
    """Progress lines change no result: the lane says so and runs on."""
    build, label, _ = LANES[lane]
    sim = build()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = sim.run(n_steps=4, report_every=2, skip_preflight=True)
    msgs = [str(w.message) for w in caught if "report_every" in str(w.message)]
    assert any(label in m and "result is unchanged" in m for m in msgs), msgs
    assert res is not None


def test_refusal_helper_passes_values_that_ask_for_nothing():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Simulation._refuse_unsupported_run_kwargs("dummy", {
            "subpixel_smoothing": False,
            "checkpoint": False,
            "snapshot": None,
            "until_decay": None,
            "conformal_pec": False,
            "compute_s_params": None,
            "s_param_freqs": None,
            "s_param_n_steps": None,
        }, instead="go elsewhere")
    assert [str(w.message) for w in caught] == []


def test_refusal_helper_warns_only_for_report_every():
    with pytest.warns(UserWarning, match=r"report_every=5 .*dummy-path"):
        Simulation._refuse_unsupported_run_kwargs(
            "dummy-path", {"report_every": 5}, instead="go elsewhere")
    with pytest.raises(NotImplementedError, match="dummy-path"):
        Simulation._refuse_unsupported_run_kwargs(
            "dummy-path", {"report_every": 5, "checkpoint": True},
            instead="go elsewhere")


def test_preflight_silent_on_pmc_plus_cpml_uniform_path():
    """Uniform mesh with PMC+CPML composition: after the per-face
    grid allocation (2026-04) the reflector wall aligns with the user domain
    edge (pad=0 on the PMC side), so P2.7 does NOT fire."""
    spec = BoundarySpec(
        x="periodic",
        y=Boundary(lo="cpml", hi="pmc"),
        z="periodic",
    )
    sim = Simulation(
        freq_max=10e9,
        domain=(4e-3, 8e-3, 4e-3),
        dx=1e-3,
        boundary=spec,
        cpml_layers=4,
    )
    sim.add_source((2e-3, 4e-3, 2e-3), "ex")
    sim.add_probe((2e-3, 6e-3, 2e-3), "ex")
    issues = sim.preflight()
    assert not any("P2.7" in s for s in issues), (
        f"P2.7 must not fire on uniform path (per-face padding 2026-04 "
        f"closes the gap). Got: {issues}"
    )


def test_preflight_silent_on_pmc_plus_cpml_nu_path():
    """NU path: per-face allocation (2026-04) extended to NonUniformGrid,
    so P2.7 is silent on NU too (gap closed on both paths)."""
    spec = BoundarySpec(
        x="periodic",
        y=Boundary(lo="cpml", hi="pmc"),
        z="periodic",
    )
    sim = Simulation(
        freq_max=10e9,
        domain=(4e-3, 8e-3, 4e-3),
        dx=1e-3,
        boundary=spec,
        cpml_layers=4,
    )
    sim._dz_profile = np.full(4, 1e-3)
    sim.add_source((2e-3, 4e-3, 2e-3), "ex")
    sim.add_probe((2e-3, 6e-3, 2e-3), "ex")
    issues = sim.preflight()
    assert not any("P2.7" in s for s in issues), (
        f"P2.7 must not fire on NU path after per-face fix. Got: {issues}"
    )


def test_nu_grid_asymmetric_pmc_allocation():
    """NonUniformGrid.pad_y_lo must be 0 when y_lo is a PMC face.
    Eight interior cells plus four high pad cells are bounded by 13 nodes because the PMC face has no low pad.
    """
    from rfx.nonuniform import make_nonuniform_grid
    dz_profile = np.full(8, 1e-3)
    g = make_nonuniform_grid(
        domain_xy=(8e-3, 8e-3),
        dz_profile=dz_profile,
        dx=1e-3,
        cpml_layers=4,
        pmc_faces={"y_lo"},
    )
    assert g.pad_y_lo == 0, f"expected pad_y_lo=0, got {g.pad_y_lo}"
    assert g.pad_y_hi == 4
    assert g.pad_x_lo == 4 and g.pad_x_hi == 4
    assert g.ny == 13, f"expected ny=13, got {g.ny}"
    assert g.axis_pads == (4, 0, 4)


def test_preflight_silent_on_cpml_without_reflector():
    """Plain all-CPML sim: no P2.7 warning."""
    sim = Simulation(
        freq_max=10e9,
        domain=(4e-3, 4e-3, 4e-3),
        dx=1e-3,
        boundary="cpml",
        cpml_layers=4,
    )
    sim.add_source((2e-3, 2e-3, 2e-3), "ex")
    sim.add_probe((3e-3, 2e-3, 2e-3), "ex")
    issues = sim.preflight()
    assert not any("P2.7" in s for s in issues), (
        f"P2.7 must not fire without a PMC/PEC reflector face. Got: {issues}"
    )


def test_preflight_silent_on_closed_cavity_with_pmc():
    """cpml_layers=0 closed cavity + PMC face: no P2.7 warning (the
    architectural gap only applies when CPML is allocated)."""
    spec = BoundarySpec(
        x="periodic",
        y=Boundary(lo="pec", hi="pmc"),
        z="periodic",
    )
    sim = Simulation(
        freq_max=10e9,
        domain=(2e-3, 8e-3, 2e-3),
        dx=1e-3,
        boundary=spec,
        cpml_layers=0,
    )
    sim.add_source((1e-3, 4e-3, 1e-3), "ex")
    sim.add_probe((1e-3, 6e-3, 1e-3), "ex")
    issues = sim.preflight()
    assert not any("P2.7" in s for s in issues), (
        f"P2.7 must not fire when cpml_layers=0 (no allocated padding). "
        f"Got: {issues}"
    )


def test_uniform_grid_asymmetric_pmc_allocation():
    """Grid.pad_y_lo must be 0 when y_lo is a PMC face (per-face
    allocation). Leading axis_pads tuple also reflects this."""
    from rfx.grid import Grid
    g = Grid(
        freq_max=10e9, domain=(10e-3, 10e-3, 10e-3), dx=1e-3,
        cpml_layers=8, pmc_faces={"y_lo"},
    )
    assert g.pad_y_lo == 0, f"expected pad_y_lo=0 for PMC face, got {g.pad_y_lo}"
    assert g.pad_y_hi == 8
    assert g.pad_x_lo == 8 and g.pad_x_hi == 8
    assert g.axis_pads == (8, 0, 8), (
        f"axis_pads must carry lo pads as leading offset, got {g.axis_pads}"
    )
    assert g.position_to_index((0.0, 0.0, 0.0))[1] == 0
    assert g.shape[1] == int(np.ceil(10e-3 / 1e-3)) + 1 + 8


FORWARD_CALL_ARGUMENTS = {
    "port_s11_freqs": {
        "uniform": "carries",
        "graded": "carries",
        "distributed_uniform": "carries",
        "distributed_graded": "carries",
    },
}
FORWARD_LANES = {"uniform": "fwd_uniform", "graded": "fwd_nonuniform",
                 "distributed_uniform": "fwd_distributed", "distributed_graded": "fwd_distributed_nu"}


@pytest.mark.parametrize("lane,disposition", FORWARD_CALL_ARGUMENTS["port_s11_freqs"].items())
def test_forward_port_s11_freqs_disposition(lane, disposition, monkeypatch):
    graded = "graded" in lane
    sim = Simulation(freq_max=10e9, domain=(8e-3,) * 3, dx=1e-3,
                     boundary="pec",
                     **({"dz_profile": np.linspace(0.8e-3, 1.2e-3, 8)} if graded else {}))
    sim.add_port(position=(4e-3, 4e-3, 3e-3), component="ez",
                 impedance=50, extent=2e-3)
    def no_step(*args, **kwargs):
        pytest.fail("port_s11_freqs refusal reached a forward runner")

    for helper in ("_forward_from_materials", "_forward_nonuniform_from_materials",
                   "_forward_distributed_nonuniform_from_materials"):
        monkeypatch.setattr(sim, helper, no_step)
    kwargs = dict(mode="forward", n_steps=1, num_periods=1, port_s11_freqs=[2e9],
                  distributed=lane.startswith("distributed"))
    if disposition == "refuses":
        with pytest.raises(NotImplementedError, match="port_s11_freqs.*single-device"):
            sim.forward(n_steps=1, port_s11_freqs=[2e9], distributed=True,
                        skip_preflight=True)
    else:
        assert sim._dispatch_plan(**kwargs).lane == FORWARD_LANES[lane]
