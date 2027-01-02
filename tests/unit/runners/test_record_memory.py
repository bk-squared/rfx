"""A record whose time steps alone do not fit the memory is refused before it is built."""
import warnings
from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary
from rfx.errors import RfxRefusal
from rfx.api import _record_memory as record_memory
from rfx.api._ad_memory_types import ADMemoryUnavailable
from rfx.api._record_memory import MachineMemory

MM = 1e-3
MESHES = {"uniform": {}, "graded": {"dz_profile": [1 * MM] * 10 + [0.8 * MM] * 10}}


def board(ghz, mesh="uniform"):
    sim = Simulation(freq_max=7 * ghz, domain=(0.02, 0.02, 0.018 if mesh == "graded" else 0.02), dx=MM,
                     boundary="cpml", cpml_layers=4, **MESHES[mesh])
    sim.add_material("board", eps_r=2.2)
    sim.add(Box((0.005, 0.005, 0.006), (0.015, 0.015, 0.008)), material="board")
    sim.add_port((0.01, 0.01, 0.006), "ez", impedance=50.0, extent=0.002, radius=0.15 * MM,
                 waveform=GaussianPulse(f0=5 * ghz, bandwidth=0.8))
    sim.add_probe((0.007, 0.01, 0.01), "ez")
    return sim


@pytest.fixture
def machine(monkeypatch):
    def set_memory(limit, resident, host=False):
        monkeypatch.setattr(record_memory, "machine_memory",
                            lambda devices=None: MachineMemory(limit, resident, "this machine", host))
    return set_memory


@pytest.mark.parametrize("mesh", MESHES)
@pytest.mark.parametrize("entry", ["run", "forward"])
def test_frequencies_typed_in_ghz_are_refused_with_the_count(mesh, entry):
    """28 periods of 7 Hz are 2e12 steps; the process grew to 378 GB before it died."""
    with pytest.raises(RfxRefusal, match=r"time steps need at least .* TB.*freq_max is 7 Hz.*freq_max=7e\+09") as refused:
        getattr(board(1.0, mesh), entry)(num_periods=28, skip_preflight=True)
    (finding,) = refused.value.diagnostics
    assert finding.code == "record_memory"
    assert finding.severity == "refusal"
    found = finding.to_dict()["measurements"]
    steps = found["n_steps"]["value"]
    assert steps > 1e12 and found["freq_max"] == {"value": 7.0, "unit": "Hz", "limit": None}
    assert found["needed"]["value"] == steps * sum(
        found[f"{kind}_per_step"]["value"] for kind in ("step_counter", "source_waveform", "probe_samples"))
    assert found["needed"]["unit"] == "byte" and found["needed"]["value"] > found["needed"]["limit"]


@pytest.mark.parametrize("mesh", MESHES)
def test_preflight_names_the_record_of_the_wrong_model_only(mesh):
    def found(sim, **options):
        return [i for i in sim.preflight(**options) if i.code == "record_memory"]
    (finding,) = found(board(1.0, mesh))
    assert finding.severity == "warning" and "default length" in finding
    assert finding.to_dict()["values"]["needed"]["unit"] == "byte"
    (finding,) = found(board(1.0, mesh), n_steps_for_memory=10**13)
    assert finding.severity == "error"
    assert found(board(1e9, mesh)) == []
    assert found(board(1e9, mesh), n_steps_for_memory=5000) == []


def test_a_record_that_only_paging_can_hold_runs_with_a_warning(machine):
    machine(limit=1e9, resident=100)
    with pytest.warns(UserWarning, match="20 time steps need at least 240 bytes"):
        result = board(1e9).run(n_steps=20, compute_s_params=False, skip_preflight=True)
    assert result.time_series.shape == (20, 1)


def test_a_cpu_warns_at_the_growth_measured_there(machine):
    """One source and one probe: 93 bytes per step between 9 and 18 million steps."""
    sim = board(1e9)
    machine(limit=40e9, resident=16e9, host=True)
    assert record_memory.judge_record(sim, 170_000_000) is None
    finding = record_memory.judge_record(sim, 180_000_000)
    assert finding.severity == "warning" and "about 16.6 GB in all" in finding
    assert finding.to_dict()["values"]["needed"]["value"] == 2_160_000_000
    machine(limit=40e9, resident=16e9)
    assert record_memory.judge_record(sim, 180_000_000) is None


def test_an_unreadable_memory_never_refuses(machine):
    machine(limit=None, resident=None)
    sim = board(1e9)
    assert record_memory.judge_record(sim, 10**6) is None
    finding = record_memory.judge_record(sim, 10**10)
    assert finding.severity == "warning" and "cannot be read" in finding


def test_a_decay_stop_is_judged_by_its_longest_record():
    with pytest.raises(RfxRefusal, match="time steps need at least"):
        board(1e9).run(until_decay=1e-3, decay_max_steps=10**13, skip_preflight=True)


def test_a_gradient_warns_where_the_steps_it_keeps_exceed_the_memory(machine):
    machine(limit=1e9, resident=1e9)
    sim = board(1e9)
    plan = sim._dispatch_plan(mode="forward", n_steps=20_000, num_periods=20.0)

    def admitted(eps, **options):
        record_memory.admit_record(sim, mode="forward", plan=plan, options=dict(
            n_steps=20_000, num_periods=20.0, eps_override=eps, checkpoint=False, **options))
        return jnp.sum(eps)
    eps = jnp.ones(sim._build_grid().shape)
    with pytest.warns(UserWarning, match="the gradient over 2e\\+04 time steps is estimated to need .*checkpoint_every"):
        jax.grad(admitted)(eps)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        admitted(eps)
        jax.grad(admitted)(eps, checkpoint_every=200)


def test_the_estimate_behind_a_gradient_warning_adds_no_warning_of_its_own(machine, monkeypatch):
    machine(limit=1e9, resident=1e9)
    sim = board(1e9)
    plan = sim._dispatch_plan(mode="forward", n_steps=20_000, num_periods=20.0)
    estimate = sim.estimate_ad_memory

    def noisy(*args, **kwargs):
        warnings.warn("a note on the same model")
        return estimate(*args, **kwargs)
    monkeypatch.setattr(sim, "estimate_ad_memory", noisy)

    def admitted(eps):
        record_memory.admit_record(sim, mode="forward", plan=plan, options=dict(
            n_steps=20_000, num_periods=20.0, eps_override=eps, checkpoint=False))
        return jnp.sum(eps)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        jax.grad(admitted)(jnp.ones(sim._build_grid().shape))
    assert ["the gradient over" in str(w.message) for w in seen] == [True]


def test_the_estimate_leaves_an_open_capture_of_the_caller_alone(machine, monkeypatch):
    """Inside the microstrip reader the estimate's own trace must not fill the reader's operands."""
    from rfx.measurement._msl_section_model import _CAPTURE
    machine(limit=1e9, resident=1e9)
    sim, seen = board(1e9), []
    plan = sim._dispatch_plan(mode="forward", n_steps=20_000, num_periods=20.0)
    estimate = sim.estimate_ad_memory

    def watched(*args, **kwargs):
        seen.append(_CAPTURE.get())
        return estimate(*args, **kwargs)
    monkeypatch.setattr(sim, "estimate_ad_memory", watched)

    def admitted(eps):
        record_memory.admit_record(sim, mode="forward", plan=plan, options=dict(
            n_steps=20_000, num_periods=20.0, eps_override=eps, checkpoint=False))
        return jnp.sum(eps)
    token = _CAPTURE.set(object())
    try:
        with pytest.warns(UserWarning, match="the gradient over"):
            jax.grad(admitted)(jnp.ones(sim._build_grid().shape))
    finally:
        _CAPTURE.reset(token)
    assert seen == [None]


@pytest.mark.parametrize("devices", [None, [], jax.devices()[:1], np.array(jax.devices()[:1]), np.array([jax.devices()[:1]])],
                         ids=["none", "empty", "list", "array", "grid"])
def test_devices_are_read_in_every_form_a_run_accepts(devices):
    assert record_memory.machine_memory(devices).resident > 1e8


def guide(mesh):
    profile = {"dx_profile": np.full(40, 2 * MM)} if mesh == "graded" else {}
    sim = Simulation(freq_max=12e9, domain=(0.08, 0.022, 0.01), dx=2 * MM, cpml_layers=8,
                     boundary={"x": "cpml", "y": "pec", "z": "pec"}, **profile)
    for direction, x in (("+x", 0.02), ("-x", 0.06)):
        sim.add_waveguide_port(direction=direction, x_position=x, y_range=(0.0, 0.022), z_range=(0.0, 0.01),
                               n_modes=1, freqs=jnp.array([9e9, 10e9]), f0=10e9)
    return partial(sim.compute_waveguide_s_matrix, normalize=True, skip_preflight=True)


def strip(lumped):
    unit, top = 0.25 * MM, 0.5 * MM
    sim = Simulation(freq_max=5e9, domain=(32 * unit, 12 * unit, 10 * unit), dx=unit, cpml_layers=4,
                     boundary={"x": "cpml", "y": "cpml", "z": Boundary(lo="pec", hi="cpml")}, snap="declared")
    sim.add_material("board", eps_r=2.2)
    sim.add(Box((0, 0, 0), (32 * unit, 12 * unit, top)), material="board")
    sim.add(Box((0, 4 * unit, top), (32 * unit, 8 * unit, top)), material="pec")
    if lumped:
        sim.add_port(position=(6 * unit, 6 * unit, 0.0), component="ez", impedance=50.0, extent=top,
                     terminates=sim._geometry[-1].shape)
    sim.add_msl_port(position=(26 * unit, 6 * unit, 0.0), width=4 * unit, height=top, direction="-x", impedance=50.0,
                     waveform=GaussianPulse(f0=2.5e9, bandwidth=0.5), n_probe_offset=6, n_probe_spacing=2)
    return partial(sim.compute_mixed_s_matrix, skip_preflight=True) if lumped else sim.compute_msl_s_matrix


def launcher():
    from tests._coax_msl_instrument_fixture import build_instrument_junction, instrument_kwargs
    sim = build_instrument_junction()
    sim._snap = "declared"
    asked = instrument_kwargs(1)
    del asked["n_steps"]
    return lambda **more: sim.compute_coax_msl_transition(**{**asked, **more})


def coaxial(entry):
    from tests.contracts.test_cause_c20_coax_layout import scene
    return lambda num_periods: getattr(scene(), entry)(n_steps=int(num_periods * 10))


@pytest.mark.parametrize("entry", [lambda: coaxial("compute_coaxial_line_reflection"),
                                   lambda: coaxial("compute_coaxial_two_port"), lambda: guide("uniform"), lambda: guide("graded"), lambda: strip(True),
                                   lambda: strip(False), launcher],
                         ids=["coax line", "coax two-port", "guide", "graded guide", "mixed", "microstrip", "coax to microstrip"])
def test_an_s_matrix_entry_refuses_a_record_that_cannot_fit(entry):
    with pytest.raises(RfxRefusal, match="time steps need at least"):
        entry()(num_periods=1e12)


def test_devices_that_cannot_be_listed_count_as_unknown_memory(monkeypatch):
    import jax
    from rfx.api._record_memory import machine_memory

    def fail(*args, **kwargs):
        raise RuntimeError("no device")

    monkeypatch.setattr(jax, "local_devices", fail)
    memory = machine_memory()
    assert memory.limit is None and memory.resident is None


def test_a_gradient_can_be_planned_for_a_larger_machine(machine):
    """The estimate traces a run that may be meant for another machine, so this one must not refuse it."""
    sim = board(1e9)
    machine(1e5, 1e5)
    with pytest.raises(RfxRefusal, match="time steps need at least"):
        sim.forward(n_steps=10**5, skip_preflight=True)
    found = sim.estimate_ad_memory(10**5, available_memory_gb=1e6)
    assert found.ad_full_gb > 1e-4 and found.available_gb == 1e6


def test_an_estimate_too_long_for_this_host_is_refused_before_its_waveform(monkeypatch):
    """The trace holds 77 bytes for each step here: 1e9 steps took 41 GB of a 17 GB machine before it was stopped."""
    monkeypatch.setattr(record_memory, "_host_memory", lambda: MachineMemory(17e9, 17e9, "this machine", True))
    with pytest.raises(ADMemoryUnavailable, match="1e\\+09 time steps builds their source waveform.*65 GB.*17 GB"):
        board(1e9).estimate_ad_memory(10**9, available_memory_gb=1e6)


@pytest.mark.parametrize("stats", [None, {}, {"bytes_limit": 0}, {"bytes_limit": -1}, {"bytes_limit": float("nan")},
                                   {"bytes_limit": float("inf")}, {"bytes_limit": "bad"}, {"bytes_limit": True}])
def test_a_device_without_a_usable_limit_counts_as_unknown_memory(stats):
    device = SimpleNamespace(platform="mps", memory_stats=lambda: stats)
    memory = record_memory.machine_memory([device])
    assert memory.limit is None and memory.resident is None


def test_two_gpus_offer_the_sum_of_their_limits():
    devices = [SimpleNamespace(platform="gpu", memory_stats=lambda: {"bytes_limit": 8e9})] * 2
    memory = record_memory.machine_memory(devices)
    assert memory.limit == memory.resident == 16e9 and not memory.host


@pytest.mark.parametrize("mesh, precision", [("uniform", "float32"), ("uniform", "mixed"), ("graded", "float32")])
def test_the_count_of_probe_samples_is_what_a_run_stores(mesh, precision):
    sim = Simulation(freq_max=7e9, domain=(0.02, 0.02, 0.018 if mesh == "graded" else 0.02), dx=MM, boundary="cpml",
                     cpml_layers=4, precision=precision, **MESHES[mesh])
    sim.add_source((0.01, 0.01, 0.008), "ez", amplitude_kind="field")
    for n in range(30):
        sim.add_probe((0.005 + n % 10 * MM, 0.006 + n // 10 * MM, 0.01), "ez")
    stored = sim.run(n_steps=20, compute_s_params=False, skip_preflight=True).time_series.nbytes
    assert 0 < 20 * record_memory.bytes_per_step(sim)["probe_samples"] <= stored


def test_probe_samples_that_a_compiled_program_may_drop_are_not_counted(machine):
    """Under a caller's jit the compiler stores the samples only if the program reads them."""
    sim = board(1e9)
    for n in range(50):
        sim.add_probe((0.005 + n % 10 * MM, 0.006 + n // 10 * MM, 0.01), "ez")
    machine(limit=20 * 100, resident=20 * 100)

    def loss(eps):
        return jnp.sum(sim.forward(n_steps=20, eps_override=eps, skip_preflight=True).time_series[-1])
    eps = jnp.ones(sim._build_grid().shape)
    jax.jit(loss).lower(eps)
    with pytest.raises(RfxRefusal, match="probe samples 204"):
        loss(eps)


def test_a_default_device_given_by_name_is_the_one_read(monkeypatch):
    gpu = SimpleNamespace(platform="gpu", memory_stats=lambda: {"bytes_limit": 8e9})
    cpu = jax.local_devices(backend="cpu")[0]
    monkeypatch.setattr(jax, "local_devices", lambda backend=None, **_: [cpu if backend == "cpu" else gpu])
    with jax.default_device("cpu"):
        assert record_memory.machine_memory() == record_memory._host_memory()
    with jax.default_device("gpu"):
        assert record_memory.machine_memory().limit == 8e9


def test_a_full_disk_does_not_lower_what_macos_can_compress(monkeypatch):
    import platform
    import shutil
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=1e6))
    monkeypatch.setattr(record_memory, "_compressor_limit", lambda: 40e9)
    memory = record_memory._host_memory()
    assert memory.limit == memory.resident + 40e9


def test_a_gradient_whose_segments_fit_is_not_estimated_again(machine, monkeypatch):
    machine(limit=2e9, resident=2e9)
    sim = board(1e9)
    plan = sim._dispatch_plan(mode="forward", n_steps=2000, num_periods=20.0)
    monkeypatch.setattr(sim, "estimate_ad_memory", lambda *a, **k: pytest.fail("traced a second forward"))

    def admitted(eps):
        record_memory.admit_record(sim, mode="forward", plan=plan, options=dict(
            n_steps=2000, num_periods=20.0, eps_override=eps, checkpoint=False, checkpoint_every=50))
        return jnp.sum(eps)
    jax.grad(admitted)(jnp.ones(sim._build_grid().shape))
