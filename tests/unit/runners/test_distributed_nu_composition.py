"""
tests/unit/runners/test_distributed_nu_composition.py

Phase 3.1 composition suite for Issue #44: Distributed + Non-Uniform +
Segmented Composition.

History
-------
Originally a Phase 1 TDD contract suite where every test was
``xfail(strict=True)`` against an unimplemented public API.  After Phase 3
wired ``Simulation.forward(distributed=True)``, Phase 3.1 removed the strict
xfail markers from the now-passing tests, fixed test bodies that referenced
non-existent kwargs/classes, and dropped the composition-level CPML
internal-seam test (its assertion is covered at the kernel level by
``tests/unit/runners/test_distributed_nu_kernel.py::test_distributed_cpml_internal_seam_is_noop``).

Two tests remain xfail (``strict=False``) as legitimate gaps:
  * ``test_shard_map_checkpoint_trivial_scan_grad`` — JAX upstream
    composition limitation; Phase 2F uses a custom-vjp path that does
    not depend on this primitive.
  * ``test_forward_distributed_nan_propagates_via_ghost_exchange`` — G2
    NaN-propagation gap; under investigation.  Source NaN does not reach
    the rank-1 probe within the test horizon under Phase 3.

XLA device guard
----------------
Every test calls ``_require_two_devices()`` as its first line.  This function
issues ``pytest.skip`` (not ``pytest.fail``) when ``len(jax.devices()) < 2``.
The repo-root ``conftest.py`` sets XLA_FLAGS before jax is imported, so in
normal pytest runs 2 CPU virtual devices are available.  If XLA_FLAGS somehow
arrived late (unusual invocation), the skip keeps the session clean without
masking unrelated failures.

Test inventory (V3 plan §Phase 1 Tolerance Contract):

 #  | Name                                                         | Class
----+--------------------------------------------------------------+------
 -- | (was) test_shard_map_checkpoint_trivial_scan_grad — removed 2026-04-17;
    |   Phase 2F custom_vjp path is the production segmented-remat path, so
    |   the minimal-reproducer xfail sentinel is no longer needed.
  1 | test_forward_distributed_flag_requires_multi_device          | E/API
  3 | test_forward_distributed_admits_uniform_mesh                | E/API
  4 | test_forward_distributed_refuses_tfsf_on_nu_path             | E/API
  5 | test_forward_distributed_requested_devices_gt_available_raises| E/API
  6 | test_forward_distributed_devices_without_distributed_flag_raises| E/API
  7 | test_forward_distributed_pec_two_device_matches_single_device_small_case | B
  8 | test_forward_distributed_cpml_two_device_matches_single_device_small_case | B
  9 | test_forward_distributed_debye_two_device_matches_single_device_small_case | B+D
 10 | test_forward_distributed_lorentz_two_device_matches_single_device_small_case | B+D
 11 | test_forward_distributed_mixed_dispersion_two_device_matches_single_device_small_case | B+D
 12 | test_forward_distributed_pec_occupancy_two_device_matches_single_device | B
 13 | test_forward_distributed_checkpoint_every_matches_no_segment_small_grad_case | A+E
 14 | test_forward_distributed_n_warmup_tail_grad_matches_single_device | A
 -- | (was) test_forward_distributed_design_mask_stop_grad_matches_single_device
    |   — removed 2026-08-11 (issue #625): design_mask was measured to corrupt
    |   the gradient (not merely fail to save memory), so the parity check it
    |   ran (two implementations of the same defective mechanism agreeing with
    |   each other) was never evidence of correctness. See CHANGELOG.md.
 -- | (was) cpml_internal_seam_is_noop — moved to kernel test, removed here
 16 | test_forward_distributed_pec_mask_seam_exchange_preserves_field | B
 17 | test_forward_distributed_grad_per_cell_matches_single_device_near_seam (G1) | A seam
     test_forward_distributed_nan_propagates_via_ghost_exchange (G2) | E [xfail]
"""

from __future__ import annotations

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from tests._distributed_nu_tolerances import (
    RTOL_A,
    assert_class_a_grad,
    assert_class_a_grad_seam,
    assert_class_b_parity,
    assert_class_c_cpml_seam_noop,
    assert_class_d_timeseries_drift,
    assert_class_e_bit_match,
)


def _require_two_devices() -> list:
    """Return jax.devices()[:2] or skip the test."""
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip(
            "XLA_FLAGS did not produce 2 virtual devices; check conftest.py load order. "
            "Expected XLA_FLAGS=--xla_force_host_platform_device_count=2."
        )
    return list(devices[:2])


def _probe_series(result):
    assert result.time_series.shape[1:] == (1,)
    trace = result.time_series[:, 0]
    assert jnp.any(trace != 0), "Expected a driven probe"
    return trace


def _field_shape(nx: int, ny: int, nz: int) -> tuple[int, int, int]:
    """Field-grid shape for an ``(nx, ny, nz)``-CELL request.

    N cells are bounded by N+1 nodes, so a grid-shaped override array (eps,
    design mask, PEC occupancy) is one sample larger per axis than the cell
    counts these tests parameterize on (#562). Stated once here rather than at
    the call sites, which all used to restate ``(nx, ny, nz)`` and would
    silently mis-size again if the node convention ever moved.
    """
    return (nx + 1, ny + 1, nz + 1)


def _make_nu_sim_small(
    *,
    nx: int = 16,
    ny: int = 12,
    nz: int = 12,
    dx: float = 5e-3,
    boundary: str = "cpml",
    add_source: bool = True,
    add_probe: bool = True,
):
    """Build a minimal NU-profiled simulation for composition tests.

    Uses a constant dx_profile so it is degenerate-uniform (safest baseline).
    The non-trivial composition tests can override profiles after calling this.
    Grid is small (16×12×12 default) to keep CPU runtime short.
    The source is well inside device-0 slab (x < nx//2) to avoid seam artifacts.
    """
    from rfx import Simulation

    sim = Simulation(
        freq_max=5e9,
        domain=(nx * dx, ny * dx, nz * dx),
        dx=dx,
        boundary=boundary,
        dx_profile=np.full(nx, dx),
    )
    if add_source:
        sx = (nx // 4) * dx
        sim.add_source(position=(sx, ny // 2 * dx, nz // 2 * dx), component="ez")
    if add_probe:
        px = (nx // 4 + 2) * dx
        sim.add_probe(position=(px, ny // 2 * dx, nz // 2 * dx), component="ez")
    return sim



def test_forward_distributed_flag_requires_multi_device():
    """forward(distributed=True) with only 1 device must raise ValueError.

    When the kwarg IS wired (Phase 2A), passing distributed=True with a
    single device should raise ValueError, not silently fall back.
    """
    _require_two_devices()

    from rfx import Simulation

    sim = _make_nu_sim_small(boundary="pec")

    with pytest.raises(ValueError, match="at least 2"):
        sim.forward(n_steps=4, distributed=True, devices=[jax.devices()[0]])


def test_forward_distributed_admits_uniform_mesh():
    """A uniform mesh is admitted by the shared distributed runner."""
    devices = _require_two_devices()

    from rfx import Simulation

    sim = Simulation(
        freq_max=5e9,
        domain=(0.1, 0.06, 0.06),
        dx=5e-3,
        boundary="pec",
    )
    sim.add_source(position=(0.025, 0.03, 0.03), component="ez")
    sim.add_probe(position=(0.05, 0.03, 0.03), component="ez")

    result = sim.forward(n_steps=4, distributed=True, devices=devices)
    assert result.time_series.shape == (4, 1)
    assert np.isfinite(np.asarray(result.time_series)).all()


def test_forward_distributed_refuses_tfsf_on_nu_path():
    """Graded multi-device TFSF is refused by name."""
    devices = _require_two_devices()

    from rfx import Simulation

    sim = _make_nu_sim_small(boundary="cpml", add_source=False)
    sim.add_tfsf_source(
        f0=3e9,
        bandwidth=0.5,
        polarization="ez",
        direction="+x",
    )

    with pytest.raises(NotImplementedError, match="TFSF.*graded multi-device"):
        sim.forward(n_steps=4, distributed=True, devices=devices)


def test_forward_distributed_requested_devices_gt_available_raises():
    """Requesting more devices than available must raise ValueError.

    E.g. passing a 4-element devices list when only 2 CPU virtual devices
    exist must raise ValueError, not hang or silently clip.
    """
    devices = _require_two_devices()

    from rfx import Simulation

    sim = _make_nu_sim_small(boundary="pec")

    fake_extra_devices = devices + devices
    assert len(fake_extra_devices) > len(jax.devices()), "The fake device list must exceed the number of available devices."

    with pytest.raises(ValueError, match="requested"):
        sim.forward(
            n_steps=4,
            distributed=True,
            devices=fake_extra_devices,
        )


def test_forward_distributed_devices_without_distributed_flag_raises():
    """forward(devices=[...]) without distributed=True must raise ValueError.

    There must be no silent activation of distributed mode. If a user passes
    devices= but forgets distributed=True, they get a clear error, not a
    silently single-device run.
    """
    devices = _require_two_devices()

    from rfx import Simulation

    sim = _make_nu_sim_small(boundary="pec")

    with pytest.raises(ValueError, match="requires distributed=True"):
        sim.forward(
            n_steps=4,
            devices=devices,
        )



def test_forward_distributed_pec_two_device_matches_single_device_small_case():
    """Distributed forward with PEC boundary must match single-device to Class B.

    PEC is the simplest boundary (no absorbing layers, no dispersion).
    This test validates basic 2-device field exchange on the NU path.
    Class B: final-step rel_err < 5e-5, energy rel_err < 5e-4.
    """
    devices = _require_two_devices()

    from rfx import Simulation

    n_steps = 20

    sim_s = _make_nu_sim_small(boundary="pec")
    res_s = sim_s.forward(n_steps=n_steps)

    sim_d = _make_nu_sim_small(boundary="pec")
    res_d = sim_d.forward(
        n_steps=n_steps,
        distributed=True,
        devices=devices,
    )

    single = _probe_series(res_s)
    distributed = _probe_series(res_d)
    assert_class_b_parity(
        single,
        distributed,
        n_steps=n_steps, label="pec_two_device",
    )


def test_forward_distributed_cpml_two_device_matches_single_device_small_case():
    """Distributed forward with CPML boundary must match single-device to Class B.

    Class B checks probe parity. The interior-seam noop (Class C) is covered at
    the kernel level by tests/unit/runners/test_distributed_nu_kernel.py::
    test_distributed_cpml_internal_seam_is_noop, since the public
    Simulation.forward() API does not expose per-rank CPML internal state.
    """
    devices = _require_two_devices()

    from rfx import Simulation

    n_steps = 20

    nx, ny, nz, dx = 36, 12, 12, 5e-3

    sim_s = _make_nu_sim_small(boundary="cpml", nx=nx, ny=ny, nz=nz, dx=dx)
    res_s = sim_s.forward(n_steps=n_steps)

    sim_d = _make_nu_sim_small(boundary="cpml", nx=nx, ny=ny, nz=nz, dx=dx)
    res_d = sim_d.forward(
        n_steps=n_steps,
        distributed=True,
        devices=devices,
    )

    single = _probe_series(res_s)
    distributed = _probe_series(res_d)
    assert_class_b_parity(
        single,
        distributed,
        n_steps=n_steps, label="cpml_two_device",
    )


def test_forward_distributed_debye_two_device_matches_single_device_small_case():
    """Distributed Debye-material forward must match single-device to Class B+D.

    Class B: final-step and energy parity.
    Class D: drift sweep at T/4, T/2, 3T/4, T to catch cumulative ADE errors.

    The Debye slab is placed near x = nx//2 (the seam) to stress ADE ordering.
    """
    devices = _require_two_devices()

    from rfx import Simulation, Box
    from rfx.materials.debye import DebyePole

    nx, ny, nz, dx = 16, 12, 12, 5e-3
    n_steps = 24

    def _build_sim():
        sim = Simulation(
            freq_max=5e9,
            domain=(nx * dx, ny * dx, nz * dx),
            dx=dx,
            boundary="pec",
            dx_profile=np.full(nx, dx),
        )
        sim.add_material(
            "debye_slab",
            eps_r=2.0,
            debye_poles=[DebyePole(delta_eps=0.5, tau=1e-11)],
        )
        sim.add(
            Box((6 * dx, 0.0, 0.0), (9 * dx, ny * dx, nz * dx)),
            material="debye_slab",
        )
        sim.add_source(position=(3 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        sim.add_probe(position=(5 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        return sim

    sim_s = _build_sim()
    res_s = sim_s.forward(n_steps=n_steps)

    sim_d = _build_sim()
    res_d = sim_d.forward(
        n_steps=n_steps,
        distributed=True,
        devices=devices,
    )

    single = _probe_series(res_s)
    distributed = _probe_series(res_d)
    assert_class_b_parity(
        single,
        distributed,
        n_steps=n_steps, label="debye_two_device",
    )

    assert_class_d_timeseries_drift(
        single,
        distributed,
        n_steps=n_steps, label="debye_drift",
    )


def test_forward_distributed_lorentz_two_device_matches_single_device_small_case():
    """Distributed Lorentz-material forward must match single-device to Class B+D.

    Class D drift sweep at 4 time points is critical: Lorentz state has a
    two-step polarisation update; an ordering error at the seam accumulates
    faster than Debye.
    """
    devices = _require_two_devices()

    from rfx import Simulation, Box
    from rfx.materials.lorentz import lorentz_pole

    nx, ny, nz, dx = 16, 12, 12, 5e-3
    n_steps = 24

    def _build_sim():
        sim = Simulation(
            freq_max=5e9,
            domain=(nx * dx, ny * dx, nz * dx),
            dx=dx,
            boundary="pec",
            dx_profile=np.full(nx, dx),
        )
        sim.add_material(
            "lorentz_slab",
            eps_r=2.0,
            lorentz_poles=[lorentz_pole(delta_eps=0.5, omega_0=2e10, delta=1e9)],
        )
        sim.add(
            Box((6 * dx, 0.0, 0.0), (9 * dx, ny * dx, nz * dx)),
            material="lorentz_slab",
        )
        sim.add_source(position=(3 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        sim.add_probe(position=(5 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        return sim

    sim_s = _build_sim()
    res_s = sim_s.forward(n_steps=n_steps)

    sim_d = _build_sim()
    res_d = sim_d.forward(
        n_steps=n_steps,
        distributed=True,
        devices=devices,
    )

    single = _probe_series(res_s)
    distributed = _probe_series(res_d)
    assert_class_b_parity(
        single,
        distributed,
        n_steps=n_steps, label="lorentz_two_device",
    )
    assert_class_d_timeseries_drift(
        single,
        distributed,
        n_steps=n_steps, label="lorentz_drift",
    )


def test_forward_distributed_mixed_dispersion_two_device_matches_single_device_small_case():
    """Distributed mixed Debye+Lorentz forward must match single-device to Class B+D.

    Mixed dispersion has both Debye AND Lorentz polarisation states in the
    same carry.  The sharded ADE update must advance both in the correct order
    (matching _update_e_nu_dispersive in rfx/nonuniform.py).
    """
    devices = _require_two_devices()

    from rfx import Simulation, Box
    from rfx.materials.debye import DebyePole
    from rfx.materials.lorentz import lorentz_pole

    nx, ny, nz, dx = 16, 12, 12, 5e-3
    n_steps = 24

    def _build_sim():
        sim = Simulation(
            freq_max=5e9,
            domain=(nx * dx, ny * dx, nz * dx),
            dx=dx,
            boundary="pec",
            dx_profile=np.full(nx, dx),
        )
        sim.add_material(
            "mixed_slab",
            eps_r=2.0,
            debye_poles=[DebyePole(delta_eps=0.3, tau=1e-11)],
            lorentz_poles=[lorentz_pole(delta_eps=0.2, omega_0=2e10, delta=1e9)],
        )
        sim.add(
            Box((6 * dx, 0.0, 0.0), (9 * dx, ny * dx, nz * dx)),
            material="mixed_slab",
        )
        sim.add_source(position=(3 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        sim.add_probe(position=(5 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        return sim

    sim_s = _build_sim()
    res_s = sim_s.forward(n_steps=n_steps)

    sim_d = _build_sim()
    res_d = sim_d.forward(
        n_steps=n_steps,
        distributed=True,
        devices=devices,
    )

    single = _probe_series(res_s)
    distributed = _probe_series(res_d)
    assert_class_b_parity(
        single,
        distributed,
        n_steps=n_steps, label="mixed_dispersion_two_device",
    )
    assert_class_d_timeseries_drift(
        single,
        distributed,
        n_steps=n_steps, label="mixed_dispersion_drift",
    )


def test_legacy_mixed_pole_sources_and_probe_reduction(monkeypatch):
    from rfx import Simulation, Box, DebyePole
    from rfx.materials.lorentz import lorentz_pole
    from rfx.stepping import slab_wrap

    devices = _require_two_devices()
    monkeypatch.setattr(slab_wrap, 'select_step', lambda **flags: 'legacy')
    dx = .005

    def scene():
        sim = Simulation(freq_max=5e9, domain=(16 * dx, 12 * dx, 12 * dx),
                         dx=dx, boundary='pec', dx_profile=np.full(16, dx))
        for name, lo, hi, delta in (('left', 1, 7, .3), ('right', 9, 15, .8)):
            sim.add_material(name, eps_r=2.,
                             debye_poles=[DebyePole(delta, 1e-11), DebyePole(.2, 2e-11)],
                             lorentz_poles=[lorentz_pole(.2, 2e10, 1e9)])
            sim.add(Box((lo * dx, dx, dx), (hi * dx, 11 * dx, 11 * dx)), material=name)
        for x in (4, 12):
            position = (x * dx, 6 * dx, 6 * dx)
            sim.add_source(position, 'ez', amplitude_kind='current')
            sim.add_probe(position, 'ez')
        return sim

    n_steps = 24
    expected = np.asarray(scene().forward(n_steps=n_steps).time_series)
    actual = np.asarray(scene().forward(n_steps=n_steps, distributed=True, devices=devices).time_series)
    assert expected.shape == actual.shape == (n_steps, 2)
    assert np.all(np.max(np.abs(expected), axis=0) > 0)
    for index in range(2):
        assert_class_b_parity(
            expected[:, index], actual[:, index], n_steps=n_steps, label="legacy_mixed_probe",
        )


def test_legacy_debye_seam_uses_pre_exchange_field(monkeypatch):
    from rfx.stepping import slab_wrap
    from tests.unit.runners.test_distributed_nu_kernel import test_distributed_debye_seam_ade_ordering_isolated

    _require_two_devices()
    monkeypatch.setattr(slab_wrap, 'select_step', lambda **flags: 'legacy')
    test_distributed_debye_seam_ade_ordering_isolated()


def test_forward_distributed_pec_occupancy_two_device_matches_single_device():
    """Distributed forward with soft-PEC (pec_occupancy_override) must match single-device.

    The single-device NU path correctly applies pec_occupancy (C2 confirmed in V3 plan).
    This test verifies that Phase 2E correctly shards the occupancy array along x
    and routes it through the distributed scan body.
    Class B: final-step and energy parity.
    """
    devices = _require_two_devices()

    from rfx import Simulation

    nx, ny, nz, dx = 16, 12, 12, 5e-3
    n_steps = 20

    def _build_sim():
        sim = Simulation(
            freq_max=5e9,
            domain=(nx * dx, ny * dx, nz * dx),
            dx=dx,
            boundary="pec",
            dx_profile=np.full(nx, dx),
        )
        sim.add_source(position=(3 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        sim.add_probe(position=(5 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        return sim

    PARTIAL_SEAM_OCCUPANCY = 0.5
    pec_occ = jnp.zeros(_field_shape(nx, ny, nz))
    pec_occ = pec_occ.at[7:9, :, :].set(PARTIAL_SEAM_OCCUPANCY)

    sim_s = _build_sim()
    res_s = sim_s.forward(n_steps=n_steps, pec_occupancy_override=pec_occ)

    sim_d = _build_sim()
    res_d = sim_d.forward(
        n_steps=n_steps,
        pec_occupancy_override=pec_occ,
        distributed=True,
        devices=devices,
    )

    single = _probe_series(res_s)
    distributed = _probe_series(res_d)
    assert_class_b_parity(
        single,
        distributed,
        n_steps=n_steps, label="pec_occupancy_two_device",
    )



def test_forward_distributed_checkpoint_every_matches_no_segment_small_grad_case():
    """Distributed forward with checkpoint_every must produce bit-identical grad.

    checkpoint_every segments the scan for memory efficiency.  On the
    distributed path, this means scan-of-scan inside shard_map — a composition
    that requires Phase 2F work.

    Class A: grad rtol < 1e-6.
    Class E: bit-identical probe output (checkpoint must not alter values).
    """
    devices = _require_two_devices()

    from rfx import Simulation

    n_steps = 16
    nx, ny, nz, dx = 12, 10, 10, 5e-3

    def _build_sim():
        sim = Simulation(
            freq_max=5e9,
            domain=(nx * dx, ny * dx, nz * dx),
            dx=dx,
            boundary="pec",
            dx_profile=np.full(nx, dx),
        )
        sim.add_source(position=(3 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        sim.add_probe(position=(5 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        return sim

    eps = jnp.ones(_field_shape(nx, ny, nz)) * 1.0

    def loss_no_segment(eps_val):
        sim = _build_sim()
        res = sim.forward(
            n_steps=n_steps,
            eps_override=eps_val,
            distributed=True,
            devices=devices,
        )
        return jnp.sum(res.time_series[:, 0] ** 2)

    def loss_with_checkpoint(eps_val):
        sim = _build_sim()
        res = sim.forward(
            n_steps=n_steps,
            eps_override=eps_val,
            distributed=True,
            devices=devices,
            checkpoint_every=4,
        )
        return jnp.sum(res.time_series[:, 0] ** 2)

    grad_no_seg = jax.grad(loss_no_segment)(eps)
    grad_checkpt = jax.grad(loss_with_checkpoint)(eps)

    assert jnp.any(grad_no_seg != 0)
    assert_class_e_bit_match(grad_no_seg, grad_checkpt, label="checkpoint_every_bit_match")


def test_forward_distributed_n_warmup_tail_grad_matches_single_device():
    """Distributed forward with n_warmup must produce same tail gradient as single-device.

    n_warmup runs steps 0..n_warmup-1 without gradient accumulation, then
    differentiates over steps n_warmup..n_steps-1.  On the distributed path,
    the stop-gradient boundary must be applied at the sharded carry boundary
    in the same way.
    Class A: max_rel_err < 1e-6.
    """
    devices = _require_two_devices()

    from rfx import Simulation

    n_steps = 20
    n_warmup = 8
    nx, ny, nz, dx = 12, 10, 10, 5e-3

    def _build_sim():
        sim = Simulation(
            freq_max=5e9,
            domain=(nx * dx, ny * dx, nz * dx),
            dx=dx,
            boundary="pec",
            dx_profile=np.full(nx, dx),
        )
        sim.add_source(position=(3 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        sim.add_probe(position=(5 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        return sim

    eps = jnp.ones(_field_shape(nx, ny, nz)) * 1.0

    def loss_single(eps_val):
        sim = _build_sim()
        res = sim.forward(n_steps=n_steps, eps_override=eps_val, n_warmup=n_warmup)
        return jnp.sum(res.time_series[:, 0] ** 2)

    def loss_dist(eps_val):
        sim = _build_sim()
        res = sim.forward(
            n_steps=n_steps,
            eps_override=eps_val,
            n_warmup=n_warmup,
            distributed=True,
            devices=devices,
        )
        return jnp.sum(res.time_series[:, 0] ** 2)

    grad_single = jax.grad(loss_single)(eps)
    grad_dist = jax.grad(loss_dist)(eps)

    assert jnp.any(grad_single != 0)
    assert_class_a_grad(grad_single, grad_dist, label="n_warmup_tail_grad")



def test_forward_distributed_pec_mask_seam_exchange_preserves_field():
    """PEC mask at the seam must survive ghost-cell exchange unchanged (Class B).

    A hard-PEC mask (pec_mask_override) that spans the seam boundary between
    rank 0 and rank 1 must produce identical field values to the single-device
    reference.  Ghost exchange must not corrupt the PEC-masked cells.
    The three-cell volume realizes walls at x = nx//2 - 1 and x = nx//2 + 2 with Ex shorted through the slab.
    """
    devices = _require_two_devices()

    from rfx import Simulation

    nx, ny, nz, dx = 16, 12, 12, 5e-3
    n_steps = 20

    pec_mask = jnp.zeros(_field_shape(nx, ny, nz), dtype=bool)
    pec_mask = pec_mask.at[nx // 2 - 1 : nx // 2 + 2, :, :].set(True)

    def _build_sim():
        sim = Simulation(
            freq_max=5e9,
            domain=(nx * dx, ny * dx, nz * dx),
            dx=dx,
            boundary="pec",
            dx_profile=np.full(nx, dx),
        )
        sim.add_source(position=(3 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        sim.add_probe(position=(5 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        return sim

    sim_s = _build_sim()
    res_s = sim_s.forward(n_steps=n_steps, pec_mask_override=pec_mask)

    sim_d = _build_sim()
    res_d = sim_d.forward(
        n_steps=n_steps,
        pec_mask_override=pec_mask,
        distributed=True,
        devices=devices,
    )

    single = _probe_series(res_s)
    distributed = _probe_series(res_d)
    assert_class_b_parity(
        single,
        distributed,
        n_steps=n_steps, label="pec_mask_seam_exchange",
    )



def test_forward_distributed_grad_per_cell_matches_single_device_near_seam():
    """Per-cell gradient for seam-adjacent cells must match single-device (Class A seam).

    This is the G1 test from the V3 plan. The gradient w.r.t. eps at x-cells
    immediately adjacent to the seam (x = nx//2 - 2 : nx//2 + 2) must match
    the single-device reference within rtol=1e-4. Cells far from the seam use
    standard Class A rtol=1e-6.

    The tighter requirement on seam-adjacent cells guards against ghost-cell
    exchange introducing systematic gradient errors at the domain boundary.
    """
    devices = _require_two_devices()

    from rfx import Simulation

    nx, ny, nz, dx = 16, 12, 12, 5e-3
    n_steps = 16

    def _build_sim():
        sim = Simulation(
            freq_max=5e9,
            domain=(nx * dx, ny * dx, nz * dx),
            dx=dx,
            boundary="pec",
            dx_profile=np.full(nx, dx),
        )
        sim.add_source(position=(3 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        sim.add_probe(position=(5 * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
        return sim

    eps = jnp.ones(_field_shape(nx, ny, nz)) * 1.0

    def loss_single(eps_val):
        sim = _build_sim()
        res = sim.forward(n_steps=n_steps, eps_override=eps_val)
        return jnp.sum(res.time_series[:, 0] ** 2)

    def loss_dist(eps_val):
        sim = _build_sim()
        res = sim.forward(
            n_steps=n_steps,
            eps_override=eps_val,
            distributed=True,
            devices=devices,
        )
        return jnp.sum(res.time_series[:, 0] ** 2)

    grad_single = jax.grad(loss_single)(eps)
    grad_dist = jax.grad(loss_dist)(eps)

    seam = slice(nx // 2 - 2, nx // 2 + 2)
    assert jnp.any(grad_single[seam] != 0)
    assert_class_a_grad_seam(
        grad_single[seam],
        grad_dist[seam],
        label="seam_adjacent_cells",
        rtol=1e-4,
    )

    non_seam_single = jnp.concatenate([grad_single[:nx//2-2].ravel(),
                                        grad_single[nx//2+2:].ravel()])
    non_seam_dist   = jnp.concatenate([grad_dist[:nx//2-2].ravel(),
                                        grad_dist[nx//2+2:].ravel()])
    assert_class_a_grad(non_seam_single, non_seam_dist, label="non_seam_cells")



def test_forward_distributed_nan_propagates_via_ghost_exchange():
    """NaN on rank 0 must reach rank 1's probe within 2*exchange_interval steps.

    This is the G2 test from the V3 plan. It validates that ghost-cell exchange
    is actually happening: if rank 0's fields contain NaN, rank 1's probe must
    show NaN within 2*exchange_interval time steps (not stay at a stale value).

    This test requires a mechanism to inject NaN into rank 0's field (e.g. via
    an eps_override containing NaN in rank 0's slab).  The probe is on rank 1.

    Class E structural: no numeric threshold, just assert NaN appears in time.
    """
    devices = _require_two_devices()

    from rfx import Simulation

    nx, ny, nz, dx = 16, 12, 12, 5e-3
    exchange_interval = 1
    n_steps = 4 * exchange_interval + 4

    sim = Simulation(
        freq_max=5e9,
        domain=(nx * dx, ny * dx, nz * dx),
        dx=dx,
        boundary="pec",
        dx_profile=np.full(nx, dx),
    )
    NAN_SOURCE_X_CELL = 3
    NAN_PROBE_SEAM_OFFSET_CELLS = 3
    assert 0 <= NAN_SOURCE_X_CELL < nx // 2 <= nx // 2 + NAN_PROBE_SEAM_OFFSET_CELLS < nx, "The NaN source and probe must straddle the rank seam."
    sim.add_source(position=(NAN_SOURCE_X_CELL * dx, ny // 2 * dx, nz // 2 * dx), component="ez")
    sim.add_probe(
        position=((nx // 2 + NAN_PROBE_SEAM_OFFSET_CELLS) * dx, ny // 2 * dx, nz // 2 * dx),
        component="ez",
    )

    eps_nan = jnp.ones(_field_shape(nx, ny, nz))
    eps_nan = eps_nan.at[: nx // 2, :, :].set(jnp.nan)

    res = sim.forward(
        n_steps=n_steps,
        eps_override=eps_nan,
        distributed=True,
        devices=devices,
        exchange_interval=exchange_interval,
    )

    ts = np.asarray(res.time_series[:, 0])

    nan_steps = np.where(np.isnan(ts))[0]
    assert len(nan_steps) > 0, (
        f"G2: NaN did not propagate from rank 0 to rank 1 probe within {n_steps} steps. "
        f"time_series={ts}. Ghost exchange may not be wired."
    )
    first_nan = nan_steps[0]
    SOURCE_INJECTION_LATENCY_STEPS = 2
    max_allowed = 2 * exchange_interval + SOURCE_INJECTION_LATENCY_STEPS
    assert first_nan <= max_allowed, (
        f"G2: NaN took {first_nan} steps to propagate; expected <= {max_allowed}. "
        f"Ghost exchange interval may be too large or exchange is not per-step."
    )



def test_distributed_cpml_preflight_error_names_per_face_thickness():
    """A high-x absorber with seven owned rows cannot hold eight layers."""
    devices = _require_two_devices()
    from rfx import Simulation
    from rfx.boundaries.spec import Boundary, BoundarySpec
    sim = Simulation(
        freq_max=15e9, domain=(6e-3, 12e-3, 12e-3), dx=1e-3,
        dx_profile=np.full(6, 1e-3), cpml_layers=8,
        boundary=BoundarySpec(x=Boundary(lo="pec", hi="cpml"), y="cpml", z="cpml"),
    )
    with pytest.raises(ValueError, match="face x_hi.*7 physical x cells.*8 absorber layers") as excinfo:
        sim.forward(n_steps=4, distributed=True, devices=devices)
    msg = str(excinfo.value)
    assert "cpml_layers" in msg
    assert "lo_thickness/hi_thickness" in msg


def test_legacy_cpml_dielectric_edges_match_single_device(monkeypatch):
    from rfx import Simulation, Box
    from rfx.boundaries.spec import Boundary, BoundarySpec
    from rfx.stepping import slab_graded_legacy_loop as legacy

    devices = _require_two_devices()
    calls = []
    original = legacy.run_graded_legacy_slab_loop

    def counted(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(legacy, 'run_graded_legacy_slab_loop', counted)
    dx = np.array([.001, .0008, .0012, .001] * 4)
    dx[-1] = .001
    length = float(dx.sum())
    sim = Simulation(freq_max=10e9, domain=(length, .012, .012), dx=.001,
                     dx_profile=dx, cpml_layers=4,
                     boundary=BoundarySpec(x='cpml', y=Boundary('pec', 'pmc'), z='pec'))
    sim.add_material('dielectric', eps_r=4.)
    sim.add(Box((-1., .003, .003), (1., .009, .007)), material='dielectric')
    sim.add_source((.004, .006, .005), 'ez', amplitude_kind='field',
                   waveform=lambda t: jnp.cos(t * 2e10))
    sim.add_probe((.002, .006, .005), 'ez')
    grid = sim._build_nonuniform_grid()
    eps = np.asarray(sim._assemble_materials_nu(grid)[0].eps_r)
    assert np.any(eps[:grid.pad_x_lo] == 4.) and np.any(eps[:grid.pad_x_lo] == 1.)
    single = sim.run(n_steps=120, skip_preflight=True, compute_s_params=False)
    distributed = sim.run(n_steps=120, devices=devices, skip_preflight=True,
                          compute_s_params=False)
    assert calls
    expected = np.asarray(single.time_series)
    actual = np.asarray(distributed.time_series)
    assert np.max(np.abs(expected)) > 0
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4 * np.max(np.abs(expected)))


def test_legacy_empty_probes_and_warmup_gradient(monkeypatch):
    from rfx import Simulation
    from rfx.boundaries.spec import Boundary, BoundarySpec
    from rfx.stepping import slab_graded_legacy_loop as legacy

    devices = _require_two_devices()
    calls = []
    original = legacy.run_graded_legacy_slab_loop

    def counted(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(legacy, 'run_graded_legacy_slab_loop', counted)
    sim = Simulation(freq_max=10e9, domain=(.016, .006, .006), dx=.001,
                     dx_profile=np.full(16, .001), cpml_layers=0,
                     boundary=BoundarySpec(x='pec', y=Boundary('pec', 'pmc'), z='pec'))
    sim.add_source((.004, .003, .003), 'ez', amplitude_kind='current',
                   waveform=lambda t: jnp.ones_like(t))
    empty = sim.forward(n_steps=6, n_warmup=3, distributed=True, devices=devices,
                        skip_preflight=True).time_series
    assert empty.shape == (6, 0)
    assert empty.sharding.is_fully_replicated
    sim.add_probe((.004, .003, .003), 'ez')
    eps = jnp.ones(sim._build_nonuniform_grid().shape)

    def first_sample(e, warmup):
        return sim.forward(eps_override=e, n_steps=6, n_warmup=warmup,
                           distributed=True, devices=devices,
                           skip_preflight=True).time_series[0, 0]

    assert np.any(np.asarray(jax.grad(lambda e: first_sample(e, 0))(eps)) != 0)
    assert np.all(np.asarray(jax.grad(lambda e: first_sample(e, 3))(eps)) == 0)
    assert calls
