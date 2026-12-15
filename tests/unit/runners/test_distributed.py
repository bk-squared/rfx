"""Tests for multi-GPU distributed FDTD runner.

Uses XLA_FLAGS to simulate up to 4 CPU devices for testing (the root
``conftest.py`` sets 2 virtual CPU devices, via ``setdefault``, for any
run that doesn't already set XLA_FLAGS — see its module docstring).
The domains written with ``299792458.0 / 3e9 / 20.0``, ``299792458.0 / 5e9 / 20.0`` or as ``(0.08, 20 * 1.25e-3, 20 * 1.25e-3)`` span whole numbers of their declared dx, so their solved lengths equal their declared lengths.
"""

import os
os.environ.setdefault(
    "XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation, GaussianPulse
from rfx.runners._distributed_common import (
    split_array_x,
    gather_array_x,
    _split_state,
)
from rfx.core.yee import init_state

_N_DEVICES = jax.device_count()
_N_MULTI = min(4, _N_DEVICES)
requires_multidevice = pytest.mark.skipif(
    _N_DEVICES < 2,
    reason=(
        f"distributed tests need >=2 JAX devices (got {_N_DEVICES}); a single-GPU "
        "pod has 1 and the XLA host-device-count sentinel only adds virtual devices "
        "on the CPU backend (issue #162)."
    ),
)


class TestSplitGather:
    """Test domain splitting and gathering operations."""

    def test_split_and_gather_identity(self):
        """Split then gather should recover original fields (interior).
        Each slab has five owned x rows plus two ghost rows, giving seven rows."""
        nx, ny, nz = 20, 8, 8
        arr = jnp.arange(nx * ny * nz, dtype=jnp.float32).reshape(nx, ny, nz)
        n_devices = 4

        slabs = split_array_x(arr, n_devices, ghost=1)
        assert slabs.shape == (4, 7, 8, 8), f"Got shape {slabs.shape}"

        recovered = gather_array_x(slabs, ghost=1)
        assert recovered.shape == (nx, ny, nz)
        np.testing.assert_allclose(recovered, arr, atol=1e-6)

    def test_split_preserves_ghost_content(self):
        """Ghost cells should contain neighbor data.
        Device 1 owns x rows 3–5 when twelve rows are split across four devices, so its low and high ghosts are rows 2 and 6."""
        nx, ny, nz = 12, 4, 4
        arr = jnp.arange(nx * ny * nz, dtype=jnp.float32).reshape(nx, ny, nz)
        n_devices = 4

        slabs = split_array_x(arr, n_devices, ghost=1)

        np.testing.assert_allclose(slabs[1, 0, :, :], arr[2, :, :])

        np.testing.assert_allclose(slabs[1, -1, :, :], arr[6, :, :])

    def test_split_boundary_ghost_zero_padded(self):
        """Device 0's left ghost and device N-1's right ghost should be zero."""
        nx, ny, nz = 8, 4, 4
        arr = jnp.ones((nx, ny, nz), dtype=jnp.float32)
        n_devices = 4

        slabs = split_array_x(arr, n_devices, ghost=1)

        np.testing.assert_allclose(slabs[0, 0, :, :], 0.0)

        np.testing.assert_allclose(slabs[3, -1, :, :], 0.0)

    def test_state_split_gather_roundtrip(self):
        """FDTDState split->gather roundtrip preserves fields."""
        shape = (16, 6, 6)
        state = init_state(shape)
        state = state._replace(
            ex=jnp.ones(shape) * 1.0,
            hy=jnp.ones(shape) * 2.0,
            ez=jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape),
        )

        slabs = _split_state(state, 4, ghost=1)
        np.testing.assert_allclose(
            gather_array_x(slabs.ex, ghost=1), state.ex, atol=1e-6)
        np.testing.assert_allclose(
            gather_array_x(slabs.hy, ghost=1), state.hy, atol=1e-6)
        np.testing.assert_allclose(
            gather_array_x(slabs.ez, ghost=1), state.ez, atol=1e-6)


@requires_multidevice
class TestDistributedRunner:
    """Integration tests for the distributed FDTD runner."""

    def test_distributed_matches_single_pec(self):
        """Distributed 4-device PEC result should match single-device."""
        sim = Simulation(
            freq_max=3e9,
            domain=(11 * (299792458.0 / 3e9 / 20.0), 5 * (299792458.0 / 3e9 / 20.0), 5 * (299792458.0 / 3e9 / 20.0)), dx=(299792458.0 / 3e9 / 20.0),
            boundary="pec",
        )
        assert sim._build_grid().nx == 3 * 4, '11 x cells plus one endpoint must give 3 rows per slab on 4 devices'
        sim.add_source(position=(0.025, 0.01, 0.01), component="ez")
        sim.add_probe(position=(0.015, 0.01, 0.01), component="ez")

        n_steps = 100

        result_single = sim.run(n_steps=n_steps)

        devices = jax.devices()[:_N_MULTI]
        assert len(devices) >= 2, f"need >=2 devices for a multi-device run, got {len(devices)}"
        result_multi = sim.run(n_steps=n_steps, devices=devices)

        ts_single = np.array(result_single.time_series)
        ts_multi = np.array(result_multi.time_series)

        assert ts_single.shape == ts_multi.shape, (
            f"Shape mismatch: single={ts_single.shape}, multi={ts_multi.shape}"
        )

        peak = np.max(np.abs(ts_single)) + 1e-30
        rel_err = np.max(np.abs(ts_single - ts_multi)) / peak
        assert rel_err < 1e-4, f"Distributed vs single relative error {rel_err:.2e}"

    def test_distributed_source_at_center(self):
        """Source at domain center should produce non-zero probe signal."""
        sim = Simulation(
            freq_max=3e9,
            domain=(7 * (299792458.0 / 3e9 / 20.0), 5 * (299792458.0 / 3e9 / 20.0), 5 * (299792458.0 / 3e9 / 20.0)), dx=(299792458.0 / 3e9 / 20.0),
            boundary="pec",
        )
        assert sim._build_grid().nx == 2 * 4, '7 x cells plus one endpoint must give 2 rows per slab on 4 devices'
        sim.add_source(position=(0.015, 0.01, 0.01), component="ez")
        sim.add_probe(position=(0.015, 0.01, 0.01), component="ez")

        devices = jax.devices()[:_N_MULTI]
        result = sim.run(n_steps=50, devices=devices)
        ts = np.array(result.time_series).ravel()

        assert np.max(np.abs(ts)) > 0, "Probe signal is zero — source not injected"

    def test_distributed_pec_symmetry(self):
        """Symmetric PEC cavity with center source should produce
        symmetric probe readings at equidistant points.
        The 1% symmetry tolerance allows floating-point ordering differences from ghost exchange."""
        sim = Simulation(
            freq_max=3e9,
            domain=(11 * (299792458.0 / 3e9 / 20.0), 5 * (299792458.0 / 3e9 / 20.0), 5 * (299792458.0 / 3e9 / 20.0)), dx=(299792458.0 / 3e9 / 20.0),
            boundary="pec",
        )
        assert sim._build_grid().nx == 3 * 4, '11 x cells plus one endpoint must give 3 rows per slab on 4 devices'
        sim.add_source(position=(0.025, 0.01, 0.01), component="ez")
        sim.add_probe(position=(0.01, 0.01, 0.01), component="ez")
        sim.add_probe(position=(0.04, 0.01, 0.01), component="ez")

        devices = jax.devices()[:_N_MULTI]
        result = sim.run(n_steps=100, devices=devices)

        ts = np.array(result.time_series)
        probe_left = ts[:, 0]
        probe_right = ts[:, 1]

        rel_diff = np.max(np.abs(probe_left - probe_right)) / (
            np.max(np.abs(probe_left)) + 1e-30
        )
        assert rel_diff < 0.01, f"Symmetry broken: rel_diff={rel_diff:.2e}"

    def test_distributed_2_devices(self):
        """Should also work with 2 devices."""
        sim = Simulation(
            freq_max=3e9,
            domain=(11 * (299792458.0 / 3e9 / 20.0), 5 * (299792458.0 / 3e9 / 20.0), 5 * (299792458.0 / 3e9 / 20.0)), dx=(299792458.0 / 3e9 / 20.0),
            boundary="pec",
        )
        assert sim._build_grid().nx == 6 * 2, '11 x cells plus one endpoint must give 6 rows per slab on 2 devices'
        sim.add_source(position=(0.025, 0.01, 0.01), component="ez")
        sim.add_probe(position=(0.025, 0.01, 0.01), component="ez")

        n_steps = 50

        result_single = sim.run(n_steps=n_steps)
        devices = jax.devices()[:2]
        result_multi = sim.run(n_steps=n_steps, devices=devices)

        ts_single = np.array(result_single.time_series)
        ts_multi = np.array(result_multi.time_series)

        peak = np.max(np.abs(ts_single)) + 1e-30
        rel_err = np.max(np.abs(ts_single - ts_multi)) / peak
        assert rel_err < 1e-4, f"2-device vs single error {rel_err:.2e}"

    def test_distributed_no_probe(self):
        """Distributed run with no probes should not crash."""
        sim = Simulation(
            freq_max=3e9,
            domain=(7 * (299792458.0 / 3e9 / 20.0), 5 * (299792458.0 / 3e9 / 20.0), 5 * (299792458.0 / 3e9 / 20.0)), dx=(299792458.0 / 3e9 / 20.0),
            boundary="pec",
        )
        assert sim._build_grid().nx == 2 * 4, '7 x cells plus one endpoint must give 2 rows per slab on 4 devices'
        sim.add_source(position=(0.015, 0.01, 0.01), component="ez")

        devices = jax.devices()[:_N_MULTI]
        result = sim.run(n_steps=20, devices=devices)
        assert result.time_series.shape[0] == 20

    def test_nx_not_divisible_pads(self):
        """Non-divisible nx should be padded automatically, not raise.
        Nine x cells plus one endpoint give ten nodes, requiring two padding rows for four devices."""
        sim = Simulation(
            freq_max=3e9,
            domain=(9 * (299792458.0 / 3e9 / 20.0), 5 * (299792458.0 / 3e9 / 20.0), 5 * (299792458.0 / 3e9 / 20.0)), dx=(299792458.0 / 3e9 / 20.0),
            boundary="pec",
        )
        sim.add_source(position=(0.02, 0.01, 0.01), component="ez")
        sim.add_probe(position=(0.02, 0.01, 0.01), component="ez")

        grid = sim._build_grid()
        nx = grid.shape[0]
        assert nx % 4 != 0, "Expected nx not divisible by 4"
        devices = jax.devices()[:_N_MULTI]
        result = sim.run(n_steps=10, devices=devices)
        assert result.state.ex.shape[0] == nx
        assert result.time_series.shape == (10, 1)


@requires_multidevice
class TestDistributedCPML:
    """Tests for CPML boundary support in the distributed runner."""

    def test_distributed_cpml_matches_single(self):
        """Distributed CPML should match single-device CPML."""
        sim = Simulation(
            freq_max=3e9,
            domain=(0.13, 0.04, 0.04),
            boundary="cpml",
        )
        sim.add_source(
            position=(0.065, 0.02, 0.02),
            component="ez",
            waveform=GaussianPulse(f0=1.5e9, bandwidth=0.8),
        )
        sim.add_probe(position=(0.065, 0.02, 0.02), component="ez")

        n_steps = 200

        result_single = sim.run(n_steps=n_steps)

        devices = jax.devices()[:_N_MULTI]
        assert len(devices) >= 2, f"need >=2 devices for a multi-device run, got {len(devices)}"
        result_multi = sim.run(n_steps=n_steps, devices=devices)

        ts_s = np.array(result_single.time_series)
        ts_m = np.array(result_multi.time_series)

        assert ts_s.shape == ts_m.shape, (
            f"Shape mismatch: single={ts_s.shape}, multi={ts_m.shape}"
        )

        peak = np.max(np.abs(ts_s)) + 1e-30
        rel_err = np.max(np.abs(ts_s - ts_m)) / peak
        assert rel_err < 1e-3, f"CPML distributed error {rel_err:.2e}"

    def test_distributed_cpml_absorbs(self):
        """CPML in distributed mode should absorb as well as single-device.

        The absolute absorption level depends on domain size and CPML
        parameters.  This test verifies that the distributed runner
        achieves the same absorption as the single-device runner,
        confirming that the distributed CPML is correctly implemented.
        """
        sim = Simulation(
            freq_max=3e9,
            domain=(0.13, 0.04, 0.04),
            boundary="cpml",
        )
        sim.add_source(
            position=(0.065, 0.02, 0.02),
            component="ez",
            waveform=GaussianPulse(f0=1.5e9, bandwidth=0.8),
        )
        sim.add_probe(position=(0.065, 0.02, 0.02), component="ez")

        n_steps = 500
        devices = jax.devices()[:_N_MULTI]

        result_single = sim.run(n_steps=n_steps)
        result_multi = sim.run(n_steps=n_steps, devices=devices)

        ts_s = np.array(result_single.time_series).ravel()
        ts_m = np.array(result_multi.time_series).ravel()

        peak_s = np.max(np.abs(ts_s[:len(ts_s) // 2]))
        tail_s = np.max(np.abs(ts_s[int(0.8 * len(ts_s)):]))
        peak_m = np.max(np.abs(ts_m[:len(ts_m) // 2]))
        tail_m = np.max(np.abs(ts_m[int(0.8 * len(ts_m)):]))

        assert tail_m < peak_m, "No absorption at all in distributed CPML"

        ratio_s = tail_s / (peak_s + 1e-30)
        ratio_m = tail_m / (peak_m + 1e-30)
        assert abs(ratio_m - ratio_s) < 0.05, (
            f"Distributed absorption differs from single: "
            f"single={ratio_s:.3f}, multi={ratio_m:.3f}"
        )

    def test_distributed_cpml_2_devices(self):
        """CPML should also work with 2 devices."""
        sim = Simulation(
            freq_max=3e9,
            domain=(0.13, 0.04, 0.04),
            boundary="cpml",
        )
        sim.add_source(
            position=(0.065, 0.02, 0.02),
            component="ez",
            waveform=GaussianPulse(f0=1.5e9, bandwidth=0.8),
        )
        sim.add_probe(position=(0.065, 0.02, 0.02), component="ez")

        n_steps = 100

        result_single = sim.run(n_steps=n_steps)
        devices = jax.devices()[:2]
        result_multi = sim.run(n_steps=n_steps, devices=devices)

        ts_s = np.array(result_single.time_series)
        ts_m = np.array(result_multi.time_series)

        peak = np.max(np.abs(ts_s)) + 1e-30
        rel_err = np.max(np.abs(ts_s - ts_m)) / peak
        assert rel_err < 1e-3, f"2-device CPML error {rel_err:.2e}"

    def test_distributed_cpml_off_center_probe(self):
        """Probe at a different position should still produce valid signal."""
        sim = Simulation(
            freq_max=3e9,
            domain=(0.13, 0.04, 0.04),
            boundary="cpml",
            cpml_layers=10,
        )
        sim.add_source(
            position=(0.065, 0.02, 0.02),
            component="ez",
            waveform=GaussianPulse(f0=1.5e9, bandwidth=0.8),
        )
        sim.add_probe(position=(0.09, 0.02, 0.02), component="ez")

        n_steps = 150

        result_single = sim.run(n_steps=n_steps)
        devices = jax.devices()[:_N_MULTI]
        result_multi = sim.run(n_steps=n_steps, devices=devices)

        ts_s = np.array(result_single.time_series)
        ts_m = np.array(result_multi.time_series)

        peak = np.max(np.abs(ts_s)) + 1e-30
        rel_err = np.max(np.abs(ts_s - ts_m)) / peak
        assert rel_err < 1e-3, f"Off-center probe CPML error {rel_err:.2e}"

    def test_distributed_cpml_pad_x_matches_single(self):
        """#623: uniform CPML distributed lane must place the x-hi
        absorber at the real physical face when nx is NOT divisible by
        n_devices (pad_x > 0 — the common case post-#564, since an
        even cell request now realizes an odd node count).

        Before the fix, ``_apply_cpml_e_distributed`` /
        ``_apply_cpml_h_distributed`` (called from distributed_v2's
        shmap wrappers, which is what production ``run(devices=...)``
        dispatches to) left the x-hi CPML window at the padded slab
        end instead of shifting it left by pad_x, displacing the
        absorber by one cell relative to the single-device reference.
        A probe positioned near the x-hi face (inside the CPML zone,
        where the displacement is most visible) is sensitive to this:
        measured rel_err 3.14e-01 pre-fix vs 8.13e-06 post-fix on this
        exact fixture (R2 falsifier record).

        Two preflight advisories fire on this fixture (both intentional,
        quoted here per repo policy that preflight output is part of the
        result — never inferred, always cited):
          - "Probe at (...) is within 2 cells (...) of the domain edge on
            the x-axis, just past which the CPML absorber is active.
            Fields there carry CPML fringe/reflection error; move inward
            for claims-bearing measurement." — expected: this is a
            boundary-MECHANISM test, not a claims-bearing physics
            measurement, so the near-edge probe is deliberate.
          - "waveform tau=... is below 3*dt (...): pulse unresolved by
            the time step — an absolute-Hz bandwidth was likely passed
            where a FRACTIONAL one is expected ... (issue #386)" —
            inherited unchanged from the ``GaussianPulse(f0=1.5e9,
            bandwidth=1.5e9)`` convention already used by every other
            CPML test in this file (e.g. ``test_distributed_cpml_matches_
            single`` above); harmless here since this test measures
            boundary placement via the multi-vs-single DIFFERENCE, not an
            absolute physical quantity, and is not #386's fix target.
        The padding precondition uses the executed grid because material-aware resolution can be resolved lazily at run time.
        """
        Lx = 0.125
        n_devices = 2
        sim = Simulation(
            freq_max=3e9,
            domain=(Lx, 0.04, 0.04),
            boundary="cpml",
        )
        sim.add_source(
            position=(Lx / 2, 0.02, 0.02),
            component="ez",
            waveform=GaussianPulse(f0=1.5e9, bandwidth=0.8),
        )
        sim.add_probe(position=(Lx - 0.006, 0.02, 0.02), component="ez")

        n_steps = 400

        result_single = sim.run(n_steps=n_steps, skip_preflight=True)
        devices = jax.devices()[:n_devices]
        result_multi = sim.run(n_steps=n_steps, devices=devices, skip_preflight=True)

        nx = int(result_single.grid.shape[0])
        pad_x = 0 if nx % n_devices == 0 else n_devices - (nx % n_devices)
        assert pad_x > 0, (
            f"fixture no longer exercises the pad_x>0 lane: realized "
            f"nx={nx} is divisible by n_devices={n_devices} -- adjust Lx"
        )

        ts_s = np.array(result_single.time_series).ravel()
        ts_m = np.array(result_multi.time_series).ravel()

        peak = np.max(np.abs(ts_s)) + 1e-30
        rel_err = np.max(np.abs(ts_s - ts_m)) / peak
        assert rel_err < 1e-4, f"pad_x={pad_x} CPML distributed error {rel_err:.2e}"


@requires_multidevice
class TestDistributedLumpedPort:
    """Tests for lumped port support in the distributed runner (Phase 3a)."""

    def test_distributed_with_lumped_port(self):
        """Distributed lumped port should match single-device result."""
        sim = Simulation(
            freq_max=5e9,
            domain=(27 * (299792458.0 / 5e9 / 20.0), 9 * (299792458.0 / 5e9 / 20.0), 9 * (299792458.0 / 5e9 / 20.0)), dx=(299792458.0 / 5e9 / 20.0),
            boundary="pec",
        )
        sim.add_port(
            position=(0.04, 0.012, 0.012),
            component="ez",
            impedance=50,
            waveform=GaussianPulse(f0=2.5e9, bandwidth=0.8),
        )
        sim.add_probe(position=(0.04, 0.012, 0.012), component="ez")

        r1 = sim.run(n_steps=100)
        r4 = sim.run(n_steps=100, devices=jax.devices()[:_N_MULTI], compute_s_params=False)

        ts1 = np.array(r1.time_series)
        ts4 = np.array(r4.time_series)
        err = np.max(np.abs(ts1 - ts4)) / (np.max(np.abs(ts1)) + 1e-30)
        assert err < 0.01, f"Lumped port distributed vs single error {err:.2e}"

    def test_distributed_lumped_port_nonzero_signal(self):
        """Lumped port in distributed mode should produce non-zero probe signal."""
        sim = Simulation(
            freq_max=5e9,
            domain=(27 * (299792458.0 / 5e9 / 20.0), 9 * (299792458.0 / 5e9 / 20.0), 9 * (299792458.0 / 5e9 / 20.0)), dx=(299792458.0 / 5e9 / 20.0),
            boundary="pec",
        )
        sim.add_port(
            position=(0.04, 0.012, 0.012),
            component="ez",
            impedance=50,
            waveform=GaussianPulse(f0=2.5e9, bandwidth=0.8),
        )
        sim.add_probe(position=(0.04, 0.012, 0.012), component="ez")

        devices = jax.devices()[:_N_MULTI]
        result = sim.run(n_steps=50, devices=devices, compute_s_params=False)
        ts = np.array(result.time_series).ravel()
        assert np.max(np.abs(ts)) > 0, "Lumped port signal is zero"

    def test_distributed_lumped_port_2_devices(self):
        """Lumped port should also work with 2 devices."""
        sim = Simulation(
            freq_max=5e9,
            domain=(27 * (299792458.0 / 5e9 / 20.0), 9 * (299792458.0 / 5e9 / 20.0), 9 * (299792458.0 / 5e9 / 20.0)), dx=(299792458.0 / 5e9 / 20.0),
            boundary="pec",
        )
        sim.add_port(
            position=(0.04, 0.012, 0.012),
            component="ez",
            impedance=50,
            waveform=GaussianPulse(f0=2.5e9, bandwidth=0.8),
        )
        sim.add_probe(position=(0.04, 0.012, 0.012), component="ez")

        r1 = sim.run(n_steps=100)
        r2 = sim.run(n_steps=100, devices=jax.devices()[:2], compute_s_params=False)

        ts1 = np.array(r1.time_series)
        ts2 = np.array(r2.time_series)
        err = np.max(np.abs(ts1 - ts2)) / (np.max(np.abs(ts1)) + 1e-30)
        assert err < 0.01, f"Lumped port 2-device error {err:.2e}"


@requires_multidevice
class TestDistributedDebye:
    """Tests for Debye dispersive material support in the distributed runner (Phase 3b)."""

    def test_distributed_debye_matches_single(self):
        """Debye dispersion in distributed PEC should match single-device."""
        from rfx import Box, DebyePole

        sim = Simulation(
            freq_max=5e9,
            domain=(0.08, 20 * 1.25e-3, 20 * 1.25e-3), dx=1.25e-3,
            boundary="pec",
        )
        sim.add_material("lossy", eps_r=4.0, debye_poles=[DebyePole(delta_eps=1.0, tau=1e-11)])
        sim.add(Box(corner_lo=(0.02, 0, 0), corner_hi=(0.06, 0.024, 0.024)), material="lossy")
        sim.add_source(position=(0.04, 0.012, 0.012), component="ez")
        sim.add_probe(position=(0.04, 0.012, 0.012), component="ez")

        r1 = sim.run(n_steps=100)
        r4 = sim.run(n_steps=100, devices=jax.devices()[:_N_MULTI])

        ts1 = np.array(r1.time_series)
        ts4 = np.array(r4.time_series)
        err = np.max(np.abs(ts1 - ts4)) / (np.max(np.abs(ts1)) + 1e-30)
        assert err < 0.01, f"Debye distributed vs single error {err:.2e}"

    def test_distributed_debye_nonzero_signal(self):
        """Debye in distributed mode should produce non-zero probe signal."""
        from rfx import Box, DebyePole

        sim = Simulation(
            freq_max=5e9,
            domain=(0.08, 20 * 1.25e-3, 20 * 1.25e-3), dx=1.25e-3,
            boundary="pec",
        )
        sim.add_material("lossy", eps_r=4.0, debye_poles=[DebyePole(delta_eps=1.0, tau=1e-11)])
        sim.add(Box(corner_lo=(0.02, 0, 0), corner_hi=(0.06, 0.024, 0.024)), material="lossy")
        sim.add_source(position=(0.04, 0.012, 0.012), component="ez")
        sim.add_probe(position=(0.04, 0.012, 0.012), component="ez")

        devices = jax.devices()[:_N_MULTI]
        result = sim.run(n_steps=50, devices=devices)
        ts = np.array(result.time_series).ravel()
        assert np.max(np.abs(ts)) > 0, "Debye distributed signal is zero"

    def test_distributed_debye_2_devices(self):
        """Debye dispersion should also work with 2 devices."""
        from rfx import Box, DebyePole

        sim = Simulation(
            freq_max=5e9,
            domain=(0.08, 20 * 1.25e-3, 20 * 1.25e-3), dx=1.25e-3,
            boundary="pec",
        )
        sim.add_material("lossy", eps_r=4.0, debye_poles=[DebyePole(delta_eps=1.0, tau=1e-11)])
        sim.add(Box(corner_lo=(0.02, 0, 0), corner_hi=(0.06, 0.024, 0.024)), material="lossy")
        sim.add_source(position=(0.04, 0.012, 0.012), component="ez")
        sim.add_probe(position=(0.04, 0.012, 0.012), component="ez")

        r1 = sim.run(n_steps=100)
        r2 = sim.run(n_steps=100, devices=jax.devices()[:2])

        ts1 = np.array(r1.time_series)
        ts2 = np.array(r2.time_series)
        err = np.max(np.abs(ts1 - ts2)) / (np.max(np.abs(ts1)) + 1e-30)
        assert err < 0.01, f"Debye 2-device error {err:.2e}"


@requires_multidevice
class TestDistributedLorentz:
    """Tests for Lorentz dispersive material support in the distributed runner (Phase 3b)."""

    def test_distributed_lorentz_matches_single(self):
        """Lorentz dispersion in distributed PEC should match single-device."""
        from rfx import Box
        from rfx.materials.lorentz import lorentz_pole

        sim = Simulation(
            freq_max=5e9,
            domain=(0.08, 0.024, 0.024),
            boundary="pec",
        )
        pole = lorentz_pole(delta_eps=1.0, omega_0=2.0 * np.pi * 3e9, delta=1e9)
        sim.add_material("resonant", eps_r=2.0, lorentz_poles=[pole])
        sim.add(Box(corner_lo=(0.02, 0, 0), corner_hi=(0.06, 0.024, 0.024)), material="resonant")
        sim.add_source(position=(0.04, 0.012, 0.012), component="ez")
        sim.add_probe(position=(0.04, 0.012, 0.012), component="ez")

        r1 = sim.run(n_steps=100)
        r4 = sim.run(n_steps=100, devices=jax.devices()[:_N_MULTI])

        ts1 = np.array(r1.time_series)
        ts4 = np.array(r4.time_series)
        err = np.max(np.abs(ts1 - ts4)) / (np.max(np.abs(ts1)) + 1e-30)
        assert err < 0.01, f"Lorentz distributed vs single error {err:.2e}"


@requires_multidevice
class TestDistributedSources:
    def scene(self, closed_box):
        transverse_length = .04 if closed_box else 14 * (299792458.0 / 5e9 / 20.0)
        sim = Simulation(freq_max=5e9, domain=(.13, transverse_length, transverse_length),
                         boundary="cpml")
        sim.add_tfsf_source(f0=2.5e9, bandwidth=.5, closed_box=closed_box)
        sim.add_probe(position=(.065, .02, .02), component="ez")
        return sim

    def test_open_tfsf_refused_by_name(self):
        with pytest.raises(NotImplementedError, match="open-slab.*periodic y/z"):
            self.scene(False).run(n_steps=50, devices=jax.devices()[:_N_MULTI])

    def test_closed_tfsf_slab_produces_valid_signal(self):
        result = self.scene(True).run(n_steps=50, devices=jax.devices()[:2])
        assert result.time_series.shape[0] == 50
        assert np.max(np.abs(result.time_series)) > 0
        assert all(d.code != "distributed.one_device_fallback" for d in result.diagnostics)

    def _closed_tfsf_probe_parity(self, entry):
        import sys
        sim = self.scene(True)
        steps = 600
        options = {"checkpoint": False} if entry == "forward" else {}
        one = getattr(sim, entry)(n_steps=steps, **options)
        options.update(devices=jax.devices()[:2])
        if entry == "forward":
            options["distributed"] = True
        multi = getattr(sim, entry)(n_steps=steps, **options)
        reference = np.asarray(one.time_series)
        actual = np.asarray(multi.time_series)
        assert actual.shape == reference.shape == (steps, 1)
        assert np.isfinite(reference).all() and np.isfinite(actual).all()
        peak = float(np.max(np.abs(reference)))
        peak_step = int(np.argmax(np.abs(reference[:, 0]))) + 1
        difference = float(np.max(np.abs(actual - reference)))
        assert peak > 0
        ratio = difference / peak
        print(f"TF/SF {entry}: steps={steps}, peak_step={peak_step}, peak={peak:.12g}, "
              f"first_50_peak={np.max(np.abs(reference[:50])):.12g}, "
              f"max_abs={difference:.12g}, ratio={ratio:.12g}, bar=1e-5", file=sys.stderr)
        assert 50 < peak_step < steps
        assert difference <= 1e-5 * peak, f"TF/SF {entry} probe ratio {ratio} > 1e-5"

    def test_closed_tfsf_slab_matches_single_device(self):
        self._closed_tfsf_probe_parity("run")

    def test_closed_tfsf_slab_forward_matches_single_device(self):
        self._closed_tfsf_probe_parity("forward")

    @pytest.mark.parametrize("entry", ["run", "forward"])
    def test_closed_tfsf_on_five_devices_refused_by_name(self, entry):
        if len(jax.devices()) < 5:
            pytest.skip("requires 5 devices")
        kw = dict(n_steps=50, devices=jax.devices()[:5])
        if entry == "forward":
            kw["distributed"] = True
        with pytest.raises(NotImplementedError, match="closed-box TFSF.*on 5 devices.*5 or more are refused"):
            getattr(self.scene(True), entry)(**kw)

    def test_waveguide_port_refused_by_name(self):
        sim = Simulation(freq_max=10e9, domain=(.13, .04, .04), boundary="cpml")
        sim.add_waveguide_port(x_position=.01, y_range=(.005, .035),
            z_range=(.005, .035), mode=(1, 0), mode_type="TE", direction="+x",
            f0=5e9, bandwidth=.5)
        with pytest.raises(NotImplementedError, match="waveguide ports"):
            sim.run(n_steps=50, devices=jax.devices()[:_N_MULTI])


class TestExchangeInterval:
    """Entry refusals and the every-step exchange control."""

    @requires_multidevice
    def test_interval_1_matches_default_pec(self):
        """exchange_interval=1 should produce identical results to default."""
        sim = Simulation(
            freq_max=3e9,
            domain=(11 * (299792458.0 / 3e9 / 20.0), 5 * (299792458.0 / 3e9 / 20.0), 5 * (299792458.0 / 3e9 / 20.0)), dx=(299792458.0 / 3e9 / 20.0),
            boundary="pec",
        )
        sim.add_source(position=(0.025, 0.01, 0.01), component="ez")
        sim.add_probe(position=(0.015, 0.01, 0.01), component="ez")

        n_steps = 100
        devices = jax.devices()[:_N_MULTI]

        result_default = sim.run(n_steps=n_steps, devices=devices)
        result_explicit = sim.run(
            n_steps=n_steps, devices=devices, exchange_interval=1)

        ts_d = np.array(result_default.time_series)
        ts_e = np.array(result_explicit.time_series)
        np.testing.assert_allclose(
            ts_e, ts_d, atol=1e-6,
            err_msg="exchange_interval=1 differs from default")

    @pytest.mark.parametrize("entry", ["public", "distributed_v2", "F2u", "R2g", "F2g"])
    @pytest.mark.parametrize("interval", [2, 4])
    def test_interval_refused(self, monkeypatch, entry, interval, before_step):
        """A skipped halo exchange must be refused on both meshes and entries."""
        self._assert_refused(monkeypatch, entry, interval)

    @pytest.mark.parametrize("entry", ["public", "distributed_v2"])
    @pytest.mark.parametrize("interval", [0, 1.5, -1, 1.0, True, "1", None])
    def test_invalid_interval_rejected(self, monkeypatch, entry, interval):
        self._assert_refused(monkeypatch, entry, interval)

    @staticmethod
    def _assert_refused(monkeypatch, entry, interval):
        from rfx.runners import distributed_v2
        from tests.admission import two_devices

        dx = 299792458.0 / 3e9 / 20.0
        profile = {"dz_profile": np.full(5, dx)} if entry.endswith("g") else {}
        sim = Simulation(freq_max=3e9, domain=(11 * dx, 5 * dx, 5 * dx),
                         dx=dx, boundary="pec", **profile)

        def unexpected_work(*args, **kwargs):
            pytest.fail("exchange_interval must be checked before preflight or grid setup")

        monkeypatch.setattr(sim, "_auto_preflight", unexpected_work)
        monkeypatch.setattr(sim, "_build_grid", unexpected_work)
        kwargs = dict(n_steps=1, devices=two_devices(), exchange_interval=interval)
        with pytest.raises(ValueError) as exc:
            if entry == "distributed_v2":
                distributed_v2.run_distributed(sim, **kwargs)
            elif entry.startswith("F"):
                sim.forward(distributed=True, **kwargs)
            else:
                sim.run(**kwargs)
        message = str(exc.value)
        assert f"exchange_interval={interval!r}" in message
        assert "stale neighbour" in message
        assert "use exchange_interval=1" in message

    @requires_multidevice
    def test_pec_window_peak_invariant(self, monkeypatch, record_property):
        """Compare first/last 50-step Ez peaks through the internal PEC scan.
        The 1000-step run retains the instability witness because an earlier measurement put the K=2 last-50/first-50 ratio at 0.48, 0.65, 0.89, 53 and 1.0e6 for 200, 300, 500, 1000 and 2000 steps respectively (crossing 3 only near 600 steps)."""
        from rfx.runners import distributed_v2

        sim = Simulation(
            freq_max=16e9, domain=(0.024, 0.008, 0.008), dx=0.001,
            boundary="pec", cpml_layers=0, precision="float32",
        )
        position = (0.012, 0.004, 0.004)
        sim.add_source(
            position, "ez", waveform=lambda t: jnp.where(t == 0, 1.0, 0.0),
            amplitude_kind="field",
        )
        sim.add_probe(position, "ez")
        monkeypatch.setattr(distributed_v2, "validate_exchange_interval", lambda value: None)
        ratios = {}
        for interval in (1, 2):
            result = distributed_v2.run_distributed(
                sim, n_steps=1000, devices=jax.devices()[:2],
                exchange_interval=interval,
            )
            trace = np.asarray(result.time_series)
            assert np.isfinite(trace).all()
            first_peak = float(np.max(np.abs(trace[:50])))
            last_peak = float(np.max(np.abs(trace[-50:])))
            assert first_peak > 0
            ratios[interval] = last_peak / first_peak
            record_property(f"K{interval}_last50_over_first50", ratios[interval])
        assert ratios[1] < 1.2, ratios
        assert ratios[2] > 3.0, ratios
