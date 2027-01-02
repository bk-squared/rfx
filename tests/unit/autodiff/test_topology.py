"""Tests for density-based topology optimization.

Validates:
1. Density filter smooths the field
2. Projection binarizes densities
3. density_to_eps output is always in [eps_bg, eps_fg]
4. Gradient flows through the entire density -> eps pipeline
5. topology_optimize reduces loss on a small example
"""


import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.boundaries.pec import apply_pec_mask, apply_pec_occupancy
from rfx.core.yee import init_state

from rfx.topology import (
    TopologyDesignRegion,
    TopologyResult,
    apply_density_filter,
    apply_projection,
    density_to_eps,
    density_to_material_fields,
    topology_optimize,
    _get_beta,
    _DEFAULT_BETA_SCHEDULE,
)


class TestTopologyDesignRegion:
    """Tests for TopologyDesignRegion construction and properties."""

    def test_construction(self):
        """Region stores bounds and materials correctly."""
        region = TopologyDesignRegion(
            corner_lo=(0.01, 0.01, 0.0),
            corner_hi=(0.04, 0.04, 0.001),
            material_bg="air",
            material_fg="fr4",
            filter_radius=0.002,
            beta_projection=4.0,
        )
        assert region.corner_lo == (0.01, 0.01, 0.0)
        assert region.corner_hi == (0.04, 0.04, 0.001)
        assert region.material_bg == "air"
        assert region.material_fg == "fr4"
        assert region.filter_radius == 0.002
        assert region.beta_projection == 4.0

    def test_effective_filter_radius_from_min_feature_size(self):
        """min_feature_size overrides filter_radius.
        The effective radius is 0.004 / 2."""
        region = TopologyDesignRegion(
            corner_lo=(0, 0, 0), corner_hi=(0.01, 0.01, 0.001),
            min_feature_size=0.004,
            filter_radius=0.001,
        )
        assert region.effective_filter_radius == 0.002

    def test_effective_filter_radius_from_filter_radius(self):
        """When min_feature_size is None, filter_radius is used."""
        region = TopologyDesignRegion(
            corner_lo=(0, 0, 0), corner_hi=(0.01, 0.01, 0.001),
            filter_radius=0.003,
        )
        assert region.effective_filter_radius == 0.003

    def test_effective_filter_radius_none(self):
        """When neither is set, returns None."""
        region = TopologyDesignRegion(
            corner_lo=(0, 0, 0), corner_hi=(0.01, 0.01, 0.001),
        )
        assert region.effective_filter_radius is None


class TestDensityFilter:
    """Tests for apply_density_filter."""

    def test_density_filter_smooths_2d(self):
        """Filter should smooth a checkerboard pattern toward uniform."""

        n = 20
        rho = jnp.zeros((n, n), dtype=jnp.float32)
        for i in range(n):
            for j in range(n):
                if (i + j) % 2 == 0:
                    rho = rho.at[i, j].set(1.0)


        rho_filtered = apply_density_filter(rho, radius_cells=3.0, dtype='float32')


        var_before = float(jnp.var(rho))
        var_after = float(jnp.var(rho_filtered))
        assert var_after < var_before, (
            f"Filter should reduce variance: {var_after:.4f} >= {var_before:.4f}"
        )
        print(f"\n  Checkerboard variance: before={var_before:.4f}, after={var_after:.4f}")

    def test_density_filter_smooths_3d(self):
        """Filter should smooth a 3D checkerboard pattern."""
        n = 10
        idx = jnp.arange(n)
        ii, jj, kk = jnp.meshgrid(idx, idx, idx, indexing="ij")
        rho = ((ii + jj + kk) % 2).astype(jnp.float32)

        rho_filtered = apply_density_filter(rho, radius_cells=2.0, dtype='float32')

        var_before = float(jnp.var(rho))
        var_after = float(jnp.var(rho_filtered))
        assert var_after < var_before, (
            f"3D filter should reduce variance: {var_after:.4f} >= {var_before:.4f}"
        )
        print(f"\n  3D checkerboard variance: before={var_before:.4f}, after={var_after:.4f}")

    def test_density_filter_preserves_uniform(self):
        """Filtering a uniform field should leave it unchanged."""
        rho = 0.6 * jnp.ones((15, 15), dtype=jnp.float32)
        rho_filtered = apply_density_filter(rho, radius_cells=3.0, dtype='float32')
        diff = float(jnp.max(jnp.abs(rho_filtered - rho)))

        assert diff < 0.05, f"Uniform field changed by {diff:.6f}"

    def test_density_filter_small_radius_noop(self):
        """Radius < 0.5 cells should be a no-op."""
        rho = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float32)
        rho_filtered = apply_density_filter(rho, radius_cells=0.3, dtype='float32')
        np.testing.assert_array_equal(rho, rho_filtered)

    def test_density_filter_is_differentiable(self):
        """jax.grad should flow through the density filter."""
        def loss_fn(rho):
            return jnp.sum(apply_density_filter(rho, radius_cells=2.0, dtype='float32') ** 2)

        rho = 0.5 * jnp.ones((8, 8), dtype=jnp.float32)
        grad = jax.grad(loss_fn)(rho)
        assert jnp.all(jnp.isfinite(grad)), "Gradient through filter is not finite"
        assert float(jnp.max(jnp.abs(grad))) > 0, "Gradient through filter is zero"


class TestProjection:
    """Tests for apply_projection."""

    def test_projection_binarizes_at_high_beta(self):
        """High beta should push densities toward 0 and 1."""
        rho = jnp.linspace(0.01, 0.99, 100)

        proj_low = apply_projection(rho, beta=1.0)
        proj_high = apply_projection(rho, beta=64.0)


        binarization_low = float(jnp.mean(4.0 * proj_low * (1.0 - proj_low)))
        binarization_high = float(jnp.mean(4.0 * proj_high * (1.0 - proj_high)))

        assert binarization_high < binarization_low, (
            f"High beta should be more binary: "
            f"low={binarization_low:.4f}, high={binarization_high:.4f}"
        )
        assert binarization_high < 0.1, (
            f"beta=64 should be nearly binary, got binarization={binarization_high:.4f}"
        )
        print(f"\n  Binarization: beta=1 -> {binarization_low:.4f}, "
              f"beta=64 -> {binarization_high:.4f}")

    def test_projection_maps_half_to_half(self):
        """Projection of 0.5 should remain 0.5 (threshold symmetry)."""
        result = apply_projection(jnp.array(0.5), beta=10.0)
        assert abs(float(result) - 0.5) < 1e-6

    def test_projection_range_01(self):
        """Projected values should be in [0, 1]."""
        rho = jnp.linspace(0.0, 1.0, 50)
        for beta in [1.0, 4.0, 16.0, 64.0]:
            proj = apply_projection(rho, beta=beta)
            assert float(jnp.min(proj)) >= -1e-6, f"Projection below 0 at beta={beta}"
            assert float(jnp.max(proj)) <= 1.0 + 1e-6, f"Projection above 1 at beta={beta}"

    def test_projection_is_differentiable(self):
        """jax.grad should flow through projection."""
        def loss_fn(rho):
            return jnp.sum(apply_projection(rho, beta=8.0) ** 2)

        rho = jnp.linspace(0.1, 0.9, 20)
        grad = jax.grad(loss_fn)(rho)
        assert jnp.all(jnp.isfinite(grad)), "Gradient through projection is not finite"
        assert float(jnp.max(jnp.abs(grad))) > 0, "Gradient through projection is zero"


class TestDensityToEps:
    """Tests for the full density -> eps pipeline."""

    def test_density_to_eps_range(self):
        """Output should always be in [eps_bg, eps_fg]."""
        eps_bg, eps_fg = 1.0, 4.4
        rho = jnp.linspace(0.0, 1.0, 100).reshape(10, 10)

        for beta in [1.0, 8.0, 64.0]:
            eps, _ = density_to_eps(rho, eps_bg, eps_fg, beta=beta)
            min_eps = float(jnp.min(eps))
            max_eps = float(jnp.max(eps))
            assert min_eps >= eps_bg - 1e-5, (
                f"eps below bg: {min_eps:.6f} < {eps_bg} at beta={beta}"
            )
            assert max_eps <= eps_fg + 1e-5, (
                f"eps above fg: {max_eps:.6f} > {eps_fg} at beta={beta}"
            )
        print("\n  eps range verified for beta in [1, 8, 64]")

    def test_density_to_eps_with_filter(self):
        """Pipeline with filtering should also keep eps in range."""
        eps_bg, eps_fg = 1.0, 9.8
        rho = jnp.linspace(0.0, 1.0, 64).reshape(8, 8)
        eps, _ = density_to_eps(rho, eps_bg, eps_fg,
                             filter_radius_cells=2.0, beta=4.0)
        assert float(jnp.min(eps)) >= eps_bg - 1e-4
        assert float(jnp.max(eps)) <= eps_fg + 1e-4

    def test_density_to_eps_endpoints(self):
        """rho=0 -> eps_bg, rho=1 -> eps_fg (approximately for beta=1)."""
        eps_bg, eps_fg = 2.0, 10.0

        rho_zero = jnp.zeros((3, 3), dtype=jnp.float32)
        rho_one = jnp.ones((3, 3), dtype=jnp.float32)

        eps_at_0, _ = density_to_eps(rho_zero, eps_bg, eps_fg, beta=64.0)
        eps_at_1, _ = density_to_eps(rho_one, eps_bg, eps_fg, beta=64.0)

        assert float(jnp.max(jnp.abs(eps_at_0 - eps_bg))) < 0.1
        assert float(jnp.max(jnp.abs(eps_at_1 - eps_fg))) < 0.1

    def test_density_to_eps_3d(self):
        """3D density field should work."""
        eps_bg, eps_fg = 1.0, 4.4
        rho = 0.5 * jnp.ones((5, 5, 3), dtype=jnp.float32)
        eps, _ = density_to_eps(rho, eps_bg, eps_fg, beta=1.0)
        assert eps.shape == (5, 5, 3)

        expected = eps_bg + 0.5 * (eps_fg - eps_bg)
        assert float(jnp.max(jnp.abs(eps - expected))) < 0.01


def test_density_to_material_fields_pec_foreground_uses_occupancy():
    """PEC foreground should produce occupancy, not huge conductivity."""
    rho = jnp.array([[0.0, 0.5, 1.0]], dtype=jnp.float32)
    fields = density_to_material_fields(
        rho,
        eps_bg=2.2,
        eps_fg=1.0,
        beta=64.0,
        sigma_bg=0.0,
        sigma_fg=1e10,
        pec_fg=True,
    dtype='float32')

    assert fields.pec_occupancy is not None
    np.testing.assert_allclose(np.array(fields.eps), 2.2, atol=1e-3)
    np.testing.assert_allclose(np.array(fields.sigma), 0.0, atol=1e-6)
    assert float(fields.pec_occupancy[0, 0]) < 1e-3
    assert 0.0 < float(fields.pec_occupancy[0, 1]) < 1.0
    assert float(fields.pec_occupancy[0, 2]) > 1.0 - 1e-3


def _ones_state(shape=(5, 5, 5)):
    return init_state(shape)._replace(
        ex=jnp.ones(shape, dtype=jnp.float32),
        ey=jnp.ones(shape, dtype=jnp.float32),
        ez=jnp.ones(shape, dtype=jnp.float32),
    )


def test_apply_pec_occupancy_matches_the_binary_volume_rule():
    """The soft path is the relaxation of the VOLUME rule (#931 §1.6).

    ``pec_occupancy`` is a per-CELL density, so the object it relaxes is a
    volume: the noisy-OR ``M = 1 - Pi(1 - o_c)`` over the four cells
    incident to an edge collapses, at binary occupancy, to exactly the four
    -cell OR of ``realized_pec_edge_masks``.  The old name said "sheet"
    because the fixture is one cell thick; a one-cell PEC body is a filled
    slab with a wall on BOTH of its bounding node planes under the
    contract, not a sheet, and the assertion below is unchanged by that
    rename because both sides moved together.
    """
    state = _ones_state()
    mask = jnp.zeros((5, 5, 5), dtype=jnp.bool_).at[2, :, :].set(True)

    hard = apply_pec_mask(state, mask)
    soft = apply_pec_occupancy(state, mask.astype(jnp.float32))

    np.testing.assert_allclose(np.array(hard.ex), np.array(soft.ex))
    np.testing.assert_allclose(np.array(hard.ey), np.array(soft.ey))
    np.testing.assert_allclose(np.array(hard.ez), np.array(soft.ez))


    from rfx.boundaries.pec import SheetSpec, realized_pec_edge_masks
    fp = jnp.zeros((5, 5, 5), dtype=jnp.bool_).at[2, :, :].set(True)
    sheet = realized_pec_edge_masks(
        None, sheets=[SheetSpec(normal_axis=0, plane=2, footprint=fp)])
    assert not bool(jnp.any(sheet[0])), "sheet normal Ex must stay live"
    assert bool(jnp.any(realized_pec_edge_masks(mask)[0])), (
        "a one-cell volume shorts its normal edge")


def test_apply_pec_occupancy_does_not_realize_a_declared_sheet():
    """A sheet's plane is a static integer, not a traced density (#931
    §1.6): the soft path carries volumes only, and sheets are OR'd in as
    static masks by the caller.  Pinned so a future "sheets through
    occupancy" shortcut has to argue with a test."""
    state = _ones_state()
    occ = jnp.zeros((5, 5, 5), dtype=jnp.float32)
    out = apply_pec_occupancy(state, occ)
    np.testing.assert_allclose(np.array(out.ex), np.array(state.ex))
    np.testing.assert_allclose(np.array(out.ey), np.array(state.ey))
    np.testing.assert_allclose(np.array(out.ez), np.array(state.ez))


class TestGradientFlow:
    """Tests that jax.grad flows through the entire density -> eps pipeline."""

    def test_gradient_flows_through_density_2d(self):
        """jax.grad through density_to_eps should produce non-zero gradients."""
        eps_bg, eps_fg = 1.0, 4.4

        def loss_fn(rho):
            eps, _ = density_to_eps(rho, eps_bg, eps_fg,
                                    filter_radius_cells=2.0, beta=4.0)

            return jnp.sum(eps)

        rho = 0.5 * jnp.ones((10, 10), dtype=jnp.float32)
        grad = jax.grad(loss_fn)(rho)

        assert jnp.all(jnp.isfinite(grad)), "Gradient is not finite"
        assert float(jnp.max(jnp.abs(grad))) > 0, "Gradient is all zeros"

        assert float(jnp.mean(grad)) > 0, "Expected positive gradient direction"
        print(f"\n  Gradient stats: mean={float(jnp.mean(grad)):.6e}, "
              f"max={float(jnp.max(grad)):.6e}")

    def test_gradient_flows_through_density_3d(self):
        """jax.grad through 3D density_to_eps."""
        eps_bg, eps_fg = 1.0, 4.4

        def loss_fn(rho):
            eps, _ = density_to_eps(rho, eps_bg, eps_fg, beta=2.0)
            return jnp.sum(eps ** 2)

        rho = 0.5 * jnp.ones((5, 5, 3), dtype=jnp.float32)
        grad = jax.grad(loss_fn)(rho)

        assert jnp.all(jnp.isfinite(grad)), "3D gradient is not finite"
        assert float(jnp.max(jnp.abs(grad))) > 0, "3D gradient is all zeros"

    def test_gradient_with_high_beta(self):
        """Gradient should still flow at high beta (no NaN)."""
        eps_bg, eps_fg = 1.0, 4.4

        def loss_fn(rho):
            eps, _ = density_to_eps(rho, eps_bg, eps_fg, beta=64.0)
            return jnp.sum(eps)

        rho = 0.5 * jnp.ones((8, 8), dtype=jnp.float32)
        grad = jax.grad(loss_fn)(rho)

        assert jnp.all(jnp.isfinite(grad)), "Gradient at beta=64 has NaN/Inf"


class TestBetaSchedule:
    """Tests for beta schedule lookup."""

    def test_get_beta_default(self):
        """Default schedule should return correct beta values."""
        assert _get_beta(0, _DEFAULT_BETA_SCHEDULE) == 1.0
        assert _get_beta(15, _DEFAULT_BETA_SCHEDULE) == 1.0
        assert _get_beta(30, _DEFAULT_BETA_SCHEDULE) == 4.0
        assert _get_beta(59, _DEFAULT_BETA_SCHEDULE) == 4.0
        assert _get_beta(60, _DEFAULT_BETA_SCHEDULE) == 16.0
        assert _get_beta(80, _DEFAULT_BETA_SCHEDULE) == 64.0
        assert _get_beta(100, _DEFAULT_BETA_SCHEDULE) == 64.0


class TestTopologyOptimize:
    """Integration test for the full topology optimization loop."""

    @pytest.mark.gpu
    def test_topology_optimize_reduces_loss(self):
        """Topology optimization should reduce the objective over iterations.

        Uses a small 2D domain with PEC boundary and a simple
        probe-energy objective.  A few iterations should suffice to
        demonstrate that the optimizer makes progress.
        """
        from rfx.api import Simulation

        sim = Simulation(
            freq_max=5e9,
            domain=(0.015, 0.015, 0.015),
            boundary="pec",
        )
        sim.add_port((0.005, 0.0075, 0.0075), "ez")
        sim.add_probe((0.01, 0.0075, 0.0075), "ez")

        region = TopologyDesignRegion(
            corner_lo=(0.006, 0.006, 0.006),
            corner_hi=(0.009, 0.009, 0.009),
            material_bg="air",
            material_fg="fr4",
            beta_projection=1.0,
        )


        def obj(result):
            return -jnp.sum(result.time_series ** 2)

        SHORT_TEST_BETA = 1.0
        result = topology_optimize(
            sim, region, obj,
            n_iterations=5,
            learning_rate=0.05,
            beta_schedule=[(0, SHORT_TEST_BETA)],
            verbose=True,
        )

        assert isinstance(result, TopologyResult)
        assert len(result.history) == 5
        assert len(result.beta_history) == 5
        assert result.density.ndim == 3
        assert result.eps_design.ndim == 3


        first_loss = result.history[0]
        last_loss = result.history[-1]
        print(f"\n  Loss: first={first_loss:.6e}, last={last_loss:.6e}")

        assert last_loss <= first_loss + abs(first_loss) * 0.1, (
            f"Loss did not decrease: {first_loss:.6e} -> {last_loss:.6e}"
        )

    @pytest.mark.gpu
    def test_topology_optimize_with_pec_foreground(self):
        """PEC foreground should optimise through conductor occupancy, not sigma hacks."""
        from rfx.api import Simulation

        sim = Simulation(
            freq_max=5e9,
            domain=(0.015, 0.015, 0.015),
            boundary="pec",
        )
        sim.add_source((0.005, 0.0075, 0.0075), "ez")
        sim.add_probe((0.01, 0.0075, 0.0075), "ez")

        region = TopologyDesignRegion(
            corner_lo=(0.006, 0.006, 0.006),
            corner_hi=(0.009, 0.009, 0.009),
            material_bg="air",
            material_fg="pec",
            beta_projection=1.0,
        )

        result = topology_optimize(
            sim,
            region,
            lambda run_result: -jnp.sum(run_result.time_series ** 2),
            n_iterations=2,
            learning_rate=0.05,
            beta_schedule=[(0, 1.0)],
            verbose=False,
        )

        assert isinstance(result, TopologyResult)
        assert len(result.history) == 2
        assert np.all(np.isfinite(result.history))
        assert result.pec_occupancy_design is not None
        assert jnp.all(jnp.isfinite(result.pec_occupancy_design))

    def test_topology_result_structure(self):
        """TopologyResult should hold the right fields."""
        result = TopologyResult(
            density=jnp.ones((5, 5, 1)),
            density_projected=jnp.ones((5, 5, 1)),
            eps_design=jnp.ones((5, 5, 1)) * 4.4,
            history=[1.0, 0.5, 0.25],
            beta_history=[1.0, 1.0, 4.0],
        )
        assert len(result.history) == 3
        assert result.density.shape == (5, 5, 1)
        assert result.eps_design.shape == (5, 5, 1)
        assert result.final_result is None

    @pytest.mark.gpu
    def test_topology_optimize_with_cpml(self):
        """Topology optimization should work with CPML boundary.

        Verifies that the design-region index clamping prevents
        the design region from overlapping with CPML padding cells.
        This is the scenario that caused shape mismatch errors before
        the fix in topology.py.
        """
        from rfx.api import Simulation


        sim = Simulation(
            freq_max=5e9,
            domain=(0.015, 0.015, 0.015),
            boundary="cpml",
            cpml_layers=8,
        )
        sim.add_port((0.005, 0.0075, 0.0075), "ez")
        sim.add_probe((0.01, 0.0075, 0.0075), "ez")


        region = TopologyDesignRegion(
            corner_lo=(0.006, 0.006, 0.006),
            corner_hi=(0.009, 0.009, 0.009),
            material_bg="air",
            material_fg="fr4",
            beta_projection=1.0,
        )

        def obj(result):
            return -jnp.sum(result.time_series ** 2)


        result = topology_optimize(
            sim, region, obj,
            n_iterations=2,
            learning_rate=0.05,
            beta_schedule=[(0, 1.0)],
            verbose=False,
        )

        assert isinstance(result, TopologyResult)
        assert len(result.history) == 2
        assert result.density.ndim == 3
        assert result.eps_design.ndim == 3


        grid = sim._build_grid()
        assert grid.pad_x == 8
        assert grid.pad_y == 8
        assert grid.pad_z == 8


        lo = grid.position_to_index(region.corner_lo)
        hi = grid.position_to_index(region.corner_hi)
        for d in range(3):
            pad = (grid.pad_x, grid.pad_y, grid.pad_z)[d]
            dim = (grid.nx, grid.ny, grid.nz)[d]
            assert lo[d] >= pad, (
                f"lo_idx[{d}]={lo[d]} inside CPML (pad={pad})"
            )
            assert hi[d] <= dim - 1 - pad, (
                f"hi_idx[{d}]={hi[d]} inside CPML (max={dim-1-pad})"
            )
        print(f"\n  CPML topology: grid={grid.shape}, pads=({grid.pad_x},{grid.pad_y},{grid.pad_z})")


def test_pec_foreground_gradient_is_finite_and_nonzero():
    """PEC occupancy topology should produce a usable simulator gradient.
    The domain length is a whole number of cells of dx, so the solved domain equals the declared one."""
    from rfx.api import Simulation
    from rfx.core.yee import MaterialArrays

    sim = Simulation(freq_max=5e9, domain=(6 * (299792458.0 / 5e9 / 20.0), 6 * (299792458.0 / 5e9 / 20.0), 6 * (299792458.0 / 5e9 / 20.0)), dx=(299792458.0 / 5e9 / 20.0), boundary="pec")
    sim.add_source((0.005, 0.0075, 0.0075), "ez")
    sim.add_probe((0.01, 0.0075, 0.0075), "ez")

    region = TopologyDesignRegion(
        corner_lo=(0.006, 0.006, 0.006),
        corner_hi=(0.009, 0.009, 0.009),
        material_bg="air",
        material_fg="pec",
        beta_projection=1.0,
    )

    grid = sim._build_grid()
    lo_idx = grid.position_to_index(region.corner_lo)
    hi_idx = grid.position_to_index(region.corner_hi)
    design_shape = tuple(hi_idx[d] - lo_idx[d] + 1 for d in range(3))

    base_materials, debye_spec, lorentz_spec, base_pec_mask, *_ = sim._assemble_materials(grid)

    def loss_fn(logit):
        rho = jax.nn.sigmoid(logit)
        fields = density_to_material_fields(
            rho,
            eps_bg=1.0006,
            eps_fg=1.0,
            sigma_bg=0.0,
            sigma_fg=1e10,
            pec_fg=True,
        dtype='float32')
        si, sj, sk = lo_idx
        ei, ej, ek = hi_idx
        eps_r = base_materials.eps_r.at[si:ei+1, sj:ej+1, sk:ek+1].set(fields.eps)
        sigma = base_materials.sigma.at[si:ei+1, sj:ej+1, sk:ek+1].set(fields.sigma)
        materials = MaterialArrays(eps_r=eps_r, sigma=sigma, mu_r=base_materials.mu_r)
        pec_occupancy = jnp.zeros(grid.shape, dtype=jnp.float32)
        pec_occupancy = pec_occupancy.at[si:ei+1, sj:ej+1, sk:ek+1].set(fields.pec_occupancy)
        result = sim._forward_from_materials(
            grid,
            materials,
            debye_spec,
            lorentz_spec,
            n_steps=20,
            checkpoint=True,
            pec_mask=base_pec_mask,
            pec_occupancy=pec_occupancy,
        )
        return -jnp.sum(result.time_series ** 2)

    logit0 = jnp.zeros(design_shape, dtype=jnp.float32)
    grad = jax.grad(loss_fn)(logit0)

    assert jnp.all(jnp.isfinite(grad))
    assert float(jnp.max(jnp.abs(grad))) > 0.0


@pytest.mark.parametrize("shape", [(8, 9), (5, 6, 7)])
def test_filter_preserves_constant_at_boundary(shape):
    density = jnp.full(shape, 0.6)
    filtered = apply_density_filter(density, radius_cells=2.0, dtype="float32")
    np.testing.assert_allclose(filtered, 0.6, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("shape,periodic", [
    ((12, 5, 3), (True, False, False)), ((4, 6, 3), (True, True, False)), ((1, 2, 6), (True, True, False)),
    ((7, 5), (False, True))])
@pytest.mark.parametrize("radius", [0.7, 2.5, 4.2])
def test_a_filter_over_a_whole_period_is_that_of_the_repeated_layout(shape, periodic, radius):
    """Also where the filter is wider than the period (#3970)."""
    rho = jnp.asarray(np.random.default_rng(3).random(shape), dtype=jnp.float32)
    copies = tuple(11 if flag else 1 for flag in periodic)
    middle = tuple(slice(5 * n, 6 * n) if flag else slice(None) for flag, n in zip(periodic, shape))
    repeated = apply_density_filter(jnp.tile(rho, copies), radius)[middle]
    np.testing.assert_allclose(apply_density_filter(rho, radius, periodic=periodic), repeated, atol=2e-6)


@pytest.mark.parametrize("periodic", [(0,), (0, 1), (True,), (True, False, False)])
def test_a_filter_takes_one_flag_per_axis(periodic):
    with pytest.raises(ValueError, match="one True or False per axis of a layout, 2 here"):
        apply_density_filter(jnp.ones((4, 4)), 2.0, periodic=periodic)


@pytest.mark.parametrize("across", [12, 6], ids=["whole_period", "half_period"])
def test_a_line_at_a_periodic_face_is_filtered_like_one_inside(across):
    """The y side of the region fills the period or half of it; only a whole period goes on across the seam (#3970)."""
    from rfx.api import Simulation
    from rfx.boundaries.spec import BoundarySpec

    dx = 1e-3
    sim = Simulation(freq_max=10e9, domain=(12 * dx, 12 * dx, 20 * dx), dx=dx, cpml_layers=4,
                     boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"))
    region = TopologyDesignRegion(corner_lo=(0., 0., 9 * dx), corner_hi=(12 * dx, across * dx, 11 * dx),
                                  material_bg="air", material_fg="fr4", filter_radius=2.5 * dx)

    def design(rho):
        return topology_optimize(sim, region, lambda result: 0.0, n_iterations=0, init_density=rho,
                                 skip_preflight=True, verbose=False)

    shape = design(None).density.shape
    assert shape[0] == 12 and (shape[1] == 12) == (across == 12)
    inside, face = (jnp.zeros(shape).at[place].set(1.) for place in (6, 0))
    for name in ("density_projected", "eps_design"):
        got, moved = getattr(design(face), name), jnp.roll(getattr(design(inside), name), -6, axis=0)
        np.testing.assert_allclose(got, moved, rtol=1e-6)
    lines = [design(jnp.zeros(shape).at[:, place].set(1.)).density_projected[0, :, 0] for place in (0, 3)]
    if across == 12:
        np.testing.assert_allclose(lines[0], jnp.roll(lines[1], -3), rtol=1e-6)
    else:
        assert lines[0][0] > 1.2 * lines[1][3] and lines[0][-1] == 0


def test_the_optimizer_works_on_the_design_that_it_returns_across_a_periodic_face():
    """A scene moved by half a period gives the same losses and the moved design (#3970)."""
    from rfx.api import Simulation
    from rfx.boundaries.spec import BoundarySpec

    dx = 1e-3
    region = TopologyDesignRegion(corner_lo=(0., 0., 9 * dx), corner_hi=(12 * dx, 12 * dx, 11 * dx),
                                  material_bg="air", material_fg="fr4", filter_radius=2.5 * dx)

    def optimize(shift):
        sim = Simulation(freq_max=10e9, domain=(12 * dx, 12 * dx, 20 * dx), dx=dx, cpml_layers=4,
                         boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"))
        sim.add_source(((5 + shift) % 12 * dx, 4 * dx, 6 * dx), "ez")
        sim.add_probe(((7 + shift) % 12 * dx, 5 * dx, 14 * dx), "ez")
        line = jnp.full((12, 12, 3), .2).at[(6 + shift) % 12].set(.9)
        return topology_optimize(sim, region, lambda result: jnp.sum(result.time_series ** 2), n_iterations=3,
                                 init_density=line, skip_preflight=True, verbose=False)

    inside, face = optimize(0), optimize(6)
    np.testing.assert_allclose(face.history, inside.history, rtol=1e-4)
    np.testing.assert_allclose(face.density, jnp.roll(inside.density, 6, axis=0), atol=1e-4)
    np.testing.assert_allclose(face.eps_design, jnp.roll(inside.eps_design, 6, axis=0), rtol=1e-4)


@pytest.mark.parametrize("boundary", ["pec", "cpml", "z_pec_lo"])
def test_topology_design_clamps_to_physical_faces(boundary):
    from rfx.api import Simulation
    from rfx.boundaries.spec import Boundary, BoundarySpec

    dx = 1e-3
    declared = (BoundarySpec(x="cpml", y="cpml", z=Boundary(lo="pec", hi="cpml"))
                if boundary == "z_pec_lo" else boundary)
    sim = Simulation(freq_max=10e9, domain=(6 * dx,) * 3, dx=dx,
                     boundary=declared, cpml_layers=2)
    outside = 0.0 if boundary == "pec" else dx
    lo_z = 0.0 if boundary == "z_pec_lo" else -outside
    region = TopologyDesignRegion(corner_lo=(-outside, -outside, lo_z),
                                  corner_hi=(6 * dx + outside,) * 3,
                                  material_bg="air", material_fg="fr4")
    result = topology_optimize(sim, region, lambda result: 0.0,
                               n_iterations=0, skip_preflight=True, verbose=False)
    grid = sim._build_grid()
    expected = tuple(n - lo - hi for n, lo, hi in zip(
        grid.shape, (grid.pad_x_lo, grid.pad_y_lo, grid.pad_z_lo),
        (grid.pad_x_hi, grid.pad_y_hi, grid.pad_z_hi)))
    if boundary == "z_pec_lo":
        assert grid.pad_z_lo == 0 and grid.pad_z_hi > 0
    assert result.density.shape == expected


@pytest.mark.parametrize("density,reported", [(0.0, "0.000"), (0.5, "1.000")])
def test_topology_reports_binarization_endpoints(density, reported, capsys):
    from rfx.api import Simulation

    dx = 1e-3
    sim = Simulation(freq_max=10e9, domain=(6 * dx,) * 3, dx=dx, boundary="pec")
    sim.add_port((2 * dx, 3 * dx, 3 * dx), "ez")
    sim.add_probe((4 * dx, 3 * dx, 3 * dx), "ez")
    region = TopologyDesignRegion(corner_lo=(2 * dx,) * 3,
                                  corner_hi=(4 * dx,) * 3,
                                  material_bg="air", material_fg="fr4")
    topology_optimize(sim, region, lambda result: jnp.sum(result.time_series ** 2),
                      n_iterations=1, learning_rate=0.0, init_density=jnp.full((3, 3, 3), density),
                      skip_preflight=True, verbose=True)
    assert f"binarization = {reported}" in capsys.readouterr().out
