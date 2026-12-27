"""f0 sheet coefficients are eps-independent at any real metal.

The rest of this file pinned the #702 sheet-node resample
(``resample_sheet_node_materials``), deleted by the lattice ownership contract
(#931): a sheet owns no cell, so there is no "own cell" whose statics could be
re-sampled. The one physical case it served — a stack-up drawn with a slot for
the foil — is a preflight WARNING (``sheet_slot_vacuum``) under the contract.
"""
import numpy as np
import pytest
import jax.numpy as jnp

STACK_CELL_WIDTH_M = 31.43e-6
D_STACK = STACK_CELL_WIDTH_M


def test_f0_sheet_coefficients_are_in_the_resistive_limit():
    """An f0 sheet's update coefficients do not see the node's eps_r at any
    real metal, and this test pins the reason rather than the claim.

    ``sheet_update_coeffs`` takes the eps_r of the sheet's edges.
    ``x2 = sigma_tot*dt/(eps0*eps_r)`` is thousands for a metal sheet, and
    both coefficients saturate there: ``A -> 0`` and ``B -> 1/sigma_tot``,
    which is the resistive-sheet limit ``E_tan = Rs*Js`` and carries no eps
    at all. The eps-independence is that limit, not a general property —
    the second half shows the coefficients separating cleanly at a sheet
    three orders of magnitude more resistive than copper foil. (Kept from
    the #702 resample suite, which the #931 contract deleted: a sheet owns
    no cell, so there is no "own cell" to re-sample.)
    """
    from rfx.materials.thin_conductor import sheet_update_coeffs

    c0, mu0, eps0 = 299792458.0, 4e-7 * np.pi, 8.8541878128e-12
    dt = 0.99 * D_STACK / (c0 * np.sqrt(3.0))
    sigma_cu, f0 = 5.8e7, 28e9
    skin = np.sqrt(1.0 / (np.pi * f0 * mu0 * sigma_cu))
    sigma_sheet = 1.0 / ((1.0 / (sigma_cu * skin)) * D_STACK)
    assert sigma_sheet == pytest.approx(7.288e5, rel=1e-3)

    def coeffs(eps_r, ss):
        a, b = sheet_update_coeffs(jnp.asarray(ss), jnp.asarray(eps_r), jnp.asarray(0.0), dt)
        return float(a), float(b)

    a1, b1 = coeffs(1.0, sigma_sheet)
    a2, b2 = coeffs(3.38, sigma_sheet)
    assert (a1, b1) == (a2, b2), (
        f"copper at {f0/1e9:.0f} GHz: eps_r 1.0 -> (A={a1:.6e}, B={b1:.6e}) "
        f"but eps_r 3.38 -> (A={a2:.6e}, B={b2:.6e})")
    assert a1 == 0.0
    assert b1 == pytest.approx(1.0 / sigma_sheet, rel=1e-6)
    assert b1 == pytest.approx(1.372111e-06, rel=1e-4)
    for eps_r in (1.0, 3.38):
        assert sigma_sheet * dt / (eps0 * eps_r) > 1e3, "not in the limit"

    a_lo, b_lo = coeffs(1.0, 1e3)
    a_hi, b_hi = coeffs(3.38, 1e3)
    assert a_lo != a_hi and b_lo != b_hi, (
        "at sigma_sheet = 1e3 S/m the coefficients must still see eps_r")


def test_sheet_coefficients_have_finite_float32_permittivity_gradient():
    import jax
    from rfx.materials.thin_conductor import sheet_update_coeffs

    dt = 1e-12
    eps0 = 8.8541878128e-12
    for sigma in (0.0, 10.0):
        def coefficient(eps_r):
            return sheet_update_coeffs(jnp.float32(sigma), eps_r, jnp.float32(0), dt)[0]
        value, gradient = jax.value_and_grad(coefficient)(jnp.float32(1.0))
        x = sigma * dt / eps0
        assert np.isfinite(float(value)) and np.isfinite(float(gradient))
        assert float(value) == pytest.approx(np.exp(-x), rel=1e-6)
        assert float(gradient) == pytest.approx(x * np.exp(-x), rel=1e-5, abs=1e-7)


def test_sheet_coefficients_have_finite_large_cotangent_vjp():
    import jax
    from rfx.materials.thin_conductor import sheet_update_coeffs

    sigma, dt, eps0, cot = 10.0, 1e-12, 8.8541878128e-12, 1e20

    def gradient(index):
        def coefficient(eps_r):
            return sheet_update_coeffs(jnp.float32(sigma), eps_r, jnp.float32(0), dt)[index]

        _, pullback = jax.vjp(coefficient, jnp.float32(1))
        return pullback(jnp.float32(cot))[0]

    grad_a = gradient(0)
    grad_b = gradient(1)
    x = sigma * dt / eps0
    assert np.isfinite(float(grad_a))
    assert float(grad_a) == pytest.approx(cot * x * np.exp(-x), rel=1e-5)
    assert np.isfinite(float(grad_b))


def test_zero_conductivity_sheet_coefficient_and_gradient():
    import jax
    from rfx.materials.thin_conductor import sheet_update_coeffs

    dt = 1e-12
    eps0 = 8.8541878128e-12
    def coefficient(eps_r):
        return sheet_update_coeffs(jnp.float32(0), eps_r, jnp.float32(0), dt)[1]
    value, gradient = jax.value_and_grad(coefficient)(jnp.float32(2.0))
    assert np.isfinite(float(value)) and np.isfinite(float(gradient))
    assert float(value) == pytest.approx(dt / (2 * eps0), rel=1e-6)
    assert float(gradient) == pytest.approx(-dt / (4 * eps0), rel=1e-6)


def _absorber(h, sheet, graded):
    """377 ohm on a grounded board, eps_r 4.4 and 3.6 mm thick: no reflection at c/(4 d sqrt(eps_r)) = 9.925 GHz.

    Two PMC and two PEC walls make a tube that carries the plane wave; its next mode starts above 80 GHz.
    """
    from rfx import Box, GaussianPulse, Simulation
    from rfx.boundaries.spec import BoundarySpec

    front, back, rs, f0 = 30e-3, 33.6e-3, 377.0, 9.925e9
    profile = {}
    if graded:
        cells = round(60e-3 / h)
        near = np.where(np.abs((np.arange(cells) + 0.5) * h - front) < 6e-3, 0.5, 1.0)
        profile = {"dx_profile": np.repeat(near, np.where(near < 1, 2, 1)) * h}
    sim = Simulation(freq_max=15e9, domain=(60e-3, 3 * h, 2 * h), dx=h, cpml_layers=20,
                     boundary=BoundarySpec(x="cpml", y="pmc", z="pec"), **profile)
    if sheet:
        sim.add_material("board", eps_r=4.4)
        sim.add(Box((front, -1, -1), (back, 1, 1)), material="board")
        sim.add(Box((back, -1, -1), (back, 1, 1)), material="pec")
        sim.add_thin_conductor(Box((front, -1, -1), (front, 1, 1)), sigma_bulk=np.pi * f0 * 4e-7 * np.pi / rs**2,
                               surface_impedance_f0=f0)
    sim.add_source((9e-3, 0, 0), "ez", waveform=GaussianPulse(f0=10e9, bandwidth=0.8), amplitude_kind="current")
    sim.add_probe((20.4e-3, 0, 0), component="ez")
    return sim


@pytest.mark.parametrize("graded", (False, True), ids=("uniform", "graded"))
@pytest.mark.parametrize("entry", ("run", "forward"))
def test_resistive_sheet_on_a_board_absorbs_where_the_closed_form_says(entry, graded):
    """With one cell's permittivity instead of the edge's the null is 6 % low and |S11| at 9.925 GHz is 0.11."""
    h, record = 0.6e-3, []
    for sheet in (False, True):
        sim = _absorber(h, sheet, graded)
        dt = float(sim._build_realized_grid().dt)
        result = getattr(sim, entry)(n_steps=round(3e-9 / dt), skip_preflight=True)
        record.append(np.asarray(result.time_series, float)[:, 0])
    phase = np.exp(-2j * np.pi * 9.925e9 * dt * np.arange(len(record[0])))
    assert abs(phase @ (record[1] - record[0])) / abs(phase @ record[0]) < 0.01
