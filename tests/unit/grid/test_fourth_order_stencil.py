"""Contract + bit-identity tests for the (2,4) fourth-order-in-space stencil
option on the core ``update_e`` / ``update_h`` kernels (``rfx/core/yee.py``).

The 4th-order
option cuts cells-per-WAVELENGTH ~2.5x for the same dispersion error (a SMOOTH-
PROPAGATION / electrically-large lever). Gate-2 established it gives NO benefit
at geometric features (PEC staircases stay 2nd order; walls are covered by
``tests/contracts/test_pec_fourth_order_walls.py``), and does NOT replace
NU/subgridding for geometric multi-scale. ``stencil_order=2`` is the byte-
identical default; this PR adds the kernel-level option only (threading through
the Simulation API + CPML-4th + per-path fences are follow-ups).

NOTE: the 4th-order convergence is verified on COARSE meshes only — in the
production float32 path the 4th-order truncation error drops below the ~1e-6
float32 round-off floor at fine meshes, so a fine-mesh slope would saturate.
This test deliberately does NOT enable jax x64 (process-global flip would turn
every pytest-split shard red — see feedback_jax_x64_module_level_tests).
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.core.yee import EPS_0, MU_0, MaterialArrays, _diff_bwd_o, _diff_fwd_o, _shift_bwd, _shift_fwd, init_state
from rfx.stepping.yee import update_e, update_h


def test_order2_helpers_byte_identical():
    """order=2 difference helpers == the original inline staggered diff, exactly."""
    arr = jax.random.normal(jax.random.PRNGKey(1), (10, 7, 6), dtype=jnp.float32)
    for ax in range(3):
        for per in (True, False):
            pe = tuple(per if i == ax else False for i in range(3))
            ref_f = (jnp.roll(arr, -1, ax) if per else _shift_fwd(arr, ax)) - arr
            ref_b = arr - (jnp.roll(arr, 1, ax) if per else _shift_bwd(arr, ax))
            assert jnp.array_equal(_diff_fwd_o(arr, ax, pe, 2), ref_f)
            assert jnp.array_equal(_diff_bwd_o(arr, ax, pe, 2), ref_b)


def _rand_state_mats(shape=(8, 7, 6)):
    ks = jax.random.split(jax.random.PRNGKey(0), 6)
    st = init_state(shape)._replace(
        ex=jax.random.normal(ks[0], shape), ey=jax.random.normal(ks[1], shape),
        ez=jax.random.normal(ks[2], shape), hx=jax.random.normal(ks[3], shape),
        hy=jax.random.normal(ks[4], shape), hz=jax.random.normal(ks[5], shape))
    mats = MaterialArrays(eps_r=jnp.full(shape, 2.0), sigma=jnp.zeros(shape),
                          mu_r=jnp.ones(shape))
    return st, mats


def test_update_order2_state_byte_identical():
    """BIT-IDENTITY GATE: stencil_order=2 update == explicit 2nd-order curl.

    The reference is built in NUMPY float32, not in JAX (#876). The claim
    is that the kernel does exactly the IEEE float32 arithmetic the Yee
    update is written as, and only numpy evaluates that arithmetic
    literally: each ufunc is one correctly-rounded float32 operation, with
    no reassociation and no contraction. A jnp reference is instead
    whatever XLA compiles the same expression into on the host at hand —
    on jax 0.10.2/arm64 the eager ``arr / dx`` is rewritten to
    ``arr * (1/dx)`` (the lowered HLO carries a ``multiply``), which moves
    49/336 ``ex`` and 60/336 ``ey`` elements by 1-3 ulp (max 24) against
    the same kernel that matches numpy on 0/336. So the pre-#876 form of
    this test compared the kernel against a second compiled program and
    called the disagreement a kernel defect; the kernel was the IEEE-
    faithful side of it. ``np.array_equal`` is unchanged: this is still a
    BYTE gate, now against arithmetic that cannot drift with the compiler.
    ey's curl_y spans axis 0 (via bwd(hz, 0)), so asserting .ex and .ey covers all three
    difference axes.
    """
    st, mats = _rand_state_mats()
    dt, dx, per = 1e-13, 1e-3, (False, True, False)

    def npf32(a):
        return np.asarray(a, dtype=np.float32)

    def bwd(a, ax):
        """a[i-1], the numpy twin of _shift_bwd / roll — indexing only."""
        if per[ax]:
            return np.roll(a, 1, ax)
        out = np.zeros_like(a)
        out[(slice(None),) * ax + (slice(1, None),)] = \
            a[(slice(None),) * ax + (slice(0, -1),)]
        return out

    def fwd(a, ax):
        """a[i+1], the numpy twin of _shift_fwd / roll — indexing only."""
        if per[ax]:
            return np.roll(a, -1, ax)
        out = np.zeros_like(a)
        out[(slice(None),) * ax + (slice(0, -1),)] = \
            a[(slice(None),) * ax + (slice(1, None),)]
        return out

    e2 = update_e(st, mats, dt, dx, per, stencil_order=2, high_wall=(False, False, False))
    h2 = update_h(st, mats, dt, dx, per, stencil_order=2, high_wall=(False, False, False))

    dx32 = np.float32(dx)
    hx, hy, hz = npf32(st.hx), npf32(st.hy), npf32(st.hz)
    cb = dt / (npf32(mats.eps_r) * EPS_0)
    assert cb.dtype == np.float32
    ex_ref = (npf32(st.ex)
              + cb * ((hz - bwd(hz, 1)) / dx32 - (hy - bwd(hy, 2)) / dx32))
    ey_ref = (npf32(st.ey)
              + cb * ((hx - bwd(hx, 2)) / dx32 - (hz - bwd(hz, 0)) / dx32))
    assert np.array_equal(np.asarray(e2.ex), ex_ref.astype(st.ex.dtype))
    assert np.array_equal(np.asarray(e2.ey), ey_ref.astype(st.ey.dtype))

    ex, ey, ez = npf32(st.ex), npf32(st.ey), npf32(st.ez)
    cm = dt / (npf32(mats.mu_r) * MU_0)
    assert cm.dtype == np.float32
    hx_ref = (npf32(st.hx)
              - cm * ((fwd(ez, 1) - ez) / dx32 - (fwd(ey, 2) - ey) / dx32))
    hy_ref = (npf32(st.hy)
              - cm * ((fwd(ex, 2) - ex) / dx32 - (fwd(ez, 0) - ez) / dx32))
    assert np.array_equal(np.asarray(h2.hx), hx_ref.astype(st.hx.dtype))
    assert np.array_equal(np.asarray(h2.hy), hy_ref.astype(st.hy.dtype))


def test_stencil_convergence_order():
    """CONTRACT: the staggered first-difference is O(h^2) at order=2 and O(h^4)
    at order=4 (coarse meshes, float32-safe — no x64 flip)."""
    for order, expect in ((2, 2.0), (4, 4.0)):
        errs, hs = [], []
        for n in (8, 12, 16, 24, 32):
            x = np.linspace(0, 1, n, endpoint=False)
            h = 1.0 / n
            a = jnp.asarray(np.sin(2 * np.pi * x).astype(np.float32)).reshape(n, 1, 1)
            d = np.asarray(_diff_fwd_o(a, 0, (True, False, False), order)[:, 0, 0]) / h
            exact = 2 * np.pi * np.cos(2 * np.pi * (x + h / 2))
            errs.append(float(np.max(np.abs(d.astype(np.float64) - exact))))
            hs.append(h)
        slope = float(np.polyfit(np.log(hs), np.log(errs), 1)[0])
        assert abs(slope - expect) < 0.4, f"order {order}: slope {slope:.2f} != {expect}"


def test_order4_is_more_accurate_at_coarse_mesh():
    """The whole point: order=4 at a COARSE mesh beats order=2 at a finer one."""
    def deriv_err(order, n):
        x = np.linspace(0, 1, n, endpoint=False)
        h = 1.0 / n
        a = jnp.asarray(np.sin(2 * np.pi * x).astype(np.float32)).reshape(n, 1, 1)
        d = np.asarray(_diff_fwd_o(a, 0, (True, False, False), order)[:, 0, 0]) / h
        return float(np.max(np.abs(d.astype(np.float64) - 2 * np.pi * np.cos(2 * np.pi * (x + h / 2)))))
    assert deriv_err(4, 16) < deriv_err(2, 48)


def test_order4_nonperiodic_stable():
    """Multi-step non-periodic order=4 stays bounded for a SMOOTH (band-limited)
    field — guards the 2-cell boundary ribbon. A RANDOM IC is deliberately NOT
    used: its near-Nyquist content transiently amplifies the max ~150x for BOTH
    order 2 and order 4 (a generic Yee group-velocity artifact, not an order-4
    instability), which would mask a real boundary blow-up. A smooth Gaussian
    bump (peak 1.0) must stay bounded < 2.0 over 500 steps."""
    nx, ny, nz = 24, 22, 20
    st = init_state((nx, ny, nz))
    gx, gy, gz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    bump = np.exp(-(((gx - nx / 2) / 4) ** 2 + ((gy - ny / 2) / 4) ** 2
                    + ((gz - nz / 2) / 4) ** 2)).astype(np.float32)
    st = st._replace(ez=jnp.asarray(bump))
    mats = MaterialArrays(eps_r=jnp.ones((nx, ny, nz)), sigma=jnp.zeros((nx, ny, nz)),
                          mu_r=jnp.ones((nx, ny, nz)))
    dx, c = 1e-3, 299_792_458.0
    dt = 0.5 * dx / (c * np.sqrt(3))
    per = (False, False, False)
    peak = 0.0
    for _ in range(500):
        st = update_h(st, mats, dt, dx, per, stencil_order=4, high_wall=(False, False, False))
        st = update_e(st, mats, dt, dx, per, stencil_order=4, high_wall=(False, False, False))
        peak = max(peak, float(jnp.max(jnp.abs(st.ez))))
    assert np.isfinite(peak) and peak < 2.0, f"order4 not bounded: peak={peak}"


def test_invalid_stencil_order_raises():
    """Only 2 and 4 are valid — order=3/6 must raise, not silently run order=4."""
    st, mats = _rand_state_mats()
    for bad in (1, 3, 6):
        with pytest.raises(ValueError):
            update_e(st, mats, 1e-13, 1e-3, (False, False, False), stencil_order=bad, high_wall=(False, False, False))
        with pytest.raises(ValueError):
            update_h(st, mats, 1e-13, 1e-3, (False, False, False), stencil_order=bad, high_wall=(False, False, False))


@pytest.mark.parametrize("update", [update_h, update_e], ids=["H", "E"])
def test_order4_is_refused_on_a_graded_spacing(update):
    """The fourth-order weights assume equal cells, so an inverse spacing per cell must not reach them."""
    st, mats = _rand_state_mats()
    inverse = tuple(jnp.full(n, 1e3, jnp.float32) for n in st.ex.shape)
    cells = tuple(jnp.full(n, 1e-3, jnp.float32) for n in st.ex.shape)
    options = dict(high_wall=(False, False, False), cell_sizes=cells)
    update(st, mats, 1e-12, inverse, **options)
    with pytest.raises(NotImplementedError, match="graded inverse spacings"):
        update(st, mats, 1e-12, inverse, stencil_order=4, **options)


def test_order4_ad_finite_and_matches_fd():
    """order=4 stays AD-traceable (plain jax.grad, no custom_vjp) and the grad
    matches central finite-difference."""
    st, mats = _rand_state_mats()
    dt, dx, per = 1e-13, 1e-3, (False, True, False)

    def loss(scale):
        m2 = mats._replace(eps_r=mats.eps_r * scale)
        return jnp.sum(update_e(st, m2, dt, dx, per, stencil_order=4, high_wall=(False, False, False)).ex ** 2)

    g = float(jax.grad(loss)(1.0))
    assert np.isfinite(g) and abs(g) > 0
    fd = float((loss(1.0 + 1e-3) - loss(1.0 - 1e-3)) / 2e-3)
    assert abs(g - fd) / (abs(fd) + 1e-30) < 1e-2, f"AD {g} vs FD {fd}"
