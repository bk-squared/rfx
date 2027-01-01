"""One device and the graded slabs must realize PEC by ONE rule (#931 §1.7).

ORACLE — an independent transcription of §1.2, written out per component
in this file with explicit zero-padded backward shifts, plus lane parity
and translation invariance. Two 1-cell 4x4 plates in a (6,6,10) domain,
counting only the distributed lane's REAL cells so the ghost convention
is not what is being compared:

    placement            §1.2 oracle    pre-#931 sheet rule
    z interior k=1, k=8  [80, 80, 50]   [32, 32,  0]
    z faces  k=0 & k=9   [60, 60, 50]   [32, 32,  0]
    y interior j=1, j=4  [80, 50, 80]   [32,  0, 32]
    y faces  j=0 & j=5   [60, 50, 60]   [32,  0, 32]

The old rule gave one wall per plate; the volume rule gives both faces,
which is the whole point of #931. The face rows lose one plane because
the far face of the plate on the last cell falls outside the array — the
domain BC owns that plane (§1.2).

Each slab realizes its own rows from the cells of its rows and one neighbour row
(``rfx/stepping/slab_setup.py:stage_pec``), so a plate across a seam is the case to check.

G3 carries realized sheet edges on this lane. The public sheet behavior is
pinned in tests/contracts/test_multidevice_sheets_wires.py.
"""

import os
from types import SimpleNamespace

os.environ.setdefault(
    "XLA_FLAGS", "--xla_force_host_platform_device_count=2")

import numpy as np
import jax
import jax.numpy as jnp
import pytest
from jax.sharding import Mesh

from rfx.boundaries.pec import SheetSpec, apply_pec_mask
from rfx.core.yee import init_state
from rfx.stepping.slab import Slab
from rfx.stepping.slab_setup import stage_pec

NX, NY, NZ = 6, 6, 10
GHOST = 1


def _plates(axis, idx):
    """Two 1-cell 4x4 plates, normal to ``axis``, at cell layers ``idx``."""
    m = np.zeros((NX, NY, NZ), bool)
    sl = [slice(1, 5)] * 3
    for i in idx:
        sl[axis] = i
        m[tuple(sl)] = True
    return m


def _oracle_counts(cell_mask):
    """§1.2 written out here, independent of the library implementation.

    ``Mx = C | C[j-1] | C[k-1] | C[j-1,k-1]`` and cyclically, with an
    explicit ZERO pad on every backward shift (the non-periodic #689
    convention). Returns the per-component count of PEC entries.
    """
    C = np.asarray(cell_mask, dtype=bool)

    def back(a, ax):
        out = np.zeros_like(a)
        dst = [slice(None)] * 3
        src = [slice(None)] * 3
        dst[ax] = slice(1, None)
        src[ax] = slice(0, -1)
        out[tuple(dst)] = a[tuple(src)]
        return out

    mx = C | back(C, 1) | back(C, 2) | back(back(C, 1), 2)
    my = C | back(C, 0) | back(C, 2) | back(back(C, 0), 2)
    mz = C | back(C, 0) | back(C, 1) | back(back(C, 0), 1)
    return [int(m.sum()) for m in (mx, my, mz)]


def _single_device_nnz(gmask, sheets=()):
    """What the single-device ``apply_pec_mask`` zeroes, per component."""
    st = init_state((NX, NY, NZ))
    one = jnp.ones((NX, NY, NZ), jnp.float32)
    out = apply_pec_mask(st._replace(ex=one, ey=one, ez=one),
                         None if gmask is None else jnp.asarray(gmask),
                         sheets=sheets)
    return [int(np.sum(np.asarray(c) == 0.0))
            for c in (out.ex, out.ey, out.ez)]


def _distributed_nnz(gmask, n_devices=1):
    """The same from the edges each slab hands its step; owned rows only."""
    layout = Slab(NX, n_devices)
    mesh = Mesh(np.asarray(jax.devices()[:n_devices]), ("x",))
    grid = SimpleNamespace(shape=(NX, NY, NZ), nx=NX, ny=NY, nz=NZ)
    edges = stage_pec(jnp.asarray(gmask), (), (), grid, layout, mesh)
    return [sum(int(np.sum(np.asarray(edge)[r * layout.nx_local + layout.ghost_width:][:hi - lo]))
                for r, (lo, hi) in enumerate(layout.owned)) for edge in edges]


@pytest.mark.parametrize("axis,faces,interior,expected_interior,expected_faces", [
    (2, [0, NZ - 1], [1, NZ - 2], [80, 80, 50], [60, 60, 50]),
    (1, [0, NY - 1], [1, NY - 2], [80, 50, 80], [60, 50, 60]),
])
def test_lanes_agree_and_match_the_volume_rule(
        axis, faces, interior, expected_interior, expected_faces):
    """Same body, two placements, two lanes, one answer — and it is §1.2."""
    for idx, expected in ((interior, expected_interior),
                          (faces, expected_faces)):
        gmask = _plates(axis, idx)
        assert _oracle_counts(gmask) == expected, (axis, idx)
        assert _single_device_nnz(gmask) == expected, (axis, idx)
        assert _distributed_nnz(gmask) == expected, (axis, idx)


def test_a_one_cell_slab_realizes_both_faces_on_both_lanes():
    """The #931 headline, on the lane that used to disagree hardest."""
    for k in (2, 5):
        g = np.zeros((NX, NY, NZ), bool)
        g[1:5, 1:5, k] = True
        st = init_state((NX, NY, NZ))
        one = jnp.ones((NX, NY, NZ), jnp.float32)
        out = apply_pec_mask(st._replace(ex=one, ey=one, ez=one),
                             jnp.asarray(g))
        ex = np.asarray(out.ex)
        assert bool((ex[1:5, 1:5, k] == 0.0).all()), "near face missing"
        assert bool((ex[1:5, 1:5, k + 1] == 0.0).all()), "FAR face missing"
        assert _distributed_nnz(g) == _single_device_nnz(g)


def test_lanes_agree_across_a_real_shard_seam():
    """Same check on 2 ranks, so the plates straddle a slab seam."""
    if jax.device_count() < 2:
        pytest.skip("needs 2 devices "
                    "(XLA_FLAGS=--xla_force_host_platform_device_count=2)")
    for axis, idx in ((2, [0, NZ - 1]), (2, [1, NZ - 2]), (1, [0, NY - 1])):
        g = _plates(axis, idx)
        assert _distributed_nnz(g, n_devices=2) == _oracle_counts(g), (axis, idx)
    xbar = np.zeros((NX, NY, NZ), bool)
    xbar[:, 2:4, 2:4] = True
    assert (_distributed_nnz(xbar, n_devices=2)
            == _distributed_nnz(xbar, n_devices=1)
            == _single_device_nnz(xbar))


def test_a_sheet_is_realized_on_the_single_device_lane():
    """A sheet owns no cell, so it exists only through ``sheets=``.
    The closed four-node footprint gives three interior edges per row on each in-plane axis."""
    foot = np.zeros((NX, NY, NZ), bool)
    foot[1:5, 1:5, 4] = True
    sheet = SheetSpec(normal_axis=2, plane=4, footprint=jnp.asarray(foot))
    counts = _single_device_nnz(None, sheets=(sheet,))
    assert counts[2] == 0, "the sheet's NORMAL edge must stay live (#690)"
    assert counts[0] > 0 and counts[1] > 0
    assert counts[0] == 3 * 4 and counts[1] == 4 * 3
    vol = np.zeros((NX, NY, NZ), bool)
    vol[1:5, 1:5, 4] = True
    assert _single_device_nnz(vol)[2] > 0, "a volume shorts its normal edge"


def _distributed_occ_nnz(occ, n_devices=1):
    """The SOFT twin of ``_distributed_nnz``; real cells only."""
    from tests.unit.materials.test_occupancy_stage import step_occupancy_on_ones
    nx_per = NX // n_devices
    nx_local = nx_per + 2 * GHOST
    out = step_occupancy_on_ones(occ, n_devices)
    tot = [0, 0, 0]
    for c, comp in enumerate((out.ex, out.ey, out.ez)):
        a = np.asarray(comp)
        for d in range(n_devices):
            base = d * nx_local
            tot[c] += int(np.sum(a[base + GHOST:base + GHOST + nx_per] == 0.0))
    return tot


@pytest.mark.parametrize("axis,idx", [
    (2, [1, NZ - 2]), (2, [0, NZ - 1]), (1, [0, NY - 1]), (0, [0, NX - 1]),
])
def test_soft_equals_hard_on_the_distributed_lane_including_faces(axis, idx):
    """The differentiable lane realizes the SAME conductor as the hard one,
    on the shmap twin, with a body sitting on a non-periodic domain face.

    §1.6: the soft rule is the noisy-OR of the four incident cells,
    ``M = 1 - prod(1 - o_c)``, under the same #689 shifts — so at binary
    occupancy it is bit-identical to §1.2. That identity is pinned on the
    single-device lane in tests/contracts; this is the shmap twin, which
    is where the two spellings drifted apart before (``rfx/boundaries/pec.py``
    used to record that ``apply_pec_occupancy``,
    the former in-step occupancy helper and ``geometry/smoothing.py`` still
    spelled the rule with ``roll`` while the hard path zero-padded, so hard
    and soft disagreed at a non-periodic domain face and no test
    discriminated). The face rows are the discriminating ones.
    """
    g = _plates(axis, idx)
    occ = g.astype(np.float32)
    assert _distributed_occ_nnz(occ) == _distributed_nnz(g) == _oracle_counts(g)
