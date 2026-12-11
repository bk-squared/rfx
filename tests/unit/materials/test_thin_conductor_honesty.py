"""What `add_thin_conductor` actually models, pinned (issue #504).

The API accepts `thickness` and `eps_r` for every conductor but reads neither
when the shape is routed to PEC — which is every real metal, because the
routing predicate is `sigma_bulk >= 1e6` alone. These tests pin the behaviour
AND the honesty of the message about it, because the previous message stated
a false inequality: at `sigma_bulk=3.5e7, thickness=17e-6, dx=1e-3` it printed
"sigma_eff=5.95e+05 S/m exceeds PEC threshold (1e6)" — 5.95e5 does not exceed
1e6, and the conductor was routed to PEC regardless, on a predicate the
message never named.
"""

import warnings

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.materials.thin_conductor import _PEC_SIGMA_THRESHOLD, ThinConductor


def _sim(dx=1e-3):
    return Simulation(freq_max=10e9, domain=(6e-3, 6e-3, 3e-3), dx=dx)


def _sheet():
    return Box((1e-3, 1e-3, 1e-3), (5e-3, 5e-3, 1e-3))


def _warn_for(**kw):
    sim = _sim()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sim.add_thin_conductor(_sheet(), **kw)
    msgs = [str(w.message) for w in rec if "add_thin_conductor" in str(w.message)]
    return msgs



def test_thickness_does_not_affect_a_metal_sheet():
    """Six orders of magnitude of `thickness` produce the SAME PEC mask.

    This is the fact the warning exists to disclose. If a future change makes
    thickness load-bearing on the PEC path, this test fails and the warning
    must be rewritten rather than silently left in place.

    Deliberately NOT parametrized. The first version of this test was, and
    compared each case against a `ref` initialised inside the same call — so
    every case compared itself to itself and the test could not fail. A
    reviewer proved it by making the mask grow with thickness; all five cases
    still passed. The comparison has to happen ACROSS thicknesses, in one
    call, which is what this does.
    """
    masks = {}
    for thickness in (1e-9, 17e-6, 35e-6, 68e-6, 1e-3):
        sim = _sim()
        sim.add_thin_conductor(_sheet(), sigma_bulk=5.8e7, thickness=thickness)
        sheets: list = []
        pec_mask = sim._assemble_materials(sim._build_grid(),
                                           pec_sheets=sheets)[3]
        assert pec_mask is None and len(sheets) == 1
        mask = np.asarray(sheets[0].footprint)
        assert mask.sum() > 0, f"sheet did not rasterise at t={thickness}"
        masks[thickness] = mask

    ref_t, ref = next(iter(masks.items()))
    for t, m in masks.items():
        assert np.array_equal(m, ref), (
            f"thickness became load-bearing on the PEC path: t={t} gives "
            f"{int(m.sum())} cells on z-layers "
            f"{np.unique(np.nonzero(m)[2]).tolist()}, but t={ref_t} gives "
            f"{int(ref.sum())} on {np.unique(np.nonzero(ref)[2]).tolist()}. "
            "The warning text now understates what the parameter does."
        )


def test_every_real_metal_is_on_the_pec_side():
    """With surface_impedance_f0 ABSENT, the threshold sits below every
    metal, so 'lower sigma_bulk' is not a knob. The kwarg-absent scope is
    the pin (issue #669): passing surface_impedance_f0 re-routes the SAME
    metal to the lossy Leontovich fold, which the second block asserts.
    """
    shape = _sheet()
    COPPER_CONDUCTIVITY_S_PER_M = 5.8e7
    ALUMINIUM_CONDUCTIVITY_S_PER_M = 3.5e7
    SILVER_CONDUCTIVITY_S_PER_M = 4.1e7
    STAINLESS_CONDUCTIVITY_S_PER_M = 1.4e6
    for sigma in (COPPER_CONDUCTIVITY_S_PER_M, ALUMINIUM_CONDUCTIVITY_S_PER_M,
                  SILVER_CONDUCTIVITY_S_PER_M, STAINLESS_CONDUCTIVITY_S_PER_M):
        assert ThinConductor(shape=shape, sigma_bulk=sigma, thickness=35e-6).is_pec
        assert not ThinConductor(shape=shape, sigma_bulk=sigma,
                                 thickness=35e-6,
                                 surface_impedance_f0=10e9).is_pec
    for sigma in (9.9e5, 1e5, 1e4):
        assert not ThinConductor(shape=shape, sigma_bulk=sigma, thickness=35e-6).is_pec


def test_lossy_path_still_depends_on_thickness():
    """The one place `thickness` is load-bearing must not regress.

    Below the threshold the sheet becomes a conductivity, `sigma_eff =
    sigma_bulk * thickness / dx`, so doubling the thickness doubles it.
    """
    from rfx.materials.thin_conductor import apply_thin_conductor
    from rfx.core.yee import MaterialArrays

    sim = _sim()
    grid = sim._build_grid()
    shape = _sheet()
    ones = np.ones(grid.shape, dtype=np.float32)
    got = []
    for t in (35e-6, 70e-6):
        tc = ThinConductor(shape=shape, sigma_bulk=1e3, thickness=t)
        mats, _ = apply_thin_conductor(
            grid, tc,
            MaterialArrays(eps_r=ones.copy(), sigma=np.zeros_like(ones),
                           mu_r=ones.copy()),
            None,
        )
        got.append(float(np.asarray(mats.sigma_film[0]).max()))
    assert got[0] > 0.0
    assert got[1] == pytest.approx(2.0 * got[0], rel=1e-9)



def test_warning_fires_for_a_metal():
    msgs = _warn_for(sigma_bulk=5.8e7, thickness=35e-6)
    assert len(msgs) == 1, msgs
    m = msgs[0]
    assert "LOSSLESS PEC sheet" in m
    assert "thickness is not used" in m


def test_warning_is_silent_below_the_threshold():
    """The lossy path honours both parameters, so it must not be warned about."""
    assert _warn_for(sigma_bulk=1e4, thickness=35e-6) == []


def test_flag_on_warning_quotes_rs0_and_band_error_formula():
    """Leontovich mode (issue #669) wording pin: the add-time warning must
    quote the computed Rs0 in ohms and the frequency-flat band-error
    formula |sqrt(f/f0)-1|, and must disclose that Xs is not modeled.
    Rs0 = sqrt(pi*1e10*mu0/1e4) = 1.987 ohm/sq is printed to four significant figures.
    """
    msgs = _warn_for(sigma_bulk=1e4, thickness=2e-4,
                     surface_impedance_f0=10e9)
    assert len(msgs) == 1, msgs
    m = msgs[0]
    assert "Rs0 = 1.987" in m, m
    assert "|sqrt(f/f0)-1|" in m, m
    assert "Xs = Rs" in m and "NOT modeled" in m, m


def test_leontovich_preflight_advisories_fire_and_stay_off():
    """Issue #669 advisory pins: (a) thickness < 3*delta(f0) advises the
    thick-conductor model is invalid for thin films (and the DC path is
    the right model); (b) f0 more than 20% from the source centre advises
    that Rs is frozen at f0. Both stay OFF for the oracle-style operating
    point (thickness >= 3*delta, f0 == source centre).
    At 10 GHz and 1e4 S/m the 50.3 µm skin depth places the three-skin-depth advisory boundary at 151 µm.
    """
    from rfx import GaussianPulse

    def _preflight_for(thickness, f0, src_f0):
        sim = _sim()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sim.add_thin_conductor(_sheet(), sigma_bulk=1e4,
                                   thickness=thickness,
                                   surface_impedance_f0=f0)
        sim.add_source((3e-3, 3e-3, 1.5e-3), "ez",
                       waveform=GaussianPulse(f0=src_f0),
                       amplitude_kind="field")
        return list(sim.preflight())

    quiet = " ".join(_preflight_for(2e-4, 10e9, 10e9))
    assert "thick-conductor" not in quiet
    assert "frozen at f0" not in quiet

    thin = " ".join(_preflight_for(35e-6, 10e9, 10e9))
    assert "below 3 skin depths" in thin and "thin films" in thin
    assert "omit surface_impedance_f0" in thin

    offband = " ".join(_preflight_for(2e-4, 10e9, 5e9))
    assert "frozen at f0" in offband and "|sqrt(f/f0)-1|" in offband


def test_warning_names_the_deciding_quantity_and_states_no_false_inequality():
    """Regression lock on the specific defect this change fixed.

    The old message printed `sigma_bulk*thickness/dx` and asserted it exceeded
    1e6. On these very inputs that product is 5.95e5, so the sentence was
    false while the routing decision (on `sigma_bulk`) was correct. The
    message must quote the quantity it is actually testing, and every
    inequality it states must hold.
    """
    sb, t, dx = 3.5e7, 17e-6, 1e-3
    sigma_eff = sb * t / dx
    assert sigma_eff < _PEC_SIGMA_THRESHOLD, "fixture no longer exercises the trap"

    msgs = _warn_for(sigma_bulk=sb, thickness=t)
    assert len(msgs) == 1
    m = msgs[0]
    assert f"sigma_bulk={sb:.2e}" in m
    assert "sigma_eff" not in m
    assert f"{sigma_eff:.2e}" not in m
    assert "at or above" in m and sb >= _PEC_SIGMA_THRESHOLD


def test_warning_does_not_invent_an_effective_thickness():
    """It must not report a cell-derived thickness as if it were the model.

    The warning under test is ``add_thin_conductor``'s, and under the lattice
    ownership contract (#931 §1.3) what that call declares is a SHEET: a
    footprint on one node plane with ZERO thickness, owning no cell. So there
    is no thickness to quote at all, and "dx thick = N oz" would replace a
    silent falsehood with a loud one.

    The docstring used to justify the same rule from the deleted #677 reading
    ("a one-cell PEC layer is a surface, because apply_pec_mask zeroes
    tangential E only where the mask has a neighbour on that axis"). That
    reading is now wrong in the opposite direction: a one-cell PEC ``Box`` is a
    VOLUME, dx thick, with a wall on each face — which is why declaring foil
    that way is the thing the contract stopped, not a thing to describe more
    honestly.
    """
    m = _warn_for(sigma_bulk=5.8e7, thickness=35e-6)[0]
    for forbidden in ("oz", "effective thickness", "modelled thickness"):
        assert forbidden not in m.lower(), forbidden


def test_warning_does_not_offer_advice_that_does_not_work():
    """'Use a lower sigma_bulk' alone would send a user to a different metal.

    The message may mention it, but only while saying it changes the material
    rather than the copper thickness.
    """
    m = _warn_for(sigma_bulk=5.8e7, thickness=35e-6)[0]
    if "lower sigma_bulk" in m:
        assert "different material" in m


def test_warning_stays_short_enough_to_read():
    """Length is part of usability, and the LONG branch is the one to guard.

    The message this replaced was 526 characters, long enough to bury its own
    first sentence — the advisory-burial problem (#470). But the first version
    of this check only rendered the DEFAULT-thickness branch (399 chars) while
    the branch nearest the limit is the one that echoes a caller's
    non-default thickness back at them. A reviewer caught that the assertion
    was not guarding the case it was meant to.

    Limit derived from measurement, not picked: the long branch measures 428
    characters today, so 460 leaves ~7% headroom while staying far below the
    526 that caused the complaint.
    """
    default_branch = _warn_for(sigma_bulk=5.8e7, thickness=35e-6)[0]
    long_branch = _warn_for(sigma_bulk=5.8e7, thickness=9.99e-6)[0]

    assert "You passed thickness=" in long_branch, (
        "the long branch no longer echoes the caller's thickness — this test "
        "is measuring the wrong branch again"
    )
    assert len(long_branch) > len(default_branch), "branches did not diverge"
    for m in (default_branch, long_branch):
        assert len(m) < 460, f"message grew to {len(m)} chars (was 526 once)"


def test_sub_cell_pec_box_is_refused_naming_the_sheet_declaration():
    """#931 §1.5: a 35 um PEC ``Box`` via ``add()`` on a 1 mm grid is not a
    thinner sheet — it is a sub-cell VOLUME, refused at assembly with the
    remedy spelled out (a zero-thickness Box or ``add_thin_conductor``);
    the same footprint through ``add_thin_conductor`` is a SheetSpec on
    the node plane the Box's mid-plane is nearest to.
    (The preflight ``pec_box_subcell`` ERROR of design note §3 is the
    preflight owner's; this pins the assembly.)"""
    sim = _sim()
    sim.add(Box((1e-3, 1e-3, 1e-3), (5e-3, 5e-3, 1e-3 + 35e-6)), material="pec")
    with pytest.raises(ValueError, match="add_thin_conductor"):
        sim._assemble_materials(sim._build_grid())

    sim2 = _sim()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim2.add_thin_conductor(Box((1e-3, 1e-3, 1e-3), (5e-3, 5e-3, 1e-3)),
                                thickness=35e-6)
    sheets: list = []
    grid = sim2._build_grid()
    assert sim2._assemble_materials(grid, pec_sheets=sheets)[3] is None
    assert len(sheets) == 1
    assert sheets[0].plane == grid.position_to_index((0.0, 0.0, 1e-3))[2]


def test_bulk_threshold_and_large_folded_sheet_conductivity():
    threshold = 1e6
    for sigma, expected in ((threshold * 0.999, False), (threshold * 1.001, True)):
        assert ThinConductor(shape=_sheet(), sigma_bulk=sigma, thickness=35e-6).is_pec is expected
    sim = _sim()
    sim.add_thin_conductor(_sheet(), sigma_bulk=threshold * 1.001,
                           thickness=35e-6, surface_impedance_f0=1.0)
    sheets = []
    pec_sheets = []
    mats, _, _, pec, *_ = sim._assemble_materials(sim._build_grid(),
                                                   sheet_specs=sheets, pec_sheets=pec_sheets)
    assert len(sheets) == 1 and not pec_sheets
    assert pec is None or not np.asarray(pec).any()
    assert float(np.asarray(sheets[0].sigma_sheet).max()) > threshold
    assert not np.asarray(mats.sigma).any()
