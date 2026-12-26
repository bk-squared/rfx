"""Tests for closed-form microstrip synthesis/analysis (rfx.microstrip).

Reference points are taken from the standard Hammerstad-Jensen quasi-static
model (Pozar, *Microwave Engineering*, 4th ed., §3.8). The model is ~1%
accurate, so tolerances are a few percent.
"""

import math

import pytest

from rfx.microstrip import (
    microstrip_impedance,
    microstrip_eps_eff,
    microstrip_open_end_extension,
    microstrip_width,
    open_stub_resonances,
)


def test_free_space_impedance_from_permittivity_and_permeability():
    from rfx.core.yee import EPS_0, MU_0
    from rfx.microstrip import _ETA_0

    assert _ETA_0 == pytest.approx(math.sqrt(MU_0 / EPS_0), abs=2e-9, rel=0)



class TestAnalysisReference:
    def test_fr4_50ohm_geometry(self):
        FR4_50_OHM_WIDTH_M = 3.06e-3
        w = FR4_50_OHM_WIDTH_M
        z0, eps_eff = microstrip_impedance(w, 1.6e-3, 4.4)
        assert z0 == pytest.approx(50.0, abs=1.0)
        assert eps_eff == pytest.approx(3.3, abs=0.1)

    def test_ro4003c_50ohm_geometry(self):
        RO4003C_50_OHM_WIDTH_M = 1.17e-3
        w = RO4003C_50_OHM_WIDTH_M
        z0, eps_eff = microstrip_impedance(w, 0.508e-3, 3.38)
        assert z0 == pytest.approx(50.0, abs=1.5)
        assert eps_eff == pytest.approx(2.67, abs=0.1)

    def test_eps_eff_bounds(self):
        eps_r = 4.4
        eps_eff = microstrip_eps_eff(3.0e-3, 1.6e-3, eps_r)
        assert 1.0 < eps_eff < eps_r

    def test_eps_eff_matches_impedance_call(self):
        _, eps_eff_from_z = microstrip_impedance(2.0e-3, 1.0e-3, 3.55)
        eps_eff_direct = microstrip_eps_eff(2.0e-3, 1.0e-3, 3.55)
        assert eps_eff_from_z == pytest.approx(eps_eff_direct, rel=1e-12)

    def test_wider_trace_lowers_impedance(self):
        z_narrow, _ = microstrip_impedance(0.5e-3, 1.6e-3, 4.4)
        z_wide, _ = microstrip_impedance(5.0e-3, 1.6e-3, 4.4)
        assert z_narrow > z_wide



class TestRoundtrip:
    @pytest.mark.parametrize("eps_r", [4.4, 3.38, 2.2, 9.8])
    @pytest.mark.parametrize("z0_target", [50.0, 75.0])
    def test_roundtrip_recovers_z0(self, eps_r, z0_target):
        h = 1.6e-3
        w = microstrip_width(z0_target, h, eps_r)
        assert w > 0.0
        z0_back, _ = microstrip_impedance(w, h, eps_r)
        assert z0_back == pytest.approx(z0_target, rel=0.03)

    def test_roundtrip_straddles_wh_boundary(self):
        h = 1.0e-3
        w_narrow = microstrip_width(120.0, h, 2.2)
        assert w_narrow / h < 1.0
        z_narrow, _ = microstrip_impedance(w_narrow, h, 2.2)
        assert z_narrow == pytest.approx(120.0, rel=0.03)
        w_wide = microstrip_width(40.0, h, 9.8)
        assert w_wide / h > 1.0
        z_wide, _ = microstrip_impedance(w_wide, h, 9.8)
        assert z_wide == pytest.approx(40.0, rel=0.03)

    def test_fr4_50ohm_width_value(self):
        w = microstrip_width(50.0, 1.6e-3, 4.4)
        assert 3.0e-3 <= w <= 3.1e-3



class TestValidation:
    def test_impedance_rejects_nonpositive_width(self):
        with pytest.raises(ValueError):
            microstrip_impedance(0.0, 1.6e-3, 4.4)
        with pytest.raises(ValueError):
            microstrip_impedance(-1e-3, 1.6e-3, 4.4)

    def test_impedance_rejects_nonpositive_height(self):
        with pytest.raises(ValueError):
            microstrip_impedance(3.0e-3, 0.0, 4.4)

    def test_impedance_rejects_eps_below_one(self):
        with pytest.raises(ValueError):
            microstrip_impedance(3.0e-3, 1.6e-3, 0.9)

    def test_eps_eff_rejects_bad_inputs(self):
        with pytest.raises(ValueError):
            microstrip_eps_eff(-1.0, 1.6e-3, 4.4)
        with pytest.raises(ValueError):
            microstrip_eps_eff(3.0e-3, 1.6e-3, 0.5)

    def test_width_rejects_nonpositive_z0(self):
        with pytest.raises(ValueError):
            microstrip_width(0.0, 1.6e-3, 4.4)
        with pytest.raises(ValueError):
            microstrip_width(-50.0, 1.6e-3, 4.4)

    def test_width_rejects_bad_substrate(self):
        with pytest.raises(ValueError):
            microstrip_width(50.0, -1.6e-3, 4.4)
        with pytest.raises(ValueError):
            microstrip_width(50.0, 1.6e-3, 0.5)



class TestSubstratePresets:
    def test_new_presets_in_library(self):
        from rfx import MATERIAL_LIBRARY
        assert "rogers4350b" in MATERIAL_LIBRARY
        assert "rt_duroid_5880" in MATERIAL_LIBRARY

    def test_ro4350b_eps_r(self):
        from rfx import MATERIAL_LIBRARY
        assert MATERIAL_LIBRARY["rogers4350b"]["eps_r"] == pytest.approx(3.66, abs=0.02)
        assert MATERIAL_LIBRARY["rogers4350b"]["sigma"] > 0.0

    def test_rt_duroid_5880_eps_r(self):
        from rfx import MATERIAL_LIBRARY
        assert MATERIAL_LIBRARY["rt_duroid_5880"]["eps_r"] == pytest.approx(2.20, abs=0.02)
        assert MATERIAL_LIBRARY["rt_duroid_5880"]["sigma"] > 0.0

    def test_presets_resolvable_via_real_api(self):
        from rfx import Simulation
        sim = Simulation(freq_max=10e9, domain=(0.01, 0.01, 0.01))
        for name, expected in (("rogers4350b", 3.66), ("rt_duroid_5880", 2.20)):
            spec = sim._resolve_material(name)
            assert spec.eps_r == pytest.approx(expected, abs=0.02)

    @pytest.mark.parametrize("name, design_dk, loss_tangent", [
        ("rogers4003c", 3.55, 0.0027),
        ("rogers4350b", 3.66, 0.0037),
        ("rt_duroid_5880", 2.20, 0.0009),
    ])
    def test_laminates_match_the_data_sheet_at_10_ghz(self, name, design_dk, loss_tangent):
        from rfx import Simulation
        spec = Simulation(freq_max=10e9, domain=(0.01, 0.01, 0.01))._resolve_material(name)
        omega_eps0 = 2 * math.pi * 10e9 * 8.8541878128e-12
        assert spec.eps_r == pytest.approx(design_dk, rel=1e-6)
        assert spec.sigma / (omega_eps0 * spec.eps_r) == pytest.approx(loss_tangent, rel=1e-6)

    def test_pcb_aliases_resolve(self):
        from rfx.pcb import resolve_pcb_material
        from rfx import MATERIAL_LIBRARY
        assert resolve_pcb_material("ro4350b") == "rogers4350b"
        assert resolve_pcb_material("rt5880") == "rt_duroid_5880"
        assert resolve_pcb_material("duroid5880") == "rt_duroid_5880"
        assert resolve_pcb_material("ro4350b") in MATERIAL_LIBRARY
        assert resolve_pcb_material("rt5880") in MATERIAL_LIBRARY


class TestSynthesisRobustness:
    def test_width_falls_as_impedance_rises_across_wh_two(self):
        """Regression for #3874: width must fall as the target impedance rises, including across w/h = 2."""
        h = 1.0e-3
        targets = [88.7 + 0.05 * i for i in range(11)]
        widths = [microstrip_width(z0, h, 1.0) for z0 in targets]
        assert all(later < earlier for earlier, later in zip(widths, widths[1:]))
        assert widths[0] / h == pytest.approx(2.02465, rel=1e-4)
        for z0, w in zip(targets, widths):
            z0_back, _ = microstrip_impedance(w, h, 1.0)
            assert z0_back == pytest.approx(z0, rel=1e-9)

    def test_high_z_high_eps_no_crash_and_warns(self):
        with pytest.warns(UserWarning, match="validated range"):
            w = microstrip_width(200.0, 1.6e-3, 9.8)
        assert math.isfinite(w) and w > 0.0


class TestOpenStub:
    """openEMS and rfx solve the 12 mm stub of the notch-filter benchmark to 3.6744 and 3.6722 GHz."""

    BENCHMARK = dict(length=12e-3, width=0.6e-3, height=0.254e-3, eps_r=3.66, through_width=0.6e-3)
    THICK = dict(length=6.4e-3, width=5.568e-3, height=3.2e-3, eps_r=3.55, through_width=5.568e-3)

    def test_benchmark_notch(self):
        notch, = open_stub_resonances(**self.BENCHMARK)
        assert notch.frequency == pytest.approx(3.6733e9, rel=0.002)

    def test_thick_board_notch(self):
        """rfx solves 5.33 to 5.38 GHz. Without the open end or the junction the estimate is 5 to 26 % higher."""
        notch, = open_stub_resonances(**self.THICK)
        assert notch.frequency == pytest.approx(5.355e9, rel=0.02)

    @pytest.mark.parametrize("u", [0.5, 1.0, 2.4, 6.0])
    @pytest.mark.parametrize("eps_r", [2.2, 3.66, 10.2])
    def test_open_end_agrees_with_hammerstads_later_formula(self, u, eps_r):
        """Qucs technical documentation, eq. 11.191. The two published fits differ by up to 8 % here."""
        later = 0.102 * (u + 0.106) / (u + 0.264) * (1.166 + (eps_r + 1) / eps_r * (0.9 + math.log(u + 2.475)))
        assert microstrip_open_end_extension(u * 1e-3, 1e-3, eps_r) == pytest.approx(later * 1e-3, rel=0.09)

    def test_junction_of_equal_strips(self):
        """Equal impedances leave d = D (0.45 - 0.7 exp(-1.6) - 0.25 (f / f_p)**2) in Hammerstad's junction."""
        notch, = open_stub_resonances(**self.THICK)
        z0, eps_eff = microstrip_impedance(5.568e-3, 3.2e-3, 3.55)
        plate = 376.7303 * 3.2e-3 / (z0 * eps_eff ** 0.5)
        plane = plate * (0.45 - 0.7 * 0.2018965 - 0.25 * (notch.frequency * 2.5e-6 * 3.2e-3 / z0) ** 2)
        assert notch.junction == pytest.approx(5.568e-3 / 2 - plane, rel=1e-3)
        assert notch.junction > 0.5e-3

    def test_next_notch_is_an_odd_multiple_lowered_by_dispersion(self):
        first, third = open_stub_resonances(**self.BENCHMARK, count=2)
        assert (first.order, third.order) == (1, 3)
        assert third.eps_eff > first.eps_eff
        assert 2.8 * first.frequency < third.frequency < 3 * first.frequency

    @pytest.mark.parametrize("change, match", [
        ({"length": 0.0}, "length must be positive"), ({"through_width": 0.0}, "through_width must be positive"),
        ({"height": 0.0}, "height must be positive"), ({"count": 0}, "count must be at least 1"),
        ({"eps_r": 80.0}, "eps_r = 80 is outside 1 to 20"),
        ({"width": 2e-6}, "width / height = 0.007874 is outside"),
        ({"through_width": 2e-6}, "through_width / height = 0.007874 is outside"),
        ({"width": 25.4e-3}, "no longer a stub"), ({**THICK, "count": 2}, "order 3 at .* first higher mode"),
        ({"length": 1e-3, "width": 1.6e-3, "through_width": 0.32e-3, "height": 3.2e-3, "eps_r": 1.0},
         "Run the structure instead"),
    ])
    def test_inputs_without_a_basis_are_refused(self, change, match):
        with pytest.raises(ValueError, match=match):
            open_stub_resonances(**{**self.BENCHMARK, **change})

    @pytest.mark.parametrize("width, eps_r", [(5e-6, 3.0), (1e-3, 60.0)])
    def test_open_end_outside_its_range_is_refused(self, width, eps_r):
        with pytest.raises(ValueError, match="open-end formula"):
            microstrip_open_end_extension(width, 1e-3, eps_r)
