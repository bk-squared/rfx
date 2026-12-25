from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rfx.api import Simulation

from rfx.boundaries.spec import Boundary, BoundarySpec

from rfx.geometry.csg import Box

C0 = 299_792_458.0

@dataclass(frozen=True)
class SubstrateSpec:
    name: str
    eps_r: float
    h_sub_m: float
    z0_target_ohm: float = 50.0

@dataclass(frozen=True)
class BandSpec:
    name: str
    freq_lo_hz: float
    freq_hi_hz: float
    n_freqs: int = 21

    @property
    def freq_max_hz(self) -> float:
        return self.freq_hi_hz

    @property
    def f0_hz(self) -> float:
        return 0.5 * (self.freq_lo_hz + self.freq_hi_hz)

SUBSTRATES = {
    "ro4003c": SubstrateSpec("RO4003C", eps_r=3.38, h_sub_m=0.787e-3),
    "teflon": SubstrateSpec("Teflon", eps_r=2.20, h_sub_m=0.508e-3),
}

BANDS = {
    "low": BandSpec("low", freq_lo_hz=2e9, freq_hi_hz=10e9, n_freqs=21),
    "high": BandSpec("high", freq_lo_hz=10e9, freq_hi_hz=20e9, n_freqs=21),
}

GEOMETRIES = ("thru", "open_stub")

DX_RESOLUTIONS = ("sub4", "sub6")

def _hammerstad_jensen_width(z0_target: float, eps_r: float, h: float) -> float:
    """Hammerstad-Jensen closed form for trace width given target Z0.

    Inverts the standard MSL Z0(W/h) curve. Validity: 0.1 <= W/h <= 20.
    """
    eta0 = 376.73
    A = (z0_target / 60.0) * np.sqrt((eps_r + 1) / 2.0) + (eps_r - 1) / (eps_r + 1) * (
        0.23 + 0.11 / eps_r
    )
    B = eta0 * np.pi / (2.0 * z0_target * np.sqrt(eps_r))

    w_over_h_low = 8 * np.exp(A) / (np.exp(2 * A) - 2)
    w_over_h_high = (2 / np.pi) * (
        B - 1 - np.log(2 * B - 1)
        + (eps_r - 1) / (2 * eps_r) * (np.log(B - 1) + 0.39 - 0.61 / eps_r)
    )
    w_over_h = w_over_h_low if w_over_h_low < 2 else w_over_h_high
    return float(w_over_h * h)

def _eps_eff_quasitem(w: float, h: float, eps_r: float) -> float:
    """Hammerstad-Jensen quasi-TEM effective permittivity."""
    u = w / h
    return float(
        (eps_r + 1) / 2.0
        + (eps_r - 1) / 2.0 * (1.0 + 12.0 / u) ** -0.5
    )

def _lambda_g_min_m(eps_eff: float, freq_max_hz: float) -> float:
    return C0 / (freq_max_hz * np.sqrt(eps_eff))

@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    substrate_key: str
    band_key: str
    geometry: str
    dx_resolution: str

    @property
    def cells_per_h_sub(self) -> int:
        return {"sub4": 4, "sub6": 6}[self.dx_resolution]

def enumerate_cases() -> list[CaseSpec]:
    """16-case grid: 2 substrates × 2 bands × 2 geom × 2 dx."""
    cases: list[CaseSpec] = []
    for sk in ("ro4003c", "teflon"):
        for bk in ("low", "high"):
            for geom in GEOMETRIES:
                for dxr in DX_RESOLUTIONS:
                    cid = f"{sk}-{bk}-{geom}-{dxr}"
                    cases.append(CaseSpec(cid, sk, bk, geom, dxr))
    return cases

def case_geometry_params(case: CaseSpec) -> dict:
    """Resolve all derived geometry/mesh params for a case.

    dx is set to ``h_sub / cells_per_h_sub`` so the substrate-air
    interface lands cleanly on a Yee face (avoids ``compute_msl_s_matrix``'s
    mixed-cell danger zone in [0.10, 0.40] fractional part of h_sub/dx).
    A sanity check then verifies dx also satisfies the wavelength
    criterion ``dx <= lambda_g_min / 20`` over the band.
    """
    sub = SUBSTRATES[case.substrate_key]
    band = BANDS[case.band_key]
    w_m = _hammerstad_jensen_width(sub.z0_target_ohm, sub.eps_r, sub.h_sub_m)
    eps_eff = _eps_eff_quasitem(w_m, sub.h_sub_m, sub.eps_r)
    lg_min = _lambda_g_min_m(eps_eff, band.freq_hi_hz)

    dx = sub.h_sub_m / float(case.cells_per_h_sub)
    if dx > lg_min / 20.0:
        raise RuntimeError(
            f"{case.case_id}: h_sub/{case.cells_per_h_sub} dx={dx*1e6:.0f}um "
            f"violates dx <= lambda_g_min/20 = {lg_min/20*1e6:.0f}um. "
            "Reduce band or increase cells_per_h_sub."
        )


    if case.geometry == "thru":
        trace_len_m = 4.0 * lg_min
    else:
        trace_len_m = 4.0 * lg_min

    air_top_m = 6.0 * sub.h_sub_m
    cpml_layers = 8





    port_margin = max(
        (cpml_layers + 4) * dx,
        cpml_layers * dx + 2.2 * sub.h_sub_m,
    )

    domain_x_m = trace_len_m + 2.0 * port_margin
    domain_y_m = 12.0 * w_m + 2.0 * (cpml_layers + 4) * dx
    domain_z_m = sub.h_sub_m + air_top_m + 2.0 * (cpml_layers + 4) * dx
    return dict(
        substrate=sub,
        band=band,
        w_m=w_m,
        eps_eff=eps_eff,
        lg_min=lg_min,
        dx=dx,
        trace_len_m=trace_len_m,
        domain_x_m=domain_x_m,
        domain_y_m=domain_y_m,
        domain_z_m=domain_z_m,
        cpml_layers=cpml_layers,
        port_margin=port_margin,
    )

def build_simulation(case: CaseSpec, geo: dict, *, snap: str | None = None) -> Simulation:
    """Build a Simulation for the case. PEC ground at z=0, substrate above,
    trace strip at z=h_sub, MSL port at each end."""
    sub: SubstrateSpec = geo["substrate"]
    band: BandSpec = geo["band"]

    sim = Simulation(
        freq_max=band.freq_hi_hz,
        domain=(geo["domain_x_m"], geo["domain_y_m"], geo["domain_z_m"]),
        dx=geo["dx"],
        boundary=BoundarySpec(
            x=Boundary(lo="cpml", hi="cpml"),
            y=Boundary(lo="cpml", hi="cpml"),
            z=Boundary(lo="pec", hi="cpml"),
        ),
        cpml_layers=geo["cpml_layers"],
        **({"snap": snap} if snap is not None else {}),
    )

    sim.add_material(f"sub_{sub.name.lower()}", eps_r=sub.eps_r, sigma=0.0)

    z_ground = 0.0
    z_sub_top = z_ground + sub.h_sub_m
    sim.add(
        Box((0.0, 0.0, z_ground), (geo["domain_x_m"], geo["domain_y_m"], z_sub_top)),
        material=f"sub_{sub.name.lower()}",
    )



    from rfx.preflight.line_stub import open_end_extension
    stub_m = geo["port_margin"] + open_end_extension(geo["w_m"], sub.h_sub_m, geo["eps_eff"])
    fq = C0 / (4 * stub_m * np.sqrt(geo["eps_eff"]))
    first_order = max(1, 2 * int(np.ceil((band.freq_lo_hz / 1.5 / fq - 1) / 2)) + 1)
    trim = geo["port_margin"] if first_order * fq <= 1.5 * band.freq_hi_hz else 0.0

    y_centre = geo["domain_y_m"] / 2.0
    w = geo["w_m"]
    sim.add(
        Box(
            (trim, y_centre - w / 2, z_sub_top),
            (geo["domain_x_m"] - trim, y_centre + w / 2, z_sub_top + geo["dx"]),
        ),
        material="pec",
    )


    if case.geometry == "open_stub":
        stub_x_centre = geo["domain_x_m"] / 2.0
        lg_centre = C0 / (band.f0_hz * np.sqrt(geo["eps_eff"]))
        stub_len_m = lg_centre / 4.0
        stub_w = w
        sim.add(
            Box(
                (stub_x_centre - stub_w / 2, y_centre + w / 2, z_sub_top),
                (
                    stub_x_centre + stub_w / 2,
                    y_centre + w / 2 + stub_len_m,
                    z_sub_top + geo["dx"],
                ),
            ),
            material="pec",
        )



    port_margin = geo["port_margin"]
    sim.add_msl_port(
        position=(port_margin, y_centre, z_ground),
        width=w,
        height=sub.h_sub_m,
        direction="+x",
        impedance=sub.z0_target_ohm,
    )
    sim.add_msl_port(
        position=(geo["domain_x_m"] - port_margin, y_centre, z_ground),
        width=w,
        height=sub.h_sub_m,
        direction="-x",
        impedance=sub.z0_target_ohm,
    )
    return sim
