"""A closed TF/SF box refuses content outside its total-field box.

The scattered-field margin and the CPML carry no incident wave, so an
object there is never lit; it is refused before the first step on both
entries and in both declaration orders. Scene: 60 mm cube at 2 mm,
CPML 4, margin 4, so the box is x 8..30 and the vacuum band x 7, 8, 30, 31.
"""
import pytest

from rfx import Box, Simulation
from rfx.errors import RfxRefusal
from rfx.sources.tfsf_discrete_plane_wave import box_bounds

DX = 0.002
MARGIN = 4
OUTSIDE = "closed_box TFSF requires vacuum outside the total-field box"
BAND = "closed_box TFSF requires vacuum on and adjacent to all six faces"


def simulation():
    return Simulation(freq_max=10e9, domain=(.06, .06, .06), dx=DX, cpml_layers=4, boundary="cpml")


GRID = simulation()._build_grid()
CFG = box_bounds(GRID.shape, GRID.cpml_layers, MARGIN)
MID = (CFG.y_lo + CFG.y_hi) // 2


def node(axis, i):
    return float(GRID.node_of(axis, int(i)))


def slab(i0, i1):
    return Box((node("x", i0) + .1 * DX, node("y", MID - 2) + .1 * DX, node("z", MID - 2) + .1 * DX),
               (node("x", i1) + .4 * DX, node("y", MID + 2) + .4 * DX, node("z", MID + 2) + .4 * DX))


def scene(content, *, source_first=True):
    sim = simulation()
    if source_first:
        sim.add_tfsf_source(f0=5e9, margin=MARGIN, closed_box=True)
    content(sim)
    if not source_first:
        sim.add_tfsf_source(f0=5e9, margin=MARGIN, closed_box=True)
    return sim


def dielectric(i0, i1):
    def add(sim):
        sim.add_material("d", eps_r=4.0)
        sim.add(slab(i0, i1), material="d")
    return add


def rlc(i):
    def add(sim):
        sim.add_lumped_rlc((node("x", i), node("y", MID), node("z", MID)), "ez", R=50.)
    return add


def step(sim, entry):
    if entry == "run":
        return sim.run(n_steps=2)
    return sim.forward(n_steps=2, checkpoint=False)


def test_scene_realizes_the_declared_box():
    assert (CFG.x_lo, CFG.x_hi) == (8, 30)
    assert GRID.cpml_layers == 4


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("source_first", [True, False], ids=["source-first", "geometry-first"])
def test_dielectric_in_low_margin_is_refused(entry, source_first):
    with pytest.raises(RfxRefusal, match=f"{OUTSIDE}.*x<{CFG.x_lo - 1}: permittivity"):
        step(scene(dielectric(GRID.cpml_layers + 1, CFG.x_lo - 2), source_first=source_first), entry)


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_dielectric_in_high_margin_is_refused(entry):
    with pytest.raises(RfxRefusal, match=f"{OUTSIDE}.*x>{CFG.x_hi + 1}: permittivity"):
        step(scene(dielectric(CFG.x_hi + 2, CFG.x_hi + 3)), entry)


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_lumped_rlc_in_margin_is_refused(entry):
    with pytest.raises(RfxRefusal, match=f"{OUTSIDE}.*x<{CFG.x_lo - 1}"):
        step(scene(rlc(CFG.x_lo - 3)), entry)


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_content_inside_the_box_is_admitted(entry):
    step(scene(dielectric(CFG.x_lo + 3, CFG.x_lo + 4)), entry)
    step(scene(rlc(CFG.x_lo + 3)), entry)


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_content_across_the_band_keeps_the_plane_message(entry):
    with pytest.raises(RfxRefusal, match=f"{BAND}; non-vacuum material found at x={CFG.x_lo - 1}"):
        step(scene(dielectric(CFG.x_lo - 2, CFG.x_lo + 1)), entry)
