"""A port refuses a line that is not the same from the port to the plane its waves are carried over.

#3754: a resistor before the first microstrip probe. #3746: a sample before or between the planes of a wire port.
What changes no field between the two, such as a sheet on a metal wall, is no part of the line.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.errors import RfxRefusal
from rfx.materials.debye import DebyePole
from rfx.materials.lorentz import LorentzPole, LorentzPoleMap

H = 1e-3
BAND = np.array([3e9, 4e9, 5e9])


def board(direction="+x"):
    """A strip 2 mm wide on 1 mm of eps 4 with a port at each end; the first probe stands 5 mm from its feed."""
    along = "xy".index(direction[1])
    turn = (lambda p: p) if along == 0 else (lambda p: (p[1], p[0], p[2]))
    absorbing = Boundary(lo="cpml", hi="cpml")
    sim = Simulation(freq_max=10e9, domain=turn((.044, .012, .005)), dx=H / 2, cpml_layers=8, snap="declared",
                     boundary=BoundarySpec(x=absorbing, y=absorbing, z=Boundary(lo="pec", hi="cpml")))
    sim.add_material("board", eps_r=4.)
    sim.add(Box((0, 0, 0), turn((.044, .012, H))), material="board")
    sim.add(Box(turn((.004, .005, H)), turn((.040, .007, H))), material="pec")
    for x, way in ((.004, "+"), (.040, "-")):
        sim.add_msl_port(turn((x, .006, 0.)), width=.002, height=H, direction=way + direction[1], eps_r_sub=4.,
                         name=way, n_probe_offset=10, n_probe_spacing=2)
    return sim, turn


def wire_line(*, height=.006, strip=.003, fed_from="below", y="pec", middle=.005, base=0.):
    """A strip in a metal channel of 10 x 6 mm with a wire port at each end, planes 10 and 20 mm before each."""
    sim = Simulation(freq_max=6e9, domain=(.066, .010, height), dx=H, snap="declared", cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y=y, z="pec"))
    sim.add(Box((.006, middle - .002, strip), (.060, middle + .002, strip)), material="pec")
    low, high = (base, strip) if fed_from == "below" else (strip, height)
    for x, way in ((.007, "-x"), (.059, "+x")):
        sim.add_port((x, middle, low), "ez", extent=high - low, direction=way, impedance=75., reference_plane_cells=10,
                     waveform=GaussianPulse(f0=4e9, bandwidth=.85))
    return sim


def planes(sim):
    """The planes that the first wire port of ``sim`` is read on."""
    kept = []
    from rfx.probes import refplane
    build = refplane.build_wire_refplane_specs
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(refplane, "build_wire_refplane_specs", lambda **asked: kept.append(build(**asked)) or kept[-1])
        solve_wires(sim)
    return kept[0]


def extents(spec):
    """``(y0, y1, z0, z1, sign)``: the end nodes of the conductor that the current is read around."""
    return spec.u_lo_leg + 1, spec.u_hi_leg, spec.v_lo_leg + 1, spec.v_hi_leg, spec.current_sign


def solve_board(sim):
    return sim.compute_msl_s_matrix(freqs=BAND, n_steps=8)


def solve_wires(sim):
    return sim.run(n_steps=600, compute_s_params=True, s_param_freqs=BAND)


@pytest.mark.parametrize("direction", ["+x", "+y"])
@pytest.mark.parametrize("part,names", [
    ("resistor", ["'+'", "add_lumped_rlc #0 at", "n_probe_offset"]),
    ("resistor at the first probe of the other port", ["'-'", "add_lumped_rlc #0 at"]),
    ("sample", ["'+'", "permittivity 9 against 4", "= 6 to 7 mm"]),
    ("lossy patch", ["conductivity in S/m 2 against 0"]),
    ("magnetic cover", ["permeability 3 against 1"]),
    ("stub", ["metal that differs from the metal at the plane"])])
def test_a_part_before_the_first_microstrip_probe_is_refused_by_name(direction, part, names):
    sim, turn = board(direction)
    if part.startswith("resistor"):
        sim.add_lumped_rlc(turn((.007 if part == "resistor" else .035, .006, 0.)), "ez", R=50., topology="parallel")
    elif part == "stub":
        sim.add(Box(turn((.006, .007, H)), turn((.007, .010, H))), material="pec")
    else:
        sim.add_material("part", **{"sample": dict(eps_r=9.), "lossy patch": dict(eps_r=4., sigma=2.),
                                    "magnetic cover": dict(mu_r=3.)}[part])
        low = H if part == "magnetic cover" else 0.
        sim.add(Box(turn((.006, 0., low)), turn((.007, .012, low + H))), material="part")
    with pytest.raises(RfxRefusal) as refusal:
        solve_board(sim)
    for name in names:
        assert name in str(refusal.value)


@pytest.mark.parametrize("change", ["plain", "resistor beyond the probe", "sample beyond the probe",
                                    "resistor on another strip", "cover along the whole line"])
def test_a_line_uniform_up_to_the_first_probe_is_solved(change):
    sim, _ = board()
    if change == "resistor beyond the probe":
        sim.add_lumped_rlc((.016, .006, 0.), "ez", R=50., topology="parallel")
    elif change == "resistor on another strip":
        sim.add_lumped_rlc((.007, .010, 0.), "ez", R=50., topology="parallel")
    elif change != "plain":
        sim.add_material("part", eps_r=9.)
        whole = change.startswith("cover")
        sim.add(Box((0. if whole else .015, 0., H if whole else 0.), (.044 if whole else .020, .012, 2 * H if whole else H)),
                material="part")
    assert np.asarray(solve_board(sim).S).shape == (2, 2, 3)


@pytest.mark.parametrize("part,name", [
    ("sample", "permittivity 2 against 1 just before the plane, x = 10 to 14 mm"),
    ("sample between the planes", "permeability 2 against 1 just before the plane, x = 20 to 24 mm"),
    ("capacitor", "add_lumped_rlc #0 at (12, 5, 0) mm"),
    ("poles", "a dispersive medium that differs from the one at the plane, x = 10 to 14 mm"),
    ("post", "metal that differs")])
def test_a_part_before_the_planes_of_a_wire_port_is_refused_by_name(part, name):
    sim = wire_line()
    if part == "capacitor":
        sim.add_lumped_rlc((.012, .005, 0.), "ez", C=1e-13, topology="parallel")
    elif part == "post":
        sim.add(Box((.012, .005, 0.), (.013, .006, .003)), material="pec")
    else:
        sim.add_material("part", **(dict(debye_poles=[DebyePole(delta_eps=1., tau=1e-11)]) if part == "poles"
                                    else dict(eps_r=2., mu_r=2.)))
        start = .020 if part.endswith("planes") else .010
        sim.add(Box((start, 0., 0.), (start + .004, .010, .006)), material="part")
    with pytest.raises(RfxRefusal) as refusal:
        solve_wires(sim)
    assert name in str(refusal.value) and "reference_plane_cells" in str(refusal.value)


DEBYE = DebyePole(1., 2e-11)
LORENTZ = LorentzPole(2e10, 1e6, 9e20)


def covered(first, rest):
    """A cover over the whole strip whose first 3 mm are declared with the poles ``first``, the rest with ``rest``."""
    sim, _ = board()
    for name, declared, low, high in (("first", first, 0., .007), ("rest", rest, .007, .044)):
        debye = [pole for pole in declared if isinstance(pole, DebyePole)]
        sim.add_material(name, eps_r=3., debye_poles=debye,
                         lorentz_poles=[pole for pole in declared if not isinstance(pole, DebyePole)])
        sim.add(Box((low, 0., H), (high, .012, 2 * H)), material=name)
    return sim


@pytest.mark.parametrize("first,rest", [
    ([DebyePole(.25, 2e-11), DebyePole(.75, 2e-11)], [DEBYE]),
    ([DebyePole(1., jnp.float32(2e-11))], [DEBYE]),
    ([LorentzPole(2e10, 1e6, 1.8e20), LorentzPole(2e10, 1e6, 7.2e20)], [LORENTZ]),
    ([LorentzPoleMap(2e10, 1e6, 9e20)], [LorentzPoleMap(2e10, 1e6, 9e20)]),
    ([LorentzPoleMap(2e10, 1e6, 9e20)], [LORENTZ]),
    ([DebyePole(1., 2e-11), DebyePole(-1., 2e-11)], []),
    ([LorentzPole(2e10, 1e6, 1e20), LorentzPole(2e10, 1e6, -1e20)], [])])
def test_one_medium_declared_with_other_poles_is_solved(first, rest):
    assert np.asarray(solve_board(covered(first, rest)).S).shape == (2, 2, 3)


@pytest.mark.parametrize("transform", ["jit", "grad", "vmap"])
def test_a_traced_split_of_a_pole_is_one_medium(transform):
    def reading(share):
        split = [LorentzPole(2e10, 1e6, part * 9e20) for part in (share, 1. - share)]
        return jnp.sum(jnp.abs(covered(split, [LORENTZ]).compute_msl_s_matrix(freqs=BAND, n_steps=64).S) ** 2)

    call = {"jit": jax.jit(reading), "grad": jax.grad(reading), "vmap": lambda x: jax.vmap(reading)(x[None])}[transform]
    assert np.isfinite(call(jnp.float32(.3))).all()


@pytest.mark.parametrize("first,rest", [
    ([DEBYE], []), ([LORENTZ], []), ([LorentzPoleMap(2e10, 1e6, 9e20)], []),
    ([DEBYE, LorentzPole(1e10, 0., 0.)], [LorentzPole(1e10, 0., 0.)]),
    ([DebyePole(3., 2e-12)], [DebyePole(1., 2e-11), DebyePole(-1., 2e-11)]),
    ([DebyePole(.8, 2e-11)], [DEBYE]), ([DebyePole(1., 3e-11)], [DEBYE]), ([DEBYE], [LORENTZ]),
    ([LorentzPole(2e10, 1e6, 8e20)], [LORENTZ]), ([LorentzPoleMap(2.2e10, 1e6, 9e20)], [LORENTZ]),
    ([LorentzPole(2e10, 1.1e6, 9e20)], [LORENTZ]), ([DEBYE, LorentzPole(2.5e10, 1e5, 3e15)], [DEBYE]),
    ([DebyePole(1., 1e-21)], [DebyePole(4., 1e-21)]),
    ([DebyePole(2.394, 5.586e-12), DebyePole(5., 9.309e-11), DebyePole(.413, 7.448e-9)],
     [DebyePole(.414, 3.724e-13), DebyePole(5.531, 2.793e-11), DebyePole(1.778, 5.586e-10)])])
def test_a_medium_with_other_poles_than_at_the_plane_is_refused(first, rest):
    with pytest.raises(RfxRefusal, match="a dispersive medium that differs from the one at the plane"):
        solve_board(covered(first, rest))


@pytest.mark.parametrize("transform", ["grad", "vmap", "jit"])
def test_a_traced_permittivity_is_judged_as_well(transform):
    """A patch under one edge of the strip, before the first probe and beyond it."""
    def reading(value, x):
        sim, _ = board()
        sim.add_material("part", eps_r=value)
        sim.add(Box((x, .008, 0.), (x + H, .010, H)), material="part")
        return jnp.sum(jnp.abs(sim.compute_msl_s_matrix(freqs=BAND, n_steps=64).S) ** 2)

    call = {"grad": lambda x: jax.grad(reading)(9., x), "jit": lambda x: jax.jit(lambda v: reading(v, x))(9.),
            "vmap": lambda x: jax.vmap(lambda v: reading(v, x))(jnp.array([4., 9.]))}[transform]
    refused = "permittivity 9 against 4 just before the plane, x = 6 to 7 mm"
    with pytest.raises(Exception, match=refused):
        jax.block_until_ready(call(.006))
        jax.effects_barrier()
    assert np.isfinite(call(.016)).all()


def test_a_port_or_a_feed_on_the_line_is_refused_by_name():
    sim, turn = board()
    sim.add_port((.007, .006, 0.), "ez", extent=H, impedance=50., excite=False)
    with pytest.raises(RfxRefusal, match=r"'\+' .*add_port #0 at \(7, 6, 0\) mm"):
        sim.compute_mixed_s_matrix(freqs=BAND, n_steps=8)
    sim, turn = board()
    sim.add_msl_port((.0065, .006, 0.), width=.002, height=H, direction="+x", eps_r_sub=4., name="second",
                     n_probe_offset=10, n_probe_spacing=2)
    with pytest.raises(RfxRefusal, match="'\\+' .*the feed of the microstrip port 'second'"):
        solve_board(sim)


@pytest.mark.parametrize("part,name", [("film", "conductivity in S/m"), ("sheet", "sheet conductivity in S/m")])
def test_a_part_that_owns_no_cell_value_is_refused_by_name(part, name):
    sim, _ = board()
    extra = {} if part == "film" else dict(surface_impedance_f0=4e9)
    sim.add_thin_conductor(Box((.006, .007, H), (.0075, .010, H)), sigma_bulk=1e4 if part == "film" else 5.8e7,
                           thickness=35e-6, **extra)
    with pytest.raises(RfxRefusal, match=name):
        solve_board(sim)


@pytest.mark.parametrize("place", ["on the bottom wall", "on the side wall", "inside a block on the wall"])
def test_metal_on_a_metal_wall_is_no_part_of_the_line(place):
    sim = wire_line(base=.001 if place.startswith("inside") else 0.)
    if place == "on the bottom wall":
        sim.add(Box((.011, .001, 0.), (.014, .009, 0.)), material="pec")
    elif place == "on the side wall":
        sim.add(Box((.011, 0., .001), (.014, 0., .005)), material="pec")
    else:
        sim.add_material("part", eps_r=5.)
        sim.add(Box((.011, 0., 0.), (.014, .010, .001)), material="part")
        sim.add(Box((.006, 0., 0.), (.060, .010, .001)), material="pec")
    assert np.all(np.isfinite(np.asarray(solve_wires(sim).s_params)))


@pytest.mark.parametrize("fed_from", ["below", "above"])
@pytest.mark.parametrize("low,high,seen", [(0., .002, True), (.004, .006, True), (.010, .012, False)])
def test_the_span_of_a_wire_line_holds_the_same_parts_from_either_side(fed_from, low, high, seen):
    """The strip stands 3 mm from its return, and its field is followed 6 mm beyond the strip."""
    flip = (lambda a, b: (a, b)) if fed_from == "below" else (lambda a, b: (.018 - b, .018 - a))
    sim = wire_line(height=.018, strip=flip(.003, .003)[0], fed_from=fed_from)
    sim.add_material("part", eps_r=3.)
    a, b = flip(low, high)
    sim.add(Box((.011, 0., a), (.014, .010, b)), material="part")
    if seen:
        with pytest.raises(RfxRefusal, match="permittivity 3 against 1"):
            solve_wires(sim)
    else:
        assert solve_wires(sim).s_params is not None


@pytest.mark.parametrize("y,seen", [(.003, True), (.009, True), (.0025, False), (.0095, False)])
def test_the_span_of_a_strip_ends_two_heights_from_either_edge(y, seen):
    """The strip fills y = 5 to 7 mm over 1 mm of board; a narrow fin stands beside it, just within or beyond."""
    sim, _ = board()
    sim.add(Box((.006, y, 2 * H), (.007, y, 3 * H)), material="pec")
    if seen:
        with pytest.raises(RfxRefusal, match="metal that differs"):
            solve_board(sim)
    else:
        assert np.asarray(solve_board(sim).S).shape == (2, 2, 3)


def test_the_signal_conductor_is_the_one_apart_from_the_walls():
    """A strip over a ridge that is narrower than the strip and stands on the wall."""
    plain = extents(planes(wire_line())[0])
    assert plain == (3, 7, 3, 3, 1)
    sim = wire_line(height=.008, strip=.004, base=.001)
    sim.add(Box((.006, .004, 0.), (.060, .006, .001)), material="pec")
    assert extents(planes(sim)[0]) == (3, 7, 4, 4, 1)


def test_a_sheet_one_cell_above_the_strip_is_another_conductor():
    sim = wire_line(height=.010)
    sim.add(Box((.006, .001, .004), (.060, .009, .004)), material="pec")
    assert extents(planes(sim)[0]) == (3, 7, 3, 3, 1)


def test_a_strip_reads_the_same_across_a_periodic_channel():
    """Moving the strip along the periodic axis changes nothing; on the seam it is refused by name."""
    first, moved = (np.asarray(solve_periodic(middle)) for middle in (.005, .003))
    np.testing.assert_allclose(moved, first, atol=1e-4)
    with pytest.raises(ValueError, match="seam of a periodic axis"):
        solve_periodic(.001)


def solve_periodic(middle):
    sim = wire_line(y="periodic", middle=middle)
    return solve_wires(sim).s_params


def _partitioned_board(y, periodic):
    sim = Simulation(freq_max=10e9, domain=(.042, .020, .008), dx=H, snap="declared",
                     boundary=BoundarySpec(x="pec", y="periodic" if periodic else "pec", z="pec"))
    sim.add_material("board", eps_r=4.)
    sim.add(Box((0., 0., 0.), (.042, .020, .002)), material="board")
    sim.add(Box((.004, y - .002, .002), (.038, y + .002, .002)), material="pec")
    for x, way in ((.004, "+x"), (.038, "-x")):
        sim.add_msl_port((x, y, 0.), width=.004, height=.002, direction=way, eps_r_sub=4.,
                         name=way, n_probe_offset=10, n_probe_spacing=2)
    return sim


def test_a_periodic_fin_is_inside_the_span_on_either_side_of_the_seam():
    for y, fin in ((.004, .019), (.010, .005)):
        sim = _partitioned_board(y, True)
        sim.add(Box((.006, fin, 0.), (.012, fin, .007)), material="pec")
        with pytest.raises(RfxRefusal, match="metal that differs"):
            solve_board(sim)


def test_only_the_part_on_the_feed_side_of_a_complete_wall_is_named():
    sim = _partitioned_board(.006, False)
    sim.add(Box((0., .010, 0.), (.042, .010, .008)), material="pec")
    sim.add_material("load", eps_r=9.)
    sim.add(Box((.006, .011, 0.), (.012, .013, .005)), material="load")
    for y in (.011, .006):
        sim.add_lumped_rlc((.007, y, 0.), "ez", R=50., topology="parallel")
    with pytest.raises(RfxRefusal, match="add_lumped_rlc #1") as refusal:
        solve_board(sim)
    assert "#0" not in str(refusal.value) and "permittivity" not in str(refusal.value)


def test_opposite_traced_strengths_cancel_before_the_span_check():
    def reading(a):
        sim = covered([DebyePole(a, 2e-11), DebyePole(-a, 2e-11)], [])
        return jnp.real(sim.compute_msl_s_matrix(freqs=BAND, n_steps=64).S[1, 0, 1])

    assert jax.grad(reading)(jnp.float32(1.)) == 0


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (0, 2, 1, 3), (3, 1, 0, 2)])
def test_poles_that_cancel_hold_none_in_any_order_or_precision(order):
    """Four strengths at one relaxation time add up to nothing; a residue of a thousandth is a pole."""
    from rfx.measurement.port_span import cell_pole_rows, other_poles

    here = np.arange(3)[:, None], np.zeros((1, 1), int), np.zeros((1, 1), int)
    first = np.arange(3).reshape(3, 1, 1) < 2

    def held(a, residue=0.):
        strengths = (a, .4*a, -a, -.4*a + residue)
        poles = [DebyePole(delta_eps=strengths[n], tau=2e-11) for n in order]
        return other_poles(cell_pole_rows((poles, [first]*4), None, 1e-12), here, -1)[:2]

    for compiled in (lambda f: f, jax.jit):
        for a in (1., np.float32(1.), jnp.float32(1.), jnp.float32(7.3)):
            assert not np.any(compiled(held)(a))
            assert np.all(compiled(lambda v: held(v, .001))(a))
