"""A port refuses a line that is not the same from the port to the plane its waves are carried over.

#3754: a resistor before the first microstrip probe. #3746: a sample before or between the planes of a wire port.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.errors import RfxRefusal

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


def wire_line():
    """A strip in a metal channel of 10 x 6 mm with a wire port at each end, planes 10 and 20 mm before each."""
    sim = Simulation(freq_max=6e9, domain=(.066, .010, .006), dx=H, snap="declared", cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y="pec", z="pec"))
    sim.add(Box((.006, .003, .003), (.060, .007, .003)), material="pec")
    for x, way in ((.007, "-x"), (.059, "+x")):
        sim.add_port((x, .005, 0.), "ez", extent=.003, direction=way, impedance=75., reference_plane_cells=10,
                     waveform=GaussianPulse(f0=4e9, bandwidth=.85))
    return sim


def solve_board(sim):
    return sim.compute_msl_s_matrix(freqs=BAND, n_steps=8)


def solve_wires(sim):
    return sim.run(n_steps=8, compute_s_params=True, s_param_freqs=BAND)


@pytest.mark.parametrize("direction", ["+x", "+y"])
@pytest.mark.parametrize("part,names", [
    ("resistor", ["'+'", "add_lumped_rlc #0 at", "n_probe_offset"]),
    ("resistor at the first probe of the other port", ["'-'", "add_lumped_rlc #0 at"]),
    ("sample", ["'+'", "permittivity 9 against 4", "= 6 to 7 mm"]),
    ("lossy patch", ["conductivity in S/m 2 against 0"]),
    ("magnetic cover", ["permeability 3 against 1"]),
    ("stub", ["metal that is not the same as beside the port"])])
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
    ("sample", "permittivity 2 against 1 beside the port, x = 10 to 14 mm"),
    ("sample between the planes", "permeability 2 against 1 beside the port, x = 20 to 24 mm"),
    ("capacitor", "add_lumped_rlc #0 at (12, 5, 0) mm"),
    ("poles", "strength of a Debye pole"),
    ("post", "metal that is not the same")])
def test_a_part_before_the_planes_of_a_wire_port_is_refused_by_name(part, name):
    from rfx.materials.debye import DebyePole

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
    with pytest.raises(Exception, match="permittivity 9 against 4 beside the port, x = 6 to 7 mm"):
        jax.block_until_ready(call(.006))
        jax.effects_barrier()
    assert np.isfinite(call(.016)).all()
