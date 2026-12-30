"""A plane wave in a closed box must not copy whole fields at every step of a run on several devices."""
import re

import jax
import numpy as np

from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.stepping import slab_wrap
from tests._multi_device_scene import host_devices


def _loop_lines(program):
    computations, name = {}, None
    for line in program.splitlines():
        if opened := re.match(r"^(?:ENTRY )?%?([\w.\-]+) .*\{\s*$", line):
            name = opened[1]
            computations[name] = []
        elif line.startswith("}"):
            name = None
        elif name is not None:
            computations[name].append(line)
    waiting = re.findall(r"\bwhile\([^\n]*\bbody=%?([\w.\-]+)", program)
    assert waiting, "the compiled run holds no time loop"
    seen: set[str] = set()
    while waiting:
        current = waiting.pop()
        if current not in seen:
            seen.add(current)
            waiting += [word for line in computations[current] for word in re.findall(r"%([\w.\-]+)", line)
                        if word in computations]
    return [line for current in seen for line in computations[current]]


def test_plane_wave_in_a_closed_box_copies_no_field_twice(monkeypatch):
    """The slower step made five copies of a flattened field here; one is left on the CPU and none on a GPU."""
    devices, programs, original = host_devices(2), [], slab_wrap.run_steps

    def compile_loop(function, *args, **kwargs):
        entry = jax.jit(function, *args, **kwargs)

        def run(*operands, **named):
            compiled = entry.lower(*operands, **named).compile()
            programs.append(compiled.as_text())
            return compiled(*operands, **named)
        return run

    monkeypatch.setattr(slab_wrap, "run_steps",
                        lambda *args, **kwargs: original(*args, **kwargs, compile_loop=compile_loop))
    wall = Boundary("cpml", "cpml", 0, 0)
    sim = Simulation(freq_max=15e9, domain=(.023,)*3, dx=.001, cpml_layers=2, precision="float32",
                     boundary=BoundarySpec(x=wall, y=wall, z=wall))
    sim.add_material("dielectric", eps_r=2.25)
    sim.add(Box((.010,)*3, (.014,)*3), material="dielectric")
    sim.add_tfsf_source(f0=7.5e9, bandwidth=.8, closed_box=True, margin=6)
    sim.add_vector_probe((.011,)*3)
    result = sim.run(n_steps=5, devices=devices, skip_preflight=True, compute_s_params=False)
    cells = int(np.prod(result.grid.shape)) // 2
    assert len(programs) == 1
    copies = [line for line in _loop_lines(programs[0])
              if (found := re.search(r"= \w+\[(\d+)\]\S* copy\(", line)) and int(found[1]) >= cells]
    assert len(copies) <= 1, copies
