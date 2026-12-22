"""The graded loop's low-level entries refuse a uniform Grid by name.

rfx.run_nonuniform and rfx.nonuniform.run_nonuniform_until_decay implement only
the graded update. Given a uniform Grid they used to fail inside their setup with
AttributeError: 'Grid' object has no attribute 'inv_dx_h' (bk-squared/rfx#3481).
"""
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
import rfx.nonuniform as nonuniform
from rfx.core.yee import init_materials
from rfx.errors import RfxUnsupported


@pytest.mark.parametrize("entry", ["run_nonuniform", "run_nonuniform_until_decay"])
def test_graded_entries_refuse_a_uniform_grid(entry):
    grid = rfx.Grid(freq_max=10e9, domain=(0.024, 0.024, 0.024), dx=0.002, cpml_layers=6)
    materials = init_materials(grid.shape)
    centre = tuple(n // 2 for n in grid.shape)
    t = np.arange(400) * float(grid.dt)
    x = (t - 45e-12) / 12e-12
    sources = [(*centre, "ez", jnp.asarray(x * np.exp(-x * x), dtype=jnp.float32))]
    probes = [(centre[0] + 2, centre[1], centre[2], "ez")]
    name = "rfx.run_nonuniform" if entry == "run_nonuniform" else "rfx.nonuniform.run_nonuniform_until_decay"
    with pytest.raises(RfxUnsupported, match=rf"{name} steps a NonUniformGrid only; it was given a Grid"):
        if entry == "run_nonuniform":
            nonuniform.run_nonuniform(grid, materials, 40, sources=sources, probes=probes)
        else:
            nonuniform.run_nonuniform_until_decay(
                grid, materials, sources=sources, probes=probes,
                min_steps=50, max_steps=200, check_interval=50)
