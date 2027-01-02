"""A periodic model moved by whole cells together with its mesh is the same model."""
import warnings

import jax
import numpy as np
import pytest

from tests._x64_compat import enable_x64
from tests.unit.boundaries.graded_period_scenes import MM, SCENES, Scene, differences, record

BAR = 1e-12


@pytest.fixture(autouse=True)
def _few_programs_kept():
    """Each shift compiles its own programs; a file of them would pass 3 GB."""
    yield
    jax.clear_caches()


@pytest.mark.parametrize("axis", range(3), ids="xyz")
@pytest.mark.parametrize("scene", SCENES, ids=lambda s: s.__name__)
def test_a_shift_of_model_and_mesh_changes_nothing(scene, axis):
    """Every scene holds objects on, beside and across the seam after each of these shifts."""
    with enable_x64():
        reference = record(scene, axis, 0)
        assert min(float(np.max(np.abs(v))) for v in reference.values()) > 0
        for shift in ((1, 4, 7) if axis == 0 else (4, 7)):
            found = differences(reference, record(scene, axis, shift))
            assert max(found.values()) <= BAR, (shift, found)


@pytest.mark.parametrize("axis", range(3), ids="xyz")
def test_an_object_between_the_last_and_the_first_cell_is_warned_about_as_elsewhere(axis):
    """The largest step of these cells, 0.5 to 1 mm, lies at the seam, and moved by three cells inside the period."""
    def warned(shift):
        s = Scene(axis, shift, precision="float32", cells=np.array([.5, .6, .8, 1., 1.2, 1.3, 1.2, 1.]) * MM)
        s.drive((0, 3, 5))
        s.sim.add_port(s.point(0, 5, 9), "e" + s.name(1), impedance=50., excite=False)
        s.sim.add(s.box((0, 1, 6), (0, 3, 8)), material="pec")
        s.sim.add_material("film", eps_r=1., sigma=1e4)
        s.sim.add_thin_conductor(s.box((0, 4, 6), (0, 6, 8)), sigma_bulk=1e4, thickness=1e-6)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = s.sim.preflight()
        named = {code: len(report.by_code(code)) for code in (
            "source_on_graded_node", "wire_port_on_graded_node", "thin_metal_nu_mesh", "thin_conductor_graded_node")}
        steps = [str(issue) for issue in report.by_code("nu_grading_ratio_beyond_validated_cap")]
        return named, len(steps), all(f"The {s.name(0)} axis is periodic" in step for step in steps)

    named, steps, told = warned(0)
    assert min(named.values()) > 0, named
    assert (steps, told) == (1, True)
    assert warned(3) == (named, steps, told)
