"""CAD features can fall between cell centres while the outer box fits exactly."""
import pytest

from rfx import MeshShape, Simulation

trimesh = pytest.importorskip("trimesh")


def housing(side=0.2, shift=0.0):
    cavity = trimesh.creation.box(extents=(8 - 2 * side, 8 - 2 * side, 6))
    cavity.invert()
    shell = trimesh.util.concatenate([trimesh.creation.box(extents=(8,) * 3), cavity])
    shell.apply_translation((6 + shift, 6, 6))
    return shell


def slotted_plate(width=0.2, x=6.0):
    outer = [(2, 2), (10, 2), (10, 10), (2, 10)]
    a, b = x - width / 2, x + width / 2
    inner = [(a, 3.5), (b, 3.5), (b, 8.5), (a, 8.5)]
    vertices = [(u, v, z) for z in (5, 7) for u, v in outer + inner]
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        for a, b, c, d in ((i, j, j + 8, i + 8), (i + 4, i + 12, j + 12, j + 4),
                           (i + 8, j + 8, j + 12, i + 12), (i, i + 4, j + 4, j)):
            faces.extend([(a, b, c), (a, c, d)])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def findings(mesh, tmp_path, dx=0.5, material="pec", snap="strict"):
    path = tmp_path / "case.stl"
    mesh.export(str(path))
    sim = Simulation(domain=(0.012,) * 3, dx=dx * 1e-3, freq_max=30e9,
                     boundary="pec", snap=snap)
    sim.add(MeshShape.from_file(str(path), scale=1e-3), material=material)
    return sim.preflight().by_code("mesh_import_underresolved")


@pytest.mark.parametrize("material", ["pec", "fr4"])
def test_vanished_walls_and_retained_walls(tmp_path, material):
    issues = findings(housing(), tmp_path, material=material)
    assert len(issues) == 2
    assert all(i.subjects == ("geometry[0]",) for i in issues)
    for axis in "xy":
        assert any(f"solid along {axis}" in str(i) for i in issues)
    assert not findings(housing(), tmp_path, dx=0.25, material=material)


def test_single_wall_lost_to_translation(tmp_path):
    assert not findings(housing(0.3), tmp_path)
    issue, = findings(housing(0.3, 0.1), tmp_path, snap="declared")
    assert "solid along x" in str(issue)


def test_closed_slot_and_retained_slot(tmp_path):
    issue, = findings(slotted_plate(), tmp_path)
    assert "void along x" in str(issue)
    assert not findings(slotted_plate(x=6.25), tmp_path)


def test_multiple_shells_only_warn_for_real_gaps(tmp_path):
    def slab(x0, x1, width=8):
        mesh = trimesh.creation.box(extents=(x1 - x0, width, width))
        mesh.apply_translation(((x0 + x1) / 2, 6, 6))
        return mesh

    combine = trimesh.util.concatenate
    split = [slab(2, 5.9), slab(6.1, 10)]
    issue, = findings(combine(split), tmp_path)
    assert "void along x" in str(issue)
    assert not findings(combine(split + [slab(5.7, 6.3)]), tmp_path)

    inner = slab(5.9, 6.1, width=6)
    assert not findings(combine([slab(2, 10), inner]), tmp_path)
    inner.invert()
    issue, = findings(combine([slab(2, 10), inner]), tmp_path)
    assert "void along x" in str(issue)


@pytest.mark.parametrize("centre, half, closed", [
    (10., .2, False), (10., .19995, True), (10.2, .2, False), (10.25, .2, False)])
def test_stl_slot_at_nominal_cell_width(tmp_path, centre, half, closed):
    """A one-cell slot survives STL rounding. A 50 nm inward move can close it."""
    def slab(a, b):
        mesh = trimesh.creation.box(extents=(b - a, 12, 2))
        mesh.apply_translation(((a + b) / 2, 10, 10))
        return mesh

    part = trimesh.util.concatenate([slab(4, centre - half), slab(centre + half, 16)])
    path = tmp_path / "slot.stl"
    part.export(str(path))
    sim = Simulation(domain=(0.020,) * 3, dx=0.0004, freq_max=20e9,
                     boundary="pec", snap="declared")
    solid = MeshShape.from_file(str(path), scale=1e-3)
    sim.add(solid, material="pec")
    if centre == 10.:
        cells = solid.mask_on_coords([.0098, .0102], [.0098], [.0098])
        assert cells[:, 0, 0].tolist() == [closed, True]
    issues = sim.preflight().by_code("mesh_import_underresolved")
    if closed:
        issue, = issues
        assert "void along x" in str(issue)
    else:
        assert not issues
