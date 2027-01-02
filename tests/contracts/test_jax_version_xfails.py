"""The JAX-version hook applies a strict xfail from each entry's version.
"""


from tests import _jax_version_xfails as plugin


def test_the_hook_adds_a_strict_mark_from_the_entry_version(monkeypatch):
    import jax

    class Item:
        def __init__(self, nodeid):
            self.nodeid, self.marks = nodeid, []

        def add_marker(self, mark):
            self.marks.append(mark)

    for issue, (since, _, ids) in plugin.JAX_XFAILS.items():
        listed, other = Item(ids[0]), Item("tests/contracts/test_jax_version_xfails.py::not_listed")
        monkeypatch.setattr(jax, "__version__", ".".join(map(str, (*since, 1))))
        plugin.pytest_collection_modifyitems(None, [listed, other])
        assert [(m.name, m.kwargs["strict"]) for m in listed.marks] == [("xfail", True)], issue
        assert listed.marks[0].kwargs["reason"].startswith(f"#{issue} ")
        assert other.marks == []
        monkeypatch.setattr(jax, "__version__", f"{since[0]}.{since[1] - 1}.2")
        again = Item(ids[0])
        plugin.pytest_collection_modifyitems(None, [again])
        assert again.marks == [], issue


def test_the_rlc_copy_tests_are_required_on_every_version():
    for topology in ("series", "parallel"):
        for path in ("uniform", "graded"):
            nodeid = (
                "tests/contracts/test_rlc_adds_no_domain_copy.py::"
                f"test_rlc_adds_no_domain_copy[{topology}-{path}]"
            )
            for version in ((0, 11, 1), (0, 11, 2), (0, 12, 1), (0, 12, 2)):
                assert plugin.reason_for(nodeid, version) is None


def test_patch_entry_starts_at_the_patch_and_minor_entry_keeps_its_boundary():
    patch_id = "tests/contracts/test_cpml_writeback_backend.py::test_selected_backend_probe_plain_vs_jit[240-graded]"
    assert plugin.reason_for(patch_id, (0, 12, 1)).startswith("#2896 ")
    assert plugin.reason_for(patch_id, (0, 12, 2)).startswith("#2896 ")
    assert plugin.reason_for(patch_id, (0, 13)).startswith("#2896 ")
    assert plugin.reason_for(patch_id, (0, 12, 0, 1)) is None
    assert plugin.reason_for(patch_id, (0, 12)) is None
    minor_id = "tests/contracts/test_field_index_high_face.py::test_c2_c2b[ii-2-pec-two_graded_forward]"
    assert plugin.reason_for(minor_id, (0, 12)).startswith("#2167 ")
    assert plugin.reason_for(minor_id, (0, 12, 0, 1)).startswith("#2167 ")
    assert plugin.reason_for(minor_id, (0, 11, 9)) is None


def test_the_nested_scan_row_starts_at_jax_0_12_2():
    node = "tests/unit/autodiff/test_nested_segmented_scan.py::test_nested_values_equal_plain_scan[lengths19-5]"
    assert plugin.reason_for(node, (0, 12, 1, 1)) is None
    for version in ((0, 12, 2), (0, 13)):
        assert plugin.reason_for(node, version).startswith("#3654 ")


def test_hook_reads_leading_integer_parts_of_the_version(monkeypatch):
    import jax

    versions = []
    monkeypatch.setattr(plugin, "reason_for", lambda nodeid, version: versions.append(version))

    class Item:
        nodeid = "unlisted"

    for version in ("0.12.0.1", "0.12.1.dev1", "0.12.1rc1", "0.12.1"):
        monkeypatch.setattr(jax, "__version__", version)
        plugin.pytest_collection_modifyitems(None, [Item()])
    assert versions == [(0, 12, 0, 1), (0, 12, 1), (0, 12), (0, 12, 1)]


def test_graded_lumped_jit_runs_normally_again_from_jax_0_12_2():
    node = (
        "tests/unit/autodiff/test_forward_jit_contract.py::"
        "test_jit_with_no_traced_input_equals_the_plain_call[lumped port, cpml/graded]"
    )
    assert plugin.reason_for(node, (0, 12, 1)).startswith("#2896 ")
    assert plugin.reason_for(node, (0, 12, 2)) is None
    assert plugin.reason_for(node, (0, 13)) is None


def test_wire_probe_marks_keep_separate_version_boundaries():
    probe = "tests/contracts/test_multidevice_wire_radius.py::test_probe_records"
    r2 = f"{probe}[uniform-pec-R2]"
    r3 = f"{probe}[uniform-pec-R3]"
    assert plugin.reason_for(r2, (0, 12, 1, 1)) is None
    assert plugin.reason_for(r2, (0, 12, 2)).startswith("#3654 ")
    for version in ((0, 12, 1), (0, 12, 2)):
        assert plugin.reason_for(r3, version).startswith("#2896 ")
        assert plugin.reason_for(f"{probe}[graded-cpml-R2]", version) is None


def test_only_the_passive_winner_expectation_is_marked_on_newer_jax():
    path = "tests/contracts/test_settling_witness_shared.py::"
    winner = path + "test_passive_drive_is_worst_at_600_steps"
    mapping = path + "test_two_port_drive_witnesses_tell_driven_from_passive"
    assert plugin.reason_for(winner, (0, 11, 1)) is None
    assert plugin.reason_for(winner, (0, 12, 0, 1)) is None
    for version in ((0, 12, 1), (0, 12, 2)):
        assert plugin.reason_for(winner, version).startswith("#2896 ")
        assert plugin.reason_for(mapping, version) is None
