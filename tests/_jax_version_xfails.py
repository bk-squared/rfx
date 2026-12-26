"""Strict xfails for failures observed with newer JAX releases.

The weekly Python 3.12 / newest-jax job (validation.yml, ``latest-jax``) installs jax above the install cap.
Its first run (jax 0.11.2, run 40468718500) found three causes: #2114 is fixed by #2108 and #2115 by #2117, so
neither is listed; the 4 tests of #2116 stay under #2125, the open slowdown issue. Its third run (jax 0.12.0.1,
run 40632569850) found #2167 (a two-device mirror case).
The jax 0.12.1 run 44523333144 found the newest-jax failures tracked in #2896.
Runs 47896248516 and 48809089969 passed 14 of its rows (XPASS strict on both), so those rows are no longer listed.
Six rows fail on jax 0.12.1 and pass on 0.11.1 at 64a8ac8f7: two C2 mirror residuals 1.3-1.5x their bar (red on
both runs), and four complex64 jit-versus-eager differences of 2**-24 that first appeared on the 12-11 run, so a
change between 2bd284532 and 64a8ac8f7 under jax 0.12.1 (#2896 tracks which).
The graded lumped JIT case passed on 0.12.2, where nine other IDs failed in run 50825531491 (#3654).
Each entry applies from its first affected version up to, but excluding, any version in _UNTIL.
A passing test with an active mark fails the job (strict XPASS).

Ids are exact node ids, parameters included, because several parametrized tests fail for some cases only.
"""
import pytest

_GRADED_LUMPED = "tests/unit/autodiff/test_forward_jit_contract.py::test_jit_with_no_traced_input_equals_the_plain_call[lumped port, cpml/graded]"
_WIRE = "tests/contracts/test_multidevice_wire_radius.py::test_probe_records[uniform-pec-R2]"
_NESTED = "tests/unit/autodiff/test_nested_segmented_scan.py::test_nested_values_equal_plain_scan[lengths19-5]"

JAX_XFAILS = {
    2125: (
        (0, 11, 2),
        "the compiled RLC step holds 26 domain copies on jaxlib 0.11.2 and later against 8 on 0.10.2 (measured in #2116)",
        (
            "tests/contracts/test_rlc_adds_no_domain_copy.py::test_rlc_adds_no_domain_copy[parallel-graded]",
            "tests/contracts/test_rlc_adds_no_domain_copy.py::test_rlc_adds_no_domain_copy[parallel-uniform]",
            "tests/contracts/test_rlc_adds_no_domain_copy.py::test_rlc_adds_no_domain_copy[series-graded]",
            "tests/contracts/test_rlc_adds_no_domain_copy.py::test_rlc_adds_no_domain_copy[series-uniform]",
        ),
    ),
    2167: (
        (0, 12),
        "C2 mirror bar (200 eps of its own peak over 200 steps) is below one run's float32 rounding; holds only for identically rounding programs",
        (
            "tests/contracts/test_field_index_high_face.py::test_c2_c2b[ii-2-pec-two_graded_forward]",
        ),
    ),
    2896: (
        (0, 12, 1),
        "jax 0.12.1 newest-jax lane: cause undetermined; rounding-level rows await the #2166 "
        "bars, the others their lanes",
        (
            "tests/contracts/test_ad_memory_tape_terms.py::test_ad_memory_tape_terms",
            "tests/contracts/test_ad_memory_tape_terms.py::test_closed_box_record_memory_slope[record-chosen]",
            "tests/contracts/test_cpml_writeback_backend.py::test_selected_backend_probe_plain_vs_jit[240-graded]",
            "tests/contracts/test_cpml_writeback_backend.py::test_selected_backend_probe_plain_vs_jit[480-graded]",
            "tests/contracts/test_design_box_constant_ca.py::test_observation_residuals_match_box_estimate[2-combined-9]",
            "tests/contracts/test_design_box_constant_ca.py::test_observation_residuals_match_box_estimate[2-flux-4]",
            "tests/contracts/test_design_box_constant_ca.py::test_observation_residuals_match_box_estimate[2-ntff-4]",
            "tests/contracts/test_design_box_constant_ca.py::test_observation_residuals_match_box_estimate[5-combined-9]",
            "tests/contracts/test_field_index_high_face.py::test_c2_c2b[i-2-pmc-graded_forward]",
            "tests/contracts/test_field_index_high_face.py::test_c2_c2b[i-2-pmc-graded_run]",
            "tests/contracts/test_field_index_high_face.py::test_c2_c2b[i-2-pmc-two_graded_forward]",
            "tests/contracts/test_field_index_high_face.py::test_c2_c2b[ii-2-pec-graded_forward]",
            "tests/contracts/test_field_index_high_face.py::test_c2_c2b[ii-2-pec-graded_run]",
            "tests/contracts/test_field_index_high_face.py::test_c2_c2b[ii-2-pec-two_uniform_run]",
            "tests/contracts/test_field_index_high_face.py::test_c2_c2b[ii-2-pec-uniform_forward]",
            "tests/contracts/test_field_index_high_face.py::test_c2_c2b[ii-2-pec-uniform_run]",
            "tests/contracts/test_field_index_high_face.py::test_c2_c2b[ii-2-pmc-graded_forward]",
            "tests/contracts/test_field_index_high_face.py::test_c2_c2b[ii-2-pmc-graded_run]",
            "tests/contracts/test_multidevice_one_setup_region.py::test_caller_jit_equals_eager[wire_port-graded-report_every-2]",
            "tests/contracts/test_multidevice_one_setup_region.py::test_caller_jit_equals_eager[wire_port-graded-report_every-3]",
            "tests/contracts/test_multidevice_one_setup_region.py::test_caller_jit_equals_eager[wire_port-graded-run-2]",
            "tests/contracts/test_multidevice_one_setup_region.py::test_caller_jit_equals_eager[wire_port-graded-run-3]",
            "tests/contracts/test_multidevice_wire_radius.py::test_probe_records[graded-pec-R1]",
            "tests/contracts/test_multidevice_wire_radius.py::test_probe_records[graded-pec-R4]",
            "tests/contracts/test_multidevice_wire_radius.py::test_probe_records[uniform-pec-R3]",
            "tests/contracts/test_oblique_bloch_material_admission.py::test_supported_probe_record_bytes_unchanged[debye-ez-0-f09bc39f1e0095e1e585cdfe5dd05e4afa593b5c8cad3c5547022f0b93b73efe]",
            "tests/contracts/test_oblique_bloch_material_admission.py::test_supported_probe_record_bytes_unchanged[diagonal-ez-0-a537be2179a2fd5d1f44280478427dea6ab14625e2a7b463df98021cc56c64b8]",
            "tests/contracts/test_oblique_bloch_material_admission.py::test_supported_probe_record_bytes_unchanged[plain-ey-30-5c0b0fa223c360448be858d0298a30f4bb0e6a645b9f947433fea5d850e30f27]",
            "tests/contracts/test_oblique_bloch_material_admission.py::test_supported_probe_record_bytes_unchanged[plain-ez-30-5c0b0fa223c360448be858d0298a30f4bb0e6a645b9f947433fea5d850e30f27]",
            "tests/contracts/test_uniform_distributed_main_s.py::test_main_record_and_s[forward-lumped-pec]",
            "tests/contracts/test_uniform_distributed_main_s.py::test_main_record_and_s[run-lumped-pec]",
            "tests/unit/autodiff/test_design_box_tape.py::test_design_box_on_a_reflecting_wall_is_accepted_and_exact[pmc-graded]",
            _GRADED_LUMPED,
        ),
    ),
    3654: (
        (0, 12, 2),
        "JAX 0.12.2 scan AD retains loop-invariant arrays at every step",
        (
            "tests/contracts/test_ad_memory_tape_terms.py::test_closed_box_record_memory_slope[line-carried]",
            _WIRE,
            "tests/unit/autodiff/test_design_box_tape.py::test_no_residual_carries_a_per_step_history_of_the_grid",
            "tests/unit/autodiff/test_design_box_tape.py::test_tape_growth_per_step_does_not_follow_the_grid",
            "tests/unit/autodiff/test_design_box_tape_nu_occupancy.py::test_nu_no_residual_carries_a_per_step_history_of_the_grid",
            "tests/unit/autodiff/test_design_box_tape_nu_occupancy.py::test_nu_tape_growth_per_step_does_not_follow_the_grid",
            "tests/unit/autodiff/test_design_box_tape_nu_occupancy.py::test_occupancy_no_residual_carries_a_per_step_history_of_the_grid",
            "tests/unit/autodiff/test_design_box_tape_nu_occupancy.py::test_occupancy_tape_growth_per_step_does_not_follow_the_grid",
            _NESTED,
        ),
    ),
}

_UNTIL = {_GRADED_LUMPED: (0, 12, 2)}
_NODE_REASONS = {
    _WIRE: "JAX 0.12.2 wire probe exceeds 9 peak ULP with the rounded drive",
    _NESTED: "JAX 0.12.2 nested scan and plain scan differ bitwise on CPU",
}

_ENTRIES = {nodeid: (since, f"#{issue} {_NODE_REASONS.get(nodeid, reason)}")
            for issue, (since, reason, ids) in JAX_XFAILS.items() for nodeid in ids}


def reason_for(nodeid, jax_version):
    """The xfail reason for this node id under this jax version (a tuple), or None."""
    since, reason = _ENTRIES.get(nodeid, (None, None))
    if since is None or tuple(jax_version[:len(since)]) < since:
        return None
    until = _UNTIL.get(nodeid)
    if until is not None and tuple(jax_version) >= until:
        return None
    return reason


def pytest_collection_modifyitems(config, items):
    import jax

    parts = []
    for part in jax.__version__.split("."):
        try:
            parts.append(int(part))
        except ValueError:
            break
    version = tuple(parts)
    for item in items:
        reason = reason_for(item.nodeid, version)
        if reason is not None:
            item.add_marker(pytest.mark.xfail(strict=True, reason=reason))
