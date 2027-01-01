"""Tests for independent V/I dump replay of port S-matrices.

These tests are algebraic E3-harness checks.  They do not run FDTD and do not
claim additional solver physics validation by themselves.
"""

from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path
from types import SimpleNamespace

_FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures"

from rfx import (
    compare_replayed_smatrix,
    load_port_vi_dump_npz,
    replay_smatrix_from_port_vi_dump,
    replay_smatrix_from_vi_dump,
    save_port_vi_dump_npz,
    validate_port_smatrix,
)


def _synthetic_two_port_dump():
    """Terminal voltages and currents into the DUT of a known two-port in matched ports."""
    freqs = np.array([1.0e9, 2.0e9, 3.0e9])
    z0 = np.array([50.0, 75.0])
    s = np.zeros((2, 2, freqs.size), dtype=np.complex128)
    s[0, 0, :] = [0.10 + 0.02j, 0.08 + 0.01j, 0.05 + 0.00j]
    s[1, 0, :] = [0.85 - 0.03j, 0.82 - 0.04j, 0.78 - 0.06j]
    s[0, 1, :] = [0.83 - 0.02j, 0.80 - 0.03j, 0.76 - 0.04j]
    s[1, 1, :] = [0.07 + 0.01j, 0.06 + 0.02j, 0.04 + 0.01j]

    a = np.zeros((2, 2, freqs.size), dtype=np.complex128)
    b = np.zeros_like(a)
    for driven in range(2):
        incident = (1.0 + 0.1 * driven) * np.exp(1j * np.linspace(0.0, 0.3, freqs.size))
        a[driven, driven, :] = incident
        b[driven, :, :] = s[:, driven, :] * incident.reshape(1, -1)

    sqrt_z = np.sqrt(z0).reshape(1, 2, 1)
    voltages = sqrt_z * (a + b)
    currents = (a - b) / sqrt_z
    return freqs, z0, s, voltages, currents


def _resistive_pad_record():
    """A 6 dB T pad for 50 ohm, solved as a circuit with a 2 V source behind 50 ohm."""
    series, shunt = 16.614, 66.931
    network = np.array([[series + shunt, shunt], [shunt, series + shunt]])
    currents = np.linalg.solve(network + 50.0 * np.eye(2), 2.0 * np.eye(2)).T[:, :, None]
    return np.einsum("pq,dqf->dpf", network, currents), currents


def test_a_circuit_record_replays_to_the_power_its_load_takes(tmp_path):
    voltages, currents = _resistive_pad_record()
    entering, delivered = 0.5 * voltages[0, 0, 0] * currents[0, 0, 0], -0.5 * voltages[0, 1, 0] * currents[0, 1, 0]
    path = tmp_path / "pad.npz"
    save_port_vi_dump_npz(path, voltages=voltages, currents=currents, freqs=[1e9])
    for replayed in (replay_smatrix_from_vi_dump(voltages, currents),
                     replay_smatrix_from_port_vi_dump(load_port_vi_dump_npz(path))):
        s = replayed.s_params[:, :, 0]
        np.testing.assert_allclose(s[1, 0], np.sqrt(delivered / entering), rtol=1e-4)
        np.testing.assert_allclose(s[1, 0], s[0, 1], rtol=1e-12)
        assert abs(s[0, 0]) < 1e-4


def test_complex_two_port_with_unequal_references_matches_its_closed_form():
    network = np.array([[30 + 40j, 12 - 25j], [12 - 25j, 80 - 15j]])
    z0 = np.array([50.0, 100.0])
    currents = np.linalg.solve(network + np.diag(z0), np.eye(2)).T
    voltages = currents @ network.T
    root = np.diag(1 / np.sqrt(z0))
    y = root @ network @ root
    expected = (y - np.eye(2)) @ np.linalg.inv(y + np.eye(2))
    replayed = replay_smatrix_from_vi_dump(voltages[:, :, None], currents[:, :, None], port_impedances=z0)
    np.testing.assert_allclose(replayed.s_params[:, :, 0], expected, rtol=1e-12)


def test_older_rfx_dump_keeps_its_meaning_when_saved_again(tmp_path):
    old = load_port_vi_dump_npz(_FIXTURE_DIR / "lumped_two_port_vi_dump_pre_driven_diagonal.npz")
    path = tmp_path / "again.npz"
    save_port_vi_dump_npz(path, voltages=old.voltages, currents=old.currents, freqs=old.freqs,
                          port_impedances=old.port_impedances.real, metadata=old.metadata,
                          driven_port_indices=old.driven_port_indices)
    again = load_port_vi_dump_npz(path)
    assert again.metadata["diagonal_frame"] == "negated_receive"
    np.testing.assert_allclose(replay_smatrix_from_port_vi_dump(again).s_params, old.production_smatrix,
                               rtol=1e-6, atol=1e-9)


def _saved_again(path, change=None, *, version=2, frame="port_branch"):
    """The older dump as 2.3.1 writes it again: with the name "port_branch", its receiving ports read as before."""
    import json

    with np.load(_FIXTURE_DIR / "lumped_two_port_vi_dump_pre_driven_diagonal.npz", allow_pickle=True) as data:
        fields = {key: data[key] for key in data}
    metadata = json.loads(str(fields["metadata_json"].item()))
    metadata.update(schema="rfx.port_vi_dump", schema_version=version, diagonal_frame=frame)
    if change is not None:
        change(fields)
    np.savez(path, **{**fields, "metadata_json": np.asarray(json.dumps(metadata))})
    return fields


def _no_drive_at_the_last_frequency(fields):
    fields["production_smatrix"][1, 1, -1] = np.nan


def _weak_coupling(fields):
    for name in ("voltages", "currents", "production_smatrix"):
        fields[name][0, 1] *= 1e-6
        fields[name][1, 0] *= 1e-6


@pytest.mark.parametrize("change", [None, _no_drive_at_the_last_frequency, _weak_coupling])
@pytest.mark.parametrize("version, frame", [(1, "port_branch"), (2, "port-branch")])
def test_older_rfx_dump_saved_again_by_2_3_1_keeps_its_meaning(tmp_path, change, version, frame):
    path = tmp_path / "again.npz"
    fields = _saved_again(path, change, version=version, frame=frame)
    want = fields["production_smatrix"]
    dump = load_port_vi_dump_npz(path)
    coupled = replay_smatrix_from_port_vi_dump(dump).s_params[[0, 1], [1, 0]]
    np.testing.assert_allclose(coupled, want[[0, 1], [1, 0]], rtol=1e-6)
    save_port_vi_dump_npz(path, voltages=dump.voltages, currents=dump.currents, freqs=dump.freqs,
                          port_impedances=dump.port_impedances, metadata=dump.metadata)
    again = replay_smatrix_from_port_vi_dump(load_port_vi_dump_npz(path)).s_params
    np.testing.assert_array_equal(again[[0, 1], [1, 0]], coupled)


def test_an_older_dump_whose_sign_nothing_settles_is_refused_until_it_is_named(tmp_path):
    path = tmp_path / "again.npz"
    _saved_again(path, lambda fields: fields.pop("production_smatrix"))
    dump = load_port_vi_dump_npz(path)
    for _ in range(2):
        with pytest.raises(ValueError, match="written by an earlier rfx"):
            replay_smatrix_from_port_vi_dump(dump)
        save_port_vi_dump_npz(path, voltages=dump.voltages, currents=dump.currents, freqs=dump.freqs,
                              port_impedances=dump.port_impedances, metadata=dump.metadata)
        dump = load_port_vi_dump_npz(path)
    s = replay_smatrix_from_vi_dump(dump.voltages, dump.currents, port_impedances=dump.port_impedances,
                                    diagonal_frame="negated_receive").s_params
    assert np.abs(s[1, 0]).min() > .01
    _saved_again(path, lambda fields: fields.update(
        {name: fields[name][:1, :1] for name in ("voltages", "currents")}
        | {"port_impedances_ohm": fields["port_impedances_ohm"][:1], "port_names": fields["port_names"][:1],
           "driven_port_indices": fields["driven_port_indices"][:1],
           "production_smatrix": fields["production_smatrix"][:1, :1]}))
    one = replay_smatrix_from_port_vi_dump(load_port_vi_dump_npz(path)).s_params
    np.testing.assert_allclose(one[0, 0], s[0, 0], rtol=1e-12)


def test_a_new_record_is_read_as_it_says_whatever_its_production_s(tmp_path):
    """A production S without the transmission fails the comparison and does not change how the record is read."""
    voltages, currents = _resistive_pad_record()
    production = replay_smatrix_from_vi_dump(voltages, currents).s_params
    wrong = production * np.eye(2)[:, :, None]
    path = tmp_path / "pad.npz"
    for claimed in (production, wrong):
        save_port_vi_dump_npz(path, voltages=voltages, currents=currents, freqs=[1e9], production_smatrix=claimed)
        dump = load_port_vi_dump_npz(path)
        assert dump.metadata["diagonal_frame"] == "port_branch"
        np.testing.assert_array_equal(replay_smatrix_from_port_vi_dump(dump).s_params, production)


def test_a_dump_that_does_not_say_which_voltage_it_stores_is_refused(tmp_path):
    from dataclasses import replace

    voltages, currents = _resistive_pad_record()
    path = tmp_path / "pad.npz"
    save_port_vi_dump_npz(path, voltages=voltages, currents=currents, freqs=[1e9])
    with pytest.raises(ValueError, match="diagonal_frame='port_branch'"):
        replay_smatrix_from_port_vi_dump(replace(load_port_vi_dump_npz(path), metadata={}))


def test_replay_smatrix_from_vi_phasors_matches_known_smatrix():
    freqs, z0, production, voltages, currents = _synthetic_two_port_dump()

    replayed = replay_smatrix_from_vi_dump(
        voltages,
        currents,
        freqs=freqs,
        port_impedances=z0,
        port_names=("in", "out"),
    )

    assert replayed.port_names == ("in", "out")
    np.testing.assert_allclose(replayed.s_params, production, rtol=1e-12, atol=1e-12)
    comparison = compare_replayed_smatrix(
        replayed,
        type("Production", (), {"s_params": production, "freqs": freqs})(),
        atol=1e-12,
        rtol=1e-12,
    )
    assert comparison.ok, comparison.summary()


def test_replay_requires_unique_driven_ports_but_allows_a_subset():
    freqs, z0, production, voltages, currents = _synthetic_two_port_dump()
    options = dict(freqs=freqs, port_impedances=z0)
    with pytest.raises(ValueError, match="driven_port_indices must be unique"):
        replay_smatrix_from_vi_dump(voltages, currents, driven_port_indices=(1, 1), **options)

    partial = replay_smatrix_from_vi_dump(
        voltages[1:], currents[1:], driven_port_indices=(1,), **options
    )
    np.testing.assert_allclose(partial.s_params[:, 1], production[:, 1], rtol=1e-12, atol=1e-12)
    assert np.isnan(partial.s_params[:, 0]).all()
    assert "nonfinite_sparams" in {issue.code for issue in validate_port_smatrix(partial).issues}


def test_replay_accepts_positive_out_current_convention():
    freqs, z0, production, voltages, currents = _synthetic_two_port_dump()

    replayed = replay_smatrix_from_vi_dump(
        voltages,
        -currents,
        freqs=freqs,
        port_impedances=z0,
        current_convention="positive_out_of_dut",
    )

    np.testing.assert_allclose(replayed.s_params, production, rtol=1e-12, atol=1e-12)


def test_power_wave_dump_replays_through_the_file(tmp_path):
    """A gap voltage and a source voltage give S = 2c V/W sqrt(Rj/Ri) - delta, with no use of the current."""
    freqs, z0, production, _, currents = _synthetic_two_port_dump()
    dt = 2e-12
    average = np.cos(np.pi * freqs * dt)
    drives = np.stack([np.exp(1j * freqs / 1e9), 2 * np.exp(-1j * freqs / 2e9)])
    root = np.sqrt(z0)
    delta = np.eye(2)[:, :, None]
    voltages = np.einsum('ijf,i,j,jf->jif', production + delta, root, 1 / root, drives / (2 * average))
    fields = dict(freqs=freqs, port_impedances=z0, diagonal_frame='power_wave',
                  drive_source_voltages=drives, dt_s=dt)
    direct = replay_smatrix_from_vi_dump(voltages, currents, **fields)
    np.testing.assert_allclose(direct.s_params, production, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(
        replay_smatrix_from_vi_dump(voltages, 0 * currents, **fields).s_params, direct.s_params)
    path = tmp_path / 'dump.npz'
    save_port_vi_dump_npz(path, voltages=voltages, currents=currents, freqs=freqs, port_impedances=z0,
                          drive_source_voltages=drives,
                          metadata={'diagonal_frame': 'power_wave', 'dt_s': dt})
    loaded = replay_smatrix_from_port_vi_dump(load_port_vi_dump_npz(path))
    np.testing.assert_allclose(loaded.s_params, production, rtol=1e-12, atol=1e-12)
    without_frame = {**fields, 'diagonal_frame': None}
    np.testing.assert_array_equal(
        replay_smatrix_from_vi_dump(voltages, currents, **without_frame).s_params, direct.s_params)
    with pytest.raises(ValueError, match='does not read drive_source_voltages'):
        replay_smatrix_from_vi_dump(voltages, currents, **{**fields, 'diagonal_frame': 'port_branch'})
    second = replay_smatrix_from_vi_dump(voltages[1:], currents[1:], driven_port_indices=(1,),
                                         **{**fields, 'drive_source_voltages': drives[1:]}).s_params
    assert np.isnan(second[:, 0]).all()
    np.testing.assert_array_equal(second[:, 1], direct.s_params[:, 1])
    with pytest.raises(ValueError, match='power_wave dump needs'):
        replay_smatrix_from_vi_dump(voltages, currents, **{**fields, 'drive_source_voltages': None})


def test_a_dump_written_before_the_driven_diagonal_still_replays():
    """A lumped dump from the old extractor replays to its own recorded S.

    tests/fixtures/lumped_two_port_vi_dump_pre_driven_diagonal.npz was written
    by the pre-2026-09-21 code on commit b4cf8f29: its production S is the
    per-cell frame — the passive port-branch diagonal and an incident wave
    built on the same (pre-injection) voltage the dump stores — so it carries
    no ``diagonal_frame`` key.

    That absence selects ``"negated_receive"``. Nothing else in the repo
    exercises it with a real stored dump: every other lumped dump test
    generates its dump at run time with today's writer, so a future change
    could break old-dump replay with every test still green.
    """
    path = _FIXTURE_DIR / "lumped_two_port_vi_dump_pre_driven_diagonal.npz"
    dump = load_port_vi_dump_npz(path)

    assert "diagonal_frame" not in dump.metadata, (
        "this fixture is only a legacy-branch witness while it declares no "
        "diagonal frame")
    assert dump.production_smatrix is not None

    replayed = replay_smatrix_from_port_vi_dump(dump)
    comparison = compare_replayed_smatrix(
        replayed,
        type("Production", (), {"s_params": dump.production_smatrix,
                                "freqs": dump.freqs})(),
    )
    assert comparison.ok, comparison.summary()


def test_reference_plane_shift_is_explicit_metadata():
    freqs = np.array([1.0e9])
    z0 = 50.0
    gamma = np.array([1j * 2.0])
    raw_s11 = np.array([[[0.5 + 0.0j]]])
    a_raw = np.array([[[1.0 + 0.0j]]])
    b_raw = raw_s11 * a_raw
    sqrt_z = np.sqrt(z0)
    voltages = sqrt_z * (a_raw + b_raw)
    currents = (a_raw - b_raw) / sqrt_z

    replayed = replay_smatrix_from_vi_dump(
        voltages,
        currents,
        freqs=freqs,
        port_impedances=z0,
        reference_plane_offsets_m=np.array([0.25]),
        propagation_constants=gamma,
    )

    expected = raw_s11 * np.exp(2.0 * gamma[0] * 0.25)
    np.testing.assert_allclose(replayed.s_params, expected, rtol=1e-12, atol=1e-12)


def test_wire_replay_old_dump_without_optional_channels(tmp_path):
    import importlib.util

    path = Path(__file__).resolve().parent / '_wire_dump_replay.py'
    spec = importlib.util.spec_from_file_location('wire_replay_for_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    v = np.array([[[-20.], [6.]], [[4.], [-30.]]])
    i = np.array([[[1.], [.1]], [[.2], [1.5]]])
    z, count = np.array([40., 80.]), np.array([2, 4])
    expected = np.empty((2, 2, 1))
    for drive in range(2):
        zin = -v[drive, drive] / i[drive, drive]
        for recv in range(2):
            if recv == drive:
                expected[recv, drive] = (zin-z[drive])/(zin+z[drive])
            else:
                zr, zd = z[recv]/count[recv], z[drive]/count[drive]
                expected[recv, drive] = ((v[drive, recv]-zr*i[drive, recv])
                    / (-v[drive, drive]+zd*i[drive, drive]) * np.sqrt(zd/zr))
    dump = tmp_path / 'legacy.npz'
    np.savez(dump, metadata_json='{}', freqs_hz=np.array([1e9]),
             raw_voltages_fdt=v, raw_currents=i, port_impedances_ohm=z,
             port_cell_counts=count, production_smatrix=expected,
             driven_port_indices=np.array([0, 1]), port_names=np.array(['a', 'b']))
    result = module.replay_wire_port_vi_dump(dump)
    assert result['status'] == 'passed'


def test_driven_diagonal_frame_selects_recorded_voltage_convention():
    voltages = np.array([[[-3.0]]])
    currents = np.array([[[0.02]]])
    common = dict(freqs=np.array([1e9]), port_impedances=50.0)
    branch = replay_smatrix_from_vi_dump(voltages, currents, **common)
    terminal = replay_smatrix_from_vi_dump(
        voltages, currents, diagonal_frame="driven_terminal", **common
    )
    np.testing.assert_allclose(branch.s_params[0, 0, 0], 2.0)
    np.testing.assert_allclose(terminal.s_params[0, 0, 0], 0.5)


def test_driven_terminal_column_uses_driven_incident_and_port_shifts():
    voltages = np.array([[[-3.0], [-2.0]]])
    currents = np.array([[[0.02], [0.01]]])
    offsets = np.array([0.2, 0.3])
    gamma = np.array([[1j], [2j]])
    replayed = replay_smatrix_from_vi_dump(
        voltages,
        currents,
        freqs=np.array([1e9]),
        port_impedances=50.0,
        diagonal_frame="driven_terminal",
        reference_plane_offsets_m=offsets,
        propagation_constants=gamma,
    )
    np.testing.assert_allclose(replayed.s_params[0, 0, 0], 0.5 * np.exp(0.4j))
    np.testing.assert_allclose(replayed.s_params[1, 0, 0], 0.375 * np.exp(0.8j))


@pytest.mark.parametrize("reference", [50.0 + 30.0j, -50.0, 0.0, np.nan, np.inf])
def test_replay_refuses_a_reference_whose_waves_do_not_carry_the_power(reference, tmp_path):
    """At the conjugate match of 50 + 30j ohm the split would read a reflection of 0.6 where all power is absorbed."""
    voltages, currents = np.array([[[0.5 - 0.3j]]]), np.array([[[0.01]]])
    with pytest.raises(ValueError, match="finite positive real references"):
        replay_smatrix_from_vi_dump(voltages, currents, port_impedances=reference)
    with pytest.raises(ValueError, match="finite positive real references"):
        save_port_vi_dump_npz(tmp_path / "dump.npz", voltages=voltages, currents=currents, freqs=[1e9], port_impedances=reference)


def test_a_real_reference_stored_as_complex_replays_as_the_real_one():
    voltages, currents = np.array([[[0.3 - 0.4j]]]), np.array([[[0.01]]])
    as_complex = replay_smatrix_from_vi_dump(voltages, currents, port_impedances=np.array([50.0 + 0.0j]))
    np.testing.assert_allclose(as_complex.s_params[0, 0, 0], -0.5j, atol=1e-15)


_BIG = 1.5e308


@pytest.mark.parametrize("ours, theirs", [
    (0.0, np.inf), (0.0, -np.inf), (np.inf, np.inf), (0.0, np.nan), (_BIG * (1 + 1j), _BIG),
])
def test_comparison_fails_where_a_difference_or_its_allowance_is_not_finite(ours, theirs):
    def record(value):
        return SimpleNamespace(freqs=np.array([1e9, 2e9]), s_params=np.array([[[0.5, value]]], dtype=complex))

    with np.errstate(over="ignore", invalid="ignore"):
        assert not compare_replayed_smatrix(record(ours), record(theirs)).ok
        assert not compare_replayed_smatrix(record(theirs), record(ours)).ok


def test_legacy_drive_does_not_override_stored_vi(tmp_path):
    import json

    path = tmp_path / "legacy.npz"
    v = np.ones((1, 1, 1))
    for frame in ({}, {"diagonal_frame": "port_branch"}):
        np.savez(path, metadata_json=json.dumps({"schema": "rfx.port_vi_dump", "dt_s": 1e-12, **frame}),
                 freqs_hz=[4e9], voltages=v, currents=v/50, port_impedances_ohm=[50.],
                 drive_source_voltages=v[:, 0], port_names=["gap"], driven_port_indices=[0])
        dump = load_port_vi_dump_npz(path)
        assert replay_smatrix_from_port_vi_dump(dump).s_params.item() == 0.


def test_new_vi_dump_records_its_frame_and_version(tmp_path):
    from rfx.validation import PortDumpMetadata

    v = np.ones((1, 1, 1))
    path = tmp_path / "new.npz"
    for metadata, frame, value in (({"dt_s": 1e-12}, "power_wave", 2*np.cos(np.pi*.004) - 1),
                                   ({"dt_s": 1e-12, "schema": "rfx.port_vi_dump", "schema_version": 2},
                                    "power_wave", 2*np.cos(np.pi*.004) - 1),
                                   (PortDumpMetadata(commit_hash="test", dt_s=1e-12), "port_branch", 0.)):
        save_port_vi_dump_npz(path, voltages=v, currents=v/50, freqs=[4e9],
                              drive_source_voltages=v[:, 0], metadata=metadata)
        dump = load_port_vi_dump_npz(path)
        assert dump.metadata["schema_version"] == 3
        assert dump.metadata["diagonal_frame"] == frame
        assert replay_smatrix_from_port_vi_dump(dump).s_params.item() == pytest.approx(value)


@pytest.mark.parametrize("version", [{}, {"schema_version": 1}, {"schema_version": 2}])
def test_port_branch_without_a_schema_needs_transmissions(tmp_path, version):
    import json

    path = tmp_path / "legacy.npz"
    fields = _saved_again(path)
    fields["metadata_json"] = json.dumps(dict(version, diagonal_frame="port_branch"))
    for production in (fields.pop("production_smatrix"), None):
        np.savez(path, **fields, **({} if production is None else dict(production_smatrix=production)))
        dump = load_port_vi_dump_npz(path)
        save_port_vi_dump_npz(path, voltages=dump.voltages, currents=dump.currents, freqs=dump.freqs,
                              port_impedances=dump.port_impedances, metadata=dump.metadata)
        for record in (dump, load_port_vi_dump_npz(path)):
            if production is None:
                with pytest.raises(ValueError, match="sign"):
                    replay_smatrix_from_port_vi_dump(record)
            else:
                assert record.metadata["schema_version"] == 3
                np.testing.assert_allclose(replay_smatrix_from_port_vi_dump(record).s_params, production, rtol=1e-6)
