"""Measure returned Kottke PEC slab S against the independent TE10 slab."""

import gc
import json
import math
import sys
import time

import jax
import numpy as np
import pytest

from rfx import Box, Simulation


A, B, LENGTH = 0.02286, 0.01016, 0.12192
SLAB_LO, SLAB_HI = 0.05588, 0.06096
FREQS = np.array([8e9, 10e9, 12e9])
MESHES = ((18, 32), (27, 48), (36, 64))
DURATIONS = (5e-9, 10e-9, 20e-9)


def _serial(value):
    """Preserve numerical witness arrays and complex values in the receipt."""
    if isinstance(value, jax.Array):
        return np.asarray(value).tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    raise TypeError(f"Unsupported evidence value {type(value).__name__}")


def _emit(kind, **values):
    """Write complete measurement evidence to stderr."""
    print("KOTTKE_SLAB " + json.dumps({"kind": kind, **values}, default=_serial),
          file=sys.stderr, flush=True)


def _expected():
    """Continuum TE10 Airy slab in vacuum, without rfx numerical helpers."""
    k0 = 2 * np.pi * FREQS / 299792458.0
    beta_vacuum = np.sqrt(k0**2 - (np.pi / A)**2)
    beta_slab = np.sqrt(4.0 * k0**2 - (np.pi / A)**2)
    interface_r = (beta_vacuum - beta_slab) / (beta_vacuum + beta_slab)
    phase = np.exp(-1j * beta_slab * (SLAB_HI - SLAB_LO))
    denominator = 1 - interface_r**2 * phase**2
    return np.abs(np.stack((interface_r * (1 - phase**2) / denominator,
                           (1 - interface_r**2) * phase / denominator)))


def _scene(order, layers):
    """Keep physical geometry fixed while refining the uniform grid."""
    sim = Simulation(freq_max=12e9, domain=(LENGTH, A, B), dx=A / order,
                     cpml_layers=layers,
                     boundary={"x": "cpml", "y": "pec", "z": "pec"})
    sim.add_material("slab", eps_r=4.0)
    sim.add(Box((SLAB_LO, 0.0, 0.0), (SLAB_HI, A, B)), material="slab")
    for position, direction, name in ((0.02032, "+x", "left"),
                                      (0.10160, "-x", "right")):
        sim.add_waveguide_port(position, direction=direction, mode=(1, 0),
                               freqs=FREQS, f0=10e9, bandwidth=0.4, name=name)
    return sim


def _geometry(sim, order):
    """Read built geometry through the public diagnostic before any solve."""
    geometry = sim.realized_geometry()
    domain = [{"axis": row.axis, "cells": row.n_cells, "length_m": row.length_m,
               "declared_m": row.declared_length_m, "padding": row.padding}
              for row in geometry.domain]
    entities = [{"label": entity.label, "kind": entity.kind, "name": entity.name,
                 "cells": entity.n_cells,
                 "axes": [{"axis": axis.axis, "cell_range": axis.cell_range,
                           "bounds_m": axis.bounds_m, "extent_m": axis.extent_m,
                           "declared_bounds_m": axis.declared_bounds_m}
                          for axis in entity.axes]}
                for entity in geometry.entities]
    _emit("geometry", order=order, domain=domain, entities=entities,
          dt_s=geometry.dt)
    tolerance = 64 * np.finfo(float).eps * LENGTH
    assert all(abs(row.length_m - target) <= tolerance
               for row, target in zip(geometry.domain, (LENGTH, A, B)))
    slab_axes = [entity.axes for entity in geometry.entities
                 if len(entity.axes) == 3 and all(
                     abs(axis.extent_m - target) <= tolerance
                     for axis, target in zip(entity.axes, (SLAB_HI - SLAB_LO, A, B)))]
    assert len(slab_axes) == 1, "Cannot compare an unverified realized slab"
    return float(geometry.dt)


def _witness_passed(row):
    """Require every device/reference run and every sampled frequency bin."""
    if not isinstance(row, dict) or row.get("status") != "pass":
        return False
    runs = row.get("runs")
    if runs is not None:
        return bool(runs) and all(_witness_passed(run) for run in runs)
    shares = np.asarray(row.get("share_per_bin", ()), dtype=float)
    return bool(shares.shape == FREQS.shape and np.isfinite(shares).all()
                and (shares <= 1e-2).all() and not row.get("source_dominated", False))


def _measure_slab(order, layers, duration, expected):
    """Measure one fixed slab with its actual geometry and settling witness."""
    sim = _scene(order, layers)
    dt = _geometry(sim, order)
    steps = math.ceil(duration / dt)
    started = time.monotonic()
    result = sim.compute_waveguide_s_matrix(
        n_steps=steps, normalize="flux", subpixel_smoothing="kottke_pec")
    s = np.asarray(result.s_params)
    actual = np.abs(s[[0, 1], 0, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        error_db = 20 * np.log10(actual / expected)
    witness = result.settling_witness
    witnessed = bool(witness) and len(witness) == 2 and all(
        _witness_passed(row) for row in witness)
    _emit("returned", order=order, duration_s=duration, steps=steps,
          elapsed_s=time.monotonic() - started, s_real=s.real, s_imag=s.imag,
          s_abs=np.abs(s), magnitude_error_db=error_db,
          reference_planes_m=result.reference_planes,
          settling_db=result.settling_db, settling_witness=witness,
          witnessed=witnessed, column_power=np.sum(np.abs(s)**2, axis=0),
          sigma_max=np.linalg.svd(np.moveaxis(s, -1, 0), compute_uv=False)[:, 0])
    assert np.isfinite(s).all(), "Non-finite public returned S"
    assert not np.all(actual[0] == 0), "Exactly zero dielectric reflection"
    observed = {"order": order, "duration_s": duration,
                "magnitude": actual, "error_db": error_db,
                "witnessed": witnessed}
    del result, sim
    jax.clear_caches()
    gc.collect()
    return observed


def _assert_witnessed_magnitude(observed):
    """Judge only witnessed curves against the unchanged closed-form bar."""
    assert all(row["witnessed"] for row in observed), "Cannot judge: final per-bin witness unavailable"
    assert all(np.isfinite(row["error_db"]).all()
               and (np.abs(row["error_db"]) <= 2).all() for row in observed), "Outside existing v2 magnitude bar"


@pytest.mark.slow
def test_kottke_default_reference_dielectric_slab_coverage():
    """Compare three meshes and three record lengths with the TE10 slab."""
    expected = _expected()
    _emit("design", freqs_hz=FREQS, expected_magnitude=expected,
          durations_s=DURATIONS, meshes=MESHES)
    observed = [_measure_slab(order, layers, duration, expected)
                for order, layers in MESHES for duration in DURATIONS]
    _emit("complete-curves", observations=observed)
    final = [row for row in observed if row["duration_s"] == DURATIONS[-1]]
    _assert_witnessed_magnitude(final)
    errors = np.abs(np.stack([row["error_db"] for row in final]))
    assert (np.diff(errors, axis=0) < 0).all(), "S11 and S21 magnitude errors must fall with refinement"


def test_kottke_default_reference_coarse_slab():
    """Pin nonzero returned dielectric reflection on the judged coarse mesh."""
    expected = _expected()
    observed = _measure_slab(*MESHES[0], DURATIONS[-1], expected)
    _assert_witnessed_magnitude([observed])
