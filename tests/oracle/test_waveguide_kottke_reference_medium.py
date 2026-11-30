"""The actual reference-update TE10 cutoff uses the resolved guide fill."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.sparams import waveguide


class _ReferenceCaptured(BaseException):
    """End the public calculator after it has formed actual solver inputs."""


def _capture_reference(monkeypatch, cells, eps_r, normalize):
    """Reach the real normalized extractor without running its time loop."""
    a, b, length = 0.02286, 0.01016, 0.0762
    dx = a / cells
    freqs = np.array([4e9, 5e9, 6e9] if eps_r == 4 else [8e9, 10e9, 12e9])
    sim = Simulation(
        freq_max=12e9, domain=(length, a, b), dx=dx, cpml_layers=8,
        boundary={"x": "cpml", "y": "pec", "z": "pec"},
    )
    sim.add_material("fill", eps_r=eps_r)
    sim.add(Box((-0.05, -0.05, -0.05), (length + 0.05, a + 0.05, b + 0.05)), material="fill")
    for position, direction, name in ((0.02, "+x", "left"), (0.056, "-x", "right")):
        sim.add_waveguide_port(
            position, direction=direction, mode=(1, 0), freqs=freqs,
            f0=float(freqs[1]), bandwidth=0.4, name=name,
        )
    captured = {}

    def capture(grid, device_materials, reference_materials, cfgs, n_steps, **kwargs):
        captured.update(grid=grid, materials=reference_materials, cfgs=cfgs,
                        inv_eps=kwargs["ref_aniso_inv_eps"])
        raise _ReferenceCaptured

    name = ("extract_waveguide_s_matrix_flux" if normalize == "flux"
            else "extract_waveguide_s_params_normalized")
    with monkeypatch.context() as patch:
        patch.setattr(waveguide, name, capture)
        with pytest.raises(_ReferenceCaptured):
            sim.compute_waveguide_s_matrix(
                n_steps=10, normalize=normalize, subpixel_smoothing="kottke_pec",
            )
    return captured


def _cutoff_row(captured, cells, eps_r, normalize):
    """Diagonalize an independent Dirichlet curl-curl matrix, in SI units."""
    grid = captured["grid"]
    nx, ny, nz = grid.shape
    cfgs = captured["cfgs"]
    assert all(cfg.medium.eps_r == eps_r and cfg.medium.mu_r == 1 for cfg in cfgs)
    np.testing.assert_allclose(np.asarray(captured["materials"].eps_r), eps_r, rtol=0, atol=0)
    assert ny - 1 == cells
    width = float(grid.node_of("y", ny - 1) - grid.node_of("y", 0))
    inv_ez = np.asarray(captured["inv_eps"][2], dtype=float)[nx // 2, 1:ny - 1, nz // 2]
    gradient = np.diff(np.eye(ny), axis=0)[:, 1:-1] / float(grid.dx)
    root = np.sqrt(inv_ez)
    operator = root[:, None] * (gradient.T @ gradient) * root[None, :]
    eigenvalue = np.linalg.eigvalsh(operator)[0]
    c0 = 299792458.0
    cutoff = np.arcsin(c0 * float(grid.dt) * np.sqrt(eigenvalue) / 2) / (np.pi * float(grid.dt))
    expected = c0 / (2 * width * np.sqrt(eps_r))
    return dict(cells=cells, eps_r=eps_r, normalize=normalize, width_m=width,
                inv_ez_min=float(inv_ez.min()), inv_ez_max=float(inv_ez.max()),
                reference_update_cutoff_hz=float(cutoff), closed_form_cutoff_hz=expected,
                relative_error=float(cutoff / expected - 1),
                port_config_cutoffs_hz=[float(cfg.f_cutoff) for cfg in cfgs])


@pytest.mark.parametrize("eps_r", [1.0, 4.0])
@pytest.mark.parametrize("normalize", [True, "flux"])
def test_reference_update_cutoff_matches_filled_guide(monkeypatch, eps_r, normalize):
    """The three-mesh reference-operator cutoff approaches the filled-guide form."""
    rows = [_cutoff_row(_capture_reference(monkeypatch, cells, eps_r, normalize),
                        cells, eps_r, normalize) for cells in (18, 36, 72)]
    for row in rows:
        print("REFERENCE_OPERATOR_CUTOFF " + json.dumps(row, sort_keys=True), file=sys.stderr)
    errors = np.abs([row["relative_error"] for row in rows])
    assert np.all(errors <= 0.01), rows
    assert errors[2] < errors[1] < errors[0], rows
