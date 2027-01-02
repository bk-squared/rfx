"""Neural surrogate data export API.

Provides utilities to export parametric sweep results as training data
for neural network surrogates, and to export simulation geometry as
signed distance fields (SDFs) for geometry-conditioned neural operators.

Typical workflow::

    sr = parametric_sweep(factory, "width", widths, n_steps=500)
    export_training_data(sr, output_path="sweep_data.npz")

    sim = Simulation(freq_max=10e9, domain=(...))
    sim.add(Box(...), material="substrate")
    sdf = export_geometry_sdf(sim, resolution=1e-3)
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rfx.api import Simulation
    from rfx.sweep import SweepResult
    from rfx.vmap_sweep import VmapSweepResult

from pathlib import Path

import jax
import numpy as np


def _normalize_npz_output_path(output_path: str | Path) -> Path:
    """Return the exact .npz destination path that np.savez will write."""
    path = Path(output_path)
    if not str(path).endswith(".npz"):
        path = Path(f"{path}.npz")
    return path


def export_training_data(
    sweep_result: SweepResult | VmapSweepResult,
    *,
    output_path: str | Path,
    format: str = "npz",
) -> Path:
    """Export parametric sweep results as neural network training data.

    From a ``SweepResult`` or ``VmapSweepResult``, creates arrays:

    - **inputs** : parameter values, shape ``(n_samples, 1)``
    - **outputs** : time-series probe data, shape ``(n_samples, n_steps, n_probes)``.
    - **dt** : time step in seconds for each output row, shape ``(n_samples,)``.
      Two rows can have different time steps on an automatic mesh. Use
      ``dt[i]`` for the sample spacing of ``outputs[i]``. If no row supplies
      a time step, the archive omits ``dt``.
    - **param_name** : name of the swept parameter.
    - **s_params** and **freqs** : S-parameters and frequency axis when available.

    Supply S-parameters for every sweep sample or omit them for all samples.
    The archive has one shared frequency axis. Supplied vectors must agree
    in value and order. When exporting S-parameters, provide a matching
    vector for every sample or omit frequencies for all samples.

    Parameters
    ----------
    sweep_result : SweepResult or VmapSweepResult
        Output of ``parametric_sweep`` or ``vmap_material_sweep``.
        Each parameter value must have one output sample. A missing sample
        axis or mismatched count raises ``ValueError`` before writing.
    output_path : str or Path
        Destination file path.
    format : ``"npz"``
        Output format (currently only NumPy ``.npz`` is supported).

    Returns
    -------
    Path
        The written file path.

    Raises
    ------
    ValueError
        If the format or sweep result type is unsupported, sample counts
        disagree, supplied time steps do not give one finite positive
        value per sample, only some samples have S-parameters, or the
        samples cannot share one frequency axis.
    """
    if format != "npz":
        raise ValueError(f"Unsupported format {format!r}; use 'npz'")

    output_path = _normalize_npz_output_path(output_path)

    param_values = np.asarray(sweep_result.param_values)
    inputs = param_values.reshape(-1, 1)

    save_dict: dict[str, np.ndarray] = {
        "inputs": inputs,
        "param_name": np.array(sweep_result.param_name),
    }

    if hasattr(sweep_result, "results"):
        ts_list = []
        dt_list = []
        s_params_list = []
        freqs = None
        missing_freqs = None
        for index, r in enumerate(sweep_result.results):
            ts_list.append(np.asarray(r.time_series))
            dt_list.append(getattr(r, "dt", None))
            sp = getattr(r, "s_params", None)
            if sp is not None:
                s_params_list.append(np.asarray(sp))
            f = getattr(r, "freqs", None)
            if f is None:
                missing_freqs = index
                continue
            axis = np.asarray(f)
            if axis.ndim != 1:
                raise ValueError(f"results[{index}].freqs must be one-dimensional")
            if sp is not None and s_params_list[-1].shape[-1:] != axis.shape:
                raise ValueError(f"results[{index}].freqs length does not match s_params")
            if freqs is not None and not np.array_equal(axis, freqs):
                raise ValueError(f"results[{index}].freqs differs from the shared frequency axis")
            freqs = axis

        save_dict["outputs"] = np.stack(ts_list, axis=0)
        steps = dt_list if any(step is not None for step in dt_list) else None

        if s_params_list:
            if len(s_params_list) != len(ts_list):
                raise ValueError(
                    f"Sweep has s_params for {len(s_params_list)} of {len(ts_list)} samples. "
                    "Provide s_params for every sample or omit them for all samples."
                )
            if freqs is not None and missing_freqs is not None:
                raise ValueError(f"results[{missing_freqs}].freqs is missing for a shared frequency axis")
            save_dict["s_params"] = np.stack(s_params_list, axis=0)

        if freqs is not None:
            save_dict["freqs"] = freqs

    elif hasattr(sweep_result, "time_series"):
        save_dict["outputs"] = np.asarray(sweep_result.time_series)
        steps = getattr(sweep_result, "dt", None)
    else:
        raise ValueError(
            f"Unrecognised sweep_result type: {type(sweep_result).__name__}"
        )

    outputs = save_dict["outputs"]
    if outputs.ndim == 0:
        raise ValueError("Sweep outputs must have a sample axis")
    if outputs.shape[0] != inputs.shape[0]:
        raise ValueError(
            f"Sweep sample count mismatch (parameter values={inputs.shape[0]}, "
            f"output samples={outputs.shape[0]})"
        )

    if steps is not None:
        message = "Sweep dt must give one finite positive time step per sample"
        try:
            dt = np.asarray(steps)
        except ValueError as exc:
            raise ValueError(message) from exc
        if (dt.shape != (outputs.shape[0],) or dt.dtype.kind not in "iuf"
                or not np.all(np.isfinite(dt) & (dt > 0))):
            raise ValueError(message)
        save_dict["dt"] = dt

    from rfx.io import _save_npz

    _save_npz(output_path, **save_dict)
    return output_path


def _sheet_footprint_on_samples(shape, x, y, z, *, name):
    """A declared SHEET's footprint on the SDF sample lattice.

    Built by the contract's own :func:`sheet_spec_from_shape`, applied to
    the exporter's sample lines instead of the solver's node lines, so the
    exporter cannot drift from the realization rule: normal = the thinnest
    bounding-box axis, plane = the nearest sample plane to the shape's
    mid-plane (an exact half-sample tie resolves LOWER), footprint = the
    drawn rectangle sampled CLOSED on the two in-plane axes (any other
    shape: its cross-section at its own mid-plane).
    """
    from rfx.geometry.rasterize_grid import (
        GridCoords, axis_cell_sizes, sheet_spec_from_shape)

    coords = GridCoords(x=x, y=y, z=z, shape=(x.size, y.size, z.size))
    sizes = tuple(axis_cell_sizes(v) for v in (x, y, z))
    try:
        spec = sheet_spec_from_shape(shape, coords, sizes, name=name)
    except ValueError as exc:
        raise ValueError(
            f"export_geometry_sdf: sheet {name!r} cannot be placed on the "
            f"SDF sample lattice — {exc} A sheet is zero-thickness, so it is "
            "exported as ONE sample layer; if it falls between samples or "
            "its footprint covers none, pass a finer `resolution=`. It is "
            "not dropped silently (the vanished-metal class)."
        ) from exc
    return np.asarray(spec.footprint, dtype=bool)


def _paint_kind(sim, entry) -> str:
    """How the solver paints a shape: metal joins, any other material replaces, vacuum clears."""
    from rfx.core.jax_utils import is_tracer
    from rfx._internal._precision import resolve_coefficient_dtype
    from rfx._traced_check import traced_check
    from rfx.errors import RfxRefusal
    from rfx.materials.library import MATERIAL_LIBRARY
    from rfx.model.materials import assembled_as_pec

    if assembled_as_pec(sim, entry):
        return "metal"
    mat = sim._resolve_material(entry.material_name)
    if mat.debye_poles or mat.lorentz_poles:
        return "body"
    values = [jax.lax.stop_gradient(value) if is_tracer(value) else value
              for value in (mat.eps_r, mat.mu_r, mat.sigma, mat.chi3)]
    air = MATERIAL_LIBRARY["air"]
    vacuums = ((1., 1., 0., 0.), (air["eps_r"], 1., air["sigma"], 0.))
    dtype = resolve_coefficient_dtype(sim._precision)

    def clear(*numbers):
        return np.any(np.all(np.asarray(numbers, dtype=dtype) == np.asarray(vacuums, dtype=dtype), axis=1))

    if not any(map(is_tracer, values)):
        return "vacuum" if clear(*map(np.asarray, values)) else "body"

    def still_a_body(*numbers):
        if clear(*map(np.asarray, numbers)):
            raise RfxRefusal(
                f"export_geometry_sdf: material {entry.material_name!r} is vacuum at this value, so its shape is a hole. "
                "jax.jit or jax.vmap hid the value and the shape was exported as a body; call the export outside the transform.")

    traced_check("export_geometry_sdf", f"material {entry.material_name!r}", still_a_body, *values)
    return "body"


def _painted(masks, shape) -> np.ndarray:
    """Solid samples after the shapes are painted in order. Metal stays under a later shape."""
    metal, body = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    for kind, mask in masks:
        if kind == "metal":
            metal |= mask
        elif kind == "vacuum":
            body &= ~mask
        else:
            body |= mask
    return metal | body


def _with_samples_behind_walls(sim, occupied, samplers, lines, sampling):
    """Occupancy with one more sample behind each metal or magnetic wall, and the domain's place in it.

    A shape that ends at such a wall has its boundary there. Behind an absorbing or a
    periodic face it goes on, as in a run, so no sample is added. A 2-D model has no z faces.
    """
    from rfx.boundaries.serialization import face_label

    walls = {face for face, kind in face_label(sim)[1].items() if kind in ("pec", "pmc")}
    wider, inner = [], []
    for axis, line, step in zip("xyz", lines, sampling, strict=True):
        lo, hi = (line.size > 1 and f"{axis}_{side}" in walls for side in ("lo", "hi"))
        wider.append(np.concatenate([[line[0] - step] * lo, line, [line[-1] + step] * hi]))
        inner.append(slice(int(lo), int(lo) + line.size))
    full = _painted([(kind, np.asarray(sample(*wider), dtype=bool)) for kind, sample in samplers],
                    tuple(line.size for line in wider))
    full[tuple(inner)] = occupied
    return full, tuple(inner)


def _refuse_traced_size(sim, resolution):
    """Refuse a traced size, position or resolution: inside-or-outside samples have no derivative by them."""
    from rfx._traced_inputs import NonDifferentiableEntry, _has_tracer, _value_rows
    from rfx.geometry.composite import entry_labels

    inputs = [("resolution", resolution)]
    inputs += [(f"the shape of {label}", entry.shape) for label, entry in zip(entry_labels(sim), sim._geometry)]
    for name, value in inputs:
        if _has_tracer(value, value_rows=_value_rows(value)):
            raise NonDifferentiableEntry(
                f"export_geometry_sdf: {name} is traced. The distances come from samples that are inside or outside a "
                "shape, so their derivative by a size or a position would be zero. Call the export with plain numbers "
                "outside the JAX transform, and take a difference between two sizes for a slope.")


def export_geometry_sdf(
    sim: Simulation,
    *,
    resolution: float = 1e-3,
) -> np.ndarray:
    """Export simulation geometry as a signed distance field.

    Builds a 3-D grid at the requested *resolution* covering the
    simulation domain and samples each shape at node coordinates. A Box
    face flush with the domain's high edge may fall just outside the last
    sample plane. A shape covering no sample point raises ValueError naming
    ``geometry[i]``, including dielectrics; use a finer ``resolution``.
    The SDF is approximated from the binary mask via a distance transform:

    - negative inside geometry (material regions). Shapes are painted in order as in a
      run, so a vacuum shape added after a dielectric is a hole in it. Metal stays metal
    - positive outside
    - magnitude = approximate Euclidean distance to the nearest boundary
      (in metres). A shape that ends at a metal or magnetic wall of the
      domain has a boundary there; at an absorbing or periodic face it
      continues

    This is suitable as input to geometry-conditioned neural operators
    (e.g., DeepONet, Fourier Neural Operator).

    A size, a position or the ``resolution`` traced by ``jax.grad`` or another transform is refused by name.

    **Sheets.** A conductor declared as a sheet — ``add_thin_conductor``,
    or a zero-thickness PEC Box, which is the same declaration (lattice
    ownership contract §1.5) — has no interior, so a containment test
    finds it only if its plane happens to land exactly on a sample. Before
    this it did not land: ``add_thin_conductor`` sheets are not in
    ``sim._geometry`` at all and never reached the exporter, so every
    sheet-declared ground plane, patch and trace was missing from the
    exported training data with no error anywhere.

    A zero-thickness region cannot be represented in a sampled occupancy
    field as zero thickness. The convention here, stated rather than
    inferred: **a sheet occupies exactly ONE sample layer** — the sample
    plane nearest its declared mid-plane, with the drawn footprint sampled
    closed in-plane — so the sheet's apparent thickness in the SDF is one sample,
    not zero. That is the same realization rule the solve uses (a sheet is
    one node plane); only the lattice differs. A sheet whose plane or
    footprint cannot be placed on this lattice raises rather than
    vanishing — refine ``resolution``.

    Parameters
    ----------
    sim : Simulation
        A configured simulation with geometry added.
    resolution : float
        Spatial resolution of the SDF grid (metres). Default 1 mm.

    Returns
    -------
    sdf : ndarray, shape (Nx, Ny, Nz)
        Signed distance field in metres.
    """
    from rfx.model.wall_loss import refuse_wall_loss
    refuse_wall_loss(sim, "export_geometry_sdf")
    if getattr(sim, "_pinned_sheets", ()):
        raise ValueError(
            "export_geometry_sdf cannot place add_pinned_sheet sheets; "
            "they would be missing: pinned sheets are declared by mesh node "
            "index, so their position is undefined on the exporter's own lattice"
        )

    _refuse_traced_size(sim, resolution)
    if getattr(sim, "_coaxial_ports", ()):
        raise ValueError(
            "export_geometry_sdf does not export coaxial port conductors; "
            "they would be missing"
        )

    domain = sim._domain
    nx = max(int(np.ceil(domain[0] / resolution)), 1)
    ny = max(int(np.ceil(domain[1] / resolution)), 1)
    nz = max(int(np.ceil(domain[2] / resolution)), 1)

    x = np.linspace(0, domain[0], nx)
    y = np.linspace(0, domain[1], ny)
    z = np.linspace(0, domain[2], nz)

    size = (nx, ny, nz)
    samplers, masks = [], []

    from rfx.geometry.composite import entry_labels
    for label, entry in zip(entry_labels(sim), sim._geometry):
        shape = entry.shape
        kind = _paint_kind(sim, entry)
        lo_b = getattr(shape, "corner_lo", None)
        hi_b = getattr(shape, "corner_hi", None)
        if lo_b is not None and hi_b is not None and kind == "metal":
            zero = [i for i in range(3)
                    if float(hi_b[i]) - float(lo_b[i]) == 0.0]
            if len(zero) == 1:
                samplers.append((kind, partial(
                    _sheet_footprint_on_samples, shape, name=f"{label} 'pec'")))
                masks.append((kind, samplers[-1][1](x, y, z)))
                continue
        try:
            mask = np.asarray(shape.mask_on_coords(x, y, z), dtype=bool)
            if mask.shape != size:
                raise ValueError(
                    f"mask shape {mask.shape} does not match {size}")
        except TimeoutError:
            raise
        except Exception as exc:
            raise ValueError(
                f"{label} ({type(shape).__name__}) cannot be "
                "evaluated on the SDF samples; it would be missing "
                "from the exported geometry"
            ) from exc
        if not np.any(mask):
            raise ValueError(
                f"{label} ({type(shape).__name__}) realizes no SDF "
                f"sample at resolution={resolution} m; it would be missing "
                "— refine resolution"
            )
        samplers.append((kind, shape.mask_on_coords))
        masks.append((kind, mask))

    for ti, tc in enumerate(getattr(sim, "_thin_conductors", ()) or ()):
        samplers.append(("metal", partial(
            _sheet_footprint_on_samples, tc.shape, name=f"thin_conductor[{ti}]")))
        masks.append(("metal", samplers[-1][1](x, y, z)))
    occupied = _painted(masks, size)

    sampling = tuple(length / (n - 1) if n > 1 else resolution
                     for length, n in zip(domain, (nx, ny, nz)))

    try:
        from scipy.ndimage import distance_transform_edt
        dist_outside = distance_transform_edt(~occupied, sampling=sampling)
        full, inner = _with_samples_behind_walls(sim, occupied, samplers, (x, y, z), sampling)
        dist_inside = distance_transform_edt(full, sampling=sampling)[inner]
        sdf = dist_outside - dist_inside
    except ImportError:
        spacing = min(sampling)
        sdf = np.where(occupied, -spacing, spacing).astype(np.float64)

    return sdf.astype(np.float64)
