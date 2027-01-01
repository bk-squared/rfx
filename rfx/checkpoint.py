"""HDF5 checkpoint save/load for FDTD state and simulation results.

Supports saving and restoring:
- Full FDTD field state (ex, ey, ez, hx, hy, hz)
- Grid metadata (shape, dx, dt, freq_max)
- Field snapshots from mid-simulation recording
- Material arrays
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rfx.grid import Grid
    from rfx.model.graded_grid import NonUniformGrid

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from rfx._internal._precision import resolve_field_dtype
from rfx.core.yee import FDTDState, MaterialArrays, lumped_components, lumped_total
from rfx.io import _hdf5_output


def _require_h5py():
    try:
        import h5py
    except ImportError as error:
        raise ImportError(
            "h5py is required for checkpoint save/load. "
            "Install with: pip install h5py"
        ) from error
    return h5py


def _write_grid(f, grid) -> None:
    """Write the mesh; a graded one also stores its cell widths, and has no ``freq_max`` or ``mode`` of its own."""
    from rfx.model.graded_grid import NonUniformGrid

    g = f.create_group("grid")
    g.attrs["shape"] = list(grid.shape)
    for name in ("dx", "dt", "freq_max", "mode", "cpml_layers"):
        if hasattr(grid, name):
            g.attrs[name] = getattr(grid, name)
    if isinstance(grid, NonUniformGrid):
        for axis in "xyz":
            g.create_dataset(f"cells_{axis}", data=np.asarray(grid.cells(axis)))


def _read_grid(g) -> dict:
    metadata = {**g.attrs, **{name: g[name][:] for name in g}}
    metadata["shape"] = tuple(metadata["shape"])
    return metadata


def save_state(path: str | Path, state: FDTDState, grid: Grid | NonUniformGrid | None = None) -> None:
    """Save FDTD state to an HDF5 file.

    Parameters
    ----------
    path : str or Path
        Output file path (.h5).
    state : FDTDState
        Field state to save.
    grid : Grid, NonUniformGrid or None
        If provided, the mesh is stored too: ``result.grid`` of any run.
    """
    _require_h5py()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with _hdf5_output(path) as f:
        grp = f.create_group("state")
        for name in ("ex", "ey", "ez", "hx", "hy", "hz"):
            grp.create_dataset(name, data=np.array(getattr(state, name)))
        grp.attrs["step"] = int(state.step)

        if grid is not None:
            _write_grid(f, grid)


def _read_checkpoint_array(dataset):
    dtype = dataset.dtype.newbyteorder("=")
    target = jax.dtypes.canonicalize_dtype(dtype)
    if target != dtype:
        raise ValueError(
            f"Checkpoint dataset {dataset.name} stores {dtype}, but JAX would "
            f"load it as {target}. Read the file inside `with jax.enable_x64():` "
            "on a backend that supports 64-bit values."
        )
    resolve_field_dtype("float64" if dtype in (np.float64, np.complex128) else "float32")
    return jnp.array(dataset[:])


def load_state(path: str | Path) -> tuple[FDTDState, dict]:
    """Load FDTD state from an HDF5 file.

    Read double-precision fields inside ``with jax.enable_x64():``.
    A read that would narrow a saved field raises ``ValueError``.

    Returns
    -------
    state : FDTDState
    metadata : dict
        Grid metadata if it was saved, otherwise empty dict. A graded mesh
        gives its cell widths in m as ``cells_x``, ``cells_y`` and ``cells_z``.
    """
    h5py = _require_h5py()
    path = Path(path)

    with h5py.File(path, "r") as f:
        grp = f["state"]
        fields = {name: _read_checkpoint_array(grp[name]) for name in
                  ("ex", "ey", "ez", "hx", "hy", "hz")}
        step = int(grp.attrs.get("step", 0))

        state = FDTDState(
            **fields,
            step=jnp.array(step, dtype=jnp.int32),
        )

        metadata = {}
        if "grid" in f:
            metadata = _read_grid(f["grid"])

    return state, metadata


def save_snapshots(
    path: str | Path,
    snapshots: dict[str, jnp.ndarray],
    grid=None,
    dt: float | None = None,
    axes: dict | None = None,
) -> None:
    """Save field snapshots to an HDF5 file.

    Parameters
    ----------
    path : str or Path
    snapshots : dict mapping component name to (n_frames, ...) array
    grid : Grid, NonUniformGrid or None
    dt : float or None
        Timestep for time-axis metadata. Also writes the attribute
        ``n_steps``, which (its historical name notwithstanding) is the
        number of FRAMES in the first array, and ``n_frames``, the same
        number under its right name.
    axes : dict[str, SnapshotAxes] or None
        ``Result.snapshot_axes``. Stored per component under
        ``axes/<component>`` -- the sample coordinates, the slice plane and
        the step count and time of every frame -- and returned by
        :func:`load_snapshots` as ``metadata["axes"]``.
    """
    _require_h5py()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with _hdf5_output(path) as f:
        grp = f.create_group("snapshots")
        for name, arr in snapshots.items():
            grp.create_dataset(name, data=np.array(arr))

        if dt is not None:
            n_frames = next(iter(snapshots.values())).shape[0]
            grp.attrs["dt"] = dt
            grp.attrs["n_steps"] = n_frames
            grp.attrs["n_frames"] = n_frames

        if axes is not None:
            agrp = f.create_group("axes")
            for comp, ax in axes.items():
                _write_snapshot_axes(agrp.create_group(comp), ax)

        if grid is not None:
            _write_grid(f, grid)


def load_snapshots(path: str | Path) -> tuple[dict[str, np.ndarray], dict]:
    """Load field snapshots from an HDF5 file.

    Returns
    -------
    snapshots : dict mapping component name to numpy array
    metadata : dict
        The saved snapshot interval takes precedence over the grid step
        in ``metadata["dt"]``. A graded mesh gives its cell widths as
        ``cells_x``, ``cells_y`` and ``cells_z``. The optional ``metadata["axes"]`` holds the
        ``{component: SnapshotAxes}`` saved with ``axes=``, when there are
        any.
    """
    h5py = _require_h5py()
    path = Path(path)

    with h5py.File(path, "r") as f:
        grp = f["snapshots"]
        snapshots = {name: grp[name][:] for name in grp}
        metadata = dict(grp.attrs)

        if "grid" in f:
            metadata = {**_read_grid(f["grid"]), **metadata}

        if "axes" in f:
            metadata["axes"] = {
                comp: _read_snapshot_axes(f["axes"][comp])
                for comp in f["axes"]}

    return snapshots, metadata


def _write_snapshot_axes(grp, ax) -> None:
    """One ``SnapshotAxes`` into an HDF5 group (``None`` as a sentinel)."""
    grp.attrs["component"] = ax.component
    grp.attrs["dims"] = [str(d) for d in ax.dims]
    grp.attrs["stagger"] = np.asarray(ax.stagger, dtype=np.float64)
    grp.attrs["slice_axis"] = "" if ax.slice_axis is None else ax.slice_axis
    grp.attrs["slice_index"] = -1 if ax.slice_index is None else int(ax.slice_index)
    grp.attrs["slice_coord"] = (np.nan if ax.slice_coord is None
                                else float(ax.slice_coord))
    grp.attrs["interval"] = int(ax.interval)
    grp.attrs["n_steps"] = int(ax.n_steps)
    grp.attrs["dt"] = float(ax.dt)
    grp.create_dataset("steps", data=np.asarray(ax.steps, dtype=np.int64))
    grp.create_dataset("times_s", data=np.asarray(ax.times_s, dtype=np.float64))
    cgrp = grp.create_group("coords")
    for name, arr in ax.coords.items():
        cgrp.create_dataset(name, data=np.asarray(arr, dtype=np.float64))


def _read_snapshot_axes(grp):
    from rfx.snapshots import SnapshotAxes

    def _ro(arr):
        arr.flags.writeable = False
        return arr

    dims = tuple(str(d) for d in grp.attrs["dims"])
    slice_axis = str(grp.attrs["slice_axis"]) or None
    slice_index = int(grp.attrs["slice_index"])
    slice_coord = float(grp.attrs["slice_coord"])
    return SnapshotAxes(
        component=str(grp.attrs["component"]),
        dims=dims,
        coords={name: _ro(grp["coords"][name][:]) for name in dims[1:]},
        stagger=tuple(float(v) for v in grp.attrs["stagger"]),
        slice_axis=slice_axis,
        slice_index=None if slice_axis is None else slice_index,
        slice_coord=None if slice_axis is None else slice_coord,
        interval=int(grp.attrs["interval"]),
        n_steps=int(grp.attrs["n_steps"]),
        steps=_ro(grp["steps"][:]),
        times_s=_ro(grp["times_s"][:]),
        dt=float(grp.attrs["dt"]),
    )


def save_materials(path: str | Path, materials: MaterialArrays) -> None:
    """Save cell material arrays and component stamps to HDF5.

    An attached tensor cannot be recovered from these arrays. Saving such
    a material raises ``RfxUnsupported`` before creating or replacing a file.
    """
    from rfx.errors import RfxUnsupported
    if materials.eps_r_cells_xyz is not None or materials.sigma_cells_xyz is not None:
        raise ValueError("save_materials cannot store CellComponents. Save the override arrays "
                         "separately and supply them again to forward().")
    _require_h5py()
    if materials.components is not None and materials.components.has_tensor:
        raise RfxUnsupported(
            "save_materials cannot store attached tensor operands in HDF5. "
            "Reuse the original material or rebuild it with the same grid and tensor inputs."
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with _hdf5_output(path) as f:
        grp = f.create_group("materials")
        grp.attrs["stamps_in_cells"] = False
        grp.create_dataset("eps_r", data=np.array(materials.eps_r))
        grp.create_dataset("sigma", data=np.array(materials.sigma))
        grp.create_dataset("mu_r", data=np.array(materials.mu_r))
        for name, components in (("wire_electric", ("ex", "ey", "ez")),
                                 ("wire_magnetic", ("hx", "hy", "hz")),
                                 ("sigma_lumped", ("ex", "ey", "ez")),
                                 ("eps_r_lumped", ("ex", "ey", "ez")),
                                 ("sigma_film", ("ex", "ey", "ez")),
                                 ("mu_r_wire", ("hx", "hy", "hz"))):
            source = (getattr(materials.wire_factors, name[5:], None) if name.startswith("wire_")
                      else getattr(materials, name, None))
            parts = lumped_components(source)
            for comp, part in zip(components, parts):
                if part is not None:
                    grp.create_dataset(f"{name}_{comp}", data=np.array(part))


def load_materials(path: str | Path) -> MaterialArrays:
    """Load material arrays from an HDF5 file.

    Read double-precision materials inside ``with jax.enable_x64():``.
    A read that would narrow a saved array raises ``ValueError``.
    """
    h5py = _require_h5py()
    path = Path(path)

    with h5py.File(path, "r") as f:
        grp = f["materials"]
        records = {}
        for name, components in (("wire_electric", ("ex", "ey", "ez")),
                                 ("wire_magnetic", ("hx", "hy", "hz")),
                                 ("sigma_lumped", ("ex", "ey", "ez")),
                                 ("eps_r_lumped", ("ex", "ey", "ez")),
                                 ("sigma_film", ("ex", "ey", "ez")),
                                 ("mu_r_wire", ("hx", "hy", "hz"))):
            parts = tuple(
                _read_checkpoint_array(grp[f"{name}_{comp}"])
                if f"{name}_{comp}" in grp else None
                for comp in components)
            records[name] = (None if all(p is None for p in parts)
                             else parts)
        from rfx.model.thin_wire import WireFactors
        factors = None
        if records["wire_electric"] is not None or records["wire_magnetic"] is not None:
            factors = WireFactors(lumped_components(records["wire_electric"]),
                                  lumped_components(records["wire_magnetic"]))
        cells = {name: _read_checkpoint_array(grp[name]) for name in ("eps_r", "sigma")}
        if grp.attrs.get("stamps_in_cells", True):
            for name in cells:
                stamp = lumped_total(records[name + "_lumped"])
                if stamp is not None:
                    cells[name] = cells[name] - stamp
        return MaterialArrays(
            **cells,
            wire_factors=factors,
            mu_r=_read_checkpoint_array(grp["mu_r"]),
            sigma_lumped=records["sigma_lumped"], eps_r_lumped=records["eps_r_lumped"],
            sigma_film=records["sigma_film"], mu_r_wire=records["mu_r_wire"],
        )
