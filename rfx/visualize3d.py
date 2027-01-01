"""3D visualization for rfx FDTD simulations.

Provides geometry rendering, field visualization, and VTK export.
Uses matplotlib 3D as default backend, with optional pyvista for
interactive/publication-quality rendering.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rfx.core.yee import FDTDState
    from rfx.grid import Grid
    from rfx.nonuniform import NonUniformGrid
    from rfx.api import Simulation

import numpy as np

from rfx._plotting import _pyplot


def _mpl3d():
    try:
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except ImportError:
        return None
    return Poly3DCollection


def _pyvista(*, required=False):
    try:
        import pyvista as pv
    except ImportError as exc:
        if required:
            raise ImportError(
                'pyvista is required; pip install "rfx-fdtd[visualization]"'
            ) from exc
        return None
    return pv


def _shape_corners(shape):
    """Return explicit box corners; enclosing bounds do not describe a solid box."""
    if hasattr(shape, "corner_lo") and hasattr(shape, "corner_hi"):
        return shape.corner_lo, shape.corner_hi
    if hasattr(shape, "corner1") and hasattr(shape, "corner2"):
        return shape.corner1, shape.corner2
    return None


def _box_faces(p0, p1, color="C0", alpha=0.3):
    """Generate 6 face polygons for a box defined by corners p0, p1."""
    x0, y0, z0 = p0
    x1, y1, z1 = p1
    verts = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]
    return verts


def plot_geometry_3d(
    sim: Simulation,
    *,
    show_domain: bool = True,
    show_ports: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (10, 8),
    scale: float = 1e3,
    scale_label: str = "mm",
    backend: str = "auto",
) -> object:
    """Render simulation geometry in 3D.

    Parameters
    ----------
    sim : Simulation
        rfx Simulation object with geometry and ports defined.
    show_domain : bool
        Show the computational domain wireframe.
    show_ports : bool
        Show port locations as arrows.
    title : str or None
        Plot title.
    figsize : tuple
        Figure size.
    scale : float
        Coordinate scale factor (default 1e3 for mm).
    scale_label : str
        Unit label for axes.
    backend : str
        "auto" (pyvista if available, else matplotlib), "matplotlib", or "pyvista".

    Returns
    -------
    Figure (matplotlib) or Plotter (pyvista)
    """
    use_pyvista = backend in ("auto", "pyvista") and _pyvista(required=backend == "pyvista") is not None

    if use_pyvista:
        return _plot_geometry_pyvista(sim, show_domain, show_ports, title, scale, scale_label)

    return _plot_geometry_mpl(sim, show_domain, show_ports, title, figsize, scale, scale_label)


def _plot_geometry_mpl(sim, show_domain, show_ports, title, figsize, scale, scale_label):
    """Matplotlib geometry renderer (3D if available, 2D multi-view fallback)."""
    plt = _pyplot()

    domain = sim._domain
    s = scale

    mat_colors = {
        "pec": ("gold", 0.6),
        "copper": ("orange", 0.6),
        "aluminum": ("silver", 0.5),
    }
    default_colors = [
        ("C0", 0.25), ("C1", 0.25), ("C2", 0.25),
        ("C3", 0.25), ("C4", 0.25),
    ]

    Poly3DCollection = _mpl3d()
    if Poly3DCollection is not None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")

        color_idx = 0
        for entry in sim._geometry:
            mat_name = entry.material_name.lower()
            shape = entry.shape
            if mat_name in mat_colors:
                color, alpha = mat_colors[mat_name]
            else:
                color, alpha = default_colors[color_idx % len(default_colors)]
                color_idx += 1
            corners = _shape_corners(shape)
            if corners is not None:
                c1, c2 = corners
                p0 = tuple(c * s for c in c1)
                p1 = tuple(c * s for c in c2)
                faces = _box_faces(p0, p1)
                poly = Poly3DCollection(faces, alpha=alpha, facecolor=color,
                                        edgecolor="k", linewidth=0.5)
                ax.add_collection3d(poly)

        if show_domain:
            dx, dy, dz = [d * s for d in domain]
            for z in [0, dz]:
                ax.plot([0, dx, dx, 0, 0], [0, 0, dy, dy, 0], [z] * 5,
                        "k--", alpha=0.3, linewidth=0.5)
            for x, y in [(0, 0), (dx, 0), (dx, dy), (0, dy)]:
                ax.plot([x, x], [y, y], [0, dz], "k--", alpha=0.3, linewidth=0.5)

        if show_ports:
            axis_map = {"ex": 0, "ey": 1, "ez": 2}
            for pe in sim._ports:
                pos = [c * s for c in pe.position]
                direction = [0, 0, 0]
                ax_idx = axis_map.get(pe.component, 2)
                extent = (pe.extent or sim._domain[ax_idx] * 0.05) * s
                direction[ax_idx] = extent
                ax.quiver(*pos, *direction, color="red", arrow_length_ratio=0.3,
                          linewidth=2)

        ax.set_xlabel(f"x ({scale_label})")
        ax.set_ylabel(f"y ({scale_label})")
        ax.set_zlabel(f"z ({scale_label})")
        ax.set_title(title or "Simulation Geometry")

        dx, dy, dz = [d * s for d in domain]
        max_range = max(dx, dy, dz) / 2
        mid = [dx / 2, dy / 2, dz / 2]
        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
        fig.tight_layout()
        return fig

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    view_labels = [
        ("x", "y", "XY (top)"),
        ("x", "z", "XZ (front)"),
        ("y", "z", "YZ (side)"),
    ]
    coord_map = {"x": 0, "y": 1, "z": 2}

    for ax, (h_label, v_label, vtitle) in zip(axes, view_labels):
        h_idx, v_idx = coord_map[h_label], coord_map[v_label]
        color_idx = 0

        for entry in sim._geometry:
            mat_name = entry.material_name.lower()
            shape = entry.shape
            if mat_name in mat_colors:
                color, alpha = mat_colors[mat_name]
            else:
                color, alpha = default_colors[color_idx % len(default_colors)]
                color_idx += 1
            corners = _shape_corners(shape)
            if corners is not None:
                c1, c2 = corners
                h0, h1 = c1[h_idx] * s, c2[h_idx] * s
                v0, v1 = c1[v_idx] * s, c2[v_idx] * s
                rect = plt.Rectangle((h0, v0), h1 - h0, v1 - v0,
                                      facecolor=color, alpha=alpha,
                                      edgecolor="k", linewidth=0.5)
                ax.add_patch(rect)

        if show_domain:
            dh, dv = domain[h_idx] * s, domain[v_idx] * s
            rect = plt.Rectangle((0, 0), dh, dv, fill=False,
                                  edgecolor="k", linestyle="--",
                                  alpha=0.3, linewidth=0.5)
            ax.add_patch(rect)

        if show_ports:
            axis_map = {"ex": 0, "ey": 1, "ez": 2}
            for pe in sim._ports:
                ph = pe.position[h_idx] * s
                pv = pe.position[v_idx] * s
                ax.plot(ph, pv, "rv", markersize=8)

        ax.set_xlabel(f"{h_label} ({scale_label})")
        ax.set_ylabel(f"{v_label} ({scale_label})")
        ax.set_title(vtitle)
        ax.set_aspect("equal")
        ax.autoscale()

    fig.suptitle(title or "Simulation Geometry", fontsize=14)
    fig.tight_layout()
    return fig


def _plot_geometry_pyvista(sim, show_domain, show_ports, title, scale, scale_label):
    """PyVista geometry renderer."""
    pv = _pyvista(required=True)
    pl = pv.Plotter(off_screen=True)
    s = scale

    mat_colors = {
        "pec": "gold",
        "copper": "orange",
        "aluminum": "silver",
    }
    default_colors = ["steelblue", "coral", "mediumseagreen", "orchid", "sandybrown"]
    color_idx = 0

    for entry in sim._geometry:
        mat_name = entry.material_name.lower()
        shape = entry.shape

        color = mat_colors.get(mat_name)
        if color is None:
            color = default_colors[color_idx % len(default_colors)]
            color_idx += 1

        corners = _shape_corners(shape)
        if corners is not None:
            c1, c2 = corners
            p0 = [c * s for c in c1]
            p1 = [c * s for c in c2]
            bounds = [p0[0], p1[0], p0[1], p1[1], p0[2], p1[2]]
            box = pv.Box(bounds)
            opacity = 0.7 if mat_name == "pec" else 0.3
            pl.add_mesh(box, color=color, opacity=opacity, label=entry.material_name)

    if show_domain:
        dx, dy, dz = [d * s for d in sim._domain]
        domain_box = pv.Box([0, dx, 0, dy, 0, dz])
        pl.add_mesh(domain_box, style="wireframe", color="black", opacity=0.2)

    if show_ports:
        axis_map = {"ex": 0, "ey": 1, "ez": 2}
        for pe in sim._ports:
            pos = np.array([c * s for c in pe.position])
            ax_idx = axis_map.get(pe.component, 2)
            extent = (pe.extent or sim._domain[ax_idx] * 0.05) * s
            end = pos.copy()
            end[ax_idx] += extent
            line = pv.Line(pos, end)
            pl.add_mesh(line, color="red", line_width=4)

    pl.add_axes()
    pl.set_background("white")
    if title:
        pl.add_title(title)

    return pl


def plot_field_3d(
    state: FDTDState,
    grid: Grid | NonUniformGrid,
    *,
    component: str = "ez",
    threshold: float = 0.1,
    title: str | None = None,
    figsize: tuple[float, float] = (10, 8),
    cmap: str = "RdBu_r",
    scale: float = 1e3,
    scale_label: str = "mm",
    backend: str = "auto",
) -> object:
    """Visualize central field slices or a field volume.

    Parameters
    ----------
    state : FDTDState
    grid : Grid
    component : field component name
    threshold : float
        Hide amplitudes below this fraction of the absolute component peak (0-1).
    title : str or None
    figsize : tuple
    cmap : colormap name
    scale : coordinate scale factor
    scale_label : unit label
    backend : "auto", "matplotlib", or "pyvista"

    Returns
    -------
    Figure (matplotlib) or Plotter (pyvista)
    """
    field = np.asarray(getattr(state, component))
    use_pyvista = backend in ("auto", "pyvista") and _pyvista(required=backend == "pyvista") is not None

    if use_pyvista:
        return _plot_field_pyvista(field, grid, component, threshold,
                                   title, cmap, scale, scale_label)

    return _plot_field_mpl(field, grid, component, threshold,
                           title, figsize, cmap, scale, scale_label)


def _plot_field_mpl(field, grid, component, threshold, title, figsize, cmap, scale, scale_label, *, figure=None):
    """Matplotlib field visualization (3D if available, else 2D tri-panel)."""
    plt = _pyplot()

    nx, ny, nz = field.shape
    if field.shape != grid.shape:
        raise ValueError(
            f"Field {component} has shape {field.shape}, expected grid shape {grid.shape}"
        )
    from rfx.visualize import _slice_coords
    coords = [values * scale for values in _slice_coords(None, grid)]
    vmax = float(np.max(np.abs(field))) or 1.0

    Poly3DCollection = _mpl3d()
    if Poly3DCollection is not None:
        fig = figure if figure is not None else plt.figure(figsize=figsize)
        ax = fig.axes[0] if figure is not None else fig.add_subplot(111, projection="3d")

        slices = [
            ("xy", field[:, :, nz // 2], 2, nz // 2),
            ("xz", field[:, ny // 2, :], 1, ny // 2),
            ("yz", field[nx // 2, :, :], 0, nx // 2),
        ]

        for name, slc, normal_axis, idx in slices:
            if normal_axis == 2:
                x, y = coords[0], coords[1]
                X, Y = np.meshgrid(x, y, indexing="ij")
                Z = np.full_like(X, coords[2][idx])
            elif normal_axis == 1:
                x, z = coords[0], coords[2]
                X, Z = np.meshgrid(x, z, indexing="ij")
                Y = np.full_like(X, coords[1][idx])
            else:
                y, z = coords[1], coords[2]
                Y, Z = np.meshgrid(y, z, indexing="ij")
                X = np.full_like(Y, coords[0][idx])

            colors = plt.get_cmap(cmap)((slc / vmax + 1) / 2)
            colors[..., 3] = np.where(np.abs(slc) >= threshold * vmax, 0.5, 0.0)
            ax.plot_surface(X, Y, Z, facecolors=colors,
                            shade=False, rstride=1, cstride=1)

        ax.set_xlabel(f"x ({scale_label})")
        ax.set_ylabel(f"y ({scale_label})")
        ax.set_zlabel(f"z ({scale_label})")
        if figure is None:
            ax.set_title(title or f"{component} field (3 slices)")
        fig.tight_layout()
        return fig

    if figure is None:
        fig, axes = plt.subplots(1, 3, figsize=figsize)
    else:
        fig, axes = figure, figure.axes[:3]
    slices_2d = [
        (field[:, :, nz // 2], 0, 1, f"z={coords[2][nz // 2]:g}"),
        (field[:, ny // 2, :], 0, 2, f"y={coords[1][ny // 2]:g}"),
        (field[nx // 2, :, :], 1, 2, f"x={coords[0][nx // 2]:g}"),
    ]

    from rfx.visualize import _axis_edges
    for ax, (slc, xaxis, yaxis, slice_label) in zip(axes, slices_2d):
        xe = _axis_edges(grid, xaxis, coords[xaxis] / scale) * scale
        ye = _axis_edges(grid, yaxis, coords[yaxis] / scale) * scale
        values = slc[:xe.size - 1, :ye.size - 1].T
        visible = np.ma.masked_where(np.abs(values) < threshold * vmax, values)
        im = ax.pcolormesh(xe, ye, visible,
                           cmap=cmap, vmin=-vmax, vmax=vmax, shading="flat", zorder=0)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{'xyz'[xaxis]} ({scale_label})")
        ax.set_ylabel(f"{'xyz'[yaxis]} ({scale_label})")
        ax.set_title(f"{component} @ {slice_label}")
        fig.colorbar(im, ax=ax, shrink=0.6)

    fig.suptitle(title or f"{component} field (3 slices)", fontsize=14)
    fig.tight_layout()
    return fig


def _plot_field_pyvista(field, grid, component, threshold, title, cmap, scale, scale_label):
    """PyVista volume rendering with an amplitude opacity cutoff."""
    pv = _pyvista(required=True)
    from rfx.visualize import _slice_coords

    axes = [axis * scale for axis in _slice_coords(None, grid)]
    mesh = pv.RectilinearGrid(*axes)
    mesh.point_data[component] = field.ravel(order="F")
    pl = pv.Plotter(off_screen=True)
    vmax = float(np.max(np.abs(field))) or 1.0

    pl.add_volume(
        mesh,
        scalars=component,
        cmap=cmap,
        clim=[-vmax, vmax],
        opacity=np.where(np.abs(np.linspace(-1.0, 1.0, 256)) >= threshold, 127, 0).astype(np.uint8),
    )

    pl.add_axes()
    pl.set_background("white")
    if title:
        pl.add_title(title)

    return pl


def save_field_vtk(
    state: FDTDState,
    grid: Grid | NonUniformGrid,
    filename: str,
    *,
    components: tuple[str, ...] = ("ex", "ey", "ez", "hx", "hy", "hz"),
    scale: float = 1e3,
) -> str:
    """Export raw field samples as POINT_DATA on N common index anchors per axis.

    The shared anchors do not collocate the staggered Yee components.

    Parameters
    ----------
    state : FDTDState
    grid : Grid or NonUniformGrid
    filename : str
        Output filename (without extension).
    components : tuple of str
        Field components to export. Each must have the grid shape or be a
        flat vector of all points in VTK order (x varying fastest).
        Without PyVista the ASCII writer requires real-valued arrays.
        Export real and imaginary parts separately for complex fields.
    scale : float
        Coordinate scale factor.

    Returns
    -------
    str : path to the written file
    """
    from rfx.io import _staged_output
    from rfx.visualize import _slice_coords

    shape = grid.shape
    nx, ny, nz = shape
    count = nx * ny * nz
    fields = []
    for comp in components:
        field = np.asarray(getattr(state, comp))
        if field.shape not in (shape, (count,)):
            raise ValueError(
                f"Field {comp} has shape {field.shape}, expected grid shape {shape} "
                f"or ({count},) in VTK point order"
            )
        fields.append((comp, field))

    axes = [axis * scale for axis in _slice_coords(None, grid)]

    pv = _pyvista()
    if pv is not None:
        mesh = pv.RectilinearGrid(*axes)

        for comp, field in fields:
            mesh.point_data[comp] = field.ravel(order="F")

        out_path = f"{filename}.vtk"
        with _staged_output(out_path) as staged:
            mesh.save(str(staged))
        return out_path

    for comp, field in fields:
        if np.iscomplexobj(field):
            raise ValueError(
                f"ASCII VTK cannot write complex field {comp}. "
                "Export the real and imaginary parts separately."
            )

    out_path = f"{filename}.vtk"
    with _staged_output(out_path) as staged, staged.open("w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("rfx FDTD field data\n")
        f.write("ASCII\n")
        f.write("DATASET RECTILINEAR_GRID\n")
        f.write(f"DIMENSIONS {nx} {ny} {nz}\n")

        for axis_label, coords in zip("XYZ", axes):
            f.write(f"{axis_label}_COORDINATES {coords.size} float\n")
            f.write(" ".join(f"{c:.6g}" for c in coords) + "\n")

        f.write(f"POINT_DATA {count}\n")
        for comp, field in fields:
            f.write(f"SCALARS {comp} float 1\n")
            f.write("LOOKUP_TABLE default\n")
            for val in field.ravel(order="F"):
                f.write(f"{val:.6g}\n")

    return out_path


def save_screenshot(
    sim,
    state=None,
    filename: str = "rfx_3d",
    *,
    component: str = "ez",
    dpi: int = 150,
    figsize: tuple[float, float] = (10, 8),
    scale: float = 1e3,
) -> str:
    """Save a 3D screenshot of geometry (and optionally field).

    Parameters
    ----------
    sim : Simulation
    state : FDTDState or None
        If provided, overlays field slices on geometry.
    filename : str
        Output filename (without extension).
    component : field component for overlay
    dpi : image resolution
    figsize : figure size
    scale : coordinate scale

    Returns
    -------
    str : path to saved image
    """
    from rfx.io import _staged_output

    fig = plot_geometry_3d(sim, figsize=figsize, scale=scale,
                           backend="matplotlib")
    try:
        if state is not None:
            field = np.asarray(getattr(state, component))
            _plot_field_mpl(field, sim._build_realized_grid(), component, 0.1,
                            None, figsize, "RdBu_r", scale, "mm", figure=fig)

        out_path = f"{filename}.png"
        with _staged_output(out_path) as staged:
            fig.savefig(str(staged), dpi=dpi, bbox_inches="tight")
        return out_path
    finally:
        _pyplot().close(fig)
