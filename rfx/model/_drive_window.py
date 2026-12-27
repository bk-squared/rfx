"""Default-device material realization for a bounded drive stencil."""
from dataclasses import dataclass
from typing import Any

import jax


@dataclass(frozen=True)
class DriveWindow:
    """A nonperiodic material view with original-grid validation metadata."""

    window: tuple
    last: bool
    globals: dict

    def widths(self, values):
        """Slice metrics after their full-grid constant-axis classification."""
        from rfx.model.host_assembly import coefficient_device
        from rfx.stepping.slab import place
        def cut(d, w):
            if d is None:
                return None
            local = d[w]
            return place(local, coefficient_device()) if isinstance(local, jax.Array) else local
        return tuple(cut(d, w) for d, w in zip(values, self.window))


@dataclass(frozen=True)
class WindowedDrive:
    """Finished cells whose requested drive edges realize on the default device."""

    grid: Any
    debye_spec: Any
    lorentz_spec: Any
    field_dtype: Any
    sheet: Any = None

    def at(self, materials, cell):
        """Call the actual component realization on all backward stencil cells."""
        from rfx.model.host_assembly import coefficient_device
        from rfx.stepping.slab import place
        from rfx.model.materials import with_components
        from rfx.geometry.rasterize_grid import unpadded_high_walls

        lo = tuple(max(int(i) - 1, 0) for i in cell)
        window = tuple(slice(a, int(i) + 1) for a, i in zip(lo, cell))
        local = tuple(int(i) - a for a, i in zip(lo, cell))
        target = coefficient_device()

        def cut(path, value):
            shape = getattr(value, 'shape', None)
            if shape == tuple(self.grid.shape):
                value = value[window]
            elif shape is not None and shape != ():
                raise ValueError(
                    f"WindowedDrive cannot safely cut {jax.tree_util.keystr(path)} "
                    f"with shape {shape}; expected scalar or grid shape {tuple(self.grid.shape)}")
            return place(value, target) if hasattr(value, 'dtype') else value

        def spec(value, name):
            return None if value is None else jax.tree_util.tree_map_with_path(
                lambda path, leaf: cut((jax.tree_util.GetAttrKey(name), *path), leaf), value)

        view = DriveWindow(window, window[0].stop == self.grid.shape[0],
                           {'pole_sets_judged': True})
        walls = tuple(wall and w.stop == n for wall, w, n in
                      zip(unpadded_high_walls(self.grid), window, self.grid.shape))
        cells = jax.tree_util.tree_map_with_path(cut, materials._replace(components=None))
        with jax.default_device(target):
            realized = with_components(cells, self.grid, periodic=(False,) * 3,
                debye_spec=spec(self.debye_spec, 'debye_spec'),
                lorentz_spec=spec(self.lorentz_spec, 'lorentz_spec'),
                view=view, high_wall=walls, field_dtype=self.field_dtype)
            if self.sheet is not None:
                from dataclasses import fields, replace
                from rfx.model.materials import with_sheet_law
                sheet = replace(self.sheet, **{
                    field.name: spec(getattr(self.sheet, field.name), field.name)
                    for field in fields(self.sheet)})
                realized = with_sheet_law(realized, sheet)
        return realized, local


def windowed_drive_model(materials, grid, debye_spec, lorentz_spec, *, field_dtype):
    """Retain whole-grid pole validation before cutting any drive stencil."""
    from rfx.materials.pole_map import refuse_maps
    from rfx.model.pole_stability import courant_budget, refuse_unstable_cells

    if lorentz_spec is not None:
        refuse_maps(lorentz_spec[0], 'distributed_v2 / distributed_nu')
        refuse_unstable_cells(materials, lorentz_spec, grid.dt, courant_budget(grid),
                              grid_kind=type(grid).__name__, debye_spec=debye_spec)
    return materials._replace(components=WindowedDrive(
        grid, debye_spec, lorentz_spec, field_dtype))
