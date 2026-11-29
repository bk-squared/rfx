### Fixed — render `Box` geometry entries in all `plot_geometry_3d` backends (#PR)

- `plot_geometry_3d` now reads `Box.corner_lo`/`corner_hi` (with fallbacks to `corner1`/`corner2` and `bounding_box()`) across the Matplotlib 3D, Matplotlib 2D multi-view fallback, and PyVista renderers instead of silently skipping `Box` shapes.
