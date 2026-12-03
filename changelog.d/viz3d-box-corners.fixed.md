### Fixed — render Box material geometry in 3D plots (#3178)

`plot_geometry_3d` now reads `Box.corner_lo`/`corner_hi` in Matplotlib 3D, its 2D fallback and PyVista, so Box entries are visible. Explicit `corner1`/`corner2` boxes remain supported. Curved or rotated shapes are not drawn as filled axis-aligned boxes from their enclosing bounds.
