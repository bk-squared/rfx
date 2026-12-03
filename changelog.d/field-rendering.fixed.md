### Fixed — retain screenshot geometry and honor field amplitude thresholds (#PR)

`save_screenshot(state=...)` retains geometry, domain and port overlays on the field slice axes, including the Matplotlib 2D fallback. Previously the field figure replaced the geometry figure.

`plot_field_3d(threshold=...)` now hides amplitudes below the given fraction of the component’s absolute peak in the Matplotlib slices and PyVista volume opacity table. Previously changing the argument changed no displayed samples. This changes display only, not the simulated fields.
