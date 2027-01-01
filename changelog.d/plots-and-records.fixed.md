### Fixed — plot edges and labels, a false warning of a series load, and the empty record of several devices (#PR)

- Uniform geometry slices and conductor overlays stop at the last cell edge; a 20 mm axis could be drawn to 21 mm.
- The antenna summary uses one sampled gain peak for both polar cuts, so a 20 dB difference between their peaks remains
  visible. The 3D far-field view names the default upper hemisphere, and its peak and dB scale refer to the sampled directions.
- A series load with two or three active NumPy scalar components no longer warns that it contains only one.
- `forward(distributed=True, emit_time_series=False)` returns the same empty record as one device. On a graded mesh
  `time_series` was `None` there and an array of shape `(n_steps, 0)` on one device.
