### Fixed — ports and current sources at a dielectric surface are reciprocal with `subpixel_smoothing="full_tensor"` (#PR)

- The drive changed the field on its own edge only. The full tensor couples that edge to its
  neighbours, so a source on it and a receiver elsewhere could not change places, and S21 differed
  from S12. The current now acts on the coupled edges too.
- Results change only for a port or a source with `amplitude_kind="current"` on an edge that the
  tensor couples. A source declared as a field still sets its own edge only.
