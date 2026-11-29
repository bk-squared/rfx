### Fixed — run()'s preflight warning listed info items that preflight() does not warn about (#PR)

- `run()`'s preflight advisory now lists the report's warning items that have
  not already been delivered as realization warnings, preserving their order.
- `sheet_plane_realized` and `dc_film_pec_face` info items stop appearing in
  that advisory (measured counts change from 2 to 1 and from 1 to 0).
- `preflight()`'s report and `infos` retain both items. Unknown severity tiers
  still count as warnings; realization warnings and blocking errors are unchanged.
