### Fixed — canonicalize Touchstone layout aliases on write and read (#PR)

- `write_touchstone` now normalizes layout aliases (`legacy`, `column-major` -> `legacy-rfx`; `touchstone`, `row-major` -> `standard`) before opening the output file so the `! rfx layout:` header always uses canonical names.
- `read_touchstone_full` (and `read_touchstone`) now normalize `! rfx layout:` markers and explicit `layout` arguments, so multi-port files tagged with `legacy` or `column-major` decode with the intended column-major layout instead of transposing.
