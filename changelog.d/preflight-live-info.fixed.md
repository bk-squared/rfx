### Fixed — compute_waveguide_s_matrix() keeps informational audits out of warnings (#PR)

- `compute_waveguide_s_matrix()` moves `port_index_mirror_known_e_plane_offset`
  and `layout_measured_from_band_low_edge` from Python warnings to `[PREFLIGHT]` stdout.
- For mirrored two-port guides and near-cutoff bands, one-step warning counts fall
  from 5 to 4 and 8 to 5 on the uniform mesh, and 4 to 3 and 7 to 4 on the graded mesh.
- Each info item is printed once per call; `skip_preflight=True` suppresses these prints.
  Setup-audit warnings and errors are delivered with either skip setting.
- Under `-W error`, the mirror info carried by mirrored two-port guides no longer raises.
- `preflight_sparameters(calculator="waveguide")` still retains info items in `.infos`.
