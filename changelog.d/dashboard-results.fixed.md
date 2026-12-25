### Fixed — the browser dashboard shows all results of a run with a port (#PR)

- The page stopped with an exception at the Smith chart, and the field, time and export tabs stayed empty.
- The results vanished when another field component or slice was chosen. They now stay until a setting changes.
- `f_min` had no effect: the S-parameters started at a tenth of `f_max`. They now cover `f_min` to `f_max`.
- The Touchstone download names the impedance of the ports. It said 50 ohm for every port. Ports of different
  impedances give a Touchstone 2.0 file. `rfx.dashboard.components.export_touchstone` now needs them as its
  third argument, `port_z0`.
