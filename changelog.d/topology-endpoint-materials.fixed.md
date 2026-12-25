### Fixed — `topology_optimize` refuses materials that a density cannot represent and replaces the old ones (#PR)

- The density changes the permittivity and the conductivity. Poles, `chi3` and `mu_r` of the
  two materials were dropped: water at 6 GHz was computed without its relaxation, and its
  transmitted power in a small cavity was 5.6 times too low. A material with poles or `chi3`,
  and a pair with different `mu_r`, are now refused by name before the first solve.
- The permeability and the poles that the model had in the design region stayed under the new
  materials. The region now takes over all of them.
- Two materials without poles and with the same `mu_r` as the model give the same numbers.
