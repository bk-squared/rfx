### Fixed — the gradient of a pole map at zero density (#PR)

`drude_pole_map` and `LorentzPoleMap` gave a zero derivative where the whole
profile is zero, and used the damping of the strongest cell of the map where
only the cells around an edge are zero. The derivative there now equals the
response to adding carriers, with the damping declared at that place. Fields
are unchanged. Where the four cells around an empty edge declare different
dampings, the derivative is the one for filling them equally.
