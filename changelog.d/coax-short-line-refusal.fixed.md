### Fixed — the refusal of a short coaxial line says what fills the line and which `freq_max` shortens it (#PR)

- `add_coaxial_port()` refuses a line that is too short for its twelve voltage planes. The message named only
  `freq_min=`, which often shortens the line less than `Simulation(freq_max=)` does. It now gives the length needed,
  the part the planes take, and, when a `freq_max` near 0.75 of the coax's TE11 cutoff needs a shorter line on the same
  cells, that `freq_max` and its length.
- Example: a 0.635/2.125 mm line on 0.25 mm cells with `freq_min=2.5e9` needs 48.75 mm at `freq_max=6e9` and 32 mm at
  the 18.4 GHz the message names. At 20 GHz it needs 33.5 mm, and the message names the same 18.4 GHz.
- The length rule and every accepted model are unchanged.
