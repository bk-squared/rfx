### Added — a datasheet loss tangent over a band, derivatives of a port's waveform, and a design as a Meep script (#PR)

- `rfx.constant_loss_tangent(eps_r, tan_delta, *, f_ref, band)` returns Debye poles for `add_material` whose loss tangent
  stays at `tan_delta` across `band` within 1 %, or refuses. A constant `sigma` gives one that falls as 1/f: FR-4 with 0.021
  at 2 GHz reads 0.012 at 3.5 GHz. The permittivity follows the causal law that equals `eps_r` at `f_ref`.
- `forward()` differentiates field probes with respect to the amplitude, delay, phase or carrier frequency of the `waveform`
  of a lumped, wire or coaxial port, on one device (the coaxial port tested on a uniform mesh). A traced waveform has no
  settling check and no ring-down completion, and rfx says so.
- `rfx.interop.emit_meep_script(document)` writes a design as a Meep Python script on rfx's own mesh, absorber thickness and
  time step, with rfx's material values at surfaces. The absorber profiles and time updates can differ. Ports, plane waves,
  Debye poles, graded meshes, 2-D modes, frequency-domain planes and some Kerr or conductive media are refused by name.
