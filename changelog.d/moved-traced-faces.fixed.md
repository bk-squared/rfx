### Fixed — a traced mesh is refused when it moves a body onto other cells, not when a width changes (#PR)

- `run()` and `forward()` compared the traced cell widths with `nominal_profiles` in preflight only. Under `jax.grad`
  and `jax.jvp` the refusal was printed and the numbers still came: a slab of permittivity 4 moved by 0.8 mm on 1 mm
  cells was 37 % off. Such a run now stops in every calling mode, also with `skip_preflight=True` and on several devices.
- Under `jax.jit` the same comparison stopped every move, down to 0.01 mm and in a model without bodies. A move that
  keeps every body on its cells now runs, and equals the model drawn on the moved nodes within 2×10⁻⁵ of its peak.
- The rule is the one for probes and ports: a face may not land on another node. A round body, a resistive film and a sheet
  with a surface impedance may not change the cells or edges they cover. A thin metal sheet stays on its nodes.
