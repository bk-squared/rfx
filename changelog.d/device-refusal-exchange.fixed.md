### Fixed — a refused value no longer ends the process when one compiled call solves for several ports on several devices (#PR)

An S-matrix inside `jax.jit` on several devices solves once per port. For a value that rfx refuses, such as a traced
permittivity below the time step's limit, one device could stop with the message while another waited for it in an exchange
of the next solve. XLA then ended the Python process after 40 seconds. On two simulated CPU devices with JAX 0.11.1 this
happened about once in ten refused calls. Now every device gives the message. Valid values and their results do not change.
