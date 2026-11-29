### Fixed — Multi-device material setup uses host memory (#PR)

Concrete runs on two or more devices assemble and commit whole-grid material
products on the host CPU before slab staging. One-device runs and excluded
material-traced, multi-process and sharded-override runs retain their existing behavior.
Eager forward differentiation through a captured waveform now works with host setup.
Host setup requires about 13.2 whole-grid arrays of CPU memory.
