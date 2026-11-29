### Fixed — Multi-device material setup uses host memory (#PR)

Concrete runs on two or more devices assemble and commit whole-grid material
products on the host CPU before slab staging. One-device runs and excluded
traced, multi-process and sharded-override runs retain their existing behavior.
Host setup requires about 13.2 whole-grid arrays of CPU memory.
