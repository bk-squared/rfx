### Fixed — the multi-device pages no longer refuse surface-impedance sheets and microstrip ports that run on several devices (#PR)

- The documentation said a surface-impedance sheet (`surface_impedance_f0`) is refused on every multi-device path and a microstrip port is refused by `forward(distributed=True)`; both run there, on uniform and graded meshes. The Multi-Device page and the support matrix now carry one table of these features, with lumped RLC elements, read against the code's admission table by a documentation test.
