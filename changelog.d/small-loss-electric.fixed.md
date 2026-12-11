### Fixed — low-loss float32 electric decay avoids rounded-Ca quantization (#PR)

- Nondispersive Yee electric updates form the conductivity loss term directly
  in working precision on uniform and graded meshes, including distributed paths.
- Debye/Lorentz, UPML and explicit-Ca updates retain their existing behavior.
