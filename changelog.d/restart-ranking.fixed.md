### Fixed — Multi-start optimization ranks the designs it returns (#PR)

- With multiple starts and `best_iterate=False`, `optimize` scores each
  eligible design after its last update with one extra forward evaluation.
  Loss histories, single starts and best-visited selection are unchanged.
