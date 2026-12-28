### Fixed — the memory estimate of a design box counts every far-field phase and the step index (#PR)

- With `design_box` and a far-field box, `estimate_ad_memory()`, `explain_ad_memory()` and `plan_ad_memory()` counted
  one phase for the six faces. XLA may keep it once per face, as it does with jax 0.12.1: 192 bytes per step and frequency
  instead of 32. The estimate now counts six.
- It also adds the index of the step, 4 bytes per step for the whole run however it is segmented. On an 8 × 8 × 8 window
  in 16 segments the estimate grew 0.7 % more slowly than the compiled program on jax 0.11.1 and 1.8 % more slowly on
  0.12.1; it now grows by 784 bytes per step where they grow by 775 and 784.
- No solver result changes.
