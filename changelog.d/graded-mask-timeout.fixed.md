### Fixed — graded subpixel smoothing propagates mask timeouts (#PR)

- `run()` and `forward()` now propagate `TimeoutError` when sampling a material
  mask on a graded mesh. Other sampling failures still identify the affected shape.
