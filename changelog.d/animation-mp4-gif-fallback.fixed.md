### Fixed — fall back from `.mp4` to `.gif` in `save_field_animation` when `ffmpeg` is unavailable (#PR)

- `save_field_animation` now checks `FFMpegWriter.isAvailable()` before selecting `FFMpegWriter`, falls back to `.gif` with `PillowWriter` when `ffmpeg` is unavailable or raises `FileNotFoundError` on save, and closes the figure in a `finally` block.
