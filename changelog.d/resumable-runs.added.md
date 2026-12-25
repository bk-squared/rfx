### Added — save a fixed-length simulation in intervals and resume it in a new process (#PR)

- `rfx.resumable` splits a single-device `forward()` or `run()` solve on a uniform or graded grid into intervals,
  saves each to disk and continues in a new process. `finalize` returns the ordinary result without replaying earlier
  steps, and `forward()` tangents (JVP) continue across saved intervals. On the CPU backend it equals the
  uninterrupted solve bit for bit; `prepare` refuses other backends.
