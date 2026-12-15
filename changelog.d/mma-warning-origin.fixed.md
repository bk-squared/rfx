### Fixed — Worst-case MMA warnings identify the calling script (#PR)

- When the largest objective entry becomes zero or negative, the warning now
  points to the line that called `rfx.minimize`. The reported iteration and
  optimization results are unchanged.
