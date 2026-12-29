### Fixed — the derivative of a completed ring-down when a growing pole is left out (#PR)

- On a record that is not decimated for pole identification, `forward(ringdown=...)` leaves a growing pole out of the
  completed value. The derivative ignored that part of the record, and its motion with the design moved the poles that
  are kept. In a three-channel record with a mode at 100 GHz and Q = 78, the derivative of 1/Q was off by 3.3e-5 to
  4.1e-4 of itself, and that of the completed spectrum by up to 6.5e-6. Both now agree with differences to 3e-9.
- Values are unchanged, and so are derivatives of records without a growing pole.
- If the growing pole cannot be told apart from a kept one, the derivative is NaN and the ring-down report names the
  reason.
