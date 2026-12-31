### Fixed — the check for a growing probe record no longer costs seconds after a run (#PR)

This check is new since 2.3.1; no release has the cost.

- After `run()` with a probe, a record whose level rises over its last half is searched for a growing field. In a closed box
  without loss, close resonances that beat can rise in the same way. That search then took 1.5 to 3 s on the CPU, longer than
  the whole run on a GPU. A fit of 300 samples, about 0.02 s, now comes first and ends the search for most such records.
