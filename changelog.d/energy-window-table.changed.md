### Changed — Energy windows side by side no longer cost memory for each other (#PR)

- `add_energy_windows` kept one weight per step for every window. It keeps one for
  each window that holds the step, so windows that do not overlap need one entry
  per step however many they are. For 877,670 steps and 5,390 windows in float64
  that is 34 MB, where the table before needed about 114 GiB by its measured size per entry. The sums do not change.
