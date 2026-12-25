### Fixed — `antenna_bandwidth` reads a sweep from high to low frequency (#PR)

- With falling frequencies the bandwidth came out negative, its edges were swapped, and
  of two matched bands the narrower one was returned. Both directions now give the same
  widest band. A sweep that turns back is refused.
