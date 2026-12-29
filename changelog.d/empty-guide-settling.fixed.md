### Fixed — the settling check of an empty or matched waveguide (#PR)

- **An empty or matched waveguide passes the settling check again.** Since the port waves were repaired its |S11| is
  about 1e-6, the rounding of the records, and the check asked for 1 % of that: no simulation time could pass, and the
  warning advised a longer one. A wave that cancels to within 1.2e-4 of the records it is formed from, with all that
  is missing beyond the record, is now judged against those records. A WR-90 guide 100 periods long reads −121 dB
  instead of −12 dB. A null above that and a weak transmitted wave are judged against their own value, as before.
  2.3.1 is not affected; no S value changes.
