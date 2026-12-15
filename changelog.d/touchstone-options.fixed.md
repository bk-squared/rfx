### Fixed — Reject unknown Touchstone options (#PR)

- Both Touchstone readers now reject explicit unsupported tokens such as THz or RX. Previously, a frequency of 1 THz could be read as 1 GHz. Omitted options keep their defaults.
