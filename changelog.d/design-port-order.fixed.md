### Fixed — a saved design keeps the order of its ports and sources (#PR)

- `design_to_json` stored soft sources and ports in separate lists, and loading put every
  source first. `port_power(port=1)` could then read another port than in the saved
  design. When a port was declared before a source, the document now records the order.
  All other documents are unchanged, and older documents load as before.
