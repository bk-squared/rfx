### Fixed — Release simulations referenced by source callbacks (#PR)

- A callback referring to its own simulation no longer keeps the model alive through the saved geometry record after the caller drops it. Live models retain their solved rows for diagnostic rebuilds.
