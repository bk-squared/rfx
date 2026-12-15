### Fixed — Batch resume preserves completed work on a read timeout (#PR)

- If checking a saved artifact times out, batch resume now raises the original timeout before rerunning the case or replacing its files. This applies in both error handling modes.
