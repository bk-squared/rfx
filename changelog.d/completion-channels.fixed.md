### Fixed — `complete_spectra` refuses a series with other channels than its model (#PR)

- `rfx.ringdown.complete_spectra` added the tail of the first channel when one column was passed with a model identified
  from several, without a message. It now raises. Pass every channel in the order of the fit and select afterwards.
