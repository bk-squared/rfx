### Fixed — a conformal PEC boundary stands at the drawn wall, and a PEC box with its faces on nodes is accepted (#PR)

- With `Boundary("pec", "pec", conformal=True)` on a uniform mesh, a length
  that rounds down to the cell count was solved at the last node inside it.
  12.4 mm at 1 mm cells was solved as 12 mm. The grid now covers the drawn
  length and cuts its last cell.
- Under `conformal_pec=True`, strict snap refused a PEC `Box` whose faces all
  lie on nodes. Its size is now measured on its own faces.
