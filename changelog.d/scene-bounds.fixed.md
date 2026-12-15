### Fixed — Scene export reads shape bounds once (#PR)

- A declared bounding box that raises `AttributeError` during lookup now
  reports the error in the scene. Shapes without bounds still report null.
