### Fixed — MeshShape public query types (#PR)

- Type checkers accept file paths as strings or Path objects and masks on
  uniform and graded grids. Projection results describe two single-use
  iterators of interval lists and two edge coverage arrays.
- Runtime type inspection needs the type-only names in scope.
  CAD dependencies still load only when requested.
