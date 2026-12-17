### Fixed — Geometry JSON keeps both corners from one bounds call (#PR)

- Each geometry entry reads and calls `bounding_box` once. Changing bounds
  no longer combine corners from different calls.
- An error reading a declared method now leaves the destination untouched.
  Shapes without the method still export a null bounding box.
