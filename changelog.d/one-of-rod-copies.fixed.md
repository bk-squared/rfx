### Fixed — copies of one rod no longer all disappear under subpixel smoothing (#PR)

- With `subpixel_smoothing=True` or `"full_tensor"`, three or more cylinders of one material whose numbers differed only
  in their last digits could all be left out, without a message (#3995). The first one drawn now stays. No release had this
  fault: it came with the joining of a body drawn in pieces.
