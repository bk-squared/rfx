### Fixed — eliminate exponential recursion when orthogonalizing higher-order discrete TE waveguide modes (#PR)

- `_discrete_te_mode_profiles` now builds each lower `TE(k,0)` or `TE(0,k)` mode once in ascending order and applies sequential Gram-Schmidt orthonormalization with dropped-cell masking, keeping mode construction `O(m)` instead of `O(2^m)` while preserving identical orthonormal profiles and `RfxRefusal` context.
