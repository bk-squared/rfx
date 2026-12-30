# Palace setups — X-band inset-fed patch (four-solver cross-validation)

The Palace (AWS open-source FEM) leg of the four-solver patch study whose
complete record is [`docs/crossval/patch_xband_4solver.md`](../../../docs/crossval/patch_xband_4solver.md).
These retained setups accompany the historical patch study.

| File | Purpose |
|---|---|
| `mesh_patch.py` | builds the Gmsh mesh of the patch (shielded and radiating variants) |
| `patch_eigen_shielded.json` | **shielded eigenmode** config — the claims-bearing leg (9.229 GHz on the mesh of `mesh_patch.py`, 9.269 GHz on the finest of three) |
| `patch_eigen.json` | open-box eigenmode variant; attribute 5, the feed's end, has no condition and acts as a magnetic wall |
| `patch_s11.json` | driven-port S11-magnitude config — **excluded from radiating comparisons** (its recorded run had a loss tangent of 0.001, and it feeds the patch through a lumped port; see the record, §4) |

**Corrected in December 2026.** The `PEC` list of `patch_eigen_shielded.json` left out
attribute 5, the face under the feed's end, so July's box had a magnetic opening there
and read 9.199 GHz. The list now holds it. To repeat the finer meshes, set `LC_MIN` in
`mesh_patch.py` to 0.125 or 0.0625 and `DIST_MIN` to 1.6 times `LC_MIN`; the record,
§3, gives the values.

Palace version used in the campaign and in the December runs: 0.16.0. July's raw outputs and the
reproduction guide are on the branch [`research/calibration-inverse`](https://github.com/bk-squared/rfx/tree/research/calibration-inverse/scripts/research/calibration/crossval).
