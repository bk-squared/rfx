# Palace setups — X-band inset-fed patch (four-solver cross-validation)

The Palace (AWS open-source FEM) leg of the four-solver patch study whose
complete record is [`docs/crossval/patch_xband_4solver.md`](../../../docs/crossval/patch_xband_4solver.md).
These retained setups accompany the historical patch study.

| File | Purpose |
|---|---|
| `mesh_patch.py` | builds the Gmsh mesh of the patch (shielded and radiating variants) |
| `patch_eigen_shielded.json` | **shielded eigenmode** config — the claims-bearing leg (9.199 GHz, agrees with rfx/openEMS/CST to 1.0 %) |
| `patch_eigen.json` | open-box eigenmode variant |
| `patch_s11.json` | driven-port S11-magnitude config — **excluded from radiating comparisons** (first-order absorbing boundary on a tight box biases the dip low; see the record, §4) |

Palace version used in the campaign: 0.16.0. Raw outputs, the falsification
ledger, and the reproduction guide are in the lab's private records.
