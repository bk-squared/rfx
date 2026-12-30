# rfx Public Docs Maintenance Policy

This policy keeps repository docs and the public `remilab.ai/rfx` surface in sync without weakening physics-claim boundaries.

## Source-of-truth surfaces

| Surface | Role | Required check |
|---|---|---|
| `docs/public/**` | public `/rfx` pages | `python scripts/check_public_docs_manifest.py` |
| `docs/guides/support_matrix.md` | support-status contract | reviewed whenever public claims change |
| `docs/guides/support_matrix.md` (S-parameters section) | S-parameter claim contract | reviewed whenever ports/S-parameters change |
| `docs/guides/public_surface_scope_inventory_*.md` | maintainer inventory for repository surfaces outside public support scope | reviewed before public-doc refreshes |
| gitops `seed-pages/rfx` | deployed `remilab.ai/rfx` snapshot | `python scripts/check_public_docs_sync.py --bundle-dir <bundle> --format text` (the bundle built from the same commit) |

`docs/public/**` is the only public-doc source surface. `docs/agent/**` is Git-repository public guidance for external LLM agents, but is excluded from `remilab.ai` navigation, export, deployment snapshots, and gitops. `docs/agent-memory/**` and `docs/research_notes/**` are private/ignored; development records and incomplete pages are not public-doc source surfaces.

## PR slicing

Use small documentation PRs unless a feature PR must include docs to remain accurate.

1. **Manifest/navigation PR:** route inventory, missing pages, site map, sidebar.
2. **User-journey PR:** quickstart, first patch, sources/ports, probes, S-parameters, sweeps, visualization, examples.
3. **Physics-claims PR:** validation, support matrix, S-parameter evidence, solver/reference-lane caveats.
4. **Deploy-sync PR:** gitops snapshot for `remilab.ai/rfx`.
5. **Maintenance PR:** docs tooling, CI checks, stale-doc policy, exposure inventory.

## Release checklist

Before publishing a release or merging a docs-heavy feature:

- Run the pole-map record-length gradient witness by hand on remi cpu-16 (64Gi): `RFX_HOST_MEMORY_WITNESS=1 python -m pytest -m slow tests/unit/materials/test_pole_map_gradients.py -k p7`; its four ids need 31-45 GiB of host memory, run out of device memory on the A6000 lane and are skipped in every automated lane; name the job and its log in the release record
- Run every committed example on the release commit and on the previous release tag in one remi CPU job, both sides on the same host and the same pinned packages, and compare their stdout and stderr; a target that fails, or a printed number that moves with no change that explains it, holds the release. Name the job and the comparison in the release record
- Re-audit docs/guides/known_limitations.md: every entry true on the release commit (tests/contracts/test_known_limitations_tracker.py, scripts/ci/check_known_limitations.py)
- In `README.md`, which PyPI shows for as long as the release exists, point the links to the known limitations and the support matrix at the documentation branch of the release (`blob/docs/vX.Y.x/`), which gains limits found later, and every other link into this repository (`blob/main/`, or `blob/` with the previous tag) at the new release tag (`blob/vX.Y.Z/`). Set the release named at the top of those two files, and its links, to the new one
- Align `pyproject.toml`, `rfx/__init__.py` (`__version__`) and `CITATION.cff` with the current release tag. Update release statements and install lines across `README.md` and `docs/public/`, including CPU, GPU and optional-extra commands, to match actual GitHub Release and PyPI availability. For v2.3.1, the pages name `rfx-fdtd` on PyPI and the GitHub tag `git+https://github.com/bk-squared/rfx.git@v2.3.1`; the extras install from either. Leave recorded computation versions on example/showcase pages and historical lines in `docs/guides/known_limitations.md` unchanged.

```bash
python scripts/check_public_docs_manifest.py
python scripts/build_public_docs_bundle.py --output-dir <bundle> --source-sha "$(git rev-parse HEAD)"
python scripts/check_public_docs_sync.py --bundle-dir <bundle> --format text
python scripts/export_public_docs_to_gitops.py --check --bundle-dir <bundle>
python -m py_compile scripts/check_public_docs_manifest.py scripts/check_public_docs_sync.py scripts/export_public_docs_to_gitops.py
```

If the gitops checkout is not available, record that as a concrete blocker with the expected path rather than silently treating source-only docs as deployed.

## Snippet and API validation

For changed public docs:

- grep the current API before documenting a function signature;
- run lightweight Python smoke snippets for pure helpers such as Touchstone I/O, `ParameterSweep`, and `SimulationDataset`;
- do not run long GPU/solver examples as docs smoke unless the PR explicitly changes those examples;
- keep generated outputs outside git unless they are curated docs assets.

## Public-exposure review

Before a public-doc refresh, search for repository surfaces that should not appear in public navigation or README copy:

```bash
rg -n -i "subgrid|SBP|SAT|Floquet|conformal|under construction|incomplete|agent|local artifact|prototype" README.md docs/public docs/agent docs/guides examples
```

Allowed places for those terms are support contracts, maintainer inventories, or explicit boundary notes. They should not appear as public tutorial routes or product highlights unless the support matrix includes the feature.

## Support-matrix review cadence

- Review `docs/guides/support_matrix.md` for any feature-status wording change.
- Review `docs/guides/support_matrix.md` (S-parameters section) for any source, port, S-parameter, Touchstone, or RF-network wording change.
- Review `docs/guides/physics_validation_evidence_rule.md` before calling a result validated, cross-validated, or production-ready.
- Keep public docs phrasing aligned with the strongest documented evidence, not with local intuition or a passing unit test alone.

## remilab.ai/rfx maintenance

`remilab.ai/rfx` is a first-class deliverable. `docs/public/**` is the only canonical site source; the gitops deploy snapshot should be regenerated from it using `scripts/export_public_docs_to_gitops.py`. Do not hand-edit the gitops snapshot as a parallel source of truth.

The exporter discovers the sibling gitops checkout in the standard workspace
layout. For another clone or worktree, provide `--gitops-root` explicitly:

```bash
python scripts/export_public_docs_to_gitops.py \
  --gitops-root /path/to/remilab-sites-gitops
```

If the checkout is absent, the source repo can still merge docs fixes, but the PR or release note must say that live-site sync remains blocked until the gitops repo is present and the sync check is re-run.
