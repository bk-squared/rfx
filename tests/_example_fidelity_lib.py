"""Shared machinery for the P4/#737 example-credibility contract.

Both ``tests/contracts/test_example_fidelity_contract.py`` (the gate) and
``scripts/capture_example_fidelity_snapshot.py`` (the regen command) import
this module, so the digest the gate compares against is BY CONSTRUCTION the
same digest the snapshot was written with — there is no second, drifting
copy of the comparison logic.

Discovery is a plain recursive glob over ``examples/`` and ``validation/``
(no directory-depth pattern, no underscore filter): a one-level
``*/*.py`` glob misses doubly-nested files
(``validation/crossval/comparators/deep/...``) and an
``name.startswith("_")`` filter hides private helpers in ANY directory —
both were measured to let a new file land with zero classification and a
green gate (2026-08-27 review). Recursive-and-unfiltered has neither hole:
every ``.py`` under either tree is discovered and must appear in
``CLASSIFICATION`` or the contract test fails.

Classification is a hand-authored table (five buckets: ``audited``,
``builder_fused_with_solve``, ``module_level_solve``, ``no_simulation``,
``no_solve``)
because "does this script have a build step separable from its solve step"
is a judgement call a machine cannot make reliably on its own — the AST
heuristic in ``_functions_building_simulation`` gets it right for all 138
scripts discovered in this repo today (re-measured 2026-09-16 at c6788ef7
plus #737 item 2: audited 39 / builder_fused_with_solve 8 /
module_level_solve 6 / no_solve 4 / no_simulation 81; on the 47 scripts
that existed when #737 was filed the split is 30/4/5/8, where the
2026-08-27 audit read 23/10/6/8 before the Sheen low-pass filter and cv15
grew build-only entry points and #737 item 2 added five more), so
``test_example_fidelity_contract.py``
uses it as a MACHINE CHECK on top of the hand-authored table for every
bucket, not just the two the audit required — a script whose classification
disagrees with what its own source does is a bug in the table, not a
judgement call, and should fail loudly rather than rot silently.
A defect-open advisory row requires an issue number so the row cannot sit in limbo.
"""
from __future__ import annotations

import ast
import importlib.util
import os
import sys
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Callable
from unittest.mock import patch

import jax.numpy as jnp

REPO_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_PATH = REPO_ROOT / "tests" / "data" / "example_fidelity_snapshot.json"
ADVISORY_PATH = REPO_ROOT / "tests" / "data" / "example_fidelity_advisories.json"

ADVISORY_DISPOSITIONS = frozenset({"intended", "defect-open"})

SOLVE_ATTRS = frozenset({
    "run",
    "forward",
    "compute_msl_s_matrix",
    "compute_waveguide_s_matrix",
    "compute_mixed_s_matrix",
    "compute_coaxial_line_reflection",
    "compute_coaxial_two_port",
    "compute_coax_msl_transition",
    "compute_rcs",
})


class UnsafeExampleExecution(RuntimeError):
    """A build-only audit attempted a solve or changed crossval evidence."""


_protected_roots: list[Path] = []


def _block_evidence_mutation(event, args):
    """Reject Python file mutations before they touch crossval evidence.

    The audit hook stays installed but is inert outside ``build_only``.
    This is an accidental-side-effect guard, not a sandbox for native code
    or child processes. The contract also checks file hashes after its run.
    Import caches are not measured evidence.
    """
    if not _protected_roots:
        return
    if event == "open":
        path, _mode, flags = args
        if not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            return
        paths = (path,)
    elif event in {"os.remove", "os.rmdir", "os.mkdir"}:
        paths = args[:1]
    elif event in {"os.rename", "os.link", "os.symlink"}:
        paths = args[:2]
    else:
        return
    for path in paths:
        if not isinstance(path, (str, bytes, os.PathLike)):
            continue
        resolved = Path(os.fsdecode(path)).resolve()
        if "__pycache__" in resolved.parts:
            continue
        if event == "os.mkdir" and resolved.is_dir():
            continue
        if any(resolved.is_relative_to(root) for root in _protected_roots):
            raise UnsafeExampleExecution(
                f"build-only audit forbids crossval mutation: {event} {resolved}")


sys.addaudithook(_block_evidence_mutation)


@contextmanager
def build_only():
    """Keep imports, builders and digests from solving or writing evidence."""
    from rfx import Simulation

    root = (REPO_ROOT / "validation" / "crossval").resolve()
    _protected_roots.append(root)
    try:
        with ExitStack() as stack:
            for method in SOLVE_ATTRS:
                if hasattr(Simulation, method):
                    stack.enter_context(patch.object(
                        Simulation, method, side_effect=UnsafeExampleExecution(
                            f"build-only audit forbids Simulation.{method}()")))
            yield
    finally:
        _protected_roots.remove(root)


def discover_scripts() -> list[str]:
    """Every committed example/validation script, as repo-relative posix paths.

    Recursive, unfiltered glob -- see module docstring for the two escape
    hatches this avoids relative to a one-level, underscore-filtered glob.
    """
    paths = sorted((REPO_ROOT / "examples").rglob("*.py")) + sorted(
        (REPO_ROOT / "validation").rglob("*.py")
    )
    return sorted(p.relative_to(REPO_ROOT).as_posix() for p in paths)


def _parse(relpath: str) -> ast.Module:
    return ast.parse((REPO_ROOT / relpath).read_text(), filename=relpath)


def _is_simulation_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
    return name == "Simulation"


def _is_solve_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    return isinstance(f, ast.Attribute) and f.attr in SOLVE_ATTRS


def real_simulation_call_count(relpath: str) -> int:
    """AST count of real ``Simulation(...)`` calls (text/docstring mentions
    do not count -- a script whose prose names "Simulation" may never
    construct one)."""
    return sum(1 for n in ast.walk(_parse(relpath)) if _is_simulation_call(n))


def _is_main_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    t = node.test
    return (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name)
            and t.left.id == "__name__" and len(t.ops) == 1
            and isinstance(t.ops[0], ast.Eq)
            and isinstance(t.comparators[0], ast.Constant)
            and t.comparators[0].value == "__main__")


def has_main_guard(relpath: str) -> bool:
    """A module-scope ``if __name__ == "__main__":`` guard exists."""
    return any(_is_main_guard(node) for node in _parse(relpath).body)


def has_any_solve_call(relpath: str) -> bool:
    """A solve entrypoint is called ANYWHERE in the module (module scope,
    inside a function, inside the main guard). The predicate the ``no_solve``
    bucket needs: those scripts build a Simulation only to read its grid and
    must never gain a solve without reclassification."""
    return any(_is_solve_call(n) for n in ast.walk(_parse(relpath)))


def has_top_level_solve_call(relpath: str, *,
                            skip_main_guard: bool = False) -> bool:
    """A solve entrypoint is called from module scope (outside any
    function/class def).

    ``skip_main_guard=True`` additionally ignores the body of
    ``if __name__ == "__main__":`` -- that block does NOT run on import, so
    it is the right predicate for "would importing this module solve?".
    Without the flag the answer is "is there a solve call anywhere outside a
    def", which is what the ``module_level_solve`` bucket (no main guard at
    all) is classified on.
    """
    tree = _parse(relpath)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if skip_main_guard and _is_main_guard(node):
            continue
        for n in ast.walk(node):
            if _is_solve_call(n):
                return True
    return False


def functions_building_simulation(relpath: str) -> dict[str, bool]:
    """{function_name: fused} for every top-level function whose OWN body
    (not nested function defs it merely contains) constructs a Simulation.
    ``fused=True`` means that same function also calls a solve entrypoint --
    build and solve are not separable."""
    tree = _parse(relpath)
    out: dict[str, bool] = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        body_nodes = list(ast.walk(node))
        has_sim = any(_is_simulation_call(n) for n in body_nodes)
        if not has_sim:
            continue
        fused = any(_is_solve_call(n) for n in body_nodes)
        out[node.name] = fused
    return out


class MissingOptionalDependency(ImportError):
    """A script could not be loaded because a DECLARED optional dep is absent.

    Distinct from any other ``ModuleNotFoundError``, which stays a hard
    error: a script that fails to import for an UNDECLARED reason is a
    broken example, not an environment difference, and must not be able to
    quietly leave this gate's coverage.
    """

    def __init__(self, relpath: str, module: str) -> None:
        super().__init__(
            f"{relpath} needs optional dependency {module!r}, which is not "
            f"installed here (declared in OPTIONAL_DEPENDENCIES)")
        self.relpath = relpath
        self.module = module


OPTIONAL_DEPENDENCIES: dict[str, frozenset[str]] = {
    "examples/tutorials/cad_mesh_import_demo.py": frozenset({"trimesh"}),
    "validation/tmtt_paper/beam_steering_superstrate.py": frozenset({"optax"}),
    "validation/tmtt_paper/waveguide_dielectric_taper.py": frozenset({"optax"}),
}


def load_module(relpath: str) -> ModuleType:
    """The build-only execution check must hold even if a caller did not run the classification tests first."""
    if not has_main_guard(relpath) or has_top_level_solve_call(
            relpath, skip_main_guard=True):
        raise UnsafeExampleExecution(
            f"{relpath}: build-only imports require a main guard and no "
            "module-scope solve")
    path = REPO_ROOT / relpath
    name = f"_example_fidelity_{path.stem}_{abs(hash(relpath))}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        with build_only():
            spec.loader.exec_module(module)
    except ModuleNotFoundError as exc:
        declared = OPTIONAL_DEPENDENCIES.get(relpath, frozenset())
        if exc.name in declared:
            raise MissingOptionalDependency(relpath, exc.name) from exc
        raise
    finally:
        sys.modules.pop(name, None)
    return module


@dataclass(frozen=True)
class Variant:
    label: str
    kwargs: Callable[[ModuleType], dict]


@dataclass(frozen=True)
class Builder:
    fn: str
    result_index: int | None
    variants: tuple[Variant, ...]


@dataclass(frozen=True)
class Entry:
    kind: str
    reason: str
    builders: tuple[Builder, ...] = field(default_factory=tuple)


def _v(label: str, **kw) -> Variant:
    return Variant(label, lambda _m, kw=kw: dict(kw))


def _v_from(label: str, fn: Callable[[ModuleType], dict]) -> Variant:
    return Variant(label, fn)


CLASSIFICATION: dict[str, Entry] = {
    "examples/visualization/field_movies.py": Entry(
        "audited", "build_simulation() returns each rendered model without solving",
        (Builder("build_simulation", None, (
            _v("cpml", variant="cpml"), _v("pec", variant="pec"),
            _v("cavity", variant="cavity"), _v("vacuum", variant="vacuum"),
            _v("dielectric", variant="dielectric"))),)),
    "examples/inverse_design/pareto_front_sweep.py": Entry(
        "no_simulation",
        "Reuses quickstart.hello_world.build_simulation via _make_sim, adds a "
        "dielectric insert, and delegates solves to parametric_sweep; the "
        "end-to-end tutorial test checks the resulting artifact."),
    "validation/crossval/comparators/realized_conductors.py": Entry(
        "no_simulation",
        "crossval-side build-time realized-conductor gate (#931): takes a "
        "built Simulation and delegates to the shared realized-edge spelling "
        "-- constructs no Simulation"),
    "validation/crossval/comparators/spectral_features.py": Entry(
        "no_simulation",
        "pure-numpy sub-bin spectral-feature estimators shared by the Sheen "
        "low-pass filter and the Palace referee producers (#812 P3) -- no rfx "
        "import at all"),
    "validation/crossval/palace/mesh_patch.py": Entry(
        "no_simulation",
        "gmsh mesh-generation utility for the Palace comparator -- no rfx "
        "import at all"),
    "validation/crossval/patch_xband/rfx_tier1_shielded.py": Entry(
        "audited",
        "`build(n_sub)` returns Simulation with no solve call; `run(n_sub)` "
        "solves it. The audited variant is the coarsest of the record's three "
        "meshes, 4 cells across the substrate",
        (Builder("build", None, (_v("n4", n_sub=4),)),)),




    "examples/quickstart/hello_world.py": Entry(
        "audited",
        "`build_simulation()` returns Simulation with no solve call (split "
        "out of main() for #737 item 2); main() consumes it and runs 120 "
        "steps. Still ALSO run end-to-end by tests/unit/api/test_diagnostics"
        ".py via runpy, so this example is covered twice",
        (Builder("build_simulation", None, (_v("default"),)),)),
    "examples/tutorials/boundary_spec_demo.py": Entry(
        "audited",
        "`build_simulation(spec)` returns Simulation with no solve call "
        "(split out of _run_and_report() for #737 item 2); the four boundary "
        "patterns the tutorial walks are declared once in the script's own "
        "PATTERNS tuple and audited from THERE, so a spec change moves the "
        "snapshot rather than leaving a stale copy in this table",
        (Builder("build_simulation", None, tuple(
            _v_from(label, lambda m, label=label: dict(
                spec=dict(m.PATTERNS)[label]))
            for label in ("open box", "ground plane", "closed cavity",
                          "periodic cell"))),)),
    "examples/tutorials/nonuniform_patch_demo.py": Entry(
        "audited",
        "`build_simulation(dz_profile=None)` returns Simulation with no solve "
        "call (#737 item 2 restructured this script's module-scope body into "
        "main(), so importing it no longer solves -- it was module_level_solve "
        "before). Called with no argument it builds the same smooth_grading "
        "profile main() passes it, which is the point of this tutorial: every "
        "z is DERIVED from the built mesh (#325), so the audited geometry is "
        "the realized one",
        (Builder("build_simulation", None, (_v("default"),)),)),
    "examples/inverse_design/differentiable_s11_design.py": Entry(
        "audited",
        "`build_simulation()` returns Simulation with no solve call (public "
        "name since #1271; it was `_build_sim()`)",
        (Builder("build_simulation", None, (_v("default"),)),)),
    "examples/tutorials/cad_mesh_import_demo.py": Entry(
        "audited",
        "`build_simulation()` returns Simulation with no solve call (split "
        "out of main() for #1271); main() consumes it, prints its preflight "
        "and runs it. The build needs `trimesh` (the optional [cad] extra), "
        "which the builder imports at CALL time, not at import time: it is "
        "declared in OPTIONAL_DEPENDENCIES and call_builder turns that "
        "build-time miss into the same visible skip load_module gives an "
        "import-time one, so validation.yml's weekly slow-tests job, which "
        "installs `.[dev]` only, skips this variant instead of failing. "
        "pr-tests.yml's fast-suite shards install `.[dev,cad]` and run it",
        (Builder("build_simulation", None, (_v("default"),)),)),
    "examples/inverse_design/field_observable_shielding.py": Entry(
        "audited", "`_build_sim()` returns Simulation with no solve call",
        (Builder("_build_sim", None, (_v("default"),)),)),
    "examples/inverse_design/multilayer_ar_coating.py": Entry(
        "audited", "`_build_simulation()` returns Simulation with no solve call",
        (Builder("_build_simulation", None, (_v("default"),)),)),
    "examples/inverse_design/progressive_demo.py": Entry(
        "audited",
        "`sim_factory(dx)` returns Simulation with no solve call; main() "
        "drives it at the two progressive-refinement cell sizes",
        (Builder("sim_factory", None, (
            _v("dx=1.0mm", dx=1.0e-3), _v("dx=0.5mm", dx=0.5e-3))),)),
    "examples/tutorials/antenna_farfield_pattern.py": Entry(
        "audited", "`build_simulation()` returns Simulation with no solve call",
        (Builder("build_simulation", None, (_v("default"),)),)),
    "examples/tutorials/artifact_report_demo.py": Entry(
        "audited", "`build_demo_simulation()` returns Simulation with no solve call",
        (Builder("build_demo_simulation", None, (_v("default"),)),)),
    "examples/tutorials/materials_and_dispersion.py": Entry(
        "audited", "`make_sim()` returns Simulation with no solve call",
        (Builder("make_sim", None, (_v("default"),)),)),
    "examples/tutorials/patch_antenna_demo.py": Entry(
        "audited", "`build_simulation()` returns Simulation with no solve call",
        (Builder("build_simulation", None, (_v("default"),)),)),
    "examples/tutorials/ports_and_sparams_101.py": Entry(
        "audited",
        "four independent builders, none of which calls a solve entrypoint",
        (
            Builder("build_generic_port_demo", None, (
                _v("add_component=False", add_component=False),
                _v("add_component=True", add_component=True))),
            Builder("build_microstrip_ports", None, (_v("default"),)),
            Builder("build_waveguide_ports", None, (_v("default"),)),
            Builder("build_coaxial_port", None, (_v("default"),)),
        )),
    "examples/tutorials/rcs_scattering.py": Entry(
        "audited", "`build_preflight_model()` returns Simulation with no solve call",
        (Builder("build_preflight_model", None, (_v("default"),)),)),
    "examples/tutorials/resonance_harminv.py": Entry(
        "audited", "`build_cavity()` returns Simulation with no solve call",
        (Builder("build_cavity", None, (_v("default"),)),)),
    "examples/tutorials/run_control_and_fields.py": Entry(
        "audited", "`build_simulation()` returns Simulation with no solve call",
        (Builder("build_simulation", None, (_v("default"),)),)),
    "examples/tutorials/slab_rt_flux_monitor.py": Entry(
        "audited",
        "`build_sim(with_slab)` returns Simulation with no solve call; "
        "main() drives it at both booleans",
        (Builder("build_sim", None, (
            _v("with_slab=False", with_slab=False),
            _v("with_slab=True", with_slab=True))),)),
    "validation/tmtt_paper/beam_steering_superstrate.py": Entry(
        "audited",
        "`build_problem()` returns (Simulation, region, grid, plate, lam, "
        "f0) with no solve call",
        (Builder("build_problem", 0, (_v("default"),)),)),
    "validation/tmtt_paper/lumped_port_gradient_check.py": Entry(
        "audited", "`build(precision=\"float32\")` returns Simulation with no solve call",
        (Builder("build", None, (_v("default"),)),)),
    "validation/tmtt_paper/msl_stub_notch_tuning.py": Entry(
        "audited",
        "`build_sim(freqs)` returns (Simulation, y_trace, trace_y_hi, "
        "d_set, p_set) with no solve call; main() drives it at F_TARGET",
        (Builder("build_sim", 0, (
            _v_from("f_target", lambda m: dict(
                freqs=jnp.asarray([m.F_TARGET], dtype=jnp.float32))),
        )),)),
    "validation/tmtt_paper/waveguide_dielectric_taper.py": Entry(
        "audited", "`build_sim()` returns Simulation with no solve call",
        (Builder("build_sim", None, (_v("default"),)),)),

}


def call_builder(relpath: str, module: ModuleType, builder: Builder,
                 variant: Variant):
    """Call one audited builder variant build-only; return its Simulation.

    A builder may import a declared optional dependency when it is CALLED
    rather than when its module is imported (cad_mesh_import_demo imports
    ``trimesh`` inside ``build_simulation()``). A ``ModuleNotFoundError``
    naming a module declared for this script in ``OPTIONAL_DEPENDENCIES``
    becomes ``MissingOptionalDependency`` here, exactly as ``load_module``
    converts an import-time miss; any other ``ModuleNotFoundError`` stays a
    hard error.
    """
    fn = getattr(module, builder.fn)
    with build_only():
        kwargs = variant.kwargs(module)
        try:
            result = fn(**kwargs)
        except ModuleNotFoundError as exc:
            declared = OPTIONAL_DEPENDENCIES.get(relpath, frozenset())
            if exc.name in declared:
                raise MissingOptionalDependency(relpath, exc.name) from exc
            raise
    return result if builder.result_index is None else result[builder.result_index]


def iter_audited_variants():
    """Yield (script, builder_fn, variant_label, module, sim) for every
    audited (script, builder, variant) triple -- the harness's atomic unit."""
    for relpath, entry in sorted(CLASSIFICATION.items()):
        if entry.kind != "audited":
            continue
        with build_only():
            module = load_module(relpath)
            for builder in entry.builders:
                for variant in builder.variants:
                    sim = call_builder(relpath, module, builder, variant)
                    yield relpath, builder.fn, variant.label, sim


def _entity_key(item: dict, seen: dict[str, int]) -> str:
    """The entity-key prefix names the DECLARATION ROUTE, not the realization class."""
    if any(f.get("kind") == "out-of-scope" for f in item.get("findings", [])):
        return "out-of-scope"
    name = str(item.get("entity", ""))
    if name.startswith("domain"):
        return "domain"
    lo, hi = item.get("declared_lo"), item.get("declared_hi")
    if lo is not None and hi is not None:
        kind = "thin_conductor" if name.startswith("thin_conductor") else "geometry"
        mat = item.get("material") or {}
        tag = mat.get("name", mat.get("kind", "?"))
        lo_s = ",".join(f"{v * 1e6:.3f}" for v in lo)
        hi_s = ",".join(f"{v * 1e6:.3f}" for v in hi)
        key = f"{kind}|{tag}|{lo_s}um->{hi_s}um"
    else:
        key = name
    n = seen.get(key, 0)
    seen[key] = n + 1
    return key if n == 0 else f"{key}#{n + 1}"


def digest_fidelity(report: list[dict]) -> dict:
    """Inserting one new entity anywhere in a script's geometry list must not relabel every entity after it in the diff."""
    seen: dict[str, int] = {}
    out = {}
    for item in report:
        key = _entity_key(item, seen)
        axes = {ax["axis"]: {k: v for k, v in ax.items() if k != "axis"}
                for ax in item.get("axes", [])}
        out[key] = dict(
            material=item.get("material"),
            n_cells=item.get("n_cells"),
            realization=item.get("realization"),
            findings=[dict(f) for f in item.get("findings", [])],
            axes=axes,
        )
    from tests._structured_snapshot import without_prose
    return without_prose(out)


def load_advisory_classification() -> list[dict]:
    """The committed per-row disposition table (``ADVISORY_PATH``).

    Separate file rather than a section inside the snapshot: the snapshot is
    MACHINE-regenerated by ``scripts/capture_example_fidelity_snapshot.py``,
    which rewrites the whole file, so a hand-written classification living
    inside it would be destroyed by every re-capture. Keeping it beside the
    snapshot means a re-capture changes what is pinned and the contract then
    reports which rows lost (or gained) an explanation.
    After a small defect is fixed, its row leaves the snapshot instead of leaving an entry in the disposition table.
    """
    import json
    if not ADVISORY_PATH.exists():
        raise FileNotFoundError(
            f"{ADVISORY_PATH} is missing -- every pinned preflight row needs "
            "a written disposition (#737 item 1)")
    return json.loads(ADVISORY_PATH.read_text())["entries"]


def snapshot_advisory_counts(snapshot: dict) -> dict[tuple[str, str], int]:
    """``{(variant, code): number of pinned rows}`` over a loaded snapshot.

    The grouping key of the classification table: rows that share a code on
    one variant are the same condition on different ports, axes or entities
    (four ``port_aperture_snap`` rows = two ports x two transverse axes), and
    each row's code and location are pinned by the snapshot, so the count is
    what the classification has to account for.
    """
    counts: dict[tuple[str, str], int] = {}
    for key, variant in snapshot.items():
        for row in variant.get("preflight", []):
            counts[(key, row["code"])] = counts.get((key, row["code"]), 0) + 1
    return counts


def digest_preflight(report) -> list[dict]:
    """Preflight rows this gate pins -- rfx's OWN findings, nothing else.

    ``Simulation.preflight`` runs its validators inside
    ``warnings.catch_warnings(record=True)`` + ``simplefilter("always")``
    (rfx/api/_preflight.py) and turns EVERY warning raised in that window
    into an issue row, including warnings from third-party libraries that
    happen to warn on first use inside it. rfx's own findings always carry a
    ``code`` (they are ``PreflightWarning`` instances, or a ``ValueError``
    escalated to a coded/uncoded ERROR row); a warning-severity row with
    ``code == "uncoded"`` is therefore foreign, and pinning it makes the
    snapshot a function of the installed dependency versions rather than of
    the example.

    Measured: on jax 0.10.2 ``examples/tutorials/patch_antenna_demo.py``
    gained a 7th row, ``uncoded None: jax.experimental.shard_map is
    deprecated in v0.8.0``, and the gate failed
    (``1 failed, 81 passed, 1 skipped in 54.33s``) -- while CI stayed green
    because it then resolved jax 0.6.2. It is also ORDER dependent: importing a
    module that pulls ``jax.experimental.shard_map`` earlier in the same
    process consumes the once-per-location warning and the row disappears.
    Uncoded ERROR rows are kept: those come from an rfx validator raising.
    """
    rows = [issue.to_dict() for issue in report]
    rows = [d for d in rows
            if not (d["code"] == "uncoded" and d["severity"] != "error")]
    from tests._structured_snapshot import without_prose
    rows = [without_prose(d) for d in rows]
    rows.sort(key=lambda d: (d["code"], str(d["loc"])))
    return rows


def _round_floats(obj):
    """Round every float in the digest to 12 significant digits.

    The digest carries sums over cell-size arrays (``np.sum`` of 200+ float
    entries), whose last one or two decimal digits depend on summation order
    and therefore on the BLAS/CPU the run lands on -- the snapshot holds
    values like ``102000.00000000001`` and ``3140.000000000011``. Comparing
    those with ``==`` makes the gate fail for a reason that has nothing to do
    with the example (this repo has been bitten by cross-machine float drift
    before -- PR #119's slow-suite lane). Twelve significant digits is ~3
    orders below float64's ~15-16 and ~6 orders above any physically
    meaningful difference here (1e-12 relative on a 100 mm domain is 1e-13 m),
    so it removes the noise without hiding a real geometry change.
    """
    if isinstance(obj, float):
        return float(f"{obj:.12g}")
    if isinstance(obj, dict):
        return {k: _round_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_floats(v) for v in obj]
    return obj


def digest_variant(sim) -> dict:
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        preflight = sim.preflight()
    fidelity = sim.fidelity_report(print_report=False)
    return _round_floats(dict(
        preflight=digest_preflight(preflight),
        fidelity=digest_fidelity(fidelity),
    ))
