"""Every traced E-coefficient builder takes its reverse pass in eps_r units (#1357).

The fix is one helper, ``rfx.core.yee.si_value_eps_r_grad(si_fn, eps_r_fn,
*args)``. It returns the SI spelling's value bit for bit and takes the
derivative from the same coefficients written in eps_r units.

Two tables, and a discovery step that holds them to the code:

* ``BUILDERS`` names each routed builder. Each must call the helper, or
  a shared coefficient builder, which calls it.
* ``NOT_A_TRACED_EPS_COEFFICIENT`` names every other function in ``rfx/`` that
  reads ``EPS_0``, with the reason no traced permittivity is divided through
  it there (host arithmetic, a vacuum constant, a profile, a pad value, a lane
  no traced permittivity reaches).

Discovery: every function in ``rfx/`` whose own body reads ``EPS_0`` (or an
import alias of it) must be a SPELLING -- a function handed to the helper, or
one such a function calls in its module -- or a
``NOT_A_TRACED_EPS_COEFFICIENT`` row. A new builder written in SI units fails
here until someone routes it or says why it is not one. A routed builder may not read
``EPS_0`` in its own body, so a builder that routes one coefficient and
leaves another in SI is found too. Module-level code runs at import and cannot
see a traced value, so it is not counted.

The allow-list only shrinks: a stale row (a function that no longer reads
``EPS_0``) fails, and its length is capped at ``ALLOWLIST_CEILING``.

What discovery cannot see: a division by an SI permittivity that arrives
already scaled, with no ``EPS_0`` in the dividing function (the mixed
Debye+Lorentz update divides by ``gamma_total = 1/cc + beta``, built in SI by
``init_lorentz``). The behaviour rows in
``tests/unit/autodiff/test_gradient_scale_invariance.py`` gate that.
"""
from __future__ import annotations

import ast
import functools
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

BUILDERS = {
    ("rfx/core/small_loss.py", "_electric_loss_coeffs"):
        "private a/Cb SI primals and eps_r-unit tangents",
    ("rfx/core/small_loss.py", "_inverse_electric_loss_coeffs"):
        "private inverse-epsilon a/Cb with a frozen PEC mask",
    ("rfx/core/yee.py", "e_update_coeffs"):
        "Ca/Cb of update_e, update_e_nu, update_e_box, the design box and every "
        "Cb-normalised source",
    ("rfx/core/yee.py", "precompute_coeffs"):
        "Ca/Cb baked once for update_he_fast and update_e_fast (_bake)",
    ("rfx/stepping/yee.py", "update_e_aniso"):
        "Stage-1 subpixel Ca/Cb (uniform and graded mesh)",
    ("rfx/stepping/yee.py", "update_e_aniso_inv"):
        "Stage-2 inverse-eps Ca/Cb (kottke_pec)",
    ("rfx/boundaries/cpml.py", "apply_cpml_e"):
        "the CPML psi coefficient dt/eps",
    ("rfx/boundaries/cpml.py", "_inverse_curl"):
        "the inverse-permittivity CPML coefficient used in the step and on prepared faces",



    ("rfx/materials/thin_conductor.py", "sheet_update_coeffs"):
        "the resistive sheet's exponential-stepping A/B",
    ("rfx/lumped.py", "edge_update_denominator"):
        "a lumped element's D0 = eps/dt + sigma/2 (traced branch)",
    ("rfx/model/dispersive_poles.py", "init_debye"): "Debye initialization",
    ("rfx/model/dispersive_poles.py", "debye_e_coeffs"):
        "Debye ADE ca/cb/cc, including distributed in-loop builders",
    ("rfx/model/dispersive_poles.py", "init_lorentz"): "Lorentz initialization",
    ("rfx/model/dispersive_poles.py", "lorentz_e_coeffs"):
        "Lorentz ADE ca/cb/cc, including distributed in-loop builders",
    ("rfx/model/dispersive_poles.py", "mixed_e_component_coeffs"):
        "mixed Debye+Lorentz ca/cb/cc on every supported lane",
    ("rfx/stepping/pole_support.py", "mixed_box_component"):
        "the mixed Debye+Lorentz box update shared by the uniform and graded "
        "steps (#1825)",
}

_HOST = "host arithmetic on Python/NumPy values"
_VACUUM = "a vacuum constant: EPS_0 divides no permittivity"
_C0 = "host: c0 or the wave impedance from EPS_0 and MU_0"
_ENERGY = "a diagnostic energy: EPS_0 multiplies fields, divides nothing"
_STORED = ("the stored energy that ends a run: EPS_0 scales polarizations, charges and inductances "
           "that the step has already used; it builds no E coefficient")
_SUBGRID = ("the SBP-SAT coupling takes SI eps, but no traced permittivity "
            "reaches the subgridded lane: forward()/optimize() refuse "
            "add_refinement (#1240) and run() takes no eps_override")

_DELAY = ("the largest index of the band, which sets how long an echo needs: a conductivity or a pole coupling over "
          "EPS_0; no update coefficient is built")

_SECTION = ("host: the float64 mode solution of a microstrip section and its adjoint; EPS_0 multiplies eps_r, "
            "and no E coefficient of the time step is built")

NOT_A_TRACED_EPS_COEFFICIENT = {
    ("rfx/boundaries/absorber_reflection.py", "normal_reflection"):
        "the reflection of the absorber in vacuum, on host floats: EPS_0 gives the Courant number and the profile's "
        "unit; no permittivity of a model is read",
    ("rfx/model/phase_resolution.py", "_spectrum"):
        "the shortest wavelength of a material for the mesh planner, on host floats read by _number: EPS_0 turns "
        "sigma into a loss factor; no update coefficient is built",
    ("rfx/core/node_tensor.py", "_node_increment"):
        "the full-tensor cross increment (#1632) is written in eps_r units: EPS_0 groups with dt as a "
        "Python float (dt/EPS_0, dt/(2 EPS_0)) and the loss term divides only the relative eps_r, so no SI permittivity "
        "is divided and the reverse pass stays in range",
    ("rfx/model/pole_stability.py", "largest_growth"):
        "host-only admission predicate on concrete floats (tracker 1590): sigma*dt/(2 EPS_0) enters a "
        "stability matrix; traced values reach this host predicate through an ordered callback",
    ("rfx/model/pole_stability.py", "judge_prebuilt_poles.check"):
        "host-only inversion of concrete ADE coefficients for admission (#1934); traced inputs reach "
        "this NumPy check through traced_check, and no coefficient derivative is taken here",
    ("rfx/measurement/monitors.py", "current_moment_owner"):
        "measurement-plan description of the current-moment reduction: the vacuum constant EPS_0/dt scales "
        "a recorded field difference; no permittivity, traced or not, is divided through it",
    ("rfx/model/dispersive_poles.py", "debye_pole_coeffs"):
        "material-independent ADE beta: EPS_0 multiplies the pole strength",
    ("rfx/model/dispersive_poles.py", "pole_update_coeffs"):
        "material-independent ADE c: EPS_0 multiplies the pole strength",



    ("rfx/auto_config.py", "_configure"): _HOST,
    ("rfx/boundaries/cpml.py", "_cpml_profile"):
        "the CPML profile: sigma_max and b = exp(-(sigma/kappa + alpha)*dt/EPS_0)",
    ("rfx/boundaries/cpml.py", "apply_cpml_e._face"):
        "the vacuum dt/EPS_0 used when no materials are given",
    ("rfx/measurement/current_moments.py", "accumulate_current_moments"):
        "EPS_0/dt multiplies a field difference (displacement current)",
    ("rfx/measurement/current_moments.py", "end_of_record_moments"): _HOST,
    ("rfx/floquet.py", "_specular_te_waves"): _C0,
    ("rfx/lumped.py", "setup_rlc_materials"):
        "a capacitor's eps_r stamp C*d/(EPS_0*A): EPS_0 divides a capacitance",
    ("rfx/model/conductors.py", "f0_uses_solved_span"):
        "host-only regime predicate: EPS_0 forms eta0 = sqrt(MU_0/EPS_0) to compare a "
        "concrete sheet Rs = 1/G with 1e-2 eta0; it builds no E coefficient and traced G never reaches it",
    ("rfx/model/source_coefficients.py", "current_source_cb"):
        "the drive Cb: its traced branch is already in eps_r units (#1317), "
        "its float branch is host arithmetic",
    ("rfx/runners/subgridded.py", "_run_subgridded_once"): _C0,
    ("rfx/api/_gradient_witness.py", "conductivity_gradient_record"): _HOST,
    ("rfx/measurement/decay.py", "static_remnant_advisory"): _ENERGY,
    ("rfx/measurement/energy_windows.py", "EnergyPlan.attach.observe"):
        "the energy_windows stored energy: EPS_0 multiplies eps_update * E^2 and divides nothing; "
        "it builds no E coefficient",
    ("rfx/model/coax_stamp.py", "build_coaxial_tem_plane_source_specs"):
        _HOST + " (float(eps_r))",
    ("rfx/sources/coaxial_port.py", "coaxial_tem_capacitance_per_m"): _HOST,
    ("rfx/sources/coax_impedance.py", "coaxial_built_line_impedance"):
        _HOST + " (unit-voltage electrostatic energy; no traced coefficient)",
    ("rfx/sources/msl_port.py", "compute_msl_mode_profile._cap_per_metre"): _HOST,
    ("rfx/sources/tfsf_discrete_plane_wave.py", "_tables"): _VACUUM,
    ("rfx/sources/tfsf_discrete_plane_wave.py", "_line_damping"):
        _C0 + "; the closed-box line's lossy ends are host float64 factors, no traced permittivity",
    ("rfx/stepping/kerr.py", "edge_strength"):
        "EPS_0/dt multiplies the Cb of the run's own coefficient, which is a routed builder's",
    ("rfx/stepping/tfsf.py", "apply_tfsf_e"): _VACUUM,
    ("rfx/sources/tfsf.py", "update_tfsf_1d_e"): _VACUUM + " (the 1-D auxiliary line)",
    ("rfx/stepping/tfsf_2d.py", "_update_e_tez"): _VACUUM + " (the 1-D auxiliary line)",
    ("rfx/stepping/tfsf_2d.py", "_update_e_tmz"): _VACUUM + " (the 1-D auxiliary line)",
    ("rfx/stepping/tfsf_2d.py", "_update_e_tmxy"): _VACUUM + " (the auxiliary line of a TM wave)",
    ("rfx/stepping/tfsf_2d.py", "_magnetic_sheet"): _C0,
    ("rfx/sources/tfsf_2d.py", "apply_tfsf_2d_e"): _VACUUM,
    ("rfx/sources/tfsf_2d.py", "oblique_angle_fields"): _C0,
    ("rfx/sources/tfsf_2d.py", "require_travelling_carrier"): _C0,
    ("rfx/stepping/tfsf_oblique.py", "apply_methodB_e"): _VACUUM,
    ("rfx/model/waveguide_modes.py", "_compute_mode_impedance"):
        "port medium is a concrete resolved scalar; a traced section only adds its slope (waveguide_medium.py)",
    ("rfx/model/waveguide_medium.py", "_Line.__init__"):
        "slope of a port's mode at its declared fill, a concrete number; the traced change only multiplies it",
    ("rfx/model/waveguide_medium.py", "_Line.cell"):
        "line elements of a port's mode at its declared fill, concrete; the traced change only multiplies them",
    ("rfx/model/waveguide_medium.py", "_table_current"):
        "the source table and its slopes at the declared fill, concrete; the traced change only multiplies them",
    ("rfx/model/waveguide_medium.py", "source_node_change"):
        "conductivity term of the source at the declared fill, concrete; the traced change only multiplies it",
    ("rfx/stepping/waveguide_source.py", "_e_coefficient"):
        "port medium is a concrete resolved scalar; a traced section only adds its slope (waveguide_medium.py)",
    ("rfx/measurement/sparam_advisories.py", "_resolve_msl_auto_offsets"): _C0,
    ("rfx/sparams/_mixed_stages.py", "_prepare_mixed_anchors"): _C0,
    ("rfx/sparams/_msl_stages.py", "_msl_geometry"): _C0,
    ("rfx/subgridding/disjoint_3d.py", "compute_disjoint_energy_3d"): _ENERGY,
    ("rfx/stepping/subgrid_coupling.py", "_z_slab_material_coupling_e_3d.face_coeffs"):
        _SUBGRID,
    ("rfx/stepping/subgrid_coupling.py", "_z_slab_material_coupling_h_3d.face_coeffs"):
        _SUBGRID,
    ("rfx/subgridding/sbp_sat_1d.py", "_update_e_1d"): _VACUUM,
    ("rfx/subgridding/sbp_sat_1d.py", "compute_energy"): _ENERGY,
    ("rfx/subgridding/sbp_sat_1d.py", "step_subgrid_1d"): _VACUUM,
    ("rfx/subgridding/sbp_sat_2d.py", "_shared_node_update_2d"): _VACUUM,
    ("rfx/subgridding/sbp_sat_2d.py", "_update_ez_interior_2d"): _VACUUM,
    ("rfx/subgridding/sbp_sat_2d.py", "compute_energy_2d"): _ENERGY,
    ("rfx/subgridding/sbp_sat_3d.py", "compute_energy_3d"): _ENERGY,
    ("rfx/measurement/reactive_energy.py", "_lorentz"): _STORED,
    ("rfx/measurement/reactive_energy.py", "pole_energy"): _STORED,
    ("rfx/measurement/reactive_energy.py", "circuit_energy"): _STORED,
    ("rfx/measurement/energy_loss.py", "sheet_storage"):
        "the stored energy read out of A and B; EPS_0 only scales the result",
    ("rfx/preflight/film_edge_loss.py", "_judge"):
        "the loss estimate of a film's stepped edge, a warning text on the host",
    ("rfx/interop/emitters/_meep_edges.py", "_targets"):
        "unit conversion of concrete solved coefficients into Meep's conductivity, on the host",
    ("rfx/interop/emitters/meep.py", "_plan_media"):
        "unit conversion of a concrete declared conductivity into Meep's D-conductivity, on the host",
    ("rfx/geometry/_lossy_edges.py", "loss_factor_per_sigma"):
        "the ratio 1 / (w EPS_0) between a conductivity and a loss factor in the fit of a cut edge; the update coefficient is built later",
    ("rfx/measurement/echo_bound.py", "_edge_bound"): _DELAY,
    ("rfx/measurement/echo_bound.py", "realized_echo_bound"): _DELAY,
    ("rfx/model/smoothed_poles.py", "_terms"):
        "the pole rows of a smoothed edge from declared pole values, on the host; EPS_0 multiplies the coupling and "
        "divides only a conductivity",
    ("rfx/model/smoothed_poles.py", "reserve_oscillators"):
        "the share of the time step an edge's Lorentz poles use: a pole coupling over EPS_0, taken from the "
        "relative eps_r",
    ("rfx/model/volume_medium.py", "ElectricVolume.pole_rows"):
        "the stored pole couplings in units of eps_r for the checks of the time step; no update coefficient is built",
    ("rfx/measurement/_msl_section_model.py", "_sections"):
        "the ratio of the absorber's E coefficient to the interior one: it divides by eps_r, then by the constant EPS_0",
    ("rfx/measurement/wire_line.py", "_with_occupancy"):
        "the loss and permittivity that stand for an occupied edge in the mode of the line's section; dt times the "
        "relative eps_r plus sigma terms, and the time loop does not read them",
    ("rfx/measurement/_msl_section_solve.py", "_Operator.__init__"): _SECTION,
    ("rfx/measurement/_msl_section_solve.py", "_Operator._search"): _SECTION,
    ("rfx/measurement/_msl_section_solve.py", "_Operator.differential"): _SECTION,
    ("rfx/measurement/_msl_section_solve.py", "_Operator.solve"): _SECTION,
    ("rfx/measurement/_msl_section_solve.py", "_Operator.transpose"): _SECTION,
}

ALLOWLIST_CEILING = 77

HELPER = "si_value_eps_r_grad"
SHARED_ROUTES = {
    ("rfx/core/small_loss.py", "_electric_loss_coeffs"),
    ("rfx/core/small_loss.py", "_inverse_electric_loss_coeffs"),
    ("rfx/core/yee.py", "e_update_coeffs"),
    ("rfx/model/dispersive_poles.py", "debye_e_coeffs"),
    ("rfx/model/dispersive_poles.py", "lorentz_e_coeffs"),
    ("rfx/model/dispersive_poles.py", "mixed_e_component_coeffs"),
}
ROUTES = {HELPER} | {name for _, name in SHARED_ROUTES}
_EPS_0 = "EPS_0"



def _module_rel(module: str) -> str:
    return module.replace(".", "/") + ".py"


class _Module:
    """One file: its function defs by qualified name, the names that mean
    EPS_0, and what its ``from ... import`` names point at."""

    def __init__(self, rel: str, text: str):
        self.rel = rel
        self.tree = ast.parse(text)
        self.defs: dict[str, ast.AST] = {}
        self.imports: dict[str, tuple[str, str]] = {}
        self.eps_names = {_EPS_0}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    local = alias.asname or alias.name
                    if alias.name == _EPS_0:
                        self.eps_names.add(local)
                    self.imports[local] = (_module_rel(node.module), alias.name)
        self._index(self.tree, [])

    def _index(self, node, stack):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.defs[".".join(stack + [child.name])] = child
                self._index(child, stack + [child.name])
            elif isinstance(child, ast.ClassDef):
                self._index(child, stack + [child.name])
            else:
                self._index(child, stack)

    @staticmethod
    def own_nodes(fn):
        """The nodes of ``fn``'s body, not descending into nested defs
        (each nested def is its own row)."""
        todo = list(ast.iter_child_nodes(fn))
        while todo:
            node = todo.pop()
            yield node
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.ClassDef)):
                todo.extend(ast.iter_child_nodes(node))

    def reads_eps_0(self, fn) -> bool:
        for node in self.own_nodes(fn):
            if isinstance(node, ast.Name) and node.id in self.eps_names:
                return True
            if isinstance(node, ast.Attribute) and node.attr == _EPS_0:
                return True
        return False

    def lookup(self, name: str, scope: str):
        """What a bare ``name`` means inside function ``scope``: a def nested
        in ``scope`` or an enclosing function, a module def, or an import."""
        parts = scope.split(".") if scope else []
        while True:
            qual = ".".join(parts + [name])
            if qual in self.defs:
                return (self.rel, qual)
            if not parts:
                break
            parts.pop()
        return self.imports.get(name)


@functools.lru_cache(maxsize=None)
def _parse_tree(root: Path) -> dict[str, _Module]:
    return {path.relative_to(root).as_posix():
            _Module(path.relative_to(root).as_posix(), path.read_text(encoding="utf-8"))
            for path in sorted((root / "rfx").rglob("*.py"))}


def _parse(root: Path, overrides=None) -> dict[str, _Module]:
    """Every ``rfx/**.py`` under ``root``; ``overrides`` maps a path to the
    text to parse instead (a new path adds a file)."""
    mods = dict(_parse_tree(root))
    for rel, text in (overrides or {}).items():
        mods[rel] = _Module(rel, text)
    return mods


def _calls(fn):
    return (n for n in _Module.own_nodes(fn) if isinstance(n, ast.Call))


def spellings(mods: dict[str, _Module]) -> set[tuple[str, str]]:
    """Every function handed to the helper as ``si_fn`` or ``eps_r_fn``, and
    every function those call by bare name, transitively."""
    found, todo = set(), []
    for mod in mods.values():
        for qual, fn in mod.defs.items():
            for call in _calls(fn):
                f = call.func
                name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
                if name != HELPER:
                    continue
                todo.extend(mod.lookup(a.id, qual) for a in call.args[:2]
                            if isinstance(a, ast.Name))
    while todo:
        key = todo.pop()
        if (key is None or key in found or key[0] not in mods
                or key[1] not in mods[key[0]].defs):
            continue
        found.add(key)
        mod = mods[key[0]]
        todo.extend(mod.lookup(c.func.id, key[1])
                    for c in _calls(mod.defs[key[1]]) if isinstance(c.func, ast.Name))
    return found


def eps_0_readers(mods: dict[str, _Module]) -> set[tuple[str, str]]:
    return {(rel, qual) for rel, mod in mods.items()
            for qual, fn in mod.defs.items() if mod.reads_eps_0(fn)}


def unclassified(mods: dict[str, _Module]) -> list[str]:
    """``file::function`` readers of EPS_0 that no table accounts for."""
    known = spellings(mods) | set(NOT_A_TRACED_EPS_COEFFICIENT)
    return sorted(f"{rel}::{qual}" for rel, qual in eps_0_readers(mods) - known)


def _called_names(fn) -> set[str]:
    names = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                names.add(f.id)
            elif isinstance(f, ast.Attribute):
                names.add(f.attr)
    return names


def unrouted(mods: dict[str, _Module], rows) -> list[str]:
    """The ``file::function`` rows whose body calls none of ``ROUTES``, or
    reads EPS_0 itself (a coefficient left in SI next to a routed one). A
    row whose function is gone raises, so a rename cannot hide it."""
    bad = []
    for rel, name in rows:
        if name not in mods[rel].defs:
            raise LookupError(f"{rel}: no def {name}")
        fn = mods[rel].defs[name]
        if not (_called_names(fn) & ROUTES) or mods[rel].reads_eps_0(fn):
            bad.append(f"{rel}::{name}")
    return bad


@pytest.fixture(scope="module")
def mods():
    return _parse(REPO)




@pytest.mark.parametrize("row", sorted(BUILDERS), ids=lambda r: f"{r[0]}::{r[1]}")
def test_builder_is_routed_through_the_eps_r_unit_helper(row, mods):
    assert unrouted(mods, [row]) == [], BUILDERS[row]


def test_every_eps_0_reader_is_accounted_for(mods):
    """Discovery: a function that reads EPS_0 is a spelling handed to the
    helper or an allow-listed non-coefficient."""
    missing = unclassified(mods)
    assert not missing, (
        "these functions read EPS_0 and no table accounts for them:\n  "
        + "\n  ".join(missing)
        + "\n\nIf one builds an E coefficient from a permittivity that can be "
        "traced, route it through rfx.core.yee.si_value_eps_r_grad (#1357) "
        "and add it to BUILDERS. Otherwise add it to "
        "NOT_A_TRACED_EPS_COEFFICIENT with the reason, and raise "
        "ALLOWLIST_CEILING in the same diff.")


def test_the_tables_are_not_stale(mods):
    readers = eps_0_readers(mods)
    stale = sorted(f"{rel}::{qual}" for rel, qual in NOT_A_TRACED_EPS_COEFFICIENT
                   if (rel, qual) not in readers)
    assert not stale, (
        "allow-listed but no longer reading EPS_0 (delete the row and lower "
        "ALLOWLIST_CEILING):\n  " + "\n  ".join(stale))
    assert len(NOT_A_TRACED_EPS_COEFFICIENT) <= ALLOWLIST_CEILING
    both = sorted(set(BUILDERS) & set(NOT_A_TRACED_EPS_COEFFICIENT))
    assert not both, f"a routed builder cannot also be allow-listed: {both}"


def test_the_scan_sees_a_builder_put_back_in_si_units():
    """CPML's psi coefficient returned to its SI spelling through a lambda
    (no EPS_0 read left in apply_cpml_e) must be named by the route check."""
    rel = "rfx/boundaries/cpml.py"
    defs = _parse(REPO)[rel].defs
    fn = defs["apply_cpml_e"]
    text = (REPO / rel).read_text(encoding="utf-8")
    body = "\n".join(text.splitlines()[fn.lineno - 1:fn.end_lineno])
    inverse = defs["_inverse_curl"]
    inverse_body = "\n".join(text.splitlines()[inverse.lineno - 1:inverse.end_lineno])
    assert body.count(f"{HELPER}(") == inverse_body.count(f"{HELPER}(") == 1
    planted = _parse(REPO, {rel: text.replace(body, body.replace(
        f"{HELPER}(", "(lambda si, r, *a: si(*a))("))})
    assert unrouted(planted, BUILDERS) == [f"{rel}::apply_cpml_e"]
