"""Inputs a uniform coax line cannot preserve or measure independently."""
import numpy as np

from rfx.errors import RfxUnsupported


def refuse_other_s_drives(sim):
    """The coax wave fit reads a record driven by this port alone."""
    if sim._coaxial_ports and sim._ports:
        names = [f'_ports[{i}] ({"add_source/add_polarized_source" if p.is_soft_source else "add_port"}, impedance={p.impedance})'
                 for i, p in enumerate(sim._ports)]
        way = ('use compute_s_params=False to run without S' if all(p.is_soft_source for p in sim._ports)
               else 'a model with a coaxial port takes no other port, with or without S: remove it')
        raise RfxUnsupported('add_coaxial_port(): S request refuses other excitations: ' + '; '.join(names) + '; ' + way)


def refuse_off_record_steps(sim, steps):
    if sim._coaxial_ports and steps is not None:
        raise RfxUnsupported(f'add_coaxial_port(): s_param_n_steps={steps} is unsupported; S11 reads the main record set by n_steps or until_decay')


def refuse_traced_materials(materials):
    from rfx.core.jax_utils import is_tracer
    import jax
    for name in materials._fields:
        if any(is_tracer(value) for value in jax.tree_util.tree_leaves(getattr(materials, name))):
            raise RfxUnsupported(f'add_coaxial_port(): traced material {name} is unsupported, including material assembly under jax.jit; use concrete material inputs')


def refuse_traced_materials_off_the_mesh(materials):
    """On a traced mesh eps_r, sigma and mu_r follow the cells; every other field must be concrete."""
    refuse_traced_materials(materials._replace(eps_r=None, sigma=None, mu_r=None))


def refuse_magnetic_bore(mu_r, bore):
    """The line's fill carries the drawn impedance in its permeability, so a declared one has no place there."""
    magnetic = np.asarray(mu_r)
    hits = (magnetic != 1) & bore
    if np.any(hits):
        raise RfxUnsupported(f'add_coaxial_port(): mu_r != 1 inside the bore ({np.count_nonzero(hits)} cells, values {np.unique(magnetic[hits]).tolist()})')


def _drawn_cells(shape, grid):
    """The cells a drawn volume fills, by the cell centres the assembly reads."""
    import jax
    from rfx.geometry.rasterize_grid import (
        centres_from_nonuniform_grid, centres_from_uniform_grid,
        coords_from_nonuniform_grid, coords_from_uniform_grid, _material_cell_mask,
    )
    graded = hasattr(grid, 'dx_arr')
    with jax.ensure_compile_time_eval():
        coords = (coords_from_nonuniform_grid if graded else coords_from_uniform_grid)(grid)
        centres = (centres_from_nonuniform_grid if graded else centres_from_uniform_grid)(grid)
        return np.asarray(_material_cell_mask(shape, coords, centres, grid=grid, refuse_empty=False), dtype=bool)


def refuse_bore_materials(sim, root, materials, bore, edge_bore, layout_grid=None):
    """``layout_grid`` holds the host widths the feed is placed on; the bore's cells are the same on it."""
    import jax
    from rfx.core.yee import lumped_components
    from rfx.core.jax_utils import is_tracer, traced_or_nonzero
    from rfx._internal._grid_metric import field_index
    from rfx.model.design_admission import sheet_edges
    from rfx._traced_check import traced_check
    on_traced_mesh = layout_grid is not None and hasattr(root.grid, 'is_traced') and any(
        root.grid.is_traced(a) for a in 'xyz')
    (refuse_traced_materials_off_the_mesh if on_traced_mesh else refuse_traced_materials)(materials)
    grid = root.grid if layout_grid is None else layout_grid
    if layout_grid is not None and any(
            is_tracer(part) for sheet in root.sheet_impedance for part in jax.tree_util.tree_leaves(vars(sheet))):
        raise RfxUnsupported('add_coaxial_port(): a surface_impedance_f0 sheet on a traced mesh is unsupported; use concrete cell widths or a PEC sheet')
    for entry in sim._geometry:
        material = sim._resolve_material(entry.material_name)
        if on_traced_mesh and any(is_tracer(getattr(material, name)) for name in ('eps_r', 'sigma', 'mu_r')):
            raise RfxUnsupported(f"add_coaxial_port(): traced material '{entry.material_name}' is unsupported; use concrete material inputs")
        if (material.debye_poles or material.lorentz_poles or traced_or_nonzero(material.chi3)) and np.any(_drawn_cells(entry.shape, grid) & bore):
            drude = [not is_tracer(p.omega_0) and float(p.omega_0) == 0.
                     for p in material.lorentz_poles or ()]
            kinds = [(material.debye_poles, 'a Debye pole'),
                     (any(not value for value in drude), 'a Lorentz pole'),
                     (any(drude), 'a Drude pole'),
                     (traced_or_nonzero(material.chi3), 'a Kerr χ³ material (chi3 != 0)')]
            words = ', '.join(word for present, word in kinds if present)
            raise RfxUnsupported(f"add_coaxial_port(): dispersive or Kerr material inside the bore: material '{entry.material_name}' has {words}")

    traced_check('add_coaxial_port()', 'mu_r inside the bore', lambda mu_r: refuse_magnetic_bore(mu_r, bore), materials.mu_r)
    for i, part in enumerate(lumped_components(materials.sigma_film)):
        if part is not None and np.any((np.asarray(part) != 0) & edge_bore[i]):
            raise RfxUnsupported(f'add_coaxial_port(): sigma_film component {i} inside the bore')
    for index, component, edges in sheet_edges(root, sim):
        if len(edges) and np.any(edge_bore['xyz'.index(component[-1])][tuple(edges.T)]):
            raise RfxUnsupported(f'add_coaxial_port(): surface_impedance_f0 sheet {index} intersects the bore or reference aperture ({component})')
    for index, spec in enumerate(sim._lumped_rlc):
        edge = field_index(grid, spec.position, spec.component)
        if edge_bore['xyz'.index(spec.component[-1])][edge]:
            raise RfxUnsupported(f'add_coaxial_port(): lumped RLC stamp {index} inside the bore at {edge}')


def refuse_bore_fill(sim, root, materials, bore, port):
    """The line's own fill replaces every cell of ``bore``, so a volume drawn there must be that fill.

    An undrawn cell is empty. Metal drawn there is not a fill: the port releases it.
    """
    from rfx.core.jax_utils import is_tracer
    from rfx._traced_check import traced_check
    from rfx.model.coax_stamp import PTFE_EPS_R
    cells = np.nonzero(bore)

    def inside(values):
        return values[cells] if is_tracer(values) else np.asarray(values)[cells]

    drawn = [(entry.material_name, inside(root.geometry_masks[id(entry)]))
             for entry in sim._geometry if id(entry) in root.geometry_masks]
    names = [name for name, _ in drawn]

    def check(eps_r, sigma, metal, masks):
        eps_r, sigma = np.asarray(eps_r), np.asarray(sigma)
        owner = np.full(eps_r.shape, -1)
        for index, mask in enumerate(masks):
            owner[np.asarray(mask, bool)] = index
        same = np.isclose(eps_r, PTFE_EPS_R, rtol=1e-6, atol=0.) | ((owner < 0) & (eps_r == 1))
        wrong = ~(same & (sigma == 0))
        if metal is not None:
            wrong &= ~np.asarray(metal, bool)
        if not wrong.any():
            return
        found = []
        for index in np.unique(owner[wrong]):
            here = wrong & (owner == index)
            found.append(f"{repr(names[index]) if index >= 0 else 'an unnamed medium'} (eps_r {_span(eps_r[here])}, "
                         f"sigma {_span(sigma[here])} S/m, {np.count_nonzero(here)} cells)")
        side = 'above' if port.face == 'top' else 'below'
        raise RfxUnsupported(
            f"add_coaxial_port(): material {', '.join(found)} is drawn inside the bore. The port fills its bore, within "
            f"outer_radius={port.outer_radius} m {side} the reference plane z={port.position[2]} m, with lossless PTFE "
            f"(eps_r {PTFE_EPS_R}), and would replace it. Leave the bore empty, or draw PTFE there "
            "(material='ptfe') over the other material. The port has no other filling")

    traced_check('add_coaxial_port()', 'filling of the bore', check, inside(materials.eps_r), inside(materials.sigma),
                 None if root.pec_cells is None else inside(root.pec_cells), [mask for _, mask in drawn])


def _span(values):
    low, high = f'{values.min():.6g}', f'{values.max():.6g}'
    return low if low == high else f'{low} to {high}'


def refuse_design_box(design, root):
    from rfx.model.design_admission import cells_in_box
    if design is not None:
        hits = cells_in_box(root.released_cells, design.bounds, root.grid.shape)
        if hits:
            raise RfxUnsupported(f'add_coaxial_port(): design_box {design.bounds} intersects {len(hits)} port-released cells')
