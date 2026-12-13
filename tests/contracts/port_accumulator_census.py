"""Source inventory of direct port additions and their named exception owners."""
import ast
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SENTENCE = ('This interface accumulates directly; Simulation.run() and '
            'Simulation.forward() use compensated accumulation.')
INTERFACES = {
    ('rfx/measurement/probes.py', 'update_sparam_probe'),
    ('rfx/measurement/probes.py', 'update_lumped_drive_ref_probe'),
    ('rfx/measurement/probes.py', 'update_wire_sparam_probe'),
    ('rfx/measurement/probes.py', 'update_wire_drive_ref_probe'),
    ('rfx/measurement/probes.py', 'extract_s_matrix'),
    ('rfx/measurement/probes.py', 'extract_s_matrix_wire'),
    ('rfx/stepping/probe_loop.py', 'make_probe_step'),
    ('rfx/stepping/probe_loop.py', 'run_probe_loop'),
    ('rfx/stepping/uniform_slab_ports.py', 'UniformSlabPorts.update'),
    ('rfx/measurement/floquet.py', 'update_floquet_dft'),
    ('rfx/measurement/waveguide_modal.py', 'update_overlap_dft'),
}
DIRECT = {
    ('rfx/measurement/probes.py', 'update_sparam_probe'): 3,
    ('rfx/measurement/probes.py', 'update_lumped_drive_ref_probe'): 1,
    ('rfx/measurement/probes.py', 'update_wire_sparam_probe'): 4,
    ('rfx/measurement/probes.py', 'update_wire_drive_ref_probe'): 1,
    ('rfx/measurement/floquet.py', 'update_floquet_dft'): 4,
    ('rfx/measurement/waveguide_modal.py', 'update_overlap_dft'): 4,
}
DELEGATED = {
    ('rfx/measurement/port_sampler.py', 'ref_dft_update'): 1,
    ('rfx/measurement/port_sampler.py', 'wire_dft_update'): 3,
    ('rfx/measurement/port_sampler.py', 'lumped_dft_update'): 2,
}
ALGEBRA = {
    ('rfx/measurement/probes.py', 'extract_lumped_s11'): 1,
    ('rfx/measurement/probes.py', 'extract_s11_normalised'): 1,
    ('rfx/measurement/waveguide_modal.py', '_overlap_to_waves'): 1,
    ('rfx/measurement/waveguide_s.py', '_extract_global_waves'): 1,
}


def _names(node):
    """Read array names and carry keys, excluding shape arithmetic and key construction."""
    if isinstance(node, ast.Attribute) and node.attr in {'shape', 'size', 'ndim'}:
        return set()
    names = {node.id} if isinstance(node, ast.Name) else set()
    if isinstance(node, ast.Attribute):
        names.add(node.attr)
    key = node.slice if isinstance(node, ast.Subscript) else None
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'get' and node.args):
        key = node.args[0]
    if isinstance(key, ast.Constant) and isinstance(key.value, str):
        names.add(key.value)
    return names | set().union(*(_names(child) for child in ast.iter_child_nodes(node)))


def _spectrum(node):
    names = _names(node)
    return any(n.endswith('_dft') or 'sparam_acc' in n or 'sparam_comp' in n
               for n in names) or bool(names & {
                   'acc', 'old_ref', 'old_vp', 'wire_refplane_accs', 'wire_sparams',
                   'lumped_sparam_v', 'lumped_sparam_i'})


def _owner(node, parents):
    names = []
    while node in parents:
        node = parents[node]
        if isinstance(node, ast.FunctionDef):
            names.append(node.name)
        elif isinstance(node, ast.ClassDef):
            names.append(node.name)
    return '.'.join(reversed(names))


def _tuple_concat(node):
    """Port record tuple packing is distinct from a carried numerical addition."""
    return all(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr == 'get' and len(n.args) == 2
               and isinstance(n.args[1], ast.Tuple) and not n.args[1].elts
               for n in (node.left, node.right))


def census(extra=None):
    """Find persisted port additions; separate algebra, offline batch DFT and moment recurrence.

    Legacy sampler additions belong to UniformSlabPorts.update's retained API.
    Their only in-tree caller is checked alongside the named interface census.
    """
    sources = {str(p): p.read_text() for directory in ('rfx/measurement', 'rfx/stepping')
               for p in sorted((ROOT/directory).rglob('*.py'))}
    sources = {str(Path(p).relative_to(ROOT)): text for p, text in sources.items()}
    if extra:
        sources.update(extra)
    direct, algebra, documented, delegated_callers = Counter(), Counter(), set(), set()
    moment, offline = [], []
    for path, source in sources.items():
        tree = ast.parse(source)
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                key = (path, _owner(node.body[0], parents))
                if SENTENCE in ' '.join((ast.get_docstring(node) or '').split()):
                    documented.add(key)
            if isinstance(node, ast.Name) and node.id in {k[1] for k in DELEGATED}:
                owner = _owner(node, parents)
                if owner:
                    delegated_callers.add((path, owner))
            binary = (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)
                      and (_spectrum(node.left) or _spectrum(node.right)) and not _tuple_concat(node))
            augmented = (isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add)
                         and _spectrum(node.target))
            if binary or augmented:
                key = (path, _owner(node, parents))
                if key == ('rfx/measurement/current_moments.py', 'accumulate_current_moments'):
                    moment.append((node, tree))
                elif key == ('rfx/measurement/ringdown_tail.py', 'plain_dft'):
                    offline.append(node)
                elif key in ALGEBRA:
                    algebra[key] += 1
                else:
                    direct[key] += 1
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == 'add' and _spectrum(node.func.value)):
                direct[path, _owner(node, parents)] += 1
    assert direct == Counter(DIRECT) + Counter(DELEGATED), direct
    assert algebra == Counter(ALGEBRA), algebra
    assert documented == INTERFACES, (documented-INTERFACES, INTERFACES-documented)
    assert delegated_callers == {('rfx/stepping/uniform_slab_ports.py', 'UniformSlabPorts.update.local')}, delegated_callers
    assert len(moment) == 1
    assert len(offline) == 1
    assert ast.unparse(offline[0]) == 'acc += np.exp(1j * np.outer(w, nn)) @ Y[n0:n1].astype(np.complex128)'
    addition, tree = moment[0]
    assert ast.unparse(addition) == 'acc + y'
    assert any(isinstance(n, ast.Assign) and ast.unparse(n) == 'y = val - comp' for n in ast.walk(tree))
    assert any(isinstance(n, ast.Assign) and ast.unparse(n) == 'comp_new = total - acc - y' for n in ast.walk(tree))
    return direct, documented
