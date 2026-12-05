"""Local one-cell terminal advisories from the shared lattice reader."""
from rfx.preflight._common import PreflightWarning
from rfx.preflight._subjects import finding_subjects


def check_lumped_terminal_contact(sim, context):
    """Append advisory contact facts without building a global partition."""
    from rfx.model.terminal_readback import _ports, _graph
    from rfx.model.conductors import preview_port_stages
    from rfx._internal._grid_metric import field_index
    ports = _ports(sim)
    if not ports:
        return
    ctx = sim._campaign_ctx()
    root = ctx.realized(defer_warnings=True) if ctx.error is None else None
    reason = ctx.error or ctx.assembly_error
    if root is not None:
        staged = preview_port_stages(sim, root)
        canonical, owners, _, _, reasons, _, _ = _graph(sim, staged, global_graph=False)
        if any(n == 1 for n in root.grid.shape) or sim._mode != '3d':
            reasons.append('2D/single-cell invariant axis')
    else:
        reasons = [str(reason or 'production conductor preparation unavailable')]
    for owner, pe in ports:
        if reasons:
            code = 'lumped.terminal_contact_unavailable'
            message = f'{owner} terminal contact unavailable: ' + '; '.join(reasons)
        else:
            lower = tuple(field_index(staged.grid, pe.position, pe.component))
            upper = list(lower)
            upper['xyz'.index(pe.component[1])] += 1
            lower_owners = sorted(owners.get(canonical(lower), ()))
            upper_owners = sorted(owners.get(canonical(tuple(upper)), ()))
            if lower_owners and upper_owners:
                continue
            code = 'lumped.terminal_missing_contact'
            message = (f'{owner} post-release local terminal contacts: '
                       f'V_minus node={lower}, owners={lower_owners}; '
                       f'V_plus node={tuple(upper)}, owners={upper_owners}. '
                       'No global component relation was requested.')
        context.warn.warn(PreflightWarning(message,
            **finding_subjects(sim, objects=[pe]), code=code,
            source='check_lumped_terminal_contact'), stacklevel=2)
