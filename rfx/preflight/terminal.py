"""Local one-cell terminal advisories from the shared lattice reader."""
from rfx.preflight._common import PreflightWarning
from rfx.preflight._subjects import finding_subjects


def _validate_cfg_lumped_terminal_contact(self, _w):
    """Append advisory contact facts without building a global partition."""
    from rfx.model.terminal_readback import _ports, _graph, _lumped_endpoints
    from rfx.model.conductors import preview_port_stages

    ports = _ports(self)
    if not ports:
        return
    terminal_nodes, endpoint_reasons, unavailable_nodes = {}, {}, {}
    root = None
    overrides = [name for name in ('pec_mask_override', 'pec_occupancy_override')
                 if getattr(self, f'_{name}_call', None) is not None]
    if overrides:
        reasons = ['active ' + ', '.join(overrides)]
    elif self._refinement:
        reasons = ['subgrid terminal mapping unavailable']
    else:
        ctx = self._campaign_ctx()
        root = ctx.realized(defer_warnings=True) if ctx.error is None else None
        reasons = [] if root is not None else [str(
            ctx.error or ctx.assembly_error or 'production conductor preparation unavailable')]
    if root is not None:
        staged = preview_port_stages(self, root)
        if any(n == 1 for n in root.grid.shape) or self._mode != '3d':
            reasons.append('2D/single-cell invariant axis')
        for owner, pe in ports:
            lower, upper, valid = _lumped_endpoints(staged.grid, staged.periodic, pe)
            terminal_nodes[owner] = lower, upper
            if not all(valid):
                endpoint_reasons[owner] = ['terminal outside physical node spine']
        if not reasons and any(owner not in endpoint_reasons for owner, _ in ports):
            canonical, owners, _, _, reasons, _, _, unavailable_nodes = _graph(
                self, staged, global_graph=False)
    for owner, pe in ports:
        unavailable = reasons + endpoint_reasons.get(owner, [])
        if not unavailable:
            lower, upper = terminal_nodes[owner]
            lower_key, upper_key = canonical(lower), canonical(upper)
            lower_owners = sorted(owners.get(lower_key, ()))
            upper_owners = sorted(owners.get(upper_key, ()))
            if lower_owners and upper_owners:
                continue
            endpoints = (('V_minus', lower, lower_key, lower_owners),
                         ('V_plus', upper, upper_key, upper_owners))
            unavailable = [
                f'{role}: {"; ".join(unavailable_nodes[key])}'
                for role, _, key, role_owners in endpoints
                if not role_owners and key in unavailable_nodes
            ]
            if unavailable:
                unavailable.extend(
                    f'{role} node={node}, owners=[]'
                    for role, node, key, role_owners in endpoints
                    if not role_owners and key not in unavailable_nodes
                )
        if unavailable:
            message = f'{owner} terminal contact unavailable: ' + '; '.join(unavailable)
            _w.warn(PreflightWarning(message,
                **finding_subjects(self, objects=[pe]), code='lumped.terminal_contact_unavailable',
                source='_validate_cfg_lumped_terminal_contact'), stacklevel=2)
        else:
            message = (f'{owner} post-release local terminal contacts: '
                       f'V_minus node={lower}, owners={lower_owners}; '
                       f'V_plus node={upper}, owners={upper_owners}. '
                       'No global component relation was requested.')
            _w.warn(PreflightWarning(message,
                **finding_subjects(self, objects=[pe]), code='lumped.terminal_missing_contact',
                source='_validate_cfg_lumped_terminal_contact'), stacklevel=2)


_validate_cfg_lumped_terminal_contact.__qualname__ = "_PreflightMixin._validate_cfg_lumped_terminal_contact"
