"""Compile completed-field waveguide observations once for either solver."""
from dataclasses import fields

import numpy as np

from .ports import waveguide_owner
from .projector import sample_table


def check_waveguide_owner(owner, expected, *, cut_rows=False):
    """Require the attached channel map to equal the runner's map in bytes.

    The plan is made before the walls are cut, so with ``cut_rows`` the weights of the runner's map stand.
    """
    def signature(channel):
        metadata = tuple(getattr(channel, f.name) for f in fields(channel) if f.name != 'nodes')
        nodes = tuple((n.component, n.i, n.j, n.k,
                       None if cut_rows else np.asarray(n.weight).tobytes(),
                       None if n.area is None else np.asarray(n.area).tobytes()) for n in channel.nodes)
        return metadata, nodes
    if tuple(map(signature, owner.channels)) != tuple(map(signature, expected.channels)):
        raise ValueError(f'{owner.id}: waveguide channel map differs from runner config')


def compile_waveguide_table(grid, cfgs, *, measurement=None, dtype):
    """Keep plan order and validate every runner config, including passive modes."""
    owners = tuple(waveguide_owner(grid, cfg, port_id=i) for i, cfg in enumerate(cfgs))
    if measurement is not None:
        selected = tuple(o for o in measurement.owners if o.kind == 'waveguide')
        if len(selected) != len(cfgs):
            raise ValueError(f'waveguide owners: plan count {len(selected)} != runner count {len(cfgs)}')
        for owner, expected, cfg in zip(selected, owners, cfgs):
            check_waveguide_owner(owner, expected, cut_rows=bool(cfg.cut_rows))
        owners = tuple(e if c.cut_rows else o for o, e, c in zip(selected, owners, cfgs))
    return sample_table(owners, dtype=dtype)
