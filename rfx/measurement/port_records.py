"""Publish port spectra by kind and arrange ring-down probe columns."""
import numpy as np


def recorded_drive(meta, n_steps):
    """``meta`` with its source voltage cut to the ``n_steps`` the record ran."""
    if hasattr(meta, 'impedance'):
        return meta if meta.source is None else meta._replace(source=meta.source[:n_steps])
    return meta if meta[15] is None else (*meta[:15], meta[15][:n_steps])


def pack_port_records(kinds, accumulators, metadata, *, graded=False, freqs=None, n_steps=None):
    """Publish each kind in declaration order, without changing spectral bits.

    Accumulator tuples pass through unchanged; each source voltage is cut to
    ``n_steps``, the steps the record ran (None: all of them). Graded wire
    metadata retain their static tuple schema; lumped records select slots
    0, 1 and 4 from the joint five-channel carry used internally for S.
    """
    from rfx._internal._uniform_specs import LumpedPortSParamSpec

    wire, lumped = [], []
    for kind, accs, meta in zip(kinds, accumulators, metadata, strict=True):
        meta = recorded_drive(meta, n_steps)
        if kind == 'wire':
            wire.append((meta, accs))
        elif kind == 'lumped':
            if graded:
                meta = LumpedPortSParamSpec(*meta[:4], freqs, float(meta[4]), bool(meta[7]), meta[15])
                accs = (accs[0], accs[1], accs[4])
            lumped.append((meta, accs))
        else:
            raise ValueError(f'Unknown port record kind: {kind}')
    return tuple(wire) or None, tuple(lumped) or None


def port_record_pairs(result):
    """Every port's ``(meta, channels)`` in the order of S: wires, then lumped ports."""
    return ((getattr(result, 'wire_port_sparams', None) or ())
            + (getattr(result, 'lumped_port_sparams', None) or ()))


def recorded_port_vi(pm, e, hx, hy, hz):
    """Combine recorded samples in the shared table's component/term order.

    E is live-edge first; H arrays are the local 2x2x2 probe neighbourhood,
    with optional trailing time. _port_layout refuses a table node with no
    probe column; the 2x2x2 arrays are filled from the owner's H nodes.
    """
    from dataclasses import replace
    import jax.numpy as jnp
    from rfx.measurement.projector import sample_table, combine
    owner = replace(pm.owner, channels=tuple(c for c in pm.owner.channels
                                             if c.sample_stage == 'post-injection'))
    table = sample_table((owner,), dtype=e.dtype)
    h = dict(hx=hx, hy=hy, hz=hz)
    samples = []
    for terms in table.components:
        for node in zip(*terms.indices):
            if terms.component == pm.component:
                samples.append(e[pm.live_cells.index(tuple(node))])
            else:
                local = tuple(int(a-b+1) for a, b in zip(node, pm.mid))
                samples.append(h[terms.component][local])
    xp = np if isinstance(e, np.ndarray) else jnp
    values = combine(xp.stack(samples), table)
    return tuple(values[..., table.channel_names.index(name)] for name in ('V', 'V_port', 'I'))
