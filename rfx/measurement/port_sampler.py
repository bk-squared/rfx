"""In-scan drive references and physical port spectra, in the carry's dtype."""
import jax.numpy as jnp
import numpy as np

from rfx.core.dft_utils import port_dft_phase
from rfx.measurement.dft import compensated_add


def pre_injection_samples(state, port_specs, edge_length, *, table=None):
    """Read each midpoint before injection, preserving the uniform operand order.

    Graded steps supply their physical table (slabs: owner-masked, routed to
    local indices and summed after the scan); its V row weight is the edge
    length, so a traced graded width stays a tracer.
    """
    if table is not None:
        refs, offset = [], 0
        for component, _, kind, _, _ in port_specs:
            term = next(t for t in table.components if t.component == component)
            owned = term.channel_ids == offset
            index = (int(np.argmax(owned)) if isinstance(owned, np.ndarray)
                     else jnp.argmax(owned))
            mid = tuple(a[index] for a in term.indices)
            value = -getattr(state, component)[mid] * (-term.weights[index])
            refs.append(jnp.where(jnp.any(owned), value, jnp.zeros_like(value)))
            offset += 3 if kind == 'wire' else 2
        return refs
    return [-getattr(state, component)[mid] * edge_length(component, mid)
            for component, _, _, mid, _ in port_specs]


def ref_dft_update(acc, sample, step_idx, freqs, dt):
    """Return the updated pre-injection spectrum and its E phase."""
    phase = port_dft_phase(step_idx, freqs, dt, dtype=acc.dtype)
    return acc + sample * phase, phase


def wire_dft_update(accs, values, step_idx, freqs, dt, phase):
    """Update physical V/I/V_port; carry the incident spectrum unchanged."""
    v_dft, i_dft, vinc_dft, v_port_dft = accs[:4]
    v, i_val, v_port = values
    i_phase = port_dft_phase(step_idx, freqs, dt, 'H', dtype=i_dft.dtype)
    return (v_dft + v * phase, i_dft + i_val * i_phase,
            vinc_dft, v_port_dft + v_port * phase)


def lumped_dft_update(accs, values, step_idx, freqs, dt, phase):
    """Update the two post-injection physical lumped channels."""
    v_dft, i_dft = accs[:2]
    v, i_val = values
    i_phase = port_dft_phase(step_idx, freqs, dt, 'H', dtype=i_dft.dtype)
    return v_dft + v * phase, i_dft + i_val * i_phase


def _ref_dft_term(sample, phase):
    """Form the pre-injection reference term in the original operand order."""
    return sample * phase


def _wire_dft_terms(values, phase, i_phase):
    """Form physical V, H-stamped I and whole-port V terms."""
    v, i_val, v_port = values
    return v * phase, i_val * i_phase, v_port * phase


def _lumped_dft_terms(values, phase, i_phase):
    """Form the two physical lumped terms without changing their dtype."""
    v, i_val = values
    return v * phase, i_val * i_phase


def _refplane_dft_terms(values, phase, i_phase):
    """Form neighbour-plane V and the two H-stamped current terms."""
    v, im, ip = values
    return v * phase, im * i_phase, ip * i_phase


def _ref_dft_update_compensated(acc, comp, sample, step_idx, freqs, dt):
    """Return the reference total, explicit companion and unchanged E phase."""
    phase = port_dft_phase(step_idx, freqs, dt, dtype=acc.dtype)
    total, comp = compensated_add(acc, comp, _ref_dft_term(sample, phase))
    return total, comp, phase


def _wire_dft_update_compensated(accs, comps, values, step_idx, freqs, dt, phase):
    """Compensate physical channels; retain incident total and companion."""
    i_dft = accs[1]
    from rfx.core.dft_utils import port_dft_phase
    i_phase = port_dft_phase(step_idx, freqs, dt, 'H', dtype=i_dft.dtype)
    terms = _wire_dft_terms(values, phase, i_phase)
    pairs = tuple(compensated_add(accs[k], comps[k], term)
                  for k, term in zip((0, 1, 3), terms, strict=True))
    return ((pairs[0][0], pairs[1][0], accs[2], pairs[2][0]),
            (pairs[0][1], pairs[1][1], comps[2], pairs[2][1]))


def _lumped_dft_update_compensated(accs, comps, values, step_idx, freqs, dt, phase):
    """Compensate physical lumped channels with explicit per-channel state."""
    i_dft = accs[1]
    i_phase = port_dft_phase(step_idx, freqs, dt, 'H', dtype=i_dft.dtype)
    pairs = tuple(compensated_add(total, comp, term) for total, comp, term in zip(
        accs[:2], comps[:2], _lumped_dft_terms(values, phase, i_phase), strict=True))
    return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)


def _refplane_dft_update_compensated(accs, comps, values, step_idx, freqs, dt):
    """Compensate neighbour planes using their existing E/H stamps."""
    acc, i_dft, _ = accs
    phase = port_dft_phase(step_idx, freqs, dt, dtype=acc.dtype)
    i_phase = port_dft_phase(step_idx, freqs, dt, 'H', dtype=i_dft.dtype)
    pairs = tuple(compensated_add(total, comp, term) for total, comp, term in zip(
        accs, comps, _refplane_dft_terms(values, phase, i_phase), strict=True))
    return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)


def stack_samples(port_values, specs, refs):
    """Append each pre-injection reference to its physical time channels."""
    samples, offset = [], 0
    for spec, ref in zip(specs, refs, strict=True):
        width = 3 if spec[2] == 'wire' else 2
        samples.append(jnp.stack((*port_values[offset:offset + width], ref)))
        offset += width
    return samples
