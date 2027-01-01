"""Fixed-record completion around the existing ordered slab measurements."""
from rfx.errors import RfxUnsupported
from rfx.ringdown import RingdownForward, RingdownRun


MULTIPROCESS = (
    "multi-process ringdown completion is not supported: record ownership and "
    "pole callbacks require devices from one JAX process. Use devices from one process.")
GRADED_PORTS = (
    "graded multi-wire-port forward(ringdown=...) is not supported on several devices. "
    "Use run(devices=..., ringdown=...) for the ordinary full matrix and "
    "completion of the main driven column, or use one device.")
UNIFORM_PORTS = (
    "uniform multi-wire-port ringdown supports one wire port: separate per-port "
    "drive runs are not observed by the port-channel probes. Use one wire port, "
    "or a graded mesh on one device.")
UNTIL_IDENTIFIED = (
    "multi-device until_identified is not supported: ringdown completion requires "
    "a fixed record. Pass n_steps= or num_periods= without until_identified.")


def refuse_until_identified():
    """Keep the adaptive stop outside the fixed-record multi-device scope."""
    raise RfxUnsupported(UNTIL_IDENTIFIED)


def refuse_distributed_request(sim, devices, *, entry="forward"):
    """Admit fixed-record completion within each entry's drive coverage."""
    from rfx.runners.distributed_v2 import _spans_other_processes

    if _spans_other_processes(devices):
        raise RfxUnsupported(MULTIPROCESS)
    wire = [p for p in sim._ports if p.impedance > 0 and p.extent is not None]
    if len(wire) > 1 and (entry != "run" or not sim._uses_nonuniform_mesh):
        raise RfxUnsupported(GRADED_PORTS if sim._uses_nonuniform_mesh else UNIFORM_PORTS)
    if entry == "run" and sum(bool(p.excite) for p in wire) > 1:
        raise RfxUnsupported(
            "Multi-device ringdown needs one isolated drive for the completed column. "
            "Set excite=False on every other wire port, or omit ringdown for the full scan.")


def _grid(assembly, devices):
    import jax
    return assembly.realized(n_devices=len(jax.devices() if devices is None else devices)).grid


def complete_run(sim, spec, *, plan, assembly, bins, devices, call):
    """Borrow internal probes while the ordinary run retains port and NTFF records."""
    return RingdownRun(sim, spec,
        lane="graded" if sim._uses_nonuniform_mesh else "uniform",
        n_steps=plan.n_steps, grid=_grid(assembly, devices), bins=bins).run(call)


class _DistributedForward(RingdownForward):
    """Use the distributed baseline's actual user columns, with no fallback probes."""

    def run(self, call):
        self._user_columns = len(self.sim._probes)
        return super().run(call)

    def _finish_forward(self, result, n_user: int):
        return super()._finish_forward(result, self._user_columns)


def complete_forward(sim, spec, *, plan, assembly, bins, devices, call):
    """Reuse traced completion after the existing distributed forward packaging."""
    from rfx.ringdown import refuse_forward_lane
    refuse_forward_lane(plan.lane, sum(p.impedance > 0 and p.extent is not None
        for p in sim._ports), port_s11_freqs=bins, spec=spec)
    return _DistributedForward(sim, spec,
        lane="graded" if sim._uses_nonuniform_mesh else "uniform",
        n_steps=plan.n_steps, grid=_grid(assembly, devices), bins=bins).run(call)
