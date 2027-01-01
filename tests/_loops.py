"""Find the time loops of a program."""


def outermost_scans(jaxpr):
    """The scans outside every other scan; from JAX 0.12.2 on ``step_scan`` puts each in a ``custom_jvp_call``."""
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "scan":
            yield eqn
        elif eqn.primitive.name == "custom_jvp_call":
            called = eqn.params["call_jaxpr"]
            yield from outermost_scans(getattr(called, "jaxpr", called))
