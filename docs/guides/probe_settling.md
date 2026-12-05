# Recorded-probe settling

`run()` and `forward()` expose `settling_db` and `settling_witness` from
the user-probe time series already recorded by the simulation:

```python
from rfx.api._sparams import settling_verdict

result = sim.forward(n_steps=1000)
print(settling_verdict(result.settling_db))  # pass, fail, or absent
print(result.settling_witness)
```

For each read frequency, the shared ring-down witness fits the poles still
present after the source ends (multichannel matrix pencil on two windows, with
partial SVD on long post-run settling windows when within the Hankel rounding
bound) and bounds the share of the DFT still ringing past the record's end.
The result `settling_db` is the worst share over the frequencies read, in dB:
`pass` requires at most −40 dB (1 % in amplitude) and an identification window
holding at least 2.05 longest round trips of the realized domain and materials
(`settling_echo_bound`). `settling_witness["status"]` is `pass`, `fail`,
`undetermined`, or `absent` (only `pass` is a pass).

When a run reads no frequencies (probes only), or has no usable post-source
probe/port record, `settling_witness["status"]` is `absent` (`settling_db` is
`None`, never a pass). When the source has not ended, coverage is not met, the
post-source window is too short, a growing pole is found, the two windows
disagree on which frequencies pass, or identification exceeds the memory bound,
`status` is `undetermined` (`settling_db` is `NaN` or `None`, never a pass) and
`reason` says why. When the 2.05 round-trip echo bound is not met, a passing
tail check is demoted to `undetermined` (`settling_db` becomes `NaN`), while an
already failing result stays `fail` with its finite `settling_db`
(`echo_bound_refused` is set to `True` in both cases). Any selected record
containing NaN or Inf makes the diagnostic unavailable.
Automatic source probes and library-internal port probes cannot substitute for
user probes on bare field/NTFF/DFT runs.

This is a probe-record decay diagnostic for ring-down measurements. A
passing record does not certify all spatial modes, global field energy,
source purity, RF accuracy or continuous-wave steady-state convergence.
Probe placement and the excitation/record window remain part of the
measurement design.

An eager forward call emits the existing aggregate failure/absence
warning when NTFF or field-DFT output is requested. Bare probe results
still carry the diagnostic; driver-internal calls keep their own warning
ownership. Reading the forward properties repeatedly does not emit the
warning again.

Forward diagnostics are host calculations on concrete records, not
differentiable objectives. During tracing they report absence; inspect
the concrete result outside the JIT/AD objective. Numeric probe metadata
preserves the selected columns and component labels without introducing
string leaves into the JAX result tree. The selected provenance remains
valid if the simulation's registrations later change.

This does not make every field of a complete `ForwardResult` JAX-compatible;
the existing host `Grid` object, for example, cannot be a JIT output leaf.
Return the numeric record and its selection metadata from a jitted function,
then reconstruct the diagnostic result on the host:

```python
import jax
from rfx.api._spec import ForwardResult

@jax.jit
def recorded_forward(eps):
    result = sim.forward(eps_override=eps, n_steps=1000)
    return result.time_series, result.settling_probe_info

record, selection = recorded_forward(eps)
diagnostic_result = ForwardResult(
    time_series=record, settling_probe_info=selection,
)
print(diagnostic_result.settling_witness)
```

The forward properties are computed from the record when read and are
not fields in `ForwardResult._asdict()`. Export them explicitly when
retaining an evidence artifact:

```python
diagnostic = {
    "settling_db": result.settling_db,
    "settling_witness": result.settling_witness,
}
```
