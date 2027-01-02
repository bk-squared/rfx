"""Validation helpers for RF port observables.

This module validates the *observable contract* of S-matrix-like port data:
array schema, frequency metadata, finite complex values, and caller-selected
physical invariants such as passivity and reciprocity.  It intentionally does
not run FDTD or calibrate ports; solver/physics validation remains in the
crossval and physics test suites.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import inspect
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from rfx.core.scale import wave_ratio

_PORT_VI_SCHEMA_VERSION = 3


@dataclass(frozen=True)
class PortSMatrixObservable:
    """Canonical S-matrix-like RF port observable.

    Parameters
    ----------
    s_params
        Complex array with shape ``(n_ports, n_ports, n_freqs)``.
    freqs
        One-dimensional frequency array in Hz with length ``n_freqs``.
    port_names
        Unique names for the ``n_ports`` rows/columns.
    source
        Human-readable provenance label used in validation diagnostics.
    """

    s_params: np.ndarray
    freqs: np.ndarray
    port_names: tuple[str, ...]
    source: str = "port_smatrix"
    wave_reader: str | None = None
    wave_reader_reason: str | None = None


@dataclass(frozen=True)
class PortDumpMetadata:
    """Metadata for a raw port-observable dump.

    The schema is intentionally explicit because dump replays are physics
    evidence, not just regression fixtures.  At minimum, claims-bearing dumps
    should record the commit, geometry/material/grid/boundary setup, port and
    reference-plane definitions, waveform, time step, frequency grid, raw
    phasor convention, and the production S-matrix being audited.
    ``diagonal_frame`` says which waves the record holds. ``"port_branch"`` is the
    terminal voltage at every port, with the current into the DUT; the other frames are
    those of rfx's own dumps, see :func:`replay_smatrix_from_vi_dump`."""

    commit_hash: str
    geometry: Mapping[str, Any] = field(default_factory=dict)
    materials: Mapping[str, Any] = field(default_factory=dict)
    grid: Mapping[str, Any] = field(default_factory=dict)
    boundaries: Mapping[str, Any] = field(default_factory=dict)
    port_definitions: tuple[Mapping[str, Any], ...] = ()
    reference_planes: Mapping[str, Any] = field(default_factory=dict)
    waveform: Mapping[str, Any] = field(default_factory=dict)
    dt_s: float | None = None
    frequency_grid_hz: tuple[float, ...] = ()
    raw_phasor_type: str = "V/I"
    phase_convention: str = "exp(-j omega t)"
    current_convention: str = "positive_into_dut"
    diagonal_frame: str = "port_branch"
    reference_plane_shift_convention: str = (
        "port coordinate is positive into the DUT; positive offset moves the "
        "raw measurement plane toward the reported reference plane"
    )
    production_smatrix_schema: str = "S[receiver_port, driven_port, frequency_index]"
    notes: str = ""

    def to_jsonable(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the metadata."""

        return {
            "schema": "rfx.port_vi_dump",
            "schema_version": _PORT_VI_SCHEMA_VERSION,
            "commit_hash": self.commit_hash,
            "geometry": dict(self.geometry),
            "materials": dict(self.materials),
            "grid": dict(self.grid),
            "boundaries": dict(self.boundaries),
            "port_definitions": [dict(port) for port in self.port_definitions],
            "reference_planes": dict(self.reference_planes),
            "waveform": dict(self.waveform),
            "dt_s": self.dt_s,
            "frequency_grid_hz": list(self.frequency_grid_hz),
            "raw_phasor_type": self.raw_phasor_type,
            "phase_convention": self.phase_convention,
            "current_convention": self.current_convention,
            "diagonal_frame": self.diagonal_frame,
            "reference_plane_shift_convention": self.reference_plane_shift_convention,
            "production_smatrix_schema": self.production_smatrix_schema,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class PortVIDump:
    """Raw V/I phasor dump for independent S-matrix replay.

    Arrays use shape ``(n_driven, n_ports, n_freqs)``.  The replay function
    recomputes ``S[receiver, driven, frequency]`` from these raw phasors and
    never calls the production extractor being audited.
    For MSL dumps, the canonical V/I arrays describe probe zero, the wave-split plane."""

    metadata: Mapping[str, Any]
    freqs: np.ndarray
    voltages: np.ndarray
    currents: np.ndarray
    port_impedances: np.ndarray
    port_names: tuple[str, ...] = ()
    driven_port_indices: tuple[int, ...] = ()
    production_smatrix: np.ndarray | None = None
    reference_plane_offsets_m: np.ndarray | None = None
    propagation_constants: np.ndarray | None = None
    drive_source_voltages: np.ndarray | None = None


@dataclass(frozen=True)
class PortReplayComparison:
    """Comparison between independent replay and production S-matrix output."""

    ok: bool
    max_abs_diff: float
    max_allowed: float
    n_ports: int
    n_freqs: int
    atol: float
    rtol: float

    def summary(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        return (
            f"{status} replay-vs-production: max_abs_diff={self.max_abs_diff:.6g}, "
            f"max_allowed={self.max_allowed:.6g}, ports={self.n_ports}, "
            f"freqs={self.n_freqs}, atol={self.atol:g}, rtol={self.rtol:g}"
        )


@dataclass(frozen=True)
class PortValidationIssue:
    """One validation diagnostic for an RF port observable."""

    code: str
    message: str
    severity: str = "error"
    frequency_index: int | None = None
    port_indices: tuple[int, ...] | None = None
    value: float | None = None
    limit: float | None = None


@dataclass(frozen=True)
class PortValidationReport:
    """Validation result returned by :func:`validate_port_smatrix`."""

    source: str
    n_ports: int = 0
    n_freqs: int = 0
    port_names: tuple[str, ...] = ()
    issues: tuple[PortValidationIssue, ...] = ()
    metrics: Mapping[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Whether all error-severity checks passed."""

        return not any(issue.severity == "error" for issue in self.issues)

    def by_code(self, code: str) -> tuple[PortValidationIssue, ...]:
        """Return all issues with diagnostic ``code``."""

        return tuple(issue for issue in self.issues if issue.code == code)

    def summary(self) -> str:
        """Compact human-readable validation summary."""

        status = "PASS" if self.ok else "FAIL"
        if not self.issues:
            return (
                f"{status} {self.source}: {self.n_ports} port(s), "
                f"{self.n_freqs} frequency point(s)"
            )
        details = "; ".join(
            f"{issue.code}: {issue.message}" for issue in self.issues[:5]
        )
        if len(self.issues) > 5:
            details += f"; ... ({len(self.issues) - 5} more)"
        return (
            f"{status} {self.source}: {self.n_ports} port(s), "
            f"{self.n_freqs} frequency point(s); {details}"
        )

    def raise_for_failure(self) -> None:
        """Raise ``AssertionError`` when the report contains an error."""

        if not self.ok:
            raise AssertionError(self.summary())


def _coerce_source(obj: Any, explicit: str | None) -> str:
    if explicit:
        return explicit
    if obj is None:
        return "port_smatrix"
    return type(obj).__name__


def _read_port_attribute(obj: Any, name: str) -> Any:
    """Read once, distinguishing a missing field from a failed descriptor."""
    try:
        return getattr(obj, name)
    except AttributeError as exc:
        try:
            inspect.getattr_static(obj, name)
        except AttributeError:
            return None
        raise ValueError(f"Could not read declared port attribute {name!r}") from exc


def _extract_s_params(obj: Any, explicit: Any) -> Any:
    if explicit is not None:
        return explicit
    if obj is None:
        raise ValueError("s_params must be provided when no result object is passed")
    for name in ("s_params", "S"):
        s_params = _read_port_attribute(obj, name)
        if s_params is not None:
            return s_params
    raise ValueError(
        "could not find S-parameter data; pass s_params=... or an object "
        "with non-None .s_params or .S"
    )


def _extract_freqs(obj: Any, explicit: Any) -> Any:
    if explicit is not None:
        return explicit
    if obj is not None:
        freqs = _read_port_attribute(obj, "freqs")
        if freqs is not None:
            return freqs
    raise ValueError(
        "frequency metadata is required; pass freqs=... or an object with .freqs"
    )


def _default_port_names(n_ports: int) -> tuple[str, ...]:
    return tuple(f"port{i}" for i in range(n_ports))


def _extract_port_names(obj: Any, explicit: Any, n_ports: int) -> tuple[str, ...]:
    raw = explicit
    if raw is None and obj is not None:
        raw = _read_port_attribute(obj, "port_names")
    if raw is None:
        return _default_port_names(n_ports)
    names = tuple(str(name) for name in raw)
    return names


def _canonical_s_params(raw_s: Any, n_freqs: int) -> np.ndarray:
    """Convert common rfx S-output layouts into ``(n, n, nf)``.

    Accepted layouts:
    - ``(nf,)``: one-port reflection vector.
    - ``(n_ports, nf)``: per-port reflection vectors; placed on the diagonal.
    - ``(n_ports, n_ports)`` with ``nf == 1``: single-frequency full matrix.
    - ``(n_ports, n_ports, nf)``: full S-matrix.
    """

    arr = np.asarray(raw_s, dtype=np.complex128)
    if arr.ndim == 1:
        return arr.reshape(1, 1, arr.shape[0])
    if arr.ndim == 2:
        if n_freqs == 1 and arr.shape[0] == arr.shape[1]:
            return arr[:, :, np.newaxis]
        if arr.shape[1] == n_freqs:
            out = np.zeros((arr.shape[0], arr.shape[0], n_freqs), dtype=arr.dtype)
            diag = np.arange(arr.shape[0])
            out[diag, diag, :] = arr
            return out
        raise ValueError(
            "2D S-parameter arrays must be either (n_ports, n_freqs) "
            "reflection vectors or an (n_ports, n_ports) matrix with one frequency"
        )
    if arr.ndim == 3:
        return arr
    raise ValueError(
        f"S-parameter array must be 1D, 2D, or 3D; got shape {arr.shape}"
    )


def normalize_port_smatrix(
    obj: Any | None = None,
    *,
    s_params: Any | None = None,
    freqs: Any | None = None,
    port_names: Any | None = None,
    source: str | None = None,
) -> PortSMatrixObservable:
    """Normalize rfx S-matrix-like outputs into a canonical observable.

    The function uses duck typing so it works for:
    - :class:`rfx.api.Result` / ``Result.s_params``
    - :class:`rfx.api.WaveguideSMatrixResult` / ``.s_params``
    - :class:`rfx.api.MSLSMatrixResult` / ``.S``
    - direct ``s_params=...`` and ``freqs=...`` arrays

    Missing fields and ``None`` allow fallback. A declared property that raises
    ``AttributeError`` is a schema error. Explicit inputs bypass the field read.
    It raises ``ValueError`` for schema problems.  Use
    :func:`validate_port_smatrix` when you want a non-raising report.
    """

    source_label = _coerce_source(obj, source)
    raw_freqs = _extract_freqs(obj, freqs)
    freqs_arr = np.asarray(raw_freqs, dtype=np.float64)
    if freqs_arr.ndim != 1:
        raise ValueError(f"freqs must be 1D; got shape {freqs_arr.shape}")
    raw_s = _extract_s_params(obj, s_params)
    from rfx.api._spec import ForwardResult
    if isinstance(obj, ForwardResult):
        s_arr = np.asarray(raw_s, dtype=np.complex128)
        if s_arr.ndim != 3:
            raise ValueError("ForwardResult requires (n_ports, n_ports, n_freqs) shape")
    else:
        s_arr = _canonical_s_params(raw_s, int(freqs_arr.shape[0]))
    if s_arr.ndim != 3 or s_arr.shape[0] != s_arr.shape[1]:
        raise ValueError(
            "canonical S-parameter data must have shape "
            f"(n_ports, n_ports, n_freqs); got {s_arr.shape}"
        )
    if s_arr.shape[2] != freqs_arr.shape[0]:
        raise ValueError(
            f"frequency length mismatch: S has {s_arr.shape[2]} frequency "
            f"point(s), freqs has {freqs_arr.shape[0]}"
        )
    names = _extract_port_names(obj, port_names, int(s_arr.shape[0]))
    return PortSMatrixObservable(
        s_params=s_arr,
        freqs=freqs_arr,
        port_names=names,
        source=source_label,
    )


def _peak_column_power(s: np.ndarray) -> tuple[float, int, int]:
    powers = np.sum(np.abs(s) ** 2, axis=0)
    port, freq = np.unravel_index(np.argmax(powers), powers.shape)
    return float(powers[port, freq]), int(port), int(freq)


def validate_port_smatrix(
    obj: Any | None = None,
    *,
    s_params: Any | None = None,
    freqs: Any | None = None,
    port_names: Any | None = None,
    source: str | None = None,
    check_passivity: bool = True,
    passivity_limit: float = 1.0,
    passivity_tol: float = 1e-9,
    check_reciprocity: bool = False,
    reciprocity_atol: float = 1e-9,
    reciprocity_rtol: float = 1e-6,
    require_positive_freqs: bool = True,
    require_strictly_increasing_freqs: bool = True,
) -> PortValidationReport:
    """Validate schema and selected invariants for an RF port observable.

    For power-normalized waves, passivity requires the largest singular
    value of S at each frequency to be at most one. A value above
    ``passivity_limit + passivity_tol`` triggers ``passivity_violation`` at
    the worst frequency, even when each input column alone passes.
    The limit and tolerance apply to amplitude. The report records
    ``max_singular_value`` and the largest single-drive power
    ``max_column_power``. Set ``check_passivity=False`` to skip the singular
    value check and retain the column power for your own comparison.

    Thresholds are caller-controlled.  Defaults are intentionally strict for
    synthetic/unit checks; integration tests may pass looser tolerances that
    match their validated physics envelope.
    """

    source_label = _coerce_source(obj, source)
    try:
        obs = normalize_port_smatrix(
            obj,
            s_params=s_params,
            freqs=freqs,
            port_names=port_names,
            source=source_label,
        )
    except (TypeError, ValueError) as exc:
        return PortValidationReport(
            source=source_label,
            issues=(
                PortValidationIssue(
                    code="invalid_schema",
                    message=str(exc),
                ),
            ),
        )

    s = obs.s_params
    f = obs.freqs
    names = obs.port_names
    n_ports = int(s.shape[0])
    n_freqs = int(s.shape[2])
    issues: list[PortValidationIssue] = []
    metrics: dict[str, float] = {
        "n_ports": float(n_ports),
        "n_freqs": float(n_freqs),
    }

    if len(names) != n_ports:
        issues.append(PortValidationIssue(
            code="port_name_count",
            message=(
                f"expected {n_ports} port name(s), got {len(names)}"
            ),
            value=float(len(names)),
            limit=float(n_ports),
        ))
    elif len(set(names)) != len(names):
        issues.append(PortValidationIssue(
            code="duplicate_port_names",
            message=f"port names must be unique; got {names!r}",
        ))
    if n_ports == 0:
        issues.append(PortValidationIssue(
            code="empty_ports",
            message="S-parameter data must contain at least one port",
        ))

    if not np.all(np.isfinite(f)):
        issues.append(PortValidationIssue(
            code="nonfinite_freqs",
            message="frequency metadata contains NaN or Inf",
        ))
    else:
        if n_freqs == 0:
            issues.append(PortValidationIssue(
                code="empty_freqs",
                message="frequency metadata must contain at least one point",
            ))
        if require_positive_freqs and np.any(f <= 0.0):
            issues.append(PortValidationIssue(
                code="nonpositive_freqs",
                message="all RF frequency points must be positive",
                value=float(np.min(f)) if f.size else None,
                limit=0.0,
            ))
        if require_strictly_increasing_freqs and f.size > 1:
            diffs = np.diff(f)
            if np.any(diffs <= 0.0):
                issues.append(PortValidationIssue(
                    code="nonmonotonic_freqs",
                    message="frequency points must be strictly increasing",
                    value=float(np.min(diffs)),
                    limit=0.0,
                ))

    finite_s = np.isfinite(s)
    if not np.all(finite_s):
        count = int(finite_s.size - np.count_nonzero(finite_s))
        issues.append(PortValidationIssue(
            code="nonfinite_sparams",
            message=f"S-parameter data contains {count} NaN/Inf value(s)",
            value=float(count),
            limit=0.0,
        ))

    data_is_checkable = bool(np.all(finite_s) and n_ports > 0 and n_freqs > 0)
    if data_is_checkable:
        metrics["max_column_power"] = _peak_column_power(s)[0]

    if data_is_checkable and check_passivity:
        sigma_max = np.linalg.svd(np.moveaxis(s, -1, 0), compute_uv=False)[:, 0]
        freq_i = int(np.argmax(sigma_max))
        peak = float(sigma_max[freq_i])
        metrics["max_singular_value"] = peak
        limit = float(passivity_limit + passivity_tol)
        if peak > limit:
            issues.append(PortValidationIssue(
                code="passivity_violation",
                message=(
                    f"largest singular value {peak:.6g} exceeds "
                    f"limit {limit:.6g} at frequency index {freq_i}"
                ),
                frequency_index=freq_i,
                value=peak,
                limit=limit,
            ))

    if data_is_checkable and check_reciprocity and n_ports >= 2:
        diff = np.abs(s - np.swapaxes(s, 0, 1))
        scale = np.maximum(
            1.0,
            np.maximum(np.abs(s), np.abs(np.swapaxes(s, 0, 1))),
        )
        allowed = float(reciprocity_atol) + float(reciprocity_rtol) * scale
        excess = diff - allowed
        max_excess_idx = np.unravel_index(int(np.argmax(excess)), excess.shape)
        max_abs_diff = float(diff[max_excess_idx])
        metrics["max_reciprocity_abs_diff"] = max_abs_diff
        if excess[max_excess_idx] > 0.0:
            i, j, k = (int(max_excess_idx[0]), int(max_excess_idx[1]), int(max_excess_idx[2]))
            issues.append(PortValidationIssue(
                code="reciprocity_violation",
                message=(
                    f"|S[{i},{j}] - S[{j},{i}]| = {max_abs_diff:.6g} "
                    f"exceeds atol+rtol scale at frequency index {k}"
                ),
                frequency_index=k,
                port_indices=(i, j),
                value=max_abs_diff,
                limit=float(allowed[max_excess_idx]),
            ))

    return PortValidationReport(
        source=obs.source,
        n_ports=n_ports,
        n_freqs=n_freqs,
        port_names=names,
        issues=tuple(issues),
        metrics=metrics,
    )


def assert_port_smatrix_valid(*args: Any, **kwargs: Any) -> PortValidationReport:
    """Validate and raise ``AssertionError`` on failure.

    Returns the report on success so tests can inspect metrics without running
    validation twice.
    """

    report = validate_port_smatrix(*args, **kwargs)
    report.raise_for_failure()
    return report


def _as_driven_port_array(name: str, raw: Any) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.complex128)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    if arr.ndim != 3:
        raise ValueError(
            f"{name} must have shape (n_driven, n_ports, n_freqs) "
            f"or (n_ports, n_freqs); got {arr.shape}"
        )
    return arr


def _impedance_vector(raw: Any, n_ports: int) -> np.ndarray:
    z = np.asarray(raw, dtype=np.complex128)
    if z.ndim == 0:
        z = np.full(n_ports, z.item(), dtype=np.complex128)
    if z.shape != (n_ports,):
        raise ValueError(
            f"port_impedances must be scalar or shape ({n_ports},); got {z.shape}"
        )
    if not np.all(np.isfinite(z)) or np.any(z.imag != 0) or np.any(z.real <= 0):
        raise ValueError(
            "port_impedances must be finite positive real references: with a complex reference "
            "(V - Z0 I) / (V + Z0 I) is no power wave, and a conjugate match would read a reflection. "
            f"Replay with the real reference the waves were defined with; got {z.tolist()}"
        )
    return z


def _metadata_to_mapping(metadata: PortDumpMetadata | Mapping[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    if isinstance(metadata, PortDumpMetadata):
        return metadata.to_jsonable()
    return dict(metadata)


def replay_smatrix_from_vi_dump(
    voltages: Any,
    currents: Any,
    *,
    freqs: Any | None = None,
    port_impedances: Any = 50.0,
    port_names: Any | None = None,
    driven_port_indices: Any | None = None,
    current_convention: str = "positive_into_dut",
    diagonal_frame: str | None = None,
    reference_plane_offsets_m: Any | None = None,
    propagation_constants: Any | None = None,
    drive_source_voltages: Any | None = None,
    dt_s: float | None = None,
    source: str = "vi_dump_replay",
) -> PortSMatrixObservable:
    """Replay an S-matrix from raw V/I phasors.

    Each drive record must identify a unique port in ``driven_port_indices``.
    Records may cover a subset of ports in any order.  The column of a port
    that was not driven is NaN, because no record measured it.

    This is an independent post-processor for E3 evidence.  At every port it
    splits the terminal voltage ``V`` and the current ``I`` into the DUT into

    ``a = (V + Z0 I) / (2 sqrt(Z0))`` (into the DUT) and
    ``b = (V - Z0 I) / (2 sqrt(Z0))`` (out of the DUT),

    and one column of S is ``b`` at every port over ``a`` at the driven one.
    Every receiving port must be closed with its own reference impedance.

    ``diagonal_frame`` says which voltage the record stores.

    ``"port_branch"`` (default without ``drive_source_voltages``): the terminal
    voltage at every port.  This is the record of a circuit, a measurement or
    another solver.

    ``"driven_terminal"``: a lumped dump of an earlier rfx.  It stores ``-V`` at every
    port, so the driven one included is read with the sign restored.

    ``"negated_receive"``: a lumped dump rfx wrote before it recorded this
    key.  Its S was formed with ``b/a`` on the stored pair at the driven port
    and with ``-V`` at the receiving ports.  On the known-load line that
    diagonal reads 4.757 where the closed form is 0.333.  The frame replays
    such a file to the S it holds.

    ``"power_wave"`` (default with ``drive_source_voltages``, which the other
    frames refuse) is the frame of rfx's lumped and wire S. It reads the
    voltages, ``drive_source_voltages`` ``(n_driven, n_freqs)`` in the same
    sign, and the time step ``dt_s``: with ``c = cos(pi f dt_s)``,
    ``S[i, j] = 2 c (V_i / W_j) sqrt(Z_j / Z_i) - delta_ij``. The currents are
    kept in the dump and not read.

    with current positive **into** the DUT by default.  If the dump records
    current positive out of the DUT, set ``current_convention="positive_out_of_dut"``
    and the sign is flipped before wave decomposition.

    Optional reference-plane shifts are explicit metadata, not hidden magic:
    ``reference_plane_offsets_m[i] > 0`` means the reported reference plane
    is farther into the DUT than the raw measurement plane in port ``i``'s
    local coordinate.  With propagation constant ``gamma`` this applies
    ``a_ref = a_raw exp(-gamma d)`` and
    ``b_ref = b_raw exp(+gamma d)``.
    """

    v = _as_driven_port_array("voltages", voltages)
    i = _as_driven_port_array("currents", currents)
    if v.shape != i.shape:
        raise ValueError(f"voltages and currents shape mismatch: {v.shape} vs {i.shape}")

    n_driven, n_ports, n_freqs = v.shape
    if freqs is None:
        freqs_arr = np.arange(n_freqs, dtype=np.float64)
    else:
        freqs_arr = np.asarray(freqs, dtype=np.float64)
        if freqs_arr.shape != (n_freqs,):
            raise ValueError(
                f"freqs must have shape ({n_freqs},); got {freqs_arr.shape}"
            )

    convention = current_convention.lower().replace("-", "_")
    if convention in {"positive_out_of_dut", "out_of_dut", "out"}:
        i = -i
    elif convention not in {"positive_into_dut", "into_dut", "in"}:
        raise ValueError(
            "current_convention must be 'positive_into_dut' or "
            "'positive_out_of_dut'"
        )

    z = _impedance_vector(port_impedances, n_ports)
    z_view = z.reshape(1, n_ports, 1)
    sqrt_z = np.sqrt(z_view)
    if diagonal_frame is None:
        diagonal_frame = "port_branch" if drive_source_voltages is None else "power_wave"
    frame = _frame_name(diagonal_frame)
    if frame not in {"driven_terminal", "negated_receive", "port_branch", "power_wave"}:
        raise ValueError(
            "diagonal_frame must be 'port_branch', 'power_wave', 'driven_terminal' or "
            "'negated_receive'"
        )

    if frame != "power_wave" and drive_source_voltages is not None:
        raise ValueError(
            f"diagonal_frame={diagonal_frame!r} does not read drive_source_voltages; "
            "use 'power_wave', or leave the frame out")

    a = (v + z_view * i) / (2.0 * sqrt_z)
    b = (v - z_view * i) / (2.0 * sqrt_z)

    b_recv = -(v + z_view * i) / (2.0 * sqrt_z)
    a_drv = (-v + z_view * i) / (2.0 * sqrt_z)
    b_drv = (-v - z_view * i) / (2.0 * sqrt_z)

    if driven_port_indices is None:
        driven = tuple(range(n_driven))
    else:
        driven = tuple(int(idx) for idx in driven_port_indices)
    if len(driven) != n_driven:
        raise ValueError(
            f"driven_port_indices length {len(driven)} does not match "
            f"n_driven {n_driven}"
        )
    if any(idx < 0 or idx >= n_ports for idx in driven):
        raise ValueError(f"driven_port_indices out of range for {n_ports} ports: {driven}")
    if len(set(driven)) != n_driven:
        raise ValueError(f"driven_port_indices must be unique, got {driven}")

    if frame == "power_wave":
        if drive_source_voltages is None or dt_s is None or freqs is None:
            raise ValueError(
                "a power_wave dump needs freqs, drive_source_voltages and dt_s")
        w = np.asarray(drive_source_voltages, dtype=np.complex128)
        if w.shape != (n_driven, n_freqs):
            raise ValueError(
                f"drive_source_voltages must have shape ({n_driven}, {n_freqs}); got {w.shape}")
        average = np.cos(np.pi * freqs_arr * float(dt_s))
        a = np.zeros_like(v)
        a[np.arange(n_driven), list(driven)] = w
        scale = 2.0 * sqrt_z * np.sqrt(average)
        b = b_recv = (2.0 * average * v - a) / scale
        a = a / scale

    if reference_plane_offsets_m is not None:
        if propagation_constants is None:
            raise ValueError(
                "propagation_constants are required when reference-plane "
                "offsets are provided"
            )
        offsets = np.asarray(reference_plane_offsets_m, dtype=np.float64)
        if offsets.shape != (n_ports,):
            raise ValueError(
                f"reference_plane_offsets_m must have shape ({n_ports},); "
                f"got {offsets.shape}"
            )
        gamma = np.asarray(propagation_constants, dtype=np.complex128)
        if gamma.ndim == 1:
            gamma = np.broadcast_to(gamma.reshape(1, n_freqs), (n_ports, n_freqs))
        if gamma.shape != (n_ports, n_freqs):
            raise ValueError(
                "propagation_constants must have shape "
                f"({n_ports}, {n_freqs}) or ({n_freqs},); got {gamma.shape}"
            )
        shift = np.exp(gamma.reshape(1, n_ports, n_freqs) * offsets.reshape(1, n_ports, 1))
        a = a / shift
        b = b * shift
        b_recv = b_recv * shift
        a_drv = a_drv / shift
        b_drv = b_drv * shift

    s = np.full((n_ports, n_ports, n_freqs), np.nan + 1j * np.nan)
    for drive_i, driven_port in enumerate(driven):
        numer = (b if frame == "port_branch" else b_recv)[drive_i, :, :].copy()
        if frame == "driven_terminal":
            numer[driven_port, :] = b_drv[drive_i, driven_port, :]
            denom = a_drv[drive_i, driven_port, :]
        else:
            numer[driven_port, :] = b[drive_i, driven_port, :]
            denom = a[drive_i, driven_port, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            s[:, driven_port, :] = np.divide(
                numer,
                denom.reshape(1, n_freqs),
                out=np.full((n_ports, n_freqs), np.nan + 1j * np.nan),
                where=np.abs(denom.reshape(1, n_freqs)) > 0.0,
            )

    names = tuple(str(name) for name in port_names) if port_names is not None else _default_port_names(n_ports)
    return PortSMatrixObservable(
        s_params=s,
        freqs=freqs_arr,
        port_names=names,
        source=source,
    )


def compare_replayed_smatrix(
    replayed: PortSMatrixObservable | Any,
    production: Any,
    *,
    atol: float = 1e-9,
    rtol: float = 1e-6,
) -> PortReplayComparison:
    """Compare an independent replay against production S-matrix output.

    An entry whose difference or allowance is not a finite number fails.
    """

    replay_obs = (
        replayed
        if isinstance(replayed, PortSMatrixObservable)
        else normalize_port_smatrix(replayed, source="replayed")
    )
    prod_obs = normalize_port_smatrix(production, source="production")
    if replay_obs.s_params.shape != prod_obs.s_params.shape:
        raise ValueError(
            "replayed and production S matrices have different shapes: "
            f"{replay_obs.s_params.shape} vs {prod_obs.s_params.shape}"
        )
    if replay_obs.freqs.shape != prod_obs.freqs.shape or not np.allclose(
        replay_obs.freqs, prod_obs.freqs, rtol=0.0, atol=0.0
    ):
        raise ValueError("replayed and production frequency grids differ")

    diff = np.abs(replay_obs.s_params - prod_obs.s_params)
    scale = np.maximum(np.abs(replay_obs.s_params), np.abs(prod_obs.s_params))
    allowed = float(atol) + float(rtol) * scale
    return PortReplayComparison(
        ok=bool(np.all(np.isfinite(allowed) & (diff <= allowed))),
        max_abs_diff=float(np.max(diff)) if diff.size else 0.0,
        max_allowed=float(np.max(allowed)) if allowed.size else float(atol),
        n_ports=int(replay_obs.s_params.shape[0]),
        n_freqs=int(replay_obs.s_params.shape[2]),
        atol=float(atol),
        rtol=float(rtol),
    )


def _frame_name(frame: Any) -> str:
    return str(frame).lower().replace("-", "_")


def _recorded_frame(metadata: Mapping[str, Any]) -> str | None:
    """Only version 3 and later give port_branch a unique receive convention."""
    version = metadata.get("schema_version", 1)
    frame = metadata.get("diagonal_frame")
    if frame is None:
        return "negated_receive" if version == 1 and metadata.get("schema") == "rfx.port_vi_dump" else None
    frame = _frame_name(frame)
    return None if frame == "port_branch" and (version or 0) < 3 else frame


def save_port_vi_dump_npz(
    path: str | Path,
    *,
    voltages: Any,
    currents: Any,
    freqs: Any,
    port_impedances: Any = 50.0,
    metadata: PortDumpMetadata | Mapping[str, Any] | None = None,
    port_names: Any | None = None,
    driven_port_indices: Any | None = None,
    production_smatrix: Any | None = None,
    reference_plane_offsets_m: Any | None = None,
    propagation_constants: Any | None = None,
    drive_source_voltages: Any | None = None,
) -> None:
    """Write version 3 when the voltage frame is known.

    Metadata that names no ``diagonal_frame`` is stored with ``"power_wave"`` when
    ``drive_source_voltages`` is given and with ``"port_branch"`` otherwise. The
    metadata of a loaded dump keeps its meaning, also where its frame is not known.
    """

    v = _as_driven_port_array("voltages", voltages)
    i = _as_driven_port_array("currents", currents)
    if v.shape != i.shape:
        raise ValueError(f"voltages and currents shape mismatch: {v.shape} vs {i.shape}")
    n_driven, n_ports, n_freqs = v.shape
    f = np.asarray(freqs, dtype=np.float64)
    if f.shape != (n_freqs,):
        raise ValueError(f"freqs must have shape ({n_freqs},); got {f.shape}")
    z = _impedance_vector(port_impedances, n_ports)
    names = np.asarray(
        tuple(str(name) for name in port_names)
        if port_names is not None else _default_port_names(n_ports),
        dtype=object,
    )
    driven = np.asarray(
        tuple(range(n_driven)) if driven_port_indices is None else tuple(driven_port_indices),
        dtype=np.int64,
    )
    meta = _metadata_to_mapping(metadata)
    if "diagonal_frame" not in meta:
        meta.update(diagonal_frame=_recorded_frame(meta) or ("port_branch" if drive_source_voltages is None else "power_wave"),
                    schema_version=_PORT_VI_SCHEMA_VERSION)
    payload = dict(freqs_hz=f, voltages=v, currents=i, port_impedances_ohm=z, port_names=names, driven_port_indices=driven)
    for key, value, dtype in (("production_smatrix", production_smatrix, complex),
                              ("reference_plane_offsets_m", reference_plane_offsets_m, float),
                              ("propagation_constants", propagation_constants, complex),
                              ("drive_source_voltages", drive_source_voltages, complex)):
        if value is not None:
            payload[key] = np.asarray(value, dtype=dtype)
    if _recorded_frame(meta) is None and meta.get("diagonal_frame") is not None:
        meta = _with_known_frame(PortVIDump(meta, f, v, i, z, tuple(names), tuple(driven),
                                            payload.get("production_smatrix"), payload.get("reference_plane_offsets_m"),
                                            payload.get("propagation_constants"))).metadata
    frame = _recorded_frame(meta)
    if frame is not None:
        meta.update(schema="rfx.port_vi_dump", schema_version=_PORT_VI_SCHEMA_VERSION, diagonal_frame=frame)
    payload["metadata_json"] = np.asarray(json.dumps(meta))
    from rfx.io import _save_npz

    _save_npz(path, **payload)


def _with_known_frame(dump: PortVIDump) -> PortVIDump:
    """``dump`` with its frame settled where an older file leaves it open and the file itself can tell.

    The two readings of ``"port_branch"`` differ at the receiving ports only. A dump without such a port has one
    meaning. Otherwise the production S tells, where one reading gives its transmissions and the other does not.
    """
    if _recorded_frame(dump.metadata) is not None or dump.metadata.get("diagonal_frame") is None:
        return dump

    def named(frame):
        return replace(dump, metadata={**dump.metadata, "schema_version": _PORT_VI_SCHEMA_VERSION,
                                       "diagonal_frame": frame})

    if dump.voltages.shape[1] == 1:
        return named("port_branch")
    if dump.production_smatrix is None:
        return dump
    readings = [named(frame) for frame in ("port_branch", "negated_receive")]
    try:
        terminal, negated = (replay_smatrix_from_port_vi_dump(d).s_params for d in readings)
    except ValueError:
        return dump
    apart = np.abs(terminal - negated)
    judged = np.isfinite(apart) & ~np.eye(len(apart), dtype=bool)[:, :, None]
    judged &= np.isfinite(dump.production_smatrix)
    if not np.any(apart[judged] > 0):
        return dump
    near = [np.max(np.abs(s - dump.production_smatrix)[judged]) <= 1e-3 * np.max(apart[judged])
            for s in (terminal, negated)]
    return readings[near.index(True)] if sum(near) == 1 else dump


def load_port_vi_dump_npz(path: str | Path) -> PortVIDump:
    """Load a compact ``.npz`` V/I dump.

    In a file of an earlier rfx ``"port_branch"`` can mean either sign of the voltage at a receiving port. The
    transmissions of its production S tell which. Where they cannot, the frame stays open and a replay is refused.
    """

    with np.load(path, allow_pickle=True) as data:
        metadata = (
            json.loads(str(data["metadata_json"].item()))
            if "metadata_json" in data
            else {}
        )
        production = data["production_smatrix"] if "production_smatrix" in data else None
        offsets = data["reference_plane_offsets_m"] if "reference_plane_offsets_m" in data else None
        gamma = data["propagation_constants"] if "propagation_constants" in data else None
        drives = data["drive_source_voltages"] if "drive_source_voltages" in data else None
        if "raw_v" in data:
            if metadata.get("schema") != "rfx.msl_nprobe_dump":
                raise ValueError("raw_v requires an explicit MSL dump schema")
            voltages = data["raw_v"][:, :, 0, :]
            currents = data["raw_i1"]
            impedances = _msl_dump_reference_impedances(metadata, voltages.shape[1])
        else:
            voltages = data["voltages"]
            currents = data["currents"]
            impedances = data["port_impedances_ohm"]
        if _recorded_frame(metadata) is None and "raw_v" not in data:
            metadata.setdefault("diagonal_frame", None)
        return _with_known_frame(PortVIDump(
            metadata=metadata,
            freqs=np.asarray(data["freqs_hz"], dtype=np.float64),
            voltages=np.asarray(voltages, dtype=np.complex128),
            currents=np.asarray(currents, dtype=np.complex128),
            port_impedances=np.asarray(impedances, dtype=np.complex128),
            port_names=tuple(str(name) for name in data["port_names"].tolist()),
            driven_port_indices=tuple(int(idx) for idx in data["driven_port_indices"].tolist()),
            production_smatrix=None if production is None else np.asarray(production, dtype=np.complex128),
            reference_plane_offsets_m=None if offsets is None else np.asarray(offsets, dtype=np.float64),
            propagation_constants=None if gamma is None else np.asarray(gamma, dtype=np.complex128),
            drive_source_voltages=None if drives is None else np.asarray(drives, dtype=np.complex128),
        ))


def _msl_dump_reference_impedances(metadata, n_ports):
    refs = metadata.get("s_reference_impedances_ohm")
    if refs is None:
        raise ValueError(
            "MSL dump lacks actual S reference impedances; source/load resistances "
            "and fitted Z0 cannot substitute for them. Legacy records require "
            "a separately verified reconstruction.")
    refs = np.asarray(refs, dtype=np.complex128)
    if (refs.shape != (n_ports,) or not np.all(np.isfinite(refs))
            or np.any(refs.imag != 0) or np.any(refs.real <= 0)):
        raise ValueError("MSL dump references must be one finite positive real impedance per port")
    return refs


def _replay_msl_port_vi_dump(dump):
    """Independent NumPy replay of the declared MSL wave/assembly contract."""
    metadata = dump.metadata
    version = metadata.get("schema_version")
    if version not in (3, 4, 5):
        raise ValueError("MSL V/I replay supports explicit v3 voltage-wave and v4/v5 power-wave records")
    expected = "power" if version in (4, 5) else "voltage"
    if metadata.get("s_wave_convention", "voltage" if version == 3 else None) != expected:
        raise ValueError("MSL dump wave convention conflicts with its schema version")
    legacy_current = ("line current sign normalized so +x and -x MSL ports "
                      "produce positive characteristic impedance on the validated thru-line envelope")
    conventions = {"native_msl_loop_current"}
    if version == 3:
        conventions.add(legacy_current)
    if metadata.get("current_convention") not in conventions:
        raise ValueError("unsupported MSL dump current convention")
    if dump.reference_plane_offsets_m is not None and np.any(dump.reference_plane_offsets_m):
        raise ValueError("MSL dump replay is at the recorded first-probe planes; shifts are not defined")
    v = _as_driven_port_array("voltages", dump.voltages)
    i = _as_driven_port_array("currents", dump.currents)
    n_driven, n_ports, n_freqs = v.shape
    if i.shape != v.shape or n_driven != n_ports:
        raise ValueError("MSL replay needs a complete square set of V/I drive records")
    if sorted(dump.driven_port_indices) != list(range(n_ports)):
        raise ValueError("MSL replay needs exactly one record for every driven port")
    refs = _msl_dump_reference_impedances(metadata, n_ports)
    if not np.array_equal(refs, dump.port_impedances):
        raise ValueError("loaded impedances differ from the MSL dump's recorded references")
    if np.asarray(dump.freqs).shape != (n_freqs,):
        raise ValueError("MSL dump frequencies do not match the V/I records")
    z = refs[None, :, None]
    a_voltage, b_voltage = (v + z * i) / 2, (v - z * i) / 2
    a, b = a_voltage, b_voltage
    if expected == "power":
        a, b = a / np.sqrt(z.real), b / np.sqrt(z.real)
    assembly = metadata.get("production_smatrix_assembly")
    single = metadata.get("single_ratio_frequency_indices")

    def solved(k):
        return np.linalg.solve(a[:, :, k], b[:, :, k]).T

    if assembly == "multi_drive_solve":
        s = np.stack([solved(k) for k in range(n_freqs)], axis=-1)
    elif assembly == "single_ratio_fallback" and single is not None:
        s = np.empty((n_ports, n_ports, n_freqs), dtype=np.complex128)
        for record, driven in enumerate(dump.driven_port_indices):
            s[:, driven, :] = wave_ratio(b[record], a[record, driven], xp=np)
        for k in sorted(set(range(n_freqs)) - set(single)):
            s[..., k] = solved(k)
    elif assembly == "single_ratio_fallback":
        if expected == "power":
            scales = np.sqrt(refs.real[0]) / np.sqrt(refs.real)
            a = a_voltage * scales[None, :, None]
            b = b_voltage * scales[None, :, None]
        s = np.empty((n_ports, n_ports, n_freqs), dtype=np.complex128)
        for record, driven in enumerate(dump.driven_port_indices):
            with np.errstate(divide="ignore", invalid="ignore"):
                s[:, driven, :] = b[record] / (a[record, driven] + 1e-30)
            s[driven, driven] = (b_voltage[record, driven]
                                 / (a_voltage[record, driven] + 1e-30))
    else:
        raise ValueError("MSL dump needs an explicit supported production assembly")
    if version == 5:
        shift = metadata.get("feed_plane_shift")
        if not shift:
            raise ValueError("v5 MSL dump lacks its feed_plane_shift record")
        offsets = np.asarray(shift["reference_plane_offsets_m"], dtype=np.float64)
        beta = np.asarray(shift["shift_beta_rad_per_m"], dtype=np.float64)
        if offsets.shape != (n_ports,) or beta.shape != (n_ports, n_freqs):
            raise ValueError("v5 MSL dump feed_plane_shift does not match its V/I records")
        from rfx.measurement.msl_planes import feed_plane_factors
        d = feed_plane_factors(offsets, beta)
        s = d[:, None, :] * s * d[None, :, :]
    return PortSMatrixObservable(s_params=s, freqs=np.asarray(dump.freqs),
                                port_names=tuple(dump.port_names), source="msl_vi_dump_" + expected,
                                wave_reader="voltage_current", wave_reader_reason="V/I dump lacks transverse fields")


def replay_smatrix_from_port_vi_dump(dump: PortVIDump) -> PortSMatrixObservable:
    """Replay the stored frame of a loaded :class:`PortVIDump`.

    An rfx dump without a ``diagonal_frame`` predates that key and replays in
    ``"negated_receive"``, even with a saved drive.  A dump that does not say which
    voltage it stores is refused: one with neither a schema nor a frame, and one named
    ``"port_branch"`` by rfx up to 2.3.1 whose production S does not settle it.
    """

    if dump.metadata.get("schema") == "rfx.msl_nprobe_dump":
        return _replay_msl_port_vi_dump(dump)
    current_convention = str(dump.metadata.get("current_convention", "positive_into_dut"))
    diagonal_frame = _recorded_frame(_with_known_frame(dump).metadata)
    if diagonal_frame is None:
        reason = ("names neither its schema nor its diagonal_frame" if dump.metadata.get("diagonal_frame") is None else
                  "was written by an earlier rfx, whose diagonal_frame='port_branch' held for either sign")
        raise ValueError(
            f"this V/I dump {reason}, so the sign of its "
            "stored voltages is unknown. Call replay_smatrix_from_vi_dump with its arrays and "
            "diagonal_frame='port_branch' for terminal voltages and currents into the DUT, or "
            "'driven_terminal' or 'negated_receive' for a lumped dump of an older rfx: the first where its stored "
            "voltage has the opposite sign at the driven port too")
    power_wave = diagonal_frame == "power_wave"
    return replay_smatrix_from_vi_dump(
        dump.voltages,
        dump.currents,
        freqs=dump.freqs,
        port_impedances=dump.port_impedances,
        port_names=dump.port_names,
        driven_port_indices=dump.driven_port_indices,
        current_convention=current_convention,
        diagonal_frame=diagonal_frame,
        reference_plane_offsets_m=dump.reference_plane_offsets_m,
        propagation_constants=dump.propagation_constants,
        drive_source_voltages=dump.drive_source_voltages if power_wave else None,
        dt_s=dump.metadata.get("dt_s"),
        source="port_vi_dump",
    )
