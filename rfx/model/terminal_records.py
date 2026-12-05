"""Compact host records for a selected one-cell port preparation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class _Terminal:
    """One terminal's contact and PEC-only component ID.

    Finite-conductivity and dielectric bodies are excluded from galvanic
    connectivity. With graph_status 'complete', owner_ids lists all PEC owners
    in the connected component. Otherwise, it lists only PEC owners directly
    incident at this node.
    """

    role: str
    node_index: list[int] | None
    position_m: list[float] | None
    periodic_equivalent_index: list[int] | None
    contact_state: str
    component_id: str | None
    owner_ids: list[str]
    unavailable_reasons: list[str]


@dataclass(frozen=True)
class _Load:
    requested_resistance_ohm: float
    own_sigma_s_per_m: float | None
    own_sigma_dtype: str | None
    own_stamp_stage: str | None
    primal_length_m: float | None
    dual_transverse_m: list[float] | None
    metric_dtypes: list[str]
    own_conductance_s: float | None
    own_resistance_ohm: float | None
    aggregate_sigma_s_per_m: float | None
    aggregate_conductance_s: float | None
    aggregate_owner_ids: list[str]
    effective_operator: dict | None
    application_state: str
    unavailable_reasons: list[str]


@dataclass(frozen=True)
class _Port:
    """One port's structure and load.

    The relation compares the terminal IDs in the PEC-only galvanic graph,
    which excludes finite-conductivity and dielectric bodies.
    """

    port_id: str
    name: str | None
    excite: bool
    component: str
    declared_position_m: list[float]
    resolved_edge_index: list[int] | None
    resolved_edge_position_m: list[float] | None
    voltage_convention: str
    lower: _Terminal
    upper: _Terminal
    relation: str | None
    pre_release_pec: bool | None
    post_release_pec: bool | None
    edge_state: str
    load: _Load
    unavailable_reasons: list[str]


@dataclass(frozen=True)
class PortTerminalReadback:
    """Structure and discrete loads from the current selected preparation.

    graph_status describes the PEC-only galvanic graph used for terminal
    component IDs and port relations. The graph excludes finite-conductivity
    and dielectric bodies. Terminal owner_ids lists all PEC owners in the
    connected component with graph_status 'complete', and only PEC owners
    directly incident at the terminal node otherwise.
    """

    schema: str
    schema_version: int
    execution: str
    requested_devices: dict | None
    invocation_flags: dict
    resolved_lane: str
    precision: str
    realization_fingerprint: str
    graph_status: str
    ports: list[_Port]
    unavailable_reasons: list[str]
