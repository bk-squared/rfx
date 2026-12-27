"""Touchstone (.sNp) S-parameter file I/O.

Reads and writes standard Touchstone 1.0, explicit legacy rfx layout, and a bounded
metadata-aware Touchstone 2.0 S-parameter subset for interoperability with ADS,
CST, HFSS, scikit-rf-style workflows, and other RF tools.

Supports:
- .s1p (1-port), .s2p (2-port), .s4p (4-port), .sNp (N-port by extension)
- Data formats: RI (real/imaginary), MA (magnitude/angle), DB (dB/angle)
- Frequency units: Hz, kHz, MHz, GHz
- Touchstone 2.0 metadata subset: [Version], [Number of Ports],
  [Number of Frequencies], [Reference], [Matrix Format] Full,
  [Two-Port Data Order], [Begin Information]/[End Information],
  [Network Data], [End]
- The S-parameters of a Touchstone 1.0 two-port file that ends in a noise
  block; the noise parameters are not returned

Legacy rfx multi-port layout:
- 1-port and 2-port: all S-parameter data on one line per frequency
- 3+ ports: max 4 S-parameter pairs per line; first line starts with
  frequency, continuation lines are indented without a frequency column.
  Column-major order: S11, S21, ..., SN1, S12, ..., SNN.

Standard Touchstone layout is the default for writing: row-major for 3+
ports, S11 S21 S12 S22 for 2 ports. Readers detect old unmarked rfx v1
exports automatically. An explicit ``layout`` overrides detection.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any
    from numpy.typing import ArrayLike
    from rfx.farfield import FarFieldResult
    import h5py
    from collections.abc import Iterable, Iterator, Mapping
    from rfx.optimize import OptimizeResult
    from rfx.api._spec import Result
    from rfx.api import Simulation
    from rfx.topology import TopologyResult

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rfx.core.scale import working
from rfx.measurement.phasors import exp_j

_MAX_PAIRS_PER_LINE = 4
_TOUCHSTONE_LAYOUTS = {
    "legacy-rfx": "legacy-rfx",
    "legacy": "legacy-rfx",
    "column-major": "legacy-rfx",
    "standard": "standard",
    "touchstone": "standard",
    "row-major": "standard",
}


@dataclass(frozen=True)
class TouchstoneData:
    """Metadata-aware Touchstone read result.

    The legacy :func:`read_touchstone` API intentionally returns only
    ``(s_params, freqs, z0)``.  Use this dataclass through
    :func:`read_touchstone_full` when Touchstone 2.0 metadata such as per-port
    reference impedances or explicit matrix layout matters.
    """

    s_params: np.ndarray
    freqs: np.ndarray
    z0: float | np.ndarray
    reference: np.ndarray
    version: str
    parameter: str
    fmt: str
    freq_unit: str
    layout: str
    matrix_format: str
    two_port_order: str
    comments: tuple[str, ...] = ()
    information: tuple[str, ...] = ()


def _parse_touchstone_float(token: str) -> float:
    """Parse a Touchstone numeric token.

    Some RF tools emit Fortran-style ``D`` exponents (for example
    ``1.0D+09``).  Python's ``float`` does not accept those, but Touchstone
    numeric data should be tolerant of both ``E`` and ``D`` exponent markers.
    """
    return float(token.replace("D", "E").replace("d", "e"))


def _parse_touchstone_int(token: str) -> int:
    """Parse an integer keyword value, accepting exponent notation."""
    value = _parse_touchstone_float(token)
    integer = int(value)
    if integer != value:
        raise ValueError(f"Expected integer Touchstone value, got {token!r}")
    return integer


def _consistent_count(keyword: str, previous: int | None, count: int) -> int:
    if previous is not None and previous != count:
        raise ValueError(f"Conflicting [{keyword}] declarations: {previous} and {count}")
    return count


def _format_pair(s: complex, fmt: str) -> tuple[str, str]:
    """Format a single complex S-parameter into two string tokens."""
    if fmt == "RI":
        return f"{s.real:.9e}", f"{s.imag:.9e}"
    elif fmt == "MA":
        return f"{abs(s):.9e}", f"{np.degrees(np.angle(s)):.6f}"
    elif fmt == "DB":
        mag_db = 20 * np.log10(max(abs(s), 1e-15))
        return f"{mag_db:.6f}", f"{np.degrees(np.angle(s)):.6f}"
    else:
        raise ValueError(f"Unknown format: {fmt!r}")


def _parse_pair(v1: float, v2: float, fmt: str) -> complex:
    """Convert two raw Touchstone values into a complex S-parameter."""
    if fmt == "RI":
        return complex(v1, v2)
    elif fmt == "MA":
        return v1 * exp_j(np.radians(v2))
    elif fmt == "DB":
        mag = 10 ** (v1 / 20)
        return mag * exp_j(np.radians(v2))
    else:
        raise ValueError(f"Unknown format: {fmt!r}")


def _reference_vector(z0: float | np.ndarray, port_z0: np.ndarray | None,
                      n_ports: int) -> np.ndarray:
    """Return one reference impedance per port."""
    if port_z0 is None:
        refs = np.full(n_ports, float(z0), dtype=float)
    else:
        refs = np.asarray(port_z0, dtype=float).reshape(-1)
        if refs.shape != (n_ports,):
            raise ValueError(
                f"port_z0 must contain one value per port "
                f"(expected {n_ports}, got {refs.size})"
            )
    if not np.all(np.isfinite(refs)):
        raise ValueError("reference impedances must be finite")
    return refs


def _uniform_reference_or_none(reference: np.ndarray) -> float | None:
    """Return scalar reference if all ports share one value."""
    refs = np.asarray(reference, dtype=float).reshape(-1)
    if refs.size == 0:
        return None
    if np.allclose(refs, refs[0], rtol=0.0, atol=0.0):
        return float(refs[0])
    return None


def _marked_layout(comments: Iterable[str], expected: str | None = None) -> str | None:
    """Resolve full-line layout markers, including aliases for the same order."""
    selected = expected
    for comment in comments:
        if not comment.lower().startswith("rfx layout:"):
            continue
        name = comment.partition(":")[2].strip().lower()
        layout = _TOUCHSTONE_LAYOUTS.get(name)
        if layout is None:
            raise ValueError(f"Unknown rfx layout marker {name!r}")
        if selected is not None and selected != layout:
            raise ValueError(f"Conflicting rfx layout markers {selected!r} and {name!r}")
        selected = layout
    return selected


def _pair_indices(n_ports: int, *, layout: str,
                  two_port_order: str) -> list[tuple[int, int]]:
    """Return ``(receiver, driven)`` order for one frequency block."""
    try:
        layout = _TOUCHSTONE_LAYOUTS[layout.lower()]
    except KeyError as exc:
        raise ValueError(
            "layout must be one of "
            + ", ".join(repr(name) for name in _TOUCHSTONE_LAYOUTS)
            + "; readers also accept 'auto'"
        ) from exc
    order = two_port_order.upper()

    if n_ports == 1:
        return [(0, 0)]

    if n_ports == 2:
        if order in ("21_12", "S21_S12"):
            return [(0, 0), (1, 0), (0, 1), (1, 1)]
        if order in ("12_21", "S12_S21"):
            return [(0, 0), (0, 1), (1, 0), (1, 1)]
        raise ValueError(
            "two_port_order must be '21_12' or '12_21' for 2-port data"
        )

    if layout == "legacy-rfx":
        return [(i, j) for j in range(n_ports) for i in range(n_ports)]
    return [(i, j) for i in range(n_ports) for j in range(n_ports)]


def _format_frequency_block(
    s_params: np.ndarray,
    fi: int,
    fmt: str,
    *,
    layout: str,
    two_port_order: str,
) -> list[tuple[str, str]]:
    n_ports = s_params.shape[0]
    return [
        _format_pair(s_params[i, j, fi], fmt)
        for i, j in _pair_indices(
            n_ports, layout=layout, two_port_order=two_port_order
        )
    ]


def _infer_touchstone_port_count(filepath: str | Path) -> int | None:
    """Infer numeric port count from a Touchstone suffix."""
    ext = Path(filepath).suffix.lower()
    if not (ext.startswith(".s") and ext.endswith("p")):
        raise ValueError(f"Cannot determine port count from extension: {ext}")
    token = ext[2:-1]
    return int(token) if token.isdigit() else None


def _information_lines(
    information: dict[str, object] | list[str] | tuple[str, ...] | None,
) -> list[str]:
    """Normalize optional Touchstone 2.0 information-block content."""
    if information is None:
        return []
    if isinstance(information, dict):
        return [
            f"{key} {information[key]}"
            for key in sorted(information)
        ]
    return [str(line) for line in information]


def write_touchstone(
    filepath: str | Path,
    s_params: np.ndarray,
    freqs: np.ndarray,
    z0: float = 50.0,
    freq_unit: str = "GHz",
    fmt: str = "RI",
    comments: list[str] | None = None,
    *,
    version: str = "1.0",
    layout: str | None = None,
    port_z0: np.ndarray | None = None,
    matrix_format: str = "Full",
    two_port_order: str = "21_12",
    information: dict[str, object] | list[str] | tuple[str, ...] | None = None,
) -> None:
    """Write S-parameters to a Touchstone file.

    Argument validation finishes before the destination is opened. A refused
    argument leaves an existing file unchanged and does not create a new one,
    and so does a write that fails partway: the new file replaces the old one
    only when it is complete.

    Parameters
    ----------
    filepath : str or Path
        Output file (extension determines port count: .s1p, .s2p, etc.)
    s_params : (n_ports, n_ports, n_freqs) complex array
    freqs : (n_freqs,) float in Hz
    z0 : reference impedance (ohm)
    freq_unit : "Hz", "kHz", "MHz", or "GHz"
    fmt : "RI" (real/imag), "MA" (mag/angle), or "DB" (dB/angle)
    comments : optional comment lines
        Any ``rfx layout:`` markers must agree with the output layout.
    version : "1.0" or "2.0"
        ``"1.0"`` preserves the historical rfx writer shape.  ``"2.0"``
        writes Touchstone 2.0 metadata keywords for the supported S-parameter
        subset.
    layout : "legacy-rfx", "standard", or None
        Multi-port order.  ``None`` means standard layout for both
        Touchstone 1.0 and 2.0 output.
        The legacy rfx layout is column-major for all port counts.  The
        standard layout is row-major for 3+ ports.  Two-port standard order is
        controlled by ``two_port_order``. ``"legacy"`` and ``"column-major"``
        alias ``"legacy-rfx"``; ``"touchstone"`` and ``"row-major"`` alias
        ``"standard"``. The supplied name is retained in the file header.
    port_z0 : array-like or None
        Optional per-port reference impedances.  Requires ``version="2.0"``
        when non-uniform.
    matrix_format : str
        Touchstone 2.0 matrix format.  Only ``"Full"`` is supported.
    two_port_order : "21_12" or "12_21"
        Explicit 2-port data order for standard Touchstone 2.0 files.
        Touchstone 1.0 requires ``"21_12"`` (alias ``"S21_S12"``).
        The reverse order (alias ``"S12_S21"``) requires version 2.0,
        whose metadata records that order for readers.
    information : dict, list, tuple, or None
        Optional Touchstone 2.0 information block.  Dicts are written as
        sorted ``"key value"`` lines; sequences are written verbatim.
    """
    s_params = np.asarray(s_params)
    freqs = np.asarray(freqs)
    if s_params.ndim != 3 or s_params.shape[0] != s_params.shape[1]:
        raise ValueError("s_params must have shape (n_ports, n_ports, n_freqs)")
    n_ports = s_params.shape[0]
    n_freqs = s_params.shape[2]
    if freqs.shape != (n_freqs,):
        raise ValueError("freqs must have shape (n_freqs,)")
    if not np.all(np.isfinite(s_params)):
        raise ValueError("s_params must contain only finite values")
    if not np.all(np.isfinite(freqs)):
        raise ValueError("freqs must contain only finite values")

    version = str(version)
    if version not in ("1.0", "2.0"):
        raise ValueError("version must be '1.0' or '2.0'")
    ext_n_ports = _infer_touchstone_port_count(filepath)
    if ext_n_ports is not None and ext_n_ports != n_ports:
        raise ValueError(
            f"file extension declares {ext_n_ports} ports, "
            f"but s_params has {n_ports}"
        )
    if ext_n_ports is None and version != "2.0":
        raise ValueError(
            "non-numeric .sNp extensions require version='2.0' "
            "with [Number of Ports] metadata"
        )
    if layout is None:
        layout = "standard"
    layout = layout.lower()
    fmt = fmt.upper()
    if fmt not in ("RI", "MA", "DB"):
        raise ValueError(f"Unknown format: {fmt!r}")
    matrix_format = matrix_format.capitalize()
    two_port_order = two_port_order.upper()
    _pair_indices(n_ports, layout=layout, two_port_order=two_port_order)
    if n_ports == 2 and version == "1.0" and two_port_order not in ("21_12", "S21_S12"):
        raise ValueError(
            "Touchstone 1.0 two-port order must be '21_12' or 'S21_S12'; "
            "use version='2.0' for '12_21' or 'S12_S21'"
        )
    if matrix_format != "Full":
        raise ValueError("Only Touchstone matrix_format='Full' is supported")
    info_lines = _information_lines(information)
    comment_lines = [f"! {line}\n" for line in comments] if comments else []
    if info_lines and version != "2.0":
        raise ValueError("Touchstone information blocks require version='2.0'")

    refs = _reference_vector(z0, port_z0, n_ports)
    uniform_z0 = _uniform_reference_or_none(refs)
    if version != "2.0" and uniform_z0 is None:
        raise ValueError("non-uniform port_z0 requires version='2.0'")

    try:
        scale = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}[freq_unit]
    except KeyError as exc:
        raise ValueError("freq_unit must be 'Hz', 'kHz', 'MHz', or 'GHz'") from exc
    option_z0 = uniform_z0 if uniform_z0 is not None else float(refs[0])

    emitted_comments = (
        line.lstrip()[1:].strip()
        for text in comment_lines
        for line in text.replace("\r", "\n").split("\n")
        if line.lstrip().startswith("!")
    )
    _marked_layout(emitted_comments, expected=_TOUCHSTONE_LAYOUTS[layout])

    with _staged_output(filepath) as staged, staged.open("w") as f:
        f.write("! rfx Touchstone export\n")
        f.write(f"! rfx layout: {layout}\n")
        f.write(f"! {n_ports}-port, {n_freqs} frequencies\n")
        f.writelines(comment_lines)

        if version == "2.0":
            f.write("[Version] 2.0\n")

        f.write(f"# {freq_unit} S {fmt} R {option_z0:.12g}\n")

        if version == "2.0":
            f.write(f"[Number of Ports] {n_ports}\n")
            f.write(f"[Number of Frequencies] {n_freqs}\n")
            f.write("[Reference] " + " ".join(f"{v:.12g}" for v in refs) + "\n")
            f.write(f"[Matrix Format] {matrix_format}\n")
            if n_ports == 2:
                f.write(f"[Two-Port Data Order] {two_port_order}\n")
            if info_lines:
                f.write("[Begin Information]\n")
                for line in info_lines:
                    f.write(f"{line}\n")
                f.write("[End Information]\n")
            f.write("[Network Data]\n")

        for fi in range(n_freqs):
            freq_scaled = float(freqs[fi]) / scale
            freq_token = f"{freq_scaled:.9e}"
            if float(freq_token) != freq_scaled:
                freq_token = f"{freq_scaled:.16e}"

            pairs = _format_frequency_block(
                s_params,
                fi,
                fmt,
                layout=layout,
                two_port_order=two_port_order,
            )

            if n_ports <= 2:
                tokens = [freq_token]
                for p1, p2 in pairs:
                    tokens.extend([p1, p2])
                f.write(" ".join(tokens) + "\n")
            else:
                for row_start in range(0, len(pairs), n_ports):
                    for start in range(row_start, row_start + n_ports, _MAX_PAIRS_PER_LINE):
                        chunk = pairs[start:min(start + _MAX_PAIRS_PER_LINE, row_start + n_ports)]
                        tokens = [freq_token] if start == 0 else []
                        for p1, p2 in chunk:
                            tokens.extend([p1, p2])
                        f.write(("" if start == 0 else "  ") + " ".join(tokens) + "\n")

        if version == "2.0":
            f.write("[End]\n")


def read_touchstone(filepath: str | Path, *, layout: str = "auto") -> tuple[np.ndarray, np.ndarray, float]:
    """Read S-parameters from a Touchstone file.

    This legacy compatibility API returns a scalar reference impedance.  If a
    Touchstone 2.0 file carries non-uniform per-port references, use
    :func:`read_touchstone_full` instead.

    Parameters
    ----------
    filepath : str or Path
    layout : str
        Auto-detect the export's layout header, including accepted aliases,
        or old unmarked rfx v1 exports; otherwise use standard order. An
        explicit layout overrides detection.

    Returns
    -------
    s_params : (n_ports, n_ports, n_freqs) complex array
    freqs : (n_freqs,) float in Hz
    z0 : float reference impedance
    """
    data = read_touchstone_full(filepath, layout=layout)
    scalar_z0 = _uniform_reference_or_none(data.reference)
    if scalar_z0 is None:
        raise ValueError(
            "Touchstone file has non-uniform per-port [Reference] values; "
            "use read_touchstone_full() to preserve reference metadata"
        )
    return data.s_params, data.freqs, scalar_z0


def _rows_before_noise(rows: list[list[float]]) -> list[list[float]]:
    """The rows of a version 1.0 two-port file that hold S-parameters.

    Version 1.0 has no keyword for noise. Its block follows the network data,
    five numbers to a line, and starts at or below the highest network
    frequency. A matrix wrapped after its fifth number needs four more, so a
    second line of five numbers also tells the two apart.
    """
    filled = 0
    highest = -np.inf
    for k, row in enumerate(rows):
        if filled == 0:
            following = len(rows[k + 1]) if k + 1 < len(rows) else 0
            if len(row) == 5 and (following == 5 or (following == 0 and row[0] <= highest)):
                noise = rows[k:]
                if k == 0:
                    raise ValueError("Touchstone file holds noise data but no S-parameters")
                if any(len(n) != 5 for n in noise) or any(
                        n[0] <= m[0] for m, n in zip(noise, noise[1:])):
                    raise ValueError(
                        "Touchstone noise data must be lines of five numbers with rising frequency")
                return rows[:k]
            highest = max(highest, row[0])
        filled = (filled + len(row)) % 9
    return rows


def read_touchstone_full(filepath: str | Path, *,
                         layout: str = "auto") -> TouchstoneData:
    """Read S-parameters and Touchstone metadata.

    Supported subset:
    - S-parameters only
    - RI, MA, and DB numeric formats
    - Touchstone 1-style data blocks
    - Touchstone 2.0 metadata keywords used by rfx interop
    - Touchstone 2.0 information blocks preserved as raw lines
    - Full matrix data only

    ``layout="auto"`` detects legacy column-major order for unmarked rfx
    v1 exports with 3+ ports. Other unmarked files use standard order.
    Auto detection accepts equivalent aliases and rejects unknown or
    conflicting ``rfx layout:`` markers. Explicit layouts override detection.
    Two-port order remains controlled by its metadata.

    A file without an option line is read as RI data, while an option line
    without a format token means MA. Only the first option line counts.

    The noise block of a version 1.0 two-port file is left out of the result.
    """
    filepath = Path(filepath)

    ext_n_ports = _infer_touchstone_port_count(filepath)
    n_ports = ext_n_ports

    freq_unit = "GHz"
    freq_scale = 1e9
    fmt = "RI"
    z0 = 50.0
    version = "1.0"
    parameter = "S"
    matrix_format = "Full"
    two_port_order = "21_12"
    reference_values: list[float] | None = None
    declared_n_freqs: int | None = None
    comments: list[str] = []
    information: list[str] = []
    has_v2_keywords = False

    raw_data_lines: list[str] = []
    in_network_data = False
    in_reference = False
    in_information = False
    has_option_line = False

    with open(filepath) as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            if in_information:
                if stripped.lower().startswith("[end information]"):
                    in_information = False
                else:
                    information.append(stripped)
                continue
            if stripped.startswith("!"):
                comments.append(stripped[1:].strip())
                continue
            if stripped.startswith("["):
                has_v2_keywords = True
                end = stripped.find("]")
                if end < 0:
                    raise ValueError(f"Malformed Touchstone keyword: {stripped}")
                key = stripped[1:end].strip().lower()
                rest = stripped[end + 1:].strip()
                if "!" in rest:
                    rest = rest[:rest.index("!")].strip()

                in_network_data = False
                in_reference = False

                if key == "version":
                    version = (rest.split()[0] if rest else version)
                    if version not in ("1.0", "2.0"):
                        raise ValueError(
                            f"Unsupported Touchstone [Version] {version!r}; "
                            "only 1.0/2.0 S-parameter files are supported"
                        )
                elif key == "number of ports":
                    if rest:
                        declared_n_ports = _parse_touchstone_int(rest.split()[0])
                        if ext_n_ports is not None and declared_n_ports != ext_n_ports:
                            raise ValueError(
                                "[Number of Ports] does not match file extension "
                                f"({declared_n_ports} != {ext_n_ports})"
                            )
                        n_ports = _consistent_count("Number of Ports", n_ports, declared_n_ports)
                elif key == "number of frequencies":
                    if rest:
                        declared_n_freqs = _consistent_count(
                            "Number of Frequencies", declared_n_freqs,
                            _parse_touchstone_int(rest.split()[0]),
                        )
                elif key == "reference":
                    if n_ports is None:
                        raise ValueError(
                            "[Number of Ports] is required before [Reference] "
                            "when the extension does not encode the port count"
                        )
                    vals = [_parse_touchstone_float(x) for x in rest.split()] if rest else []
                    reference_values = vals
                    in_reference = len(vals) < n_ports
                elif key == "matrix format":
                    matrix_format = (rest.split()[0] if rest else "Full").capitalize()
                    if matrix_format != "Full":
                        raise ValueError("Only Touchstone [Matrix Format] Full is supported")
                elif key == "two-port data order":
                    two_port_order = rest.upper() if rest else two_port_order
                elif key == "begin information":
                    in_information = True
                elif key == "end information":
                    raise ValueError("[End Information] without [Begin Information]")
                elif key == "network data":
                    if n_ports is None:
                        raise ValueError(
                            "Cannot determine port count; use an .sNp extension "
                            "with N digits or provide [Number of Ports] before "
                            "[Network Data]"
                        )
                    in_network_data = True
                elif key == "end":
                    break
                else:
                    raise ValueError(f"Unsupported Touchstone keyword [{key}]")
                continue

            line = stripped
            if "!" in line:
                line = line[:line.index("!")]
            line = line.strip()
            if not line:
                continue

            if in_reference:
                vals = [_parse_touchstone_float(x) for x in line.split()]
                reference_values = (reference_values or []) + vals
                if n_ports is None:
                    raise ValueError(
                        "[Number of Ports] is required before multi-line [Reference]"
                    )
                if len(reference_values) >= n_ports:
                    in_reference = False
                continue

            if line.startswith("#"):
                if has_option_line:
                    continue
                has_option_line = True
                freq_unit = "GHz"
                freq_scale = 1e9
                parameter = "S"
                fmt = "MA"
                z0 = 50.0
                tokens = line[1:].split()
                i = 0
                while i < len(tokens):
                    t = tokens[i].upper()
                    if t in ("HZ", "KHZ", "MHZ", "GHZ"):
                        freq_unit = {"HZ": "Hz", "KHZ": "kHz", "MHZ": "MHz", "GHZ": "GHz"}[t]
                        freq_scale = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}[t]
                    elif t in ("S", "Y", "Z", "G", "H"):
                        parameter = t
                        if parameter != "S":
                            raise ValueError("Only Touchstone S-parameter files are supported")
                    elif t in ("RI", "MA", "DB"):
                        fmt = t
                    elif t == "R":
                        if i + 1 < len(tokens):
                            z0 = _parse_touchstone_float(tokens[i + 1])
                            i += 1
                    else:
                        raise ValueError(f"Unsupported Touchstone option {tokens[i]!r}")
                    i += 1
                continue

            if in_network_data or not has_v2_keywords:
                raw_data_lines.append(line)

    if n_ports is None:
        raise ValueError(
            "Cannot determine port count; use an .sNp extension with N digits "
            "or provide [Number of Ports] metadata"
        )

    n_pairs = n_ports * n_ports
    n_values_expected = 1 + 2 * n_pairs

    rows = [[_parse_touchstone_float(x) for x in line.split()] for line in raw_data_lines]
    if n_ports == 2 and not has_v2_keywords:
        rows = _rows_before_noise(rows)
    all_values = [value for row in rows for value in row]

    if len(all_values) % n_values_expected != 0:
        raise ValueError(
            f"Data length {len(all_values)} is not a multiple of "
            f"expected {n_values_expected} values per frequency point "
            f"(n_ports={n_ports})"
        )

    n_freqs = len(all_values) // n_values_expected
    if declared_n_freqs is not None and n_freqs != declared_n_freqs:
        raise ValueError(
            "[Number of Frequencies] declares "
            f"{declared_n_freqs} points, but parsed {n_freqs}"
        )

    freqs_list: list[float] = []
    s_data: list[list[complex]] = []

    offset = 0
    for _ in range(n_freqs):
        freq_val = all_values[offset] * freq_scale
        freqs_list.append(freq_val)
        offset += 1

        row: list[complex] = []
        for _ in range(n_pairs):
            v1 = all_values[offset]
            v2 = all_values[offset + 1]
            row.append(_parse_pair(v1, v2, fmt))
            offset += 2
        s_data.append(row)

    freqs = np.array(freqs_list)

    if layout.lower() == "auto":
        marked = _marked_layout(comments)
        if marked is not None:
            resolved_layout = marked
        else:
            legacy_export = (
                version == "1.0" and n_ports >= 3
                and "rfx Touchstone export" in comments
            )
            resolved_layout = "legacy-rfx" if legacy_export else "standard"
    else:
        resolved_layout = layout.lower()

    if reference_values is None:
        reference = np.full(n_ports, z0, dtype=float)
    else:
        reference = np.asarray(reference_values, dtype=float).reshape(-1)
        if reference.shape != (n_ports,):
            raise ValueError(
                f"[Reference] must contain {n_ports} values, got {reference.size}"
            )

    scalar_z0 = _uniform_reference_or_none(reference)
    z0_out: float | np.ndarray = scalar_z0 if scalar_z0 is not None else reference.copy()

    s_params = np.zeros((n_ports, n_ports, n_freqs), dtype=np.complex128)
    indices = _pair_indices(
        n_ports,
        layout=resolved_layout,
        two_port_order=two_port_order,
    )
    for fi in range(n_freqs):
        for idx, (i, j) in enumerate(indices):
            s_params[i, j, fi] = s_data[fi][idx]

    return TouchstoneData(
        s_params=s_params,
        freqs=freqs,
        z0=z0_out,
        reference=reference,
        version=version,
        parameter=parameter,
        fmt=fmt,
        freq_unit=freq_unit,
        layout=resolved_layout,
        matrix_format=matrix_format,
        two_port_order=two_port_order,
        comments=tuple(comments),
        information=tuple(information),
    )


def network_quality_metrics(
    s_params: np.ndarray,
    *,
    reciprocity_tol: float = 1e-12,
    passivity_tol: float = 1e-12,
) -> dict[str, object]:
    """Return common RF network quality metrics for an S-matrix cube.

    The input must have shape ``(n_ports, n_ports, n_freqs)``.  Metrics are
    host-side diagnostics for reports and interop gates; they do not alter any
    solver path.
    """
    s, = working(s_params, xp=np)
    if s.ndim != 3 or s.shape[0] != s.shape[1]:
        raise ValueError("s_params must have shape (n_ports, n_ports, n_freqs)")

    n_ports, _, n_freqs = s.shape
    finite = bool(np.all(np.isfinite(s)))
    if not finite:
        return {
            "n_ports": int(n_ports),
            "n_freqs": int(n_freqs),
            "finite": False,
            "max_abs_s": float("nan"),
            "max_column_power": float("nan"),
            "max_singular_value": float("nan"),
            "passivity_excess": float("nan"),
            "reciprocity_error": float("nan"),
            "is_passive": False,
            "is_reciprocal": False,
        }

    max_column_power = 0.0
    max_singular_value = 0.0
    for fi in range(n_freqs):
        mat = s[:, :, fi]
        column_power = float(np.max(np.sum(np.abs(mat) ** 2, axis=0)))
        max_column_power = max(max_column_power, column_power)
        eig_max = float(np.linalg.eigvalsh(mat.conj().T @ mat).max())
        max_singular_value = max(max_singular_value, float(np.sqrt(max(eig_max, 0.0))))

    passivity_excess = max(0.0, max_singular_value**2 - 1.0)
    reciprocity_error = float(np.max(np.abs(s - np.swapaxes(s, 0, 1))))
    return {
        "n_ports": int(n_ports),
        "n_freqs": int(n_freqs),
        "finite": True,
        "max_abs_s": float(np.max(np.abs(s))) if s.size else 0.0,
        "max_column_power": float(max_column_power),
        "max_singular_value": float(max_singular_value),
        "passivity_excess": float(passivity_excess),
        "reciprocity_error": reciprocity_error,
        "is_passive": bool(passivity_excess <= passivity_tol),
        "is_reciprocal": bool(reciprocity_error <= reciprocity_tol),
    }


_MISSING = object()


def _result_field(obj, name, default=None):
    """Read once and use the default only for an absent attribute."""
    try:
        return getattr(obj, name)
    except AttributeError:
        from inspect import getattr_static

        if getattr_static(obj, name, _MISSING) is _MISSING:
            return default
        raise


def _loss_history(result):
    history = _result_field(result, "loss_history", _MISSING)
    if history is _MISSING:
        return _result_field(result, "history", _MISSING)
    return history


@contextmanager
def _staged_output(path: str | Path) -> Iterator[Path]:
    """Publish a completed path with its requested name and compression suffix."""
    import os
    import stat
    from tempfile import TemporaryDirectory

    if not isinstance(path, (str, bytes, os.PathLike)) and hasattr(path, "write"):
        yield path
        return

    raw = os.fsdecode(path)
    if os.path.basename(raw) in ("", ".", ".."):
        os.stat(raw)
        raise IsADirectoryError(raw)
    target = Path(raw).absolute()
    name = target.name
    if target.is_symlink():
        target = target.resolve()
    try:
        mode = target.stat().st_mode
    except FileNotFoundError:
        mode = None
    if mode is not None:
        if stat.S_ISDIR(mode):
            raise IsADirectoryError(target)
        if not stat.S_ISREG(mode):
            raise OSError(f"Expected a regular file: {target}")
        if not os.access(target, os.W_OK):
            raise PermissionError(target)

    with TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / name
        yield staged
        if mode is not None:
            staged.chmod(mode & 0o777)
        staged.replace(target)


@contextmanager
def _hdf5_output(path: str | Path) -> Iterator[h5py.File]:
    """Replace the destination only after the complete HDF5 file closes."""
    import h5py

    with _staged_output(path) as staged, h5py.File(staged, "w") as f:
        yield f


def _save_npz(path: str | Path, *, compressed: bool = False, **arrays: Any) -> None:
    """Stage NumPy's effective filename, leaving caller-owned streams open."""
    import os

    save = np.savez_compressed if compressed else np.savez
    writable = hasattr(path, "write")
    if writable and not isinstance(path, (str, bytes, os.PathLike)):
        save(path, **arrays)
        return
    name = os.fspath(path)
    if not writable and not name.endswith(".npz"):
        name += ".npz"
    with _staged_output(name) as staged, staged.open("wb") as stream:
        save(stream, **arrays)


def _write_json_output(path: str | Path, value: object) -> None:
    import json

    with _staged_output(path) as staged, staged.open("w") as f:
        json.dump(value, f, indent=2, default=str)


def save_optimization_result(path: str | Path, result: OptimizeResult | TopologyResult, metadata: Mapping[str, object] | None = None, *,
                             include_latent: bool = True,
                             include_density: bool = True,
                             include_history: bool = True) -> None:
    """Save OptimizeResult or TopologyResult to HDF5.

    Parameters
    ----------
    path : str or Path
    result : OptimizeResult or TopologyResult
    metadata : dict or None
        Extra metadata (grid shape, freq_max, etc.) stored as HDF5 attrs.
    include_latent : bool
        Save the optimizer's latent array or the raw topology density
        (default True).
    include_density : bool
        Save projected density and PEC occupancy (default True). For
        compatibility this also saves raw topology density. Disable both
        options to omit raw density.
    include_history : bool
        Save loss/beta history (default True).
    """
    with _hdf5_output(path) as f:
        f.create_dataset("eps_design", data=np.asarray(result.eps_design))

        if include_history:
            history = _loss_history(result)
            if history is not _MISSING:
                f.create_dataset("loss_history", data=np.array(history))
            beta = _result_field(result, "beta_history", _MISSING)
            if beta is not _MISSING:
                f.create_dataset("beta_history", data=np.array(beta))

        for enabled, name, key in (
            (include_latent, "latent", "latent"),
            (include_latent or include_density, "density", "density"),
            (include_density, "density_projected", "density_projected"),
            (include_density, "pec_occupancy_design", "pec_occupancy"),
        ):
            if not enabled:
                continue
            value = _result_field(result, name)
            if value is not None:
                f.create_dataset(key, data=np.asarray(value))

        if metadata:
            for k, v in metadata.items():
                f.attrs[k] = v


def load_optimization_result(path: str | Path) -> dict[str, np.ndarray | dict[str, object]]:
    """Load optimization result from HDF5.

    Returns
    -------
    dict with keys: eps_design, loss_history, latent, density, etc.
    """
    import h5py

    path = Path(path)
    data = {}
    with h5py.File(path, "r") as f:
        for key in f.keys():
            data[key] = np.array(f[key])
        data["metadata"] = dict(f.attrs)
    return data


def save_far_field(path: str | Path, ff_result: FarFieldResult, metadata: Mapping[str, object] | None = None) -> None:
    """Save FarFieldResult to HDF5.

    Parameters
    ----------
    path : str or Path
    ff_result : FarFieldResult
    metadata : dict or None
    """
    with _hdf5_output(path) as f:
        f.create_dataset("E_theta", data=np.asarray(ff_result.E_theta))
        f.create_dataset("E_phi", data=np.asarray(ff_result.E_phi))
        f.create_dataset("theta", data=np.asarray(ff_result.theta))
        f.create_dataset("phi", data=np.asarray(ff_result.phi))
        f.create_dataset("freqs", data=np.asarray(ff_result.freqs))
        lobes = getattr(ff_result, "array_lobes", None)
        if lobes is not None:
            for name, values in lobes._asdict().items():
                f.create_dataset(f"array_lobes_{name}", data=np.asarray(values))

        E_th = np.asarray(ff_result.E_theta)
        E_ph = np.asarray(ff_result.E_phi)
        power = np.abs(E_th) ** 2 + np.abs(E_ph) ** 2
        f.create_dataset("power_pattern", data=power)

        if metadata:
            for k, v in metadata.items():
                f.attrs[k] = v


def export_radiation_pattern(path: str | Path, ff_result: FarFieldResult, freq_idx: int = 0, *, input_power: ArrayLike | None = None) -> None:
    """Export radiation pattern as CSV for measurement comparison.

    Columns: theta_deg, phi_deg, E_theta_mag, E_theta_phase_deg,
             E_phi_mag, E_phi_phase_deg, gain_dBi

    Parameters
    ----------
    path : str or Path
    ff_result : FarFieldResult
    freq_idx : int
        Frequency index to export.
    input_power : array-like (n_freqs,) or scalar, optional
        Input power in watts, passed to :func:`rfx.antenna.antenna_gain_dB`
        for realized gain. Without it, gain_dBi is absolute IEEE gain
        normalized by total radiated power. That integral requires full-sphere
        coverage, or one phi cut under an axisymmetric assumption. Realized
        gain with input_power accepts partial angular patterns.
    """
    from rfx.antenna import antenna_gain_dB

    path = Path(path)
    E_th = np.asarray(ff_result.E_theta[freq_idx])
    E_ph = np.asarray(ff_result.E_phi[freq_idx])
    theta = np.asarray(ff_result.theta)
    phi = np.asarray(ff_result.phi)

    gain_dbi = antenna_gain_dB(ff_result, input_power=input_power)[freq_idx]

    rows = []
    for i in range(len(theta)):
        for j in range(len(phi)):
            rows.append([
                np.degrees(theta[i]), np.degrees(phi[j]),
                np.abs(E_th[i, j]), np.degrees(np.angle(E_th[i, j])),
                np.abs(E_ph[i, j]), np.degrees(np.angle(E_ph[i, j])),
                gain_dbi[i, j],
            ])

    header = "theta_deg,phi_deg,E_theta_mag,E_theta_phase_deg,E_phi_mag,E_phi_phase_deg,gain_dBi"
    with _staged_output(path) as staged:
        np.savetxt(staged, rows, delimiter=",", header=header, comments="", fmt="%.6e")


def _geometry_json_bounds(shape):
    read_bounds = _result_field(shape, "bounding_box", _MISSING)
    if read_bounds is _MISSING:
        return None
    bounds = read_bounds()
    return [list(bounds[0]), list(bounds[1])]


def export_geometry_json(path: str | Path, sim: Simulation) -> None:
    """Export a lightweight geometry *index* as JSON (bounding boxes only).

    Intended for dataset indexing and eyeball review. Each geometry entry is
    recorded as its shape class name plus a bounding box, so a ``Cylinder`` and
    a ``Box`` with the same bounds are indistinguishable here, and materials are
    reduced to scalar ``eps_r``/``sigma``/``mu_r`` (dispersion poles are
    dropped). Sources are recorded as position + component only.
    Bounds are read once per entry. A missing method gives a null box.
    Errors reading or calling a declared method propagate before writing.

    These entries **cannot round-trip** and are not a design description:
    do not drive an external solver from them. For a round-trip-complete design
    document use :func:`rfx.interop.design_to_dict` /
    :func:`rfx.interop.design_to_json`, which record constructor parameters and
    refuse rather than degrade what they cannot represent. The ``design`` entry
    of this file holds that document, or null with the reason in
    ``design_missing``.

    Parameters
    ----------
    path : str or Path
    sim : Simulation
    """
    from rfx._declarations import refuse_unexported
    refuse_unexported(sim, "export_geometry_json")
    from rfx.boundaries.serialization import face_label
    from rfx.geometry.composite import drawn_entries
    boundary, faces = face_label(sim)
    geo = {
        "freq_max": sim._freq_max,
        "domain": list(sim._domain),
        "boundary": boundary,
        "boundary_faces": faces,
        "dx": sim._dx,
        "mode": sim._mode,
        "cpml_layers": sim._cpml_layers,
        "materials": {
            name: {"eps_r": float(m.eps_r), "sigma": float(m.sigma), "mu_r": float(m.mu_r)}
            for name, m in sim._materials.items()
        },
        "geometry": [
            {
                "material": e.material_name,
                "type": type(e.shape).__name__,
                "bbox": _geometry_json_bounds(e.shape),
            }
            for e in drawn_entries(sim)
        ],
        "sources": [
            {"position": list(p.position), "component": p.component}
            for p in sim._ports if p.is_soft_source
        ],
        "probes": [
            {"position": list(p.position), "component": p.component}
            for p in sim._probes
        ],
    }

    from rfx.interop._design_record import design_record
    _write_json_output(path, {**geo, **design_record(sim)})


def save_experiment_report(path: str | Path, sim: Simulation, result: Result | OptimizeResult | TopologyResult, extra: Mapping[str, object] | None = None) -> None:
    """Save standardized experiment metadata as JSON.

    Auto-collects: sim config, grid shape, timing, loss history.
    An empty time series retains its shape and has a JSON null peak.
    A nonempty series records the maximum absolute sample.

    Parameters
    ----------
    path : str or Path
    sim : Simulation
    result : Result, OptimizeResult, or TopologyResult
    extra : dict or None
        Additional metadata (GPU info, notes, etc.)
    """
    import time

    from rfx._declarations import refuse_unexported
    refuse_unexported(sim, "save_experiment_report")
    from rfx.boundaries.serialization import face_label
    boundary, faces = face_label(sim)
    grid = _result_field(result, "grid")
    dt = _result_field(result, "dt") if grid else None

    report: dict[str, object] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "simulation": {
            "freq_max": sim._freq_max,
            "domain": list(sim._domain),
            "boundary": boundary,
            "boundary_faces": faces,
            "dx": sim._dx,
            "mode": sim._mode,
            "solver": getattr(sim, "_solver", "yee"),
        },
        "grid": {
            "shape": list(grid.shape) if grid else None,
            "dx": float(grid.dx) if grid else None,
            "dt": float(grid.dt if dt is None else dt),
        } if grid else None,
        "result_type": type(result).__name__,
    }

    history = _loss_history(result)
    if history is not _MISSING:
        report["loss_history"] = [float(x) for x in history]

    time_series = _result_field(result, "time_series")
    if time_series is not None:
        ts = np.asarray(time_series)
        report["time_series"] = {
            "shape": list(ts.shape),
            "peak": float(np.max(np.abs(ts))) if ts.size else None,
        }

    if extra:
        report["extra"] = extra

    from rfx.interop._design_record import design_record
    _write_json_output(path, {**report, **design_record(sim)})


def save_simulation_dataset(path: str | Path, sim: Simulation, result: Result, *,
                            include_fields: bool = False,
                            include_time_series: bool = True,
                            include_s_params: bool = True,
                            include_config: bool = True) -> None:
    """Save simulation input-output pair for surrogate model training.

    Creates an HDF5 file with selectable sections:
    - Input: simulation config and grid metadata
    - Output: time series, S-parameters
    - Fields: final 3D E/H snapshot (large, opt-in)

    Parameters
    ----------
    path : str or Path
    sim : Simulation
    result : Result
    include_fields : bool
        Save full 3D E/H field arrays (default False — large).
    include_time_series : bool
        Save probe time series (default True).
    include_s_params : bool
        Save S-parameters and frequencies (default True).
    include_config : bool
        Save simulation config as input metadata (default True).

    The ``dt`` attribute of the ``input`` group is the time step the solver took,
    which ``stencil_order=4`` derates below ``grid.dt``. The ``components`` attribute of
    ``output/time_series`` names the field of each column; H is sampled half a step before E.
    ``boundary`` is the kind all faces share, or ``"mixed"``; ``boundary_faces`` is a
    JSON object with the kind of each face.
    """
    from rfx._declarations import refuse_unexported
    refuse_unexported(sim, "save_simulation_dataset")
    import json
    from rfx.boundaries.serialization import face_label
    with _hdf5_output(path) as f:
        if include_config:
            inp = f.create_group("input")
            inp.attrs["freq_max"] = sim._freq_max
            inp.attrs["domain"] = sim._domain
            inp.attrs["boundary"], faces = face_label(sim)
            inp.attrs["boundary_faces"] = json.dumps(faces)
            if sim._dx is not None:
                inp.attrs["dx"] = sim._dx
            grid = _result_field(result, "grid")
            if grid is not None:
                inp.attrs["grid_shape"] = grid.shape
                dt = _result_field(result, "dt")
                inp.attrs["dt"] = float(grid.dt if dt is None else dt)

            from rfx.interop._design_record import write_design
            write_design(inp, sim)

        out = f.create_group("output")

        if include_time_series:
            time_series = _result_field(result, "time_series")
            if time_series is not None:
                ts = np.asarray(time_series)
                record = out.create_dataset("time_series", data=ts, compression="gzip")
                components = [probe.component for probe in sim._probes]
                if ts.ndim == 2 and len(components) == ts.shape[1]:
                    record.attrs["components"] = components

        if include_s_params:
            for name in ("s_params", "freqs"):
                value = _result_field(result, name)
                if value is not None:
                    out.create_dataset(name, data=np.asarray(value))

        state = _result_field(result, "state") if include_fields else None
        if state is not None:
            fields = f.create_group("fields")
            for comp in ("ex", "ey", "ez", "hx", "hy", "hz"):
                arr = _result_field(state, comp)
                if arr is not None:
                    fields.create_dataset(comp, data=np.asarray(arr),
                                          compression="gzip")


def save_optimization_trajectory(path, history_callback_data):
    """Save full optimization trajectory for meta-learning / warm-start.

    Parameters
    ----------
    path : str or Path
    history_callback_data : list of dict
        Each entry: {"iter": int, "loss": float, "eps_design": ndarray,
                     "s_params": ndarray (optional)}
        Group names follow storage order. Each group's ``iter`` attribute
        holds the supplied iteration number when present.
    """
    n = len(history_callback_data)
    if n == 0:
        return

    with _hdf5_output(path) as f:
        f.attrs["n_iterations"] = n
        losses = [d["loss"] for d in history_callback_data]
        f.create_dataset("losses", data=np.array(losses))

        for i, d in enumerate(history_callback_data):
            g = f.create_group(f"iter_{i:04d}")
            if "iter" in d:
                g.attrs["iter"] = d["iter"]
            g.attrs["loss"] = d["loss"]
            g.create_dataset("eps_design", data=np.asarray(d["eps_design"]),
                             compression="gzip")
            if "s_params" in d and d["s_params"] is not None:
                g.create_dataset("s_params", data=np.asarray(d["s_params"]))
            if "density" in d and d["density"] is not None:
                g.create_dataset("density", data=np.asarray(d["density"]))
