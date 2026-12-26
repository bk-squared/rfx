"""Account for every entry of a design document that an exporter was given.

An exporter reads the document section by section, so an entry it does not know
would vanish from its output without a word. ``ReadLedger`` hands the document
out in mappings that note each entry when it is read. ``close`` then refuses
every entry that carries a value and was neither read nor stated.

An entry an exporter does not use is stated in one of two ways:

- ``restated``: the same fact stands elsewhere in the document, or the output
  takes it from the model rebuilt from the document;
- ``not_carried``: the output does without it. ``close`` returns the reason
  with the values, and the exporter prints both.
"""

from __future__ import annotations

import re
from typing import Any, Iterator, Mapping, NamedTuple

from rfx.interop._errors import UnsupportedDesignFeature


class NotCarried(NamedTuple):
    """Why an output does without an entry; ``neutral`` is the value that needs no mention."""

    reason: str
    neutral: Any = None


class _Section(dict):
    """A mapping of the document that notes each entry read through ``[]`` or ``get``."""

    def __init__(self, payload: dict, path: str, read: set[str]) -> None:
        super().__init__((key, _noted(value, _join(path, key), read)) for key, value in payload.items())
        self._path = path
        self._read = read

    def __getitem__(self, key: Any) -> Any:
        value = super().__getitem__(key)
        self._read.add(_join(self._path, key))
        return value

    def get(self, key: Any, default: Any = None) -> Any:
        return self[key] if key in self else default


def _join(path: str, key: Any) -> str:
    return f"{path}.{key}" if path else str(key)


def _holds_mappings(value: Any) -> bool:
    return isinstance(value, list) and any(isinstance(item, dict) for item in value)


def _noted(value: Any, path: str, read: set[str]) -> Any:
    if isinstance(value, dict):
        return _Section(value, path, read)
    if _holds_mappings(value):
        return [_noted(item, f"{path}[{index}]", read) for index, item in enumerate(value)]
    return value


def _entries(value: Any, path: str) -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _entries(item, _join(path, key))
    elif _holds_mappings(value):
        for index, item in enumerate(value):
            yield from _entries(item, f"{path}[{index}]")
    elif not (value is None or value is False or (isinstance(value, (str, list)) and not value)):
        yield path, value


def _stated_as(path: str, stated: Mapping[str, Any]) -> str | None:
    """The statement that covers *path*: its own, or that of a section around it."""
    plain = re.sub(r"\[\d+\]", "[]", path)
    return next((key for key in stated if plain == key or plain.startswith((f"{key}.", f"{key}["))), None)


class ReadLedger:
    """Hand out *document* and account for its entries when the exporter is done."""

    def __init__(self, document: dict, *, target: str, restated: Mapping[str, str],
                 not_carried: Mapping[str, NotCarried]) -> None:
        self._read: set[str] = set()
        self._entries = tuple(_entries(document, ""))
        self._target = target
        self._restated = restated
        self._not_carried = not_carried
        self.document = _Section(document, "", self._read)

    def close(self, not_carried: Mapping[str, NotCarried] | None = None) -> list[str]:
        """Refuse what nobody accounted for; return one note per kind of entry left out.

        *not_carried* adds statements that depend on the document's own values.
        """
        stated = {**self._not_carried, **(not_carried or {})}
        left_out: dict[str, list[str]] = {}
        unknown: list[str] = []
        for path, value in self._entries:
            if path in self._read or _stated_as(path, self._restated) is not None:
                continue
            key = _stated_as(path, stated)
            if key is None:
                unknown.append(f"{path}={value!r}")
            elif value != stated[key].neutral:
                left_out.setdefault(key, []).append(f"{path}={value!r}")
        if unknown:
            raise UnsupportedDesignFeature(
                f"{self._target} cannot project {', '.join(unknown)}: it does not read "
                f"{'this entry' if len(unknown) == 1 else 'these entries'} of the design document, "
                "so its output would describe a different design")
        return [f"not carried: {', '.join(values)} — {stated[key].reason}" for key, values in left_out.items()]
