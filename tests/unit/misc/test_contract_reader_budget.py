"""A root reader can be the only evidence for a specific path."""

import json

from scripts.ci.contract_reader_map.__main__ import compact


def test_keep_specific_coverage_before_root_only_rows():
    root = "tests/contracts/test_a.py"
    changelog = "tests/contracts/test_b.py"
    other = "tests/contracts/test_c.py"
    blobs = {root: "a" * 40, changelog: "b" * 40, other: "c" * 40}
    data = {
        "version": 4,
        "rfx_commit": "d" * 40,
        "blobs": blobs,
        "files": {root: ["./"], changelog: ["./", "changelog.d/"], other: []},
        "dependencies": {
            root: {},
            changelog: {changelog: blobs[changelog]},
            other: {"helper.py": "e" * 40},
        },
    }
    text = compact(data, budget=550)
    result = json.loads(text)
    assert len(text.encode()) <= 550
    assert result["blobs"] == blobs
    assert result["files"] == {changelog: ["./", "changelog.d/"], other: []}
    assert result["dependencies"] == {changelog: {}, other: {"helper.py": "e" * 40}}
