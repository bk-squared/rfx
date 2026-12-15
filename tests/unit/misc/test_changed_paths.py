"""A script moved into the test tree can leave importers outside the selected tests."""

import pytest

from scripts.ci import changed_paths


@pytest.mark.parametrize("module", ["scripts/helper.py", "scripts/ci/helper.py"])
def test_script_and_test_require_full_suite(module):
    paths = [module, "tests/other/test_new.py"]
    assert changed_paths.code_changed(paths)
    assert not changed_paths.test_only_changed(paths)
    assert not changed_paths.code_changed([module])


@pytest.mark.parametrize("other", ["scripts/helper.sh", "docs/guides/sparameter_support_matrix.json"])
def test_non_code_input_alongside_a_test_requires_full_suite(other):
    assert not changed_paths.code_changed([other])
    assert not changed_paths.test_only_changed(["tests/other/test_new.py", other])
