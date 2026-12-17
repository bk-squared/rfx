"""A script moved into the test tree can leave importers outside the selected tests."""

import pytest

from scripts.ci import changed_paths


@pytest.mark.parametrize("module", ["scripts/helper.py", "scripts/ci/helper.py"])
def test_script_and_test_require_full_suite(module):
    paths = [module, "tests/other/test_new.py"]
    assert changed_paths.code_changed(paths)
    assert not changed_paths.test_only_changed(paths)
    assert not changed_paths.code_changed([module])


def test_non_python_script_does_not_expand_test_selection():
    assert changed_paths.test_only_changed(["tests/other/test_new.py", "scripts/helper.sh"])
