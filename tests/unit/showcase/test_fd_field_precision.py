from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/showcase"))
import _lens_filter_common as common
import design_filter
import design_lens


@pytest.mark.parametrize("case, start, options", [
    (design_filter, "S1", {}), (design_lens, "primary", {"boundary": "arith"})])
def test_the_gradient_check_reads_the_field_precision(case, start, options):
    model = case.Model(smoke=True, **options)
    seen = common.observe_field_dtypes(model, case.starts()[start], 48, "float32")
    assert seen == [{"requested": "float32", "observed": "float32"}]
    with pytest.raises(RuntimeError, match="float64 FD refused"):
        common.require_field_dtypes(seen, "float64")
