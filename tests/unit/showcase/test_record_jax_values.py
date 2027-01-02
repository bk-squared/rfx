from pathlib import Path
import json
import sys

import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/showcase"))
import _design_common as common


def test_a_report_with_jax_values_is_written(tmp_path):
    path = tmp_path / "settling.json"
    common.save_json(path, {"echo_bound": jnp.float32(0.25), "s": jnp.array([1 + 2j])})
    assert json.loads(path.read_text()) == {"echo_bound": 0.25, "s": [{"re": 1.0, "im": 2.0}]}
