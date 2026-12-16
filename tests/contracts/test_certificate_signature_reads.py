"""Compiled certificates require successful reads of declared signature metadata."""

from types import SimpleNamespace

import pytest

import rfx


_ARRAY = {"shape": [2, 3], "dtype": "float32"}


def _certificate(leaf, route, expected):
    compiled = SimpleNamespace(memory_analysis=lambda: SimpleNamespace(
        temp_size_in_bytes=1000, argument_size_in_bytes=2000,
        output_size_in_bytes=3000, alias_size_in_bytes=500,
    ))
    signature = {"eps_r": leaf}
    if route == "compiled":
        compiled.rfx_memory_scope = {"input_signature": signature}
        signature = {"eps_r": expected}
    sim = rfx.Simulation(freq_max=10e9, domain=(0.01,) * 3, dx=0.001, boundary="pec")
    return sim.ad_memory_compiled_certificate(
        compiled, n_steps=120, available_memory_gb=1.0, precision="float32",
        input_signature=signature, static_signature={"dx": 0.001},
        compiled_object_id="synthetic", runner_or_objective="loss",
    )


@pytest.mark.parametrize("route, status", [
    ("direct", "scope_incomplete"), ("compiled", "scope_mismatch"),
])
@pytest.mark.parametrize("field", ["shape", "weak_type"])
def test_failed_signature_property_refuses_without_fallback(route, status, field):
    reads = []

    class Leaf:
        dtype = "float32"
        shape = (2, 3)

        def to_dict(self):
            reads.append("to_dict")
            return dict(_ARRAY)

    def read(self):
        reads.append(field)
        if len(reads) == 1:
            raise AttributeError("signature read failed")
        return (2, 3) if field == "shape" else True

    setattr(Leaf, field, property(read))
    cert = _certificate(Leaf(), route, _ARRAY)
    assert reads == [field]
    assert not cert.is_valid_certificate
    assert cert.status == status
    assert f"input_signature.eps_r.{field}" in cert.scope_status_reason
    assert "AttributeError" in cert.scope_status_reason


@pytest.mark.parametrize("route", ["direct", "compiled"])
@pytest.mark.parametrize("mode", ["missing_shape", "missing_weak_type", "dynamic"])
def test_optional_and_dynamic_signature_fields(route, mode):
    class Dynamic:
        def __getattr__(self, name):
            if name in ("shape", "dtype", "weak_type"):
                return {"shape": (2, 3), "dtype": "float32", "weak_type": False}[name]
            raise AttributeError(name)

    expected = dict(_ARRAY)
    if mode == "missing_shape":
        leaf = SimpleNamespace(dtype="float32", to_dict=lambda: dict(_ARRAY))
    elif mode == "missing_weak_type":
        leaf = SimpleNamespace(dtype="float32", shape=(2, 3))
    else:
        leaf = Dynamic()
        expected["weak_type"] = False
    cert = _certificate(leaf, route, expected)
    assert cert.is_valid_certificate
    assert cert.exact_scope["input_signature"] == {"eps_r": expected}
