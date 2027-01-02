set -euo pipefail
site=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
test ! -e "$site/sitecustomize.py"
cat > "$site/sitecustomize.py" <<'PY'
import os
_cap = "--xla_cpu_max_isa=AVX2"
_flags = os.environ.get("XLA_FLAGS", "")
if not _flags.strip():
    os.environ["XLA_FLAGS"] = _cap
elif "--xla_cpu_max_isa=" not in _flags and _flags.lstrip().startswith("--"):
    os.environ["XLA_FLAGS"] = _flags.rstrip() + " " + _cap
os.environ.setdefault("ONEDNN_MAX_CPU_ISA", "AVX2")
PY
env -u XLA_FLAGS python -c 'import os; f = os.environ["XLA_FLAGS"]; assert f == "--xla_cpu_max_isa=AVX2", f'
XLA_FLAGS=--xla_force_host_platform_device_count=2 python -c 'import os; f = os.environ["XLA_FLAGS"]; assert f == "--xla_force_host_platform_device_count=2 --xla_cpu_max_isa=AVX2", f'
