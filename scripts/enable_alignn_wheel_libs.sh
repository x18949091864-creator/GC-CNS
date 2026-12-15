#!/usr/bin/env bash
# Source this only in the isolated ALIGNN environment for CUDA-enabled pip wheels.
# PyTorch/DGL GraphBolt may require the environment's own CUDA dynamic libraries,
# even when running DGL CPU graph operations.
_gccns_libs="$(python - <<'PY'
import sys
import sysconfig
from pathlib import Path
s = Path(sysconfig.get_paths()["purelib"])
p = [*sorted((s / "nvidia").glob("*/lib")), s / "torch/lib", Path(sys.prefix) / "lib"]
print(":".join(str(x) for x in p if x.is_dir()))
PY
)"
if [ -n "$_gccns_libs" ]; then
    export LD_LIBRARY_PATH="$_gccns_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
unset _gccns_libs
