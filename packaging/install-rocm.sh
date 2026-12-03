#!/bin/sh
set -eu

if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
    echo "The vcbot ROCm installer requires Linux x86-64." >&2
    exit 1
fi

if [ "${1:-}" = "--editable" ]; then
    set -- -e ".[dev,rocm]"
else
    bundle_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
    set -- "$bundle_dir"/vcbot-*-py3-none-any.whl
    if [ "$#" -ne 1 ] || [ ! -f "$1" ]; then
        echo "Extract the ROCm bundle into its own directory before installing." >&2
        exit 1
    fi
    set -- "$1[rocm]"
fi

system_python=${ROCM_SYSTEM_PYTHON:-}
default_venv=.venv-rocm
if [ -n "$system_python" ]; then
    default_venv=.venv-rocm-system
fi
venv=${VCBOT_VENV:-$default_venv}
python="$venv/bin/python"
uv=${UV:-uv}
check_torch='
import torch
from torch.torch_version import TorchVersion

if not torch.version.hip or TorchVersion(torch.__version__) < "2.6":
    raise SystemExit("Expected a ROCm build of PyTorch 2.6 or newer.")
'
if [ -n "$system_python" ]; then
    "$system_python" -c "$check_torch"
    if [ ! -x "$python" ]; then
        "$uv" venv "$venv" --python "$system_python" --system-site-packages
    fi
    "$python" -c "$check_torch"
elif [ ! -x "$python" ]; then
    "$uv" venv "$venv" --python "${PYVER:-3.13}"
fi
if [ -n "$system_python" ]; then
    # uv's resolver ignores inherited site-packages; pip can reuse system torch.
    if ! "$python" -m pip --version >/dev/null 2>&1; then
        "$uv" pip install --python "$python" pip
    fi
    "$python" -m pip install "$@"
else
    if ! "$python" -c "$check_torch" 2>/dev/null; then
        index=${ROCM_INDEX_URL:-https://download.pytorch.org/whl/rocm7.2}
        "$uv" pip install --python "$python" --index-url "$index" --reinstall-package torch "torch>=2.6"
    fi
    "$uv" pip install --python "$python" "$@"
fi

if ! "$python" -c '
from vcbot.whisper_backend import WhisperBackendError, rocm_memory_budget

try:
    budget = rocm_memory_budget()
except WhisperBackendError as error:
    raise SystemExit(str(error)) from None
print(f"ROCm GPU ready: {budget.name}" if budget else "PyTorch installed; no ROCm GPU is visible.")
'; then
    echo "See the README for ROCM_INDEX_URL and ROCM_SYSTEM_PYTHON installation options." >&2
    exit 1
fi
echo "Start vcbot with: $venv/bin/vcbot --whisper-backend rocm"
