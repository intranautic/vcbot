"""Install vcbot with ROCm, reusing a compatible PyTorch whenever possible."""

import argparse
import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYSTEM_PYTHON = Path("/usr/bin/python3")
DEFAULT_INDEX = "https://download.pytorch.org/whl/rocm7.2"
MIN_TORCH = "2.6"
PROBE = f"""
import resource
import sys

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
if sys.version_info < (3, 11):
    raise SystemExit("vcbot requires Python 3.11 or newer.")

import torch
from torch.torch_version import TorchVersion

if not torch.version.hip or TorchVersion(torch.__version__) < {MIN_TORCH!r}:
    raise SystemExit("Expected a ROCm build of PyTorch {MIN_TORCH} or newer.")
if torch.cuda.is_available():
    sample = torch.ones((16, 16), device="cuda:0", dtype=torch.float16)
    torch.mm(sample, sample)
    torch.cuda.synchronize("cuda:0")
print(torch.__version__)
"""


def probe_torch(python):
    try:
        result = subprocess.run(
            [python, "-c", PROBE], capture_output=True, text=True, errors="replace", timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"{python}: {error}", file=sys.stderr)
        return None
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip().splitlines()[-1]
    if result.returncode < 0:
        detail = f"Torch probe crashed (signal {-result.returncode})."
    else:
        lines = result.stderr.strip().splitlines()
        detail = lines[-1] if lines else f"Torch probe exited with status {result.returncode}."
    print(f"{python}: {detail}", file=sys.stderr)
    return None


def install_target(editable):
    if editable:
        return ["-e", f"{HERE.parent}[rocm]"]
    wheels = list(HERE.glob("vcbot-*-py3-none-any.whl"))
    if len(wheels) != 1:
        raise SystemExit("Extract the release bundle into its own directory, or use --editable from a checkout.")
    return [f"{wheels[0]}[rocm]"]


def interpreter(args):
    # A running venv's private packages cannot be inherited by another venv.
    active = Path(sys.executable)
    base = Path(sys._base_executable)
    requested = args.python
    if args.venv and args.venv.exists():
        python = args.venv / "bin/python"
        if not (args.venv / "pyvenv.cfg").is_file() or not python.is_file():
            raise SystemExit(f"{args.venv} is not a usable virtual environment.")
        if requested and base_executable(python) != base_executable(requested):
            raise SystemExit(f"{args.venv} was built with a different Python. Choose another --venv path.")
        return python, probe_torch(python)

    primary = requested or (base if args.venv else active)
    candidates = [primary]
    if not requested and SYSTEM_PYTHON.is_file() and SYSTEM_PYTHON != primary:
        candidates.append(SYSTEM_PYTHON)
    for candidate in candidates:
        version = probe_torch(candidate)
        if version:
            if not args.venv and candidate != primary:
                raise SystemExit(
                    f"Found ROCm PyTorch {version} in {candidate}. To reuse it, add "
                    f"--python {shlex.quote(str(candidate))} --venv .venv-rocm."
                )
            return prepare_environment(args.venv, candidate, version)
    if not args.install_torch:
        return primary, None
    return prepare_environment(args.venv, primary, None)


def base_executable(python):
    return subprocess.check_output(
        [python, "-c", "from pathlib import Path; import sys; print(Path(sys._base_executable).resolve())"],
        text=True,
    ).strip()


def prepare_environment(venv, base, version):
    if not venv:
        return base, version
    command = [base, "-m", "venv"]
    if version:
        command.append("--system-site-packages")
    subprocess.run([*command, venv], check=True)
    python = venv / "bin/python"
    if version:
        version = probe_torch(python)
        if not version:
            raise SystemExit(
                f"{python} could not inherit ROCm PyTorch. Use the existing interpreter or a different base."
            )
    return python, version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--editable", action="store_true", help="install from the source checkout")
    parser.add_argument("--python", help="use this Python instead of checking the active and distro interpreters")
    parser.add_argument("--venv", type=Path, help="create or reuse a virtual environment at this path")
    parser.add_argument("--install-torch", action="store_true", help="allow a ROCm Torch wheel download as a fallback")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("the ROCm installer requires Linux x86-64")
    if args.venv:
        args.venv = args.venv.absolute()
    if args.python:
        executable = shutil.which(args.python)
        if not executable:
            parser.error(f"could not find Python executable: {args.python}")
        args.python = Path(executable).absolute()

    target = install_target(args.editable)
    try:
        python, version = interpreter(args)
        pip = [python, "-m", "pip", "install"]
        if not version:
            if not args.install_torch:
                raise SystemExit("No compatible ROCm PyTorch found. Use --python or explicitly allow --install-torch.")
            index = os.environ.get("ROCM_INDEX_URL", DEFAULT_INDEX)
            subprocess.run(
                [*pip, "--index-url", index, "--only-binary=:all:", "--force-reinstall", f"torch>={MIN_TORCH}"],
                check=True,
            )
            version = probe_torch(python)
            if not version:
                raise SystemExit("The downloaded PyTorch wheel did not pass the ROCm probe.")

        print(f"Using ROCm PyTorch {version} in {python}.", flush=True)
        # Keep pip from selecting a different Torch build while resolving vcbot.
        subprocess.run([*pip, *target, f"torch=={version}"], check=True)
        subprocess.run([python, "-c", """
from vcbot.whisper_backend import WhisperBackendError, rocm_memory_budget

try:
    budget = rocm_memory_budget()
except WhisperBackendError as error:
    raise SystemExit(str(error)) from None
print(f"ROCm GPU ready: {budget.name}" if budget else "PyTorch installed; no ROCm GPU is visible.")
"""], cwd=HERE, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"ROCm installation failed: {error}") from None
    print(f"Start vcbot with: {shlex.quote(str(python))} -m vcbot --whisper-backend rocm")


if __name__ == "__main__":
    main()
