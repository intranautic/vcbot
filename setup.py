"""Setuptools shim for tooling that still expects a ``setup.py``.

The authoritative metadata is ``pyproject.toml`` and the released artefact is
built by hatchling (``make build``). Every field below is read back out of
``pyproject.toml`` and ``vcbot/__init__.py``, so this file cannot drift from the
real package definition — it exists only so that ``python setup.py develop``,
``bdist_wheel`` and older CI images keep working.

Prefer ``pip install .`` or ``make install``.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).parent
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def read_version():
    """Read ``__version__`` without importing the package or its dependencies."""
    init = (ROOT / "vcbot" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', init, re.MULTILINE)
    if match is None:
        raise SystemExit("vcbot/__init__.py does not define __version__")
    return match.group(1)


setup(
    name=PROJECT["name"],
    version=read_version(),
    description=PROJECT["description"],
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    python_requires=PROJECT["requires-python"],
    keywords=PROJECT["keywords"],
    classifiers=PROJECT["classifiers"],
    install_requires=PROJECT["dependencies"],
    extras_require=PROJECT["optional-dependencies"],
    entry_points={"console_scripts": [f"{name} = {target}" for name, target in PROJECT["scripts"].items()]},
    packages=find_packages(include=["vcbot", "vcbot.*"]),
    package_data={"vcbot.vendor.whisper_streaming": ["LICENSE"]},
    zip_safe=False,
)
