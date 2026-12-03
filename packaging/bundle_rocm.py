"""Bundle an already built vcbot wheel with the optional ROCm installer."""

import argparse
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

INSTALLER_FILES = ("install-rocm.sh", "install_rocm.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    wheel = args.wheel
    match = re.fullmatch(r"vcbot-(.+)-py3-none-any\.whl", wheel.name)
    if not match or not wheel.is_file():
        parser.error("expected an existing vcbot-<version>-py3-none-any.whl")

    archive = wheel.with_name(f"vcbot-{match[1]}-rocm-linux-x86_64.zip")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.write(wheel, wheel.name)
        for name in INSTALLER_FILES:
            bundle.write(Path(__file__).with_name(name), name)
    print(archive)


if __name__ == "__main__":
    main()
