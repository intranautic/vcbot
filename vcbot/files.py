"""Shared helpers for writing local state."""

from pathlib import Path
from tempfile import NamedTemporaryFile


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Publish a complete file using a unique temporary sibling."""
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding=encoding, dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(text)
        temporary.replace(path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except OSError:
                pass
