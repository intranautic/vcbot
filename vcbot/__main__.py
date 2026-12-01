"""Support ``python -m vcbot`` for checkouts that are not installed."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
