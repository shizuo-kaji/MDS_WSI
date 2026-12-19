"""Allow running via `python -m mds_wsi`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
