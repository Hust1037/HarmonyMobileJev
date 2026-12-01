"""Module entrypoint for `python -m harmony_mobile_jev`."""

import sys
from .cli import main

if __name__ == "__main__":
    sys.exit(main())
