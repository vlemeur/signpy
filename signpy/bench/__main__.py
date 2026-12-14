"""CLI entry point: ``python -m signpy.bench``."""

import sys

from signpy.bench.run import main

if __name__ == "__main__":
    sys.exit(main())
