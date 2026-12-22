"""Hugging Face Spaces entry point.

The Space repository is assembled by ``space/publish.py``: this file sits at
the repository root next to the ``signpy/`` package, so the package is
importable directly. HF runs ``python app.py`` and proxies the app port.

The demo is built at module level (not inside ``main()``) because the Spaces
runtime attaches a reloader that looks up a module-level ``demo`` Blocks
object in ``__main__``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import signpy.app.zerogpu  # noqa: F401 — import spaces before torch (ZeroGPU requirement)
from signpy.app.web import create_demo, main

demo = create_demo()

if __name__ == "__main__":
    main(demo)
