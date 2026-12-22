"""Hugging Face Spaces entry point.

The Space repository is assembled by ``space/publish.sh``: this file sits at
the repository root next to the ``signpy/`` package, so the package is
importable directly. HF runs ``python app.py`` and proxies port 7860.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from signpy.app.web import main

if __name__ == "__main__":
    main()
