"""
Script Name : __init__.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Shared library behind patch_library/: data, models, the training loop, run
    bookkeeping and command-line arguments.

Usage:
    Imported by the patch_library scripts.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (PROJECT_ROOT, os.path.join(PROJECT_ROOT, "classifier")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

__version__ = "1.0.0"
