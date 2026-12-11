"""
Script Name : __init__.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    The patch library: patches trained independently, stored as weight deltas and
    merged on demand. See patch_library/README.md.

Usage:
    Imported by the patch_library scripts.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import elytra

__version__ = "1.0.0"
