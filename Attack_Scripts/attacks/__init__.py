"""
Script Name : __init__.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    The attack package; importing it registers every attack.

Usage:
    Imported by Attack_Scripts/make_attacks.py.
"""
from . import base
from . import gradient, autoattack_attack, patch, uap, rp2, corruptions  # noqa: F401  (register attacks)
from .base import GROUPS, REGISTRY

MODULES = (gradient, autoattack_attack, patch, uap, rp2, corruptions)

__version__ = "1.0.0"


def add_all_args(parser):
    for m in MODULES:
        m.add_args(parser)
