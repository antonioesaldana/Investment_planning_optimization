"""
dnep — Distribution Network Expansion Planning
================================================
SOCP-based MILP optimisation for distribution network expansion planning.
"""

__version__ = "1.0.0"

__all__ = ["DNEP"]


def __getattr__(name):
    if name == "DNEP":
        from dnep.core import DNEP
        return DNEP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
