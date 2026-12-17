"""Experimental fal APIs.

.. warning::
    Everything here is **experimental**: it may change or be removed in a minor
    release. Import it explicitly (``import fal.experimental``); it is
    deliberately not part of the top-level ``fal`` namespace.
"""

from fal.experimental._restore import RestoreOutcome, restore

__all__ = ["RestoreOutcome", "restore"]
