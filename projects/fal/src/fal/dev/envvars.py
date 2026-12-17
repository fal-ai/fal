"""Settings read from the environment, under their new and old names.

They are named FAL_SANDBOX_*; the FAL_DEV_* names from before the rename still
work when the new one is unset or empty (an empty value always meant unset, so
an empty new name cannot switch off an old guardrail such as MAX_GPUS). Imports
only os, so any module can use it.
"""

from __future__ import annotations

import os
from typing import Mapping

PREFIX = "FAL_SANDBOX_"
LEGACY_PREFIX = "FAL_DEV_"


def legacy_name(name: str) -> str:
    """The FAL_DEV_* name of a FAL_SANDBOX_* setting."""
    return LEGACY_PREFIX + name.removeprefix(PREFIX)


def get(name: str, environ: Mapping[str, str] | None = None) -> str:
    """$name (a FAL_SANDBOX_* name), else its legacy FAL_DEV_* twin, else ""."""
    env = os.environ if environ is None else environ
    value = env.get(name)
    if not value and name.startswith(PREFIX):
        value = env.get(legacy_name(name))
    return value or ""
