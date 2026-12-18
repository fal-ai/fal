"""Settings read from the environment (FAL_SANDBOX_*).

An empty value means unset. Imports only os, so any module can use it.
"""

from __future__ import annotations

import os
from typing import Mapping


def get(name: str, environ: Mapping[str, str] | None = None) -> str:
    """$name, or "" when it is unset or empty."""
    env = os.environ if environ is None else environ
    return env.get(name) or ""
