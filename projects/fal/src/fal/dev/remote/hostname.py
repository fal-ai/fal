"""Show the sandbox's name, not the runner's UUID, as the machine in the Claude app.

Claude Code registers Remote Control under the hostname. A runner cannot change
its own (no CAP_SYS_ADMIN), so `claude` alone is started with a preloaded
`gethostname()` that answers with the sandbox name.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Callable

from fal.dev.remote.agent_login import run

ENV_NAME = "SANDBOX_HOSTNAME"


def build(
    source: str,
    out_dir: Path,
    runner: Callable[..., tuple[int, str]] = run,
) -> Path | None:
    """Compile the shim into `out_dir`; None if it cannot be built.

    A custom image may have no compiler, and the name is only cosmetic, so the
    caller carries on without it.
    """
    try:
        out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        c_file = out_dir / "hostname_shim.c"
        c_file.write_text(source)
    except OSError:
        return None
    library = out_dir / "hostname_shim.so"
    code, _ = runner(
        ["cc", "-shared", "-fPIC", "-O2", "-o", str(library), str(c_file)],
        timeout=60,
    )
    if code != 0 or not library.exists():
        return None
    # A library that cannot load (noexec /tmp, wrong architecture) would make
    # every process under it print a preload warning.
    code, _ = runner(["env", f"LD_PRELOAD={library}", "true"], timeout=10)
    return library if code == 0 else None


def env_words(library: Path | None, name: str) -> str:
    """`env` arguments that give a command the sandbox's name; empty without a shim."""
    if library is None:
        return ""
    return f"{ENV_NAME}={shlex.quote(name)} LD_PRELOAD={shlex.quote(str(library))} "
