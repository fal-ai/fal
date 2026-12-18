"""Show the sandbox's name, not the runner's UUID, as the machine in the Claude app.

Claude Code registers Remote Control under the hostname. A runner cannot change
its own (no CAP_SYS_ADMIN), so `claude` alone is started with a preloaded
`gethostname()` that answers with the sandbox name. The shim removes itself
from the environment on load, so claude's children see the real hostname.
"""

from __future__ import annotations

import shlex
import sys
from pathlib import Path
from typing import Callable

from fal.dev.remote.agent_login import run

ENV_NAME = "SANDBOX_HOSTNAME"
PROBE_NAME = "sandbox-shim-probe"


def _log(message: str) -> None:
    print(f"[sandbox] hostname shim: {message}", flush=True)


def build(
    source: str,
    out_dir: Path,
    runner: Callable[..., tuple[int, str]] = run,
    log: Callable[[str], None] = _log,
) -> Path | None:
    """Compile the shim into `out_dir`; None if it cannot be built.

    A custom image may have no compiler, and the name is only cosmetic, so the
    caller carries on without it. The reason is logged.
    """
    try:
        out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        c_file = out_dir / "hostname_shim.c"
        c_file.write_text(source)
    except OSError as exc:
        log(f"cannot write to {out_dir}: {exc}")
        return None
    library = out_dir / "hostname_shim.so"
    code, out = runner(
        ["cc", "-shared", "-fPIC", "-O2", "-o", str(library), str(c_file)],
        timeout=60,
    )
    if code != 0 or not library.exists():
        log(f"compile failed (exit {code}): {out.strip()[-300:]}")
        return None
    # ld.so exits 0 and only prints "cannot be preloaded" when it cannot load a
    # library (noexec mount, wrong architecture), so the exit code proves nothing:
    # ask a process under the shim for its hostname instead.
    code, out = runner(
        [
            "env",
            f"LD_PRELOAD={library}",
            f"{ENV_NAME}={PROBE_NAME}",
            sys.executable,
            "-c",
            "import socket; print(socket.gethostname())",
        ],
        timeout=10,
    )
    if out.strip() != PROBE_NAME:
        log(f"built but does not load (exit {code}): {out.strip()[-300:]}")
        return None
    return library


def env_words(library: Path | None, name: str) -> str:
    """`env` arguments that give a command the sandbox's name; empty without a shim."""
    if library is None:
        return ""
    return f"{ENV_NAME}={shlex.quote(name)} LD_PRELOAD={shlex.quote(str(library))} "
