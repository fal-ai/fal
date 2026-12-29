from __future__ import annotations

import enum
import subprocess
import sys
from typing import Callable, Optional, Tuple

from fal.apps import _get_http_client
from fal.toolkit.file.providers.fal import (
    fal_v2_token_manager,
    fal_v3_token_manager,
)

DEFAULT_TIMEOUT = 300
SAVE_MEMORY_OVERHEAD = 1.01


class RestoreOutcome(str, enum.Enum):
    """How a runner came out of a `restore()` call."""

    SAVED = "resume"
    """This process saved the snapshot and kept running."""

    RESTORED = "restore"
    """This process is a new replica started from the snapshot."""

    SKIPPED = "skipped"
    """Nothing was saved or restored; this runner continues cold."""

    @property
    def reason(self) -> Optional[str]:
        """Why the latest `restore()` call was skipped; None for other outcomes."""
        return self.__dict__.get("_reason")

    def __str__(self) -> str:
        return self.value


def _runtime_hook() -> Optional[Callable[[int], str]]:
    # The runner exposes the hook on its own module, which runs as __main__.
    main = sys.modules.get("__main__")
    hook = getattr(main, "checkpoint", None)
    return hook if callable(hook) else None


def _reset_sdk_state() -> None:
    """Drop SDK state that is tied to the process that saved the snapshot."""
    # Direct references: on a runner the SDK is shipped inside the pickled
    # app, so its modules may not be registered in `sys.modules`.
    _get_http_client.cache_clear()
    fal_v2_token_manager.invalidate()
    fal_v3_token_manager.invalidate()


def _gpu_and_free_memory() -> Optional[Tuple[float, float]]:
    """GPU memory in use and available RAM, in GiB, or None if either is unknown."""
    try:
        used = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.split()
        with open("/proc/meminfo") as meminfo:
            fields = dict(line.split(":", 1) for line in meminfo)
        available_kib = int(fields["MemAvailable"].split()[0])
        return sum(map(int, used)) / 1024, available_kib / 1024**2
    except (OSError, subprocess.SubprocessError, ValueError, LookupError):
        return None


def _skip(reason: str) -> RestoreOutcome:
    print(f"fal.experimental.restore: skipped: {reason}", file=sys.stderr)
    # Stored on the member so that `is` and `==` checks on the outcome hold.
    outcome = RestoreOutcome.SKIPPED
    outcome.__dict__["_reason"] = reason
    return outcome


def restore(*, timeout: int = DEFAULT_TIMEOUT) -> RestoreOutcome:
    """Snapshot this runner so later runners of the same revision restore from it.

    Import it by name at module level (`from fal.experimental import
    restore`); referring to `fal.experimental` inside an app method ships the
    whole SDK with the app.

    Call it from `setup()` once the state worth keeping is built. Code after
    the call runs in every runner, including restored ones, which start with
    the saving runner's random state, clocks and open connections. Reseed
    from fresh entropy and reopen connections there; doing so on every
    outcome is simplest.

    Snapshots are kept per app revision, region and CPU model, so a runner
    elsewhere boots cold and saves its own. Raise `timeout` for snapshots of
    many GPUs or very large memory.

    Saving copies GPU memory into RAM, so release what can be rebuilt (a KV
    cache, for example) before the call.

    Never raises: when there is no snapshot runtime (`fal run`, a local
    process), a snapshot already exists, GPU memory in use does not fit in
    the available RAM, or the runtime cannot take a snapshot within
    `timeout` seconds, this returns `RestoreOutcome.SKIPPED`, logs the reason
    to stderr, and the runner continues cold. The same text is on the
    returned outcome's `reason`.
    """
    hook = _runtime_hook()
    if hook is None:
        return _skip("no snapshot runtime")

    # A save that runs out of RAM kills the runner instead of returning.
    memory = _gpu_and_free_memory()
    if memory is not None:
        needed, available = memory[0] * SAVE_MEMORY_OVERHEAD, memory[1]
        if needed > available:
            return _skip(
                f"saving GPU memory needs {needed:.1f} GiB of RAM but only "
                f"{available:.1f} GiB is available; free GPU memory before "
                "calling restore() or use a machine with more RAM"
            )

    try:
        reply = hook(timeout)
    except Exception as error:
        return _skip(repr(error))

    try:
        outcome = RestoreOutcome(reply)
    except ValueError:
        return _skip(f"unexpected runtime reply {reply!r}")

    if outcome is RestoreOutcome.SKIPPED:
        return _skip("a snapshot already exists")
    if outcome is RestoreOutcome.RESTORED:
        _reset_sdk_state()
    print(f"fal.experimental.restore: {outcome}", file=sys.stderr)
    return outcome
