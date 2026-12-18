from __future__ import annotations

import enum
import sys
from typing import Callable, Optional

from fal.apps import _get_http_client
from fal.toolkit.file.providers.fal import (
    fal_v2_token_manager,
    fal_v3_token_manager,
)

DEFAULT_TIMEOUT = 300


class RestoreOutcome(str, enum.Enum):
    """How a runner came out of a `restore()` call."""

    SAVED = "resume"
    """This process saved the snapshot and kept running."""

    RESTORED = "restore"
    """This process is a new replica started from the snapshot."""

    SKIPPED = "skipped"
    """Nothing was saved or restored; this runner continues cold."""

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
    fal_client = sys.modules.get("fal_client")
    reset_client_state = getattr(fal_client, "_reset_sdk_state", None)
    if reset_client_state is not None:
        reset_client_state()


def _skip(reason: str) -> RestoreOutcome:
    print(f"fal.experimental.restore: skipped: {reason}", file=sys.stderr)
    return RestoreOutcome.SKIPPED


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

    Never raises: when there is no snapshot runtime (`fal run`, a local
    process), a snapshot already exists, or the runtime cannot take one
    within `timeout` seconds, this returns `RestoreOutcome.SKIPPED`, logs the
    reason to stderr, and the runner continues cold.
    """
    hook = _runtime_hook()
    if hook is None:
        return _skip("no snapshot runtime")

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
