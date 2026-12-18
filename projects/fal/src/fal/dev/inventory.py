"""The dev boxes of an account: what `fal sandbox list` shows."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace

from fal.api.client import SyncServerlessClient
from fal.dev import config
from fal.dev.account import Account
from fal.dev.box import LIVE_STATES, Box, derive_state

# Boxes whose holds are read at once; each read is a command on the box.
HOLD_WORKERS = 8


@dataclass(frozen=True)
class BoxRow:
    name: str
    app: str
    # RUNNING, STARTING, STOPPING, FAILED, STOPPED, or UNKNOWN (runners unreadable)
    state: str
    machine_type: str | None
    uptime_seconds: float | None
    hold_until: float | None
    # False when the hold could not be read, so "no hold" is not certain.
    hold_known: bool
    # The box's own volume; boxes deployed with --team-data do not use it.
    volume: str

    def as_dict(self) -> dict:
        return asdict(self)


def _row(app, runners: list | None, live: str | None = None) -> BoxRow:
    name = config.box_name_of(app.alias) or app.alias
    if runners is None:
        state, runner = "UNKNOWN", None
    else:
        code, runner = derive_state(app, runners, live)
        state = code.upper()
    machine = runner.machine_type if runner else None
    if machine is None and app.machine_types:
        machine = app.machine_types[0]
    up = runner is not None and runner.state in LIVE_STATES
    return BoxRow(
        name=name,
        app=app.alias,
        state=state,
        machine_type=machine,
        uptime_seconds=runner.uptime.total_seconds()
        if runner is not None and up
        else None,
        hold_until=None,
        # Only a running box's hold is read; for the others, "no hold" is a guess.
        hold_known=state not in {"UNKNOWN", "RUNNING"},
        volume=config.volume_name(name, config.prefix_of(app.alias)),
    )


def _runners(client: SyncServerlessClient, app) -> list | None:
    """The app's runners; None when they could not be read."""
    # Only boxes that are armed or still have a runner can have one up.
    if not (app.min_concurrency or app.active_runners):
        return []
    try:
        return client.apps.runners(app.alias)
    except Exception:
        return None


def _hold(box: Box) -> tuple[float | None, bool]:
    """The hold's end and whether it could be read; best effort."""
    try:
        # The hold is read on the runner: never on an app that is not a box.
        box.ensure_sandbox()
        return box.hold_until(), True
    except Exception:
        return None, False


def list_boxes(
    client: SyncServerlessClient,
    account: Account,
    host: str | None,
    *,
    holds: bool = True,
) -> list[BoxRow]:
    """Every `sandbox-*` and older `devbox-*` app of the account, by name.

    One app listing for all boxes, then a runner lookup only for boxes that are
    up or starting, and, for running ones, a read of their hold.
    """
    apps = sorted(
        (a for a in client.apps.list() if config.box_name_of(a.alias) is not None),
        key=lambda a: a.alias,
    )
    rows: list[BoxRow] = []
    running = []
    for app in apps:
        runners = _runners(client, app)
        live = None
        if runners and not app.min_concurrency:
            name = config.box_name_of(app.alias) or app.alias
            live = Box(name, host=host, account=account, app=app.alias)._live_code(app)
        row = _row(app, runners, live)
        if row.state == "RUNNING" and app.min_concurrency:
            running.append(len(rows))
        rows.append(row)
    if holds and running:
        boxes = [
            Box(rows[i].name, host=host, account=account, app=rows[i].app)
            for i in running
        ]
        with ThreadPoolExecutor(max_workers=HOLD_WORKERS) as pool:
            for i, (until, known) in zip(running, pool.map(_hold, boxes)):
                rows[i] = replace(rows[i], hold_until=until, hold_known=known)
    return rows


def hold_left(row: BoxRow, now: float | None = None) -> float | None:
    """Seconds of hold left, None when there is no hold."""
    if row.hold_until is None:
        return None
    left = row.hold_until - (time.time() if now is None else now)
    return left if left > 0 else None
