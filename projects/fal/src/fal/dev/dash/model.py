"""Status model for a running dev box (`fal sandbox status`).

A status read costs one exec round trip: `remote/probe.py` runs on the box and
returns everything as one JSON document. Reading it never counts as activity for
the idle watchdog (see the probe).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from fal.dev import config
from fal.dev.box import Box, BoxState

# The sandbox warns when an idle box is this close to stopping itself.
IDLE_WARNING_SECONDS = 600

# Warnings the box writes when its idle watchdog cannot stop it.
WATCHDOG_OFF_PATTERNS = (
    "idle shutdown is off",
    "idle shutdown may not work",
    "idle shutdown failed",
)
# Control characters, including ESC: text from the box must not drive the terminal.
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def clean(value: Any) -> Any:
    """Box-originated JSON with control characters removed from every string."""
    if isinstance(value, str):
        return _CONTROL.sub("", value)
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {clean(k): clean(v) for k, v in value.items()}
    return value


def probe_command(box: Box, check_dirty: bool) -> list[str]:
    settings = {
        "workspace": f"{config.WORKSPACE_ROOT}/{box.name}",
        "check_dirty": check_dirty,
    }
    path = f"{config.PROBE_DIR}/probe.py"
    # A box deployed before the probe was installed has no probe.py: say so at
    # once instead of letting python3 fail and the read wait for the end marker.
    script = (
        f'test -f "$0" || {{ echo {config.PROBE_MISSING}; echo {config.PROBE_END}; '
        'exit 1; }; exec python3 "$0" "$1"'
    )
    return ["sh", "-c", script, path, json.dumps(settings)]


MISSING = object()
# The keys the view reads, and the keys it reads inside some of them.
PROBE_KEYS: dict[str, set[str]] = {
    "now": set(),
    "gpus": set(),
    "gpu_error": set(),
    "idle_state": set(),
    "admin_key_set": set(),
    "warnings": set(),
    "claude_running": set(),
    "activity": {
        "ssh_sessions",
        "gpu_busy",
        "hold_until",
        "held",
        "last_claude_activity",
    },
    "work": {"snapshot", "last_save", "lease", "dirty"},
}


def parse_probe(output: str) -> dict:
    """The probe's JSON document from exec output that may carry other lines."""
    if config.PROBE_MISSING in output:
        raise ValueError(
            "this sandbox predates the dashboard probe; redeploy with: fal sandbox "
            "update"
        )
    text = output.split(config.PROBE_END, 1)[0]
    lines = [line for line in text.splitlines() if line.startswith("{")]
    if not lines:
        raise ValueError(f"no status in the probe output: {text.strip()[-300:]!r}")
    probe = clean(json.loads(lines[-1]))
    if "probe_error" in probe:
        raise ValueError(f"the probe failed on the sandbox: {probe['probe_error']}")
    for key, subkeys in PROBE_KEYS.items():
        value = probe.get(key, MISSING)
        if value is MISSING or (subkeys and not subkeys <= value.keys()):
            raise ValueError(
                "the sandbox's probe is from another fal version; "
                "redeploy with: fal sandbox update"
            )
    return probe


@dataclass
class IdleView:
    watchdog: str  # on, off, unknown
    idle_minutes: int | None
    last_active: float | None  # box clock
    remaining_seconds: float | None
    active_now: list[str]
    reasons: list[str]


def idle_view(probe: dict, now: float) -> IdleView:
    """When the idle watchdog will stop the box, and why it is awake.

    `now` and every timestamp are on the box's clock. The watchdog keeps its
    last-activity time in memory and publishes it every tick; before its first
    tick there is nothing to show but the signals read live by the probe.
    """
    activity = probe["activity"]
    warnings = " ".join(probe["warnings"]).lower()
    if any(pattern in warnings for pattern in WATCHDOG_OFF_PATTERNS):
        watchdog = "off"
    elif probe["admin_key_set"]:
        watchdog = "on"
    else:
        watchdog = "unknown"

    active_now = []
    if activity["ssh_sessions"]:
        active_now.append(f"{activity['ssh_sessions']} SSH session(s)")
    if activity["gpu_busy"]:
        active_now.append("GPU busy")
    if activity["held"]:
        active_now.append("hold")

    published = probe["idle_state"] or {}
    last_active = published.get("last_active")
    idle_minutes = published.get("idle_minutes")
    remaining = None
    if idle_minutes and last_active is not None:
        remaining = max(0.0, idle_minutes * 60 - (now - last_active))
    return IdleView(
        watchdog,
        idle_minutes,
        last_active,
        remaining,
        active_now,
        published.get("reasons") or active_now,
    )


@dataclass(frozen=True)
class Cost:
    """What the box's current run has cost so far."""

    spent: float
    per_hour: float | None  # None until the platform has usage rows for the run


def fetch_cost(box: Box, runner_uptime: float) -> Cost | None:
    """The run's cost from the platform's Usage API; None if this login may not read it.

    Needs billing access (an ADMIN-scoped key), which the platform answers with
    401 or 403 otherwise. Usage is aggregated by the platform, so it can lag the
    box by a while.
    """
    from fal import flags

    started = datetime.now(timezone.utc) - timedelta(seconds=runner_uptime)
    response = httpx.get(
        f"{flags.PLATFORM_URL}/serverless/usage",
        params={
            "app": box.app,
            "start": started.isoformat(),
            "expand": "summary",
            "bound_to_timeframe": "false",
        },
        headers=box.auth_headers(),
        timeout=10,
    )
    if response.status_code in (401, 403):
        return None
    response.raise_for_status()
    rows = response.json()["summary"]
    # Surge and regular usage of the same machine type are separate rows.
    spent = sum(row["cost"] for row in rows)
    rates = [row["unit_price"] * 3600 for row in rows if not row["is_surge"]]
    return Cost(spent, rates[0] if rates else None)


@dataclass
class Snapshot:
    """One read of the box: runner state, one probe and the run's cost."""

    state: BoxState | None = None
    state_at: float | None = None  # local clock
    probe: dict | None = None
    probe_at: float | None = None  # local clock
    # The cost of cost_runner's run; None until the platform has answered.
    cost: Cost | None = None
    cost_runner: str | None = None
    cost_hidden: bool = False  # this login may not read usage
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def runner_id(self) -> str | None:
        """The runner to talk to, while one is up (running or being stopped)."""
        state = self.state
        if state and state.runner and state.code in ("running", "stopping"):
            return state.runner.runner_id
        return None


class Poller:
    """Reads a Snapshot of the box: `prime` is the one entry point."""

    def __init__(self, box: Box) -> None:
        self.box = box
        self.snapshot = Snapshot()
        self._polls = 0

    def update(self, errors: dict[str, str | None] | None = None, **changes) -> None:
        """Replace snapshot fields; a None in `errors` clears that source's error."""
        merged: dict[str, str | None] = {**self.snapshot.errors, **(errors or {})}
        self.snapshot = replace(
            self.snapshot,
            errors={source: text for source, text in merged.items() if text},
            **changes,
        )

    def poll_once(self) -> None:
        """Refresh the runner state and, while a runner is up, the probe."""
        now = time.time()
        try:
            self.update(state=self.box.state(), state_at=now, errors={"state": None})
        except Exception as exc:
            self.update(errors={"state": _short(exc)})
        # After the state, so a slow lookup never delays it.
        self.box.owner()
        runner_id = self.snapshot.runner_id
        if self.snapshot.cost_runner != runner_id:
            # Another runner (or none): the old run's cost is not this one's.
            self.update(
                cost=None,
                cost_runner=runner_id,
                cost_hidden=False,
                errors={"cost": None},
            )
        if not runner_id:
            if self.snapshot.probe is not None:
                # A stopped box has no live state; drop the last runner's.
                self.update(probe=None, probe_at=None)
            return
        try:
            self.update(
                probe=self.probe(runner_id),
                probe_at=time.time(),
                errors={"probe": None},
            )
        except Exception as exc:
            self.update(errors={"probe": _short(exc)})

    def probe(self, runner_id: str) -> dict:
        """One run of the box's probe, parsed."""
        # Walking /work for unsaved changes is the probe's only costly part;
        # do it every tenth refresh.
        check_dirty = self._polls % 10 == 0
        self._polls += 1
        _, output = self.box.run(
            runner_id,
            probe_command(self.box, check_dirty),
            timeout=30,
            until=config.PROBE_END.encode(),
        )
        probe = parse_probe(output)
        last = self.snapshot.probe
        if probe["work"]["dirty"] is None and last:
            # Keep the last answer between dirty checks.
            probe["work"]["dirty"] = last["work"]["dirty"]
        return probe

    def refresh_cost(self) -> None:
        """Update the run's cost; a failure keeps the last cost."""
        state, state_at = self.snapshot.state, self.snapshot.state_at
        runner_id = self.snapshot.runner_id
        if not (state and state.runner and state_at and runner_id):
            return
        uptime = state.runner.uptime.total_seconds() + (time.time() - state_at)
        try:
            cost = fetch_cost(self.box, uptime)
        except Exception as exc:
            reason = _short(exc)
            if self.box.host:
                reason += (
                    " (on another host, point FAL_PLATFORM_URL at its platform API)"
                )
            changes: dict[str, Any] = {"errors": {"cost": reason}}
        else:
            changes = {
                "cost": cost,
                "cost_hidden": cost is None,
                "errors": {"cost": None},
            }
        self.update(**changes)

    def prime(self) -> None:
        """Poll until the first probe: the first poll may only find the runner."""
        self.poll_once()
        if self.snapshot.probe is None:
            self.poll_once()
        self.refresh_cost()


def _short(exc: BaseException) -> str:
    text = str(exc) or exc.__class__.__name__
    return clean(" ".join(text.split())[:300])
