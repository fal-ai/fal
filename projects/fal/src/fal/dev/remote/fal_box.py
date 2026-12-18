"""fal-box: lets an agent on a sandbox control its own runner, and only that runner.

One file, a CLI and an MCP stdio server (`fal-box mcp`). Standard library only: it
runs on the box's plain python3, installed by box_app.py next to config.py and
signals.py. Nearly everything it changes is already on the box: the hold file, the
outputs folder, the runner's label. The one exception is `keepalive`, which calls
the platform with the runner's own credential (FAL_RUNNER_TOKEN, SERV-3913).

Contracts other work reads (SERV-3898 outputs, SERV-3900 names):
- Outputs: files published with `outputs publish` land in /work/outputs/<name>
  (saved with /work). Each publish appends one JSON line to
  /work/outputs/.events.jsonl: file, size, published_at, runner_id, runner_name.
  Names starting with "." are reserved.
- Name: /tmp/fal-box-name.json, {"name", "set_by": "agent", "set_at"}. Per runner:
  a new runner starts unnamed.

Keepalive (SERV-3913): `GET/PUT/DELETE {REST}/runners/self/lifecycle` with
`Authorization: Runner <FAL_RUNNER_TOKEN>`. Without the token the box falls back to
the local hold file and says so. The token is never printed or logged.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import math
import os
import re
import shutil
import socket
import stat
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, TextIO

if __package__:
    from fal.dev import config
    from fal.dev.remote import signals
else:  # installed as a plain script beside config.py and signals.py
    import config
    import signals

ENV_RUNNER_TOKEN = "FAL_RUNNER_TOKEN"
DEFAULT_REST_HOST = "rest.alpha.fal.ai"
# The platform enforces these (live flags); the box mirrors the defaults to cap a
# request early and to show them. A different platform value still wins on the wire.
KEEPALIVE_MAX_CALL_SECONDS = 2 * 3600
KEEPALIVE_MAX_TOTAL_SECONDS = 8 * 3600
KEEPALIVE_TIMEOUT_SECONDS = 10
# `status` also asks the platform, and the MCP server is single-threaded.
STATUS_TIMEOUT_SECONDS = 3
MAX_RESPONSE_BYTES = 65536
NO_TOKEN_REASON = (
    f"{ENV_RUNNER_TOKEN} is not set on this runner, so the platform keepalive is "
    "not available; using the local hold instead (`fal-box hold`), which only "
    "keeps this box's idle watchdog from stopping it"
)
UNITS = {"s": 1, "m": 60, "h": 3600}


class BoxError(Exception):
    """A request the box cannot do; the message says why and what to do instead."""


def parse_duration(text: str) -> float:
    """Seconds in `text`: a number of hours ("2", "1.5h"), or with s, m or h."""
    match = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([smh]?)\s*", str(text))
    if not match:
        raise BoxError(
            f"{text!r} is not a duration; use 2h, 90m, 30s or a number of hours"
        )
    seconds = float(match.group(1)) * UNITS[match.group(2) or "h"]
    if not math.isfinite(seconds) or not 0 < seconds <= config.MAX_HOLD_HOURS * 3600:
        raise BoxError(
            f"a hold is more than 0 and at most {config.MAX_HOLD_HOURS} hours; "
            f"got {text!r}"
        )
    return seconds


def rest_url(env: dict[str, str]) -> str:
    """The REST base URL, resolved like fal.flags.REST_URL (which this file cannot
    import): FAL_REST_HOST, else the gRPC host with its `api` label swapped."""
    host = env.get("FAL_REST_HOST")
    if not host:
        grpc = env.get("FAL_GRPC_HOST") or env.get("FAL_HOST") or ""
        labels = grpc.split(".")
        if "api" in labels:
            labels[labels.index("api")] = "rest"
        host = ".".join(labels) if grpc else None
    return f"https://{host or DEFAULT_REST_HOST}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: it would forward the Authorization header."""

    def redirect_request(self, *args, **kwargs):  # noqa: ARG002
        return None


def _http(
    method: str,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any] | None,
    timeout: float,
) -> tuple[int, Any]:
    """(status, parsed JSON or None). Any failure raises BoxError, without the
    request headers (the token) in its message."""
    data = None if body is None else json.dumps(body).encode()
    try:
        request = urllib.request.Request(url, data=data, method=method, headers=headers)
        opener = urllib.request.build_opener(_NoRedirect)
        try:
            with opener.open(request, timeout=timeout) as response:
                status, raw = response.status, response.read(MAX_RESPONSE_BYTES)
        except urllib.error.HTTPError as exc:
            status = exc.code
            try:
                raw = exc.read(MAX_RESPONSE_BYTES)
            except (OSError, http.client.HTTPException):
                raw = b""
    except urllib.error.URLError as exc:
        raise BoxError(
            f"cannot reach the fal platform ({exc.reason}); try again"
        ) from None
    except (OSError, http.client.HTTPException, ValueError):
        raise BoxError("cannot talk to the fal platform; try again") from None
    try:
        return status, json.loads(raw) if raw else None
    except ValueError:
        return status, None


def _detail(payload: Any) -> str:
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if not isinstance(detail, str):
        return ""
    return "".join(c for c in detail if c.isprintable())[:200]


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    # Keep the mode of a file that is already there (Claude's config is 0600).
    with contextlib.suppress(OSError):
        tmp.chmod(stat.S_IMODE(path.stat().st_mode))
    os.replace(tmp, path)


def _machine() -> dict[str, Any]:
    gpus, error = signals.gpus()
    cpus = signals._cpu_limit(signals.CGROUP)  # noqa: SLF001
    memory = signals._memory_limit(signals.CGROUP) or signals._meminfo()[1]  # noqa: SLF001
    return {
        # The platform's machine type name is not on the box; the limits are.
        "type": os.environ.get(config.ENV_MACHINE_TYPE),
        "cpus": signals.num(round(cpus, 2)) if cpus else os.cpu_count(),
        "memory_gib": round(memory / 2**30, 1) if memory else None,
        # An error is not "no GPU": unknown stays distinguishable from none.
        "gpus": None if error else [gpu["name"] for gpu in gpus],
        **({"gpu_error": error} if error else {}),
    }


def _hold_fields(payload: dict[str, Any]) -> dict[str, Any]:
    remaining = payload.get("hold_remaining_seconds")
    if isinstance(remaining, bool) or not isinstance(remaining, (int, float)):
        remaining = None
    by = payload.get("hold_set_by")
    return {
        "held": bool(remaining),
        "hold_remaining_seconds": remaining,
        "hold_set_by": by,
        "hold_set_at": payload.get("hold_set_at"),
        "by_agent": isinstance(by, str) and by.startswith("agent:"),
    }


def _hold_text(fields: dict[str, Any], with_caps: bool = True) -> str:
    caps = (
        f" (caps: {_ago(KEEPALIVE_MAX_CALL_SECONDS)} per call, "
        f"{_ago(KEEPALIVE_MAX_TOTAL_SECONDS)} from runner start)"
        if with_caps
        else ""
    )
    if not fields["held"]:
        return f"no platform hold{caps}"
    who = (
        "this runner's agent"
        if fields["by_agent"]
        else f"a person ({fields['hold_set_by'] or 'unknown'})"
    )
    return f"held for {_ago(fields['hold_remaining_seconds'])} more, set by {who}{caps}"


def _failure(code: int, method: str, payload: Any) -> str:
    """A plain-words reason for a non-200 answer from /runners/self/lifecycle."""
    detail = _detail(payload)
    extra = f" ({detail})" if detail else ""
    if code == 401:
        return (
            f"the platform rejected this runner's credential{extra}; keepalive is "
            "not available here, use `fal-box hold` instead"
        )
    if code == 404:
        return f"the platform no longer has this runner{extra}; nothing to keep alive"
    if code == 409 and method == "DELETE":
        return (
            "a person's hold is probably live on this runner (or it is stopping), "
            f"and an agent cannot release it; their hold wins{extra}. Ask them "
            "to release it"
        )
    if code == 409:
        return (
            f"the runner is stopping or has no job record, so it cannot be held{extra}"
        )
    if code == 422:
        return (
            "the platform refused this hold: it is over the per-call cap or would "
            f"end more than {_ago(KEEPALIVE_MAX_TOTAL_SECONDS)} after the runner "
            f"started{extra}. Stop renewing and ask a person to hold the runner"
        )
    if code == 503:
        return f"the platform cannot route this runner right now{extra}; retry shortly"
    return f"unexpected answer {code} from the platform{extra}"


class Box:
    """This runner's state files; paths and clock are parameters for tests."""

    def __init__(
        self,
        hold_file: str | Path = config.HOLD_FILE,
        idle_file: str | Path = config.IDLE_STATE_FILE,
        save_stamp: str | Path = config.SAVE_STAMP,
        work_pending: str | Path = config.WORK_PENDING_FILE,
        saves_blocked: str | Path = config.SAVES_BLOCKED_FILE,
        name_file: str | Path = config.RUNNER_NAME_FILE,
        outputs_dir: str | Path = config.OUTPUTS_DIR,
        clock: Callable[[], float] = time.time,
        hostname: Callable[[], str] = socket.gethostname,
        machine: Callable[[], dict[str, Any]] = _machine,
        env: dict[str, str] | None = None,
        http: Callable[..., tuple[int, Any]] = _http,
    ):
        self.hold_file = Path(hold_file)
        self.idle_file = Path(idle_file)
        self.save_stamp = Path(save_stamp)
        self.work_pending = Path(work_pending)
        self.saves_blocked = Path(saves_blocked)
        self.name_file = Path(name_file)
        self.outputs_dir = Path(outputs_dir)
        self.clock = clock
        self.hostname = hostname
        self.machine = machine
        self._env = env
        self._http = http

    # -- status ---------------------------------------------------------------

    def _hold_until(self) -> float | None:
        until = signals.hold_until(str(self.hold_file))
        return until if until and until > self.clock() else None

    def _idle(self, held: bool) -> dict[str, Any]:
        # A hold keeps the watchdog from stopping the box, whatever it reports.
        unknown = {"state": "held" if held else "unknown", "seconds_left": None}
        now = self.clock()
        try:
            state = json.loads(self.idle_file.read_text())
            written = self.idle_file.stat().st_mtime
            last_active = float(state["last_active"])
            idle_minutes = float(state["idle_minutes"])
            reasons = list(state.get("reasons") or [])
        except (OSError, ValueError, KeyError, TypeError):
            return {**unknown, "reasons": []}
        if now - written > config.IDLE_STATE_STALE_TICKS * (
            config.WATCHDOG_INTERVAL_SECONDS
        ):
            return {**unknown, "reasons": []}
        left = max(0.0, last_active + idle_minutes * 60 - now)
        if held:
            kind = "held"
        elif reasons:
            kind = "active"
        else:
            kind = "counting"
        return {
            "state": kind,
            "seconds_left": round(left),
            "idle_minutes": idle_minutes,
            "reasons": reasons,
        }

    def status(self) -> dict[str, Any]:
        now = self.clock()
        until = self._hold_until()
        try:
            saved_at: float | None = self.save_stamp.stat().st_mtime
        except OSError:
            saved_at = None
        return {
            "runner_id": self.hostname(),
            "name": self.name().get("name"),
            "machine": self.machine(),
            "idle": self._idle(until is not None),
            "hold": {
                "active": until is not None,
                "until": until,
                "seconds_left": round(until - now) if until else 0,
            },
            "platform_hold": self._platform_hold(),
            "work": {
                "saved_at": saved_at,
                "seconds_ago": None if saved_at is None else round(now - saved_at),
                "pending": self.work_pending.exists(),
                # The snapshot could not be restored: saves go to a side copy.
                "saves_blocked": self.saves_blocked.exists(),
            },
        }

    # -- hold -----------------------------------------------------------------

    def hold(self, seconds: float) -> dict[str, Any]:
        """Keep the box up for `seconds`; a longer hold already in place is kept."""
        until = self.clock() + seconds
        existing = self._hold_until()
        if existing and existing > until:
            return {"held": True, "until": existing, "kept_longer": True}
        _write_atomic(self.hold_file, f"{until}\n")
        return {"held": True, "until": until, "kept_longer": False}

    def release(self) -> dict[str, bool]:
        """Clear the hold so idle shutdown applies again."""
        was_set = self._hold_until() is not None
        with contextlib.suppress(FileNotFoundError):
            self.hold_file.unlink()
        return {"released": was_set}

    # -- platform keepalive ---------------------------------------------------

    @property
    def env(self) -> dict[str, str]:
        return os.environ if self._env is None else self._env  # type: ignore[return-value]

    def _token(self) -> str | None:
        return (self.env.get(ENV_RUNNER_TOKEN) or "").strip() or None

    def _lifecycle(
        self,
        method: str,
        body: dict[str, Any] | None = None,
        timeout: float = KEEPALIVE_TIMEOUT_SECONDS,
    ) -> tuple[int, Any]:
        headers = {
            "Authorization": f"Runner {self._token()}",
            "Accept": "application/json",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
        url = f"{rest_url(self.env)}/runners/self/lifecycle"
        return self._http(method, url, headers, body, timeout)

    def _platform_hold(self) -> dict[str, Any]:
        """The platform's hold for `status`; never raises, status must still work."""
        if not self._token():
            return {"available": False, "reason": f"{ENV_RUNNER_TOKEN} is not set"}
        try:
            code, payload = self._lifecycle("GET", timeout=STATUS_TIMEOUT_SECONDS)
        except Exception as exc:  # status must work whatever the platform does
            reason = str(exc) if isinstance(exc, BoxError) else "platform check failed"
            return {"available": False, "reason": reason}
        if code != 200 or not isinstance(payload, dict):
            return {"available": False, "reason": _failure(code, "GET", payload)}
        return {"available": True, **_hold_fields(payload)}

    def keepalive(
        self, seconds: float | None = None, release: bool = False
    ) -> dict[str, Any]:
        """Read (no arguments), extend (`seconds`) or drop (`release`) the platform
        hold on this runner; falls back to the local hold without a token."""
        if seconds is not None and release:
            raise BoxError("give a duration or --release, not both")
        if not self._token():
            return self._keepalive_local(seconds, release)
        if release:
            result = self._keepalive_result("DELETE", *self._lifecycle("DELETE"))
            # The idle watchdog reads only the local hold file: drop it too.
            self.release()
            return result
        if seconds is None:
            return self._keepalive_result("GET", *self._lifecycle("GET"))
        capped = seconds > KEEPALIVE_MAX_CALL_SECONDS
        asked = min(seconds, KEEPALIVE_MAX_CALL_SECONDS)
        # Whole seconds, rounded up: 0 < N is the platform's rule.
        body = {"hold_for_seconds": max(1, math.ceil(asked))}
        result = self._keepalive_result("PUT", *self._lifecycle("PUT", body))
        result["requested_seconds"] = body["hold_for_seconds"]
        result["capped"] = capped
        if capped:
            result["message"] = (
                f"capped at {_ago(KEEPALIVE_MAX_CALL_SECONDS)}: an agent can extend "
                "its runner by at most that per call (renew before it ends); "
                "for a longer hold ask a person.\n" + result["message"]
            )
        if result["held"] and result["by_agent"]:
            # The idle watchdog reads only the local hold file, so mirror the
            # platform hold there or it would still stop the box when idle.
            self.hold(min(result["hold_remaining_seconds"], asked))
        if result["left_unchanged"]:
            result["message"] += (
                "\nA person's hold is live and was left unchanged; renew after it ends."
            )
        return result

    def _keepalive_local(self, seconds: float | None, release: bool) -> dict[str, Any]:
        if release:
            done = self.release()
            text = "hold cleared" if done["released"] else "no hold was set"
            return {
                "source": "local",
                "reason": NO_TOKEN_REASON,
                "message": text,
                **done,
            }
        if seconds is None:
            until = self._hold_until()
            text = (
                f"local hold until {_clock_time(until)}"
                f" ({_ago(until - self.clock())} left)"
                if until
                else "no local hold"
            )
            return {
                "source": "local",
                "reason": NO_TOKEN_REASON,
                "held": until is not None,
                "until": until,
                "message": text,
            }
        done = self.hold(seconds)
        note = " (a longer hold was kept)" if done["kept_longer"] else ""
        return {
            "source": "local",
            "reason": NO_TOKEN_REASON,
            "message": f"held until {_clock_time(done['until'])}{note}",
            **done,
        }

    def _keepalive_result(self, method: str, code: int, payload: Any) -> dict[str, Any]:
        if code != 200 or not isinstance(payload, dict):
            raise BoxError(_failure(code, method, payload))
        fields = _hold_fields(payload)
        mine = fields["by_agent"]
        left_unchanged = bool(fields["held"] and not mine and method == "PUT")
        return {
            "source": "platform",
            **fields,
            "left_unchanged": left_unchanged,
            "caps": {
                "per_call_seconds": KEEPALIVE_MAX_CALL_SECONDS,
                "total_seconds_from_runner_start": KEEPALIVE_MAX_TOTAL_SECONDS,
            },
            "message": "platform hold released"
            if method == "DELETE"
            else _hold_text(fields),
        }

    # -- name -----------------------------------------------------------------

    def name(self, value: str | None = None) -> dict[str, Any]:
        """The runner's label; with `value`, set it ("" clears it)."""
        if value is None:
            try:
                saved = json.loads(self.name_file.read_text())
                return {
                    "name": saved["name"],
                    "set_by": saved.get("set_by"),
                    "set_at": saved.get("set_at"),
                }
            except (OSError, ValueError, KeyError, TypeError):
                return {"name": None}
        if value == "":
            with contextlib.suppress(FileNotFoundError):
                self.name_file.unlink()
            return {"name": None}
        if not config.RUNNER_NAME_PATTERN.fullmatch(value):
            raise BoxError(
                f"{value!r} is not a valid name: up to {config.RUNNER_NAME_MAX} "
                "letters, digits, '.', '_' or '-', starting with a letter or digit"
            )
        record = {"name": value, "set_by": "agent", "set_at": self.clock()}
        _write_atomic(self.name_file, json.dumps(record))
        return {"name": value}

    # -- outputs --------------------------------------------------------------

    def publish(
        self, path: str, name: str | None = None, force: bool = False
    ) -> dict[str, Any]:
        """Copy a file into the outputs folder (config.OUTPUTS_DIR)."""
        if self.work_pending.exists():
            raise BoxError(
                "/work is still being restored on this runner, and a file published "
                "now would be moved aside with the old /work; publish again once "
                "`fal-box status` no longer says /work is not restored"
            )
        src = Path(path)
        if not src.is_file():
            raise BoxError(f"{path} is not a file; publish one file at a time")
        label = name if name is not None else src.name
        if (
            not label
            or label.startswith(".")
            or "/" in label
            or "\\" in label
            or "\0" in label
        ):
            raise BoxError(
                f"{label!r} is not a usable output name: no folders, and it must "
                "not start with '.'; pass --name to choose one"
            )
        dest = self.outputs_dir / label
        with contextlib.suppress(OSError):
            if dest.exists() and os.path.samefile(src, dest):
                raise BoxError(f"{label} is already in the outputs folder")
        if dest.exists() and not force:
            raise BoxError(
                f"{label} is already in the outputs folder; pass --force to replace it"
            )
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        # Unique and dot-prefixed (reserved), so a leftover from a killed publish is
        # never written through by a later one.
        handle, tmp_name = tempfile.mkstemp(
            dir=self.outputs_dir, prefix=".publish-", suffix=".tmp"
        )
        tmp = Path(tmp_name)
        try:
            with os.fdopen(handle, "wb") as out, src.open("rb") as source:
                shutil.copyfileobj(source, out)
            shutil.copymode(src, tmp)  # mkstemp would leave it 0600
            size = tmp.stat().st_size
            if force:
                os.replace(tmp, dest)
            else:
                try:  # fails, instead of replacing, if another publish got there first
                    os.link(tmp, dest)
                except FileExistsError:
                    raise BoxError(
                        f"{label} is already in the outputs folder; "
                        "pass --force to replace it"
                    ) from None
        finally:
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()
        event = {
            "file": label,
            "size": size,
            "published_at": self.clock(),
            "runner_id": self.hostname(),
            "runner_name": self.name().get("name"),
        }
        # The file is published either way: a failed log line must not make the
        # caller retry into "already exists".
        with contextlib.suppress(OSError):
            with (self.outputs_dir / config.OUTPUTS_EVENTS_FILE).open("a") as events:
                events.write(json.dumps(event) + "\n")
        return {"path": str(dest), "size": size}


# -- CLI ----------------------------------------------------------------------


def _ago(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    if seconds < 60:
        return f"{int(seconds)}s"
    minutes = int(seconds // 60)
    if minutes < 60:
        return f"{minutes}m"
    return f"{minutes // 60}h{minutes % 60:02d}m"


def _clock_time(epoch: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(epoch))


def _status_text(status: dict[str, Any]) -> str:
    idle, hold, work = status["idle"], status["hold"], status["work"]
    machine = status["machine"]
    if machine.get("gpus") is None and machine.get("gpu_error"):
        gpus = f"unknown ({machine['gpu_error']})"
    else:
        gpus = ", ".join(machine.get("gpus") or []) or "none"
    lines = [
        f"runner:  {status['runner_id']}"
        + (f" ({status['name']})" if status["name"] else ""),
        f"machine: {machine.get('type') or 'unknown'}, "
        f"{machine.get('cpus') or 'unknown'} CPUs, "
        f"{machine.get('memory_gib') or 'unknown'} GiB, GPUs: {gpus}",
    ]
    if idle["seconds_left"] is None:
        state = "held" if idle["state"] == "held" else "unknown"
        lines.append(f"idle:    {state} (the idle watchdog has not reported)")
    elif idle["state"] == "unknown":
        lines.append("idle:    unknown (the idle watchdog has not reported)")
    else:
        why = f" ({', '.join(idle['reasons'])})" if idle["reasons"] else ""
        lines.append(
            f"idle:    {idle['state']}{why}, "
            f"stops in {_ago(idle['seconds_left'])} if idle"
        )
    lines.append(
        f"hold:    until {_clock_time(hold['until'])}"
        f" ({_ago(hold['seconds_left'])} left)"
        if hold["active"]
        else "hold:    none"
    )
    platform = status.get("platform_hold") or {}
    if platform.get("available"):
        lines.append("platform hold: " + _hold_text(platform, with_caps=False))
    elif platform.get("reason"):
        lines.append(f"platform hold: unknown ({platform['reason']})")
    if work["pending"]:
        lines.append("/work:   not restored on this runner yet")
    elif work["saved_at"] is None:
        lines.append("/work:   not saved yet")
    else:
        lines.append(f"/work:   last save started {_ago(work['seconds_ago'])} ago")
    if work["saves_blocked"]:
        lines.append(
            "/work:   saves are blocked: the snapshot could not be restored and is "
            "kept untouched. Ask the user to restore it by hand first; only then "
            "`sandbox-save --overwrite` replaces it"
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fal-box", description="Control this sandbox runner (and only it)."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    status = sub.add_parser("status", help="runner id, machine, idle time left, hold")
    status.add_argument("--json", action="store_true")
    hold = sub.add_parser("hold", help="keep this runner up past the idle timeout")
    hold.add_argument("duration", help="2h, 90m, 30s, or hours")
    sub.add_parser("release", help="clear the hold")
    name = sub.add_parser("name", help="show or set this runner's label")
    name.add_argument("name", nargs="?", help='the label; "" clears it')
    outputs = sub.add_parser("outputs", help="the outputs folder")
    out_sub = outputs.add_subparsers(dest="outputs_command", required=True)
    publish = out_sub.add_parser("publish", help=f"copy a file to {config.OUTPUTS_DIR}")
    publish.add_argument("path")
    publish.add_argument("--name", help="the name in the outputs folder")
    publish.add_argument("--force", action="store_true", help="replace an output")
    keepalive = sub.add_parser(
        "keepalive",
        help="platform keepalive: show it, extend it (at most 2h per call) or "
        "--release it",
    )
    keepalive.add_argument("duration", nargs="?", help="2h, 90m, 30s, or hours")
    keepalive.add_argument(
        "--release", action="store_true", help="drop the agent's own hold"
    )
    sub.add_parser("mcp", help="run as an MCP server over stdio")
    return parser


def main(
    argv: list[str] | None = None,
    box: Box | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    out = out or sys.stdout
    err = err or sys.stderr
    box = box or Box()
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit as exit_:
        return int(exit_.code or 0)
    try:
        if args.command == "status":
            status = box.status()
            print(
                json.dumps(status, indent=2) if args.json else _status_text(status),
                file=out,
            )
        elif args.command == "hold":
            result = box.hold(parse_duration(args.duration))
            note = " (a longer hold was kept)" if result["kept_longer"] else ""
            print(
                f"held until {_clock_time(result['until'])}{note}",
                file=out,
            )
        elif args.command == "release":
            result = box.release()
            print("hold cleared" if result["released"] else "no hold was set", file=out)
        elif args.command == "name":
            result = box.name(args.name)
            print(result["name"] or "(no name)", file=out)
        elif args.command == "outputs":
            result = box.publish(args.path, args.name, args.force)
            print(f"published {result['path']} ({result['size']} bytes)", file=out)
        elif args.command == "keepalive":
            seconds = parse_duration(args.duration) if args.duration else None
            result = box.keepalive(seconds, args.release)
            if result.get("reason"):
                print(f"fal-box: {result['reason']}", file=err)
            print(result["message"], file=out)
        elif args.command == "mcp":
            serve(box, sys.stdin, sys.stdout)
    except (BoxError, OSError) as error:
        print(f"fal-box: {error}", file=err)
        return 1
    return 0


# -- MCP ----------------------------------------------------------------------

PROTOCOL_VERSION = "2025-06-18"


def _schema(
    properties: dict[str, Any] | None = None, required: list[str] | None = None
):
    return {
        "type": "object",
        "properties": properties or {},
        "required": required or [],
        "additionalProperties": False,
    }


def _tools(box: Box) -> dict[str, tuple[str, dict[str, Any], Callable[[dict], Any]]]:
    def hold(a: dict) -> Any:
        return box.hold(parse_duration(a.get("duration", "")))

    def name(a: dict) -> Any:
        return box.name(a.get("name"))

    def publish(a: dict) -> Any:
        return box.publish(
            str(a.get("path", "")), a.get("name"), bool(a.get("force", False))
        )

    def keepalive(a: dict) -> Any:
        duration = a.get("duration")
        seconds = parse_duration(duration) if duration else None
        return box.keepalive(seconds, bool(a.get("release", False)))

    return {
        "box_status": (
            "This runner's id, name, machine, idle time left before the watchdog "
            "stops it, hold state and when /work was last saved.",
            _schema(),
            lambda a: box.status(),
        ),
        "box_hold": (
            "Keep this runner up past the idle timeout for a duration (2h, 90m, "
            f"or hours; at most {config.MAX_HOLD_HOURS}h). A longer hold already "
            "in place is kept. It stops the idle watchdog from starting a shutdown; "
            "one already under way is not cancelled. A held runner keeps billing "
            "until released, so hold only as long as the work needs.",
            _schema({"duration": {"type": "string"}}, ["duration"]),
            hold,
        ),
        "box_release": (
            "Clear this runner's hold so idle shutdown applies again.",
            _schema(),
            lambda a: box.release(),
        ),
        "box_name": (
            "Get this runner's display label, or set it (empty string clears). "
            "Use it to tell parallel runners apart.",
            _schema({"name": {"type": "string"}}),
            name,
        ),
        "box_outputs_publish": (
            f"Copy a file into {config.OUTPUTS_DIR}, the outputs folder, which is "
            "saved with /work.",
            _schema(
                {
                    "path": {"type": "string"},
                    "name": {"type": "string"},
                    "force": {"type": "boolean"},
                },
                ["path"],
            ),
            publish,
        ),
        "box_keepalive": (
            "Platform keepalive for this runner. With no arguments, show the hold "
            "remaining, who set it and the caps. With duration (2h, 90m), hold "
            "this runner for that long from now, at most "
            f"{_ago(KEEPALIVE_MAX_CALL_SECONDS)} per call and "
            f"{_ago(KEEPALIVE_MAX_TOTAL_SECONDS)} from runner start; renew while "
            "working. A person's live hold is left unchanged. With release=true, "
            "drop your own hold (refused while a person's hold is live). Without "
            f"{ENV_RUNNER_TOKEN} it falls back to the local box_hold.",
            _schema({"duration": {"type": "string"}, "release": {"type": "boolean"}}),
            keepalive,
        ),
    }


SUPPORTED_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")


def _handle(box: Box, message: dict[str, Any]) -> dict[str, Any] | None:
    method, ident = message.get("method"), message.get("id")
    if ident is None:  # a notification takes no reply
        return None

    def reply(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": ident, "result": result}

    def error(code: int, text: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": ident, "error": {"code": code, "message": text}}

    if method == "initialize":
        params = message.get("params")
        asked = params.get("protocolVersion") if isinstance(params, dict) else None
        return reply(
            {
                "protocolVersion": asked
                if asked in SUPPORTED_PROTOCOLS
                else PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": config.BOX_TOOL_MCP_NAME, "version": "0.1.0"},
            }
        )
    if method == "ping":
        return reply({})
    tools = _tools(box)
    if method == "tools/list":
        return reply(
            {
                "tools": [
                    {"name": n, "description": d, "inputSchema": s}
                    for n, (d, s, _) in tools.items()
                ]
            }
        )
    if method == "tools/call":
        params = message.get("params") or {}
        tool = tools.get(params.get("name"))
        if tool is None:
            return error(-32602, f"unknown tool {params.get('name')!r}")
        try:
            text, failed = json.dumps(tool[2](params.get("arguments") or {})), False
        except BoxError as exc:
            text, failed = str(exc), True
        except Exception as exc:  # a bug here must not end the agent's session
            text, failed = f"fal-box failed: {exc!r}", True
        return reply({"content": [{"type": "text", "text": text}], "isError": failed})
    return error(-32601, f"unknown method {method!r}")


def serve(box: Box, stdin: TextIO, stdout: TextIO) -> None:
    """Newline-delimited JSON-RPC: one request per line in, one reply per line out."""
    for line in stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
            if not isinstance(message, dict):
                raise ValueError("not an object")
        except ValueError:
            response: dict[str, Any] | None = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "parse error"},
            }
        else:
            try:
                response = _handle(box, message)
            except Exception as exc:  # a malformed request must not end the server
                response = {
                    "jsonrpc": "2.0",
                    "id": message.get("id"),
                    "error": {"code": -32603, "message": f"internal error: {exc!r}"},
                }
        if response is not None:
            stdout.write(json.dumps(response) + "\n")
            stdout.flush()


# -- registration -------------------------------------------------------------


def register_mcp(config_files: list[Path], command: str) -> list[str]:
    """Add fal-box to each agent's MCP config, keeping what is there.

    Returns a problem per file it left alone (unreadable JSON is never overwritten).
    The write is atomic but not locked: a Claude Code still running on the previous
    runner could rewrite the file at the same moment and drop this entry; the next
    runner start registers it again.
    """
    entry = {"type": "stdio", "command": command, "args": ["mcp"]}
    problems = []
    for path in config_files:
        try:
            try:
                data = json.loads(path.read_text())
            except FileNotFoundError:
                data = {}
            if not isinstance(data, dict) or not isinstance(
                data.get("mcpServers", {}), dict
            ):
                raise ValueError("unexpected layout")
            if data.get("mcpServers", {}).get(config.BOX_TOOL_MCP_NAME) == entry:
                continue
            data.setdefault("mcpServers", {})[config.BOX_TOOL_MCP_NAME] = entry
            _write_atomic(path, json.dumps(data, indent=2) + "\n")
        except (OSError, ValueError) as exc:
            problems.append(f"{path}: {exc}")
    return problems


if __name__ == "__main__":
    sys.exit(main())
