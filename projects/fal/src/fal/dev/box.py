"""A personal, persistent dev box: a private fal app kept at one runner while in use.

`fal sandbox update` deploys remote/box_app.py as `sandbox-<name>`; `up` and `down`
scale it between one runner and none. Its files live on /data, so they survive
restarts: the box's own team-owned volume (named like the app) mounted at /data, or
with --team-data the team-shared /data.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import posixpath
import shlex
import shutil
import socket
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Callable, Iterator

import grpc
import httpx

from fal.api.client import SyncServerlessClient
from fal.cli.runners import recent_logs, shell_session
from fal.dev import config, state
from fal.dev.account import Account
from fal.dev.errors import EXIT_NO_BOX, EXIT_TIMEOUT, EXIT_USAGE, DevError
from fal.dev.transport import CONNECT_TIMEOUT, host_of, retry_connect
from fal.sdk import AliasInfo, RunnerInfo, RunnerState

if TYPE_CHECKING:
    from fal.dev.steps import Steps

REMOTE = Path(__file__).parent / "remote"
BOX_APP = REMOTE / "box_app.py"
LIVE_STATES = {RunnerState.RUNNING, RunnerState.IDLE}
# Runner states that will not come back; anything else may still bill.
FINAL_STATES = {RunnerState.DEAD, RunnerState.TERMINATED, RunnerState.TERMINATING}
# A runner in these may still be running its final save of /work.
SAVING_STATES = {RunnerState.DRAINING, RunnerState.TERMINATING}
STOPPING_STATES = {RunnerState.DRAINING}
POLL_SECONDS = 10
SSH_READY_MARKER = b"__devbox_sshd_ready__\n"
# Pythons the default image's torch pin has wheels for.
SUPPORTED_PYTHON = ((3, 10), (3, 13))
# `--agent-dockerfile default` drops a remembered custom image.
DEFAULT_IMAGE = "default"
# Commands on the runner that take longer than this are given up on.
RUN_TIMEOUT_SECONDS = 60
SAVE_TIMEOUT_SECONDS = 1800
# Credentials are rebuilt this often; building them can cost an API call.
AUTH_TTL_SECONDS = 300
# A failed owner lookup (for display) is tried again after this long.
OWNER_RETRY_SECONDS = 30


def local_python() -> tuple[int, int]:
    """The Python the sandbox is built for: the one running fal."""
    return sys.version_info[0], sys.version_info[1]


def is_network_error(exc: BaseException) -> bool:
    """A failure to reach fal at all. Only for idempotent reads, like polling."""
    if isinstance(exc, grpc.RpcError):
        code = getattr(exc, "code", None)
        return callable(code) and code() in (
            grpc.StatusCode.UNAVAILABLE,
            grpc.StatusCode.DEADLINE_EXCEEDED,
        )
    return isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
            ConnectionError,
            TimeoutError,
            socket.gaierror,
        ),
    )


# What ssh-proxy tells an editor while a stopped box wakes (a cold start is ~4 min).
COLD_START_MINUTES = 4


def log(message: str) -> None:
    # stderr: under ssh-proxy, stdout is the SSH connection.
    print(message, file=sys.stderr, flush=True)


def fal_spec(version: str) -> str:
    """The fal requirement for the box image: this release, or the latest one."""
    from packaging.version import InvalidVersion, Version

    try:
        parsed = Version(version)
    except InvalidVersion:
        return "fal"
    # A development build is not on PyPI; the box's fal code ships with the app anyway.
    if parsed.is_devrelease or parsed.is_prerelease or parsed.local:
        return "fal"
    return f"fal=={parsed}"


@contextlib.contextmanager
def _environ(values: dict[str, str]) -> Iterator[None]:
    saved = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _is_windows() -> bool:
    return os.name == "nt"


def _remembered_int(remembered: dict, key: str, default: int) -> int:
    value = remembered.get(key)
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return default


def check_classic_env(
    box_name: str,
    secrets: list[str] | None,
    set_env: dict[str, str] | None,
) -> dict[str, str]:
    """Check new settings and return the paths reserved by this sandbox."""
    paths = config.classic_paths(box_name)
    for name in paths:
        if name in (secrets or []) or name in (set_env or {}):
            raise DevError(
                f"{name} is set by the sandbox. Choose a different name.",
                code=EXIT_USAGE,
            )
    return paths


def merge_user_env(
    remembered: dict,
    secrets: list[str] | None = None,
    set_env: dict[str, str] | None = None,
    unset_secrets: list[str] | None = None,
    unset_env: list[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """The box's secret names and variables: those remembered, plus --secret and
    --set-env, minus --unset-secret and --unset-env."""
    names = remembered.get("secrets")
    env = remembered.get("env")
    kept = [n for n in names if isinstance(n, str)] if isinstance(names, list) else []
    values = (
        {k: v for k, v in env.items() if isinstance(k, str) and isinstance(v, str)}
        if isinstance(env, dict)
        else {}
    )
    names = list(dict.fromkeys([*kept, *(secrets or [])]))
    names = [n for n in names if n not in (unset_secrets or [])]
    values = {**values, **(set_env or {})}
    values = {k: v for k, v in values.items() if k not in (unset_env or [])}
    # Saved names bypass the CLI parser and can reach errors and deploy summaries.
    try:
        for name in names:
            config.check_env_name(name, "secret name")
        for name in values:
            config.check_env_name(name, "variable name")
    except ValueError as exc:
        raise DevError(str(exc)) from None
    clash = sorted(set(names) & set(values))
    if clash:
        raise DevError(
            f"{', '.join(clash)} is both a secret and an environment variable; "
            "keep one (--unset-secret or --unset-env removes the other)"
        )
    return names, values


def newest_first(runners: list[RunnerInfo]) -> list[RunnerInfo]:
    return sorted(runners, key=lambda r: r.uptime.total_seconds())


# Appends each public key argument ($@) to root's authorized_keys unless present.
# Never fails: a key that cannot be written must not stop sshd from starting.
AUTHORIZE_KEYS = (
    "{ mkdir -p /root/.ssh && chmod 700 /root/.ssh && "
    "touch /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys && "
    # A hand-edited file may lack its final newline, which would glue two keys.
    '{ [ -n "$(tail -c1 /root/.ssh/authorized_keys)" ] '
    "&& echo >> /root/.ssh/authorized_keys; true; } && "
    'for k in "$@"; do grep -qxF "$k" /root/.ssh/authorized_keys '
    "|| printf '%s\\n' \"$k\" >> /root/.ssh/authorized_keys; done; true; }"
)
MAX_PUBLIC_KEYS = 10


def local_public_keys() -> list[str]:
    """The public keys of ~/.ssh/id_*.pub (not certificates), at most a few."""
    keys = []
    for path in sorted((Path.home() / ".ssh").glob("id_*.pub")):
        if path.name.endswith("-cert.pub"):
            continue
        try:
            lines = path.read_text().splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        keys += [
            line.strip()
            for line in lines
            if line.startswith(("ssh-", "ecdsa-", "sk-")) and "\0" not in line
        ]
    return keys[:MAX_PUBLIC_KEYS]


def newest_live(runners: list[RunnerInfo]) -> list[RunnerInfo]:
    """Ready runners, newest first."""
    return newest_first([r for r in runners if r.state in LIVE_STATES])


class _HoldUntilMarker:
    """Output stream that drops everything up to and including the SSH marker."""

    def __init__(self, out: BinaryIO) -> None:
        self.out = out
        self.seen = b""
        self.ready = False

    def write(self, data: bytes) -> None:
        if self.ready:
            self.out.write(data)
            return
        self.seen += data
        if SSH_READY_MARKER in self.seen:
            self.ready = True
            rest = self.seen.split(SSH_READY_MARKER, 1)[1]
            if rest:
                self.out.write(rest)

    def flush(self) -> None:
        self.out.flush()


def live_code(app: AliasInfo | None) -> str:
    """A box with a live runner is stopping once it is no longer armed."""
    return "running" if app and app.min_concurrency else "stopping"


def derive_state(
    app: AliasInfo | None, runners: list[RunnerInfo], live: str | None = None
) -> tuple[str, RunnerInfo | None]:
    """The box's state code and its newest runner that is up or on its way.

    One rule for `Box.state()` and `fal sandbox list`, so they cannot disagree.
    `live` is the code for a box with a live runner (default: `live_code(app)`).
    """
    if app is None:
        return "stopped", None  # never deployed: no runners
    up = newest_live(runners)
    if up:
        return (live or live_code(app)), up[0]
    pending = newest_first([r for r in runners if r.state not in FINAL_STATES])
    if not pending:
        return "stopped", None
    states = {r.state for r in pending}
    if RunnerState.CRASH_BACKOFF in states:
        return "failed", pending[0]
    if states <= STOPPING_STATES:
        return "stopping", pending[0]
    return "starting", pending[0]


@dataclass(frozen=True)
class BoxState:
    """What the platform says about the box (not the box itself)."""

    # running, stopping (being shut down), starting, stopped or failed (to start)
    code: str
    app: AliasInfo | None
    # The newest runner that is up or on its way, if any.
    runner: RunnerInfo | None

    @property
    def machine_type(self) -> str | None:
        if self.runner:
            return self.runner.machine_type
        return (
            self.app.machine_types[0] if self.app and self.app.machine_types else None
        )


class Box:
    def __init__(
        self,
        name: str,
        *,
        host: str | None = None,
        account: Account,
        app: str | None = None,
    ) -> None:
        self.name = name
        self._app = app
        self.host = host
        self.account = account
        self.client = SyncServerlessClient(host=host, team=account.fal_team)
        self.start_cancelled: bool | None = None
        # Whether the last `start` found a runner already up; None before any start.
        self.was_live: bool | None = None
        # `fal sandbox up` sets this to show its steps: messages and deploy logs then
        # go to it instead of stderr.
        self.progress: Steps | None = None
        self.volume_created = False
        # Readiness polls that could not connect, and the last such error.
        self.poll_failures = 0
        self.poll_error: BaseException | None = None
        self._stub = None
        self._auth: dict[str, str] = {}
        self._auth_at = 0.0
        self._identity: str | None = None
        self._owner: str | None = None
        self._owner_read = False
        self._owner_retry_at = 0.0

    @property
    def app(self) -> str:
        if self._app is None:
            self._app = config.app_name(self.name)
        return self._app

    @app.setter
    def app(self, value: str) -> None:
        self._app = value

    @property
    def volume(self) -> str:
        """The box's own /data volume, named like its app."""
        return config.volume_name(self.name)

    @property
    def work_volume(self) -> str:
        """The /work volume of a persistent project box."""
        return config.work_volume_name(self.name)

    def _say(self, message: str) -> None:
        if self.progress is not None:
            self.progress.say(message)
        else:
            log(message)

    def _begin(self, key: str, detail: str = "") -> None:
        if self.progress is not None:
            self.progress.begin(key, detail)

    def _finish(self, key: str, detail: str | None = None) -> None:
        if self.progress is not None:
            self.progress.finish(key, detail)

    def _deploy_handlers(self) -> dict:
        """Result handlers that turn the deploy's logs into step changes."""
        progress = self.progress
        if progress is None:
            return {}
        steps: Steps = progress
        from fal.api.api import ResultHandler

        class Build(ResultHandler):
            def on_log(self, entry) -> None:
                steps.begin("build")
                steps.capture(entry.message)

        class Register(ResultHandler):
            def __call__(self, partial_result) -> None:
                # The build is over once the platform starts registering.
                steps.finish("build")
                steps.begin("deploy")
                super().__call__(partial_result)

            def on_log(self, entry) -> None:
                steps.capture(entry.message)

        return {"build_result_handler": Build(), "result_handler": Register()}

    def auth_headers(self) -> dict[str, str]:
        """Headers that sign calls to the platform as you, rebuilt now and then."""
        from fal.sdk import get_credentials

        if time.time() - self._auth_at > AUTH_TTL_SECONDS:
            self._auth = get_credentials(team=self.account.fal_team).to_headers()
            self._auth_at = time.time()
        return self._auth

    def runners(self, since: datetime | None = None) -> list[RunnerInfo]:
        return self.client.apps.runners(self.app, since=since)

    def poll_runners(self, attempts: int = 3) -> list[RunnerInfo]:
        """List runners, retrying briefly so one network blip does not abort a start."""
        for _ in range(attempts - 1):
            try:
                return self.runners()
            except Exception:
                time.sleep(POLL_SECONDS)
        return self.runners()

    def app_info(self) -> AliasInfo | None:
        apps = self.client.apps.list(filter=self.app)
        return next((a for a in apps if a.alias == self.app), None)

    def owner_identity(self) -> str:
        """Who you are, as stamped on boxes you deploy."""
        from fal.dev.guard import identity

        if self._identity is None:
            self._identity = identity()
        return self._identity

    def is_sandbox(self) -> bool | None:
        """Whether the server tagged the app a sandbox; None if it cannot tell.

        The server assigns the tag to private apps that request the sandbox type;
        it marks the app, not whether scheduling protection is on right now.
        """
        if not self.account.team:
            return None
        rest = self.client._create_rest_client()
        try:
            response = httpx.get(
                f"{rest.base_url}/tags/assignments/",
                params={"entity_type": "app", "entity_id": self.app},
                headers=rest.get_headers(),
                timeout=5,
                verify=rest.verify_ssl,
            )
            if response.status_code != 200:
                return None
            tags = response.json()
        except (ValueError, httpx.HTTPError):
            return None
        if not isinstance(tags, list):
            return None
        return any(
            isinstance(tag, dict) and tag.get("name") == config.SANDBOX_TAG
            for tag in tags
        )

    def _stored_annotations(
        self, attempts: int = 3, *, what: str = "the deployment metadata"
    ) -> dict | None:
        """The live app's deployment annotations; None if the app is not there.

        Read from the app's metadata over REST, so any machine sees it. Raises
        DevError when the lookup fails: a guard that cannot look must not pass.
        `what` names the thing being read, for the error message.
        """
        import openapi_fal_rest.api.applications.app_metadata as app_metadata

        namespace = self.account.team
        if not namespace:
            return None
        for attempt in range(attempts):
            try:
                response = app_metadata.sync_detailed(
                    app_user_id=namespace,
                    app_alias_or_id=self.app,
                    client=self.client._create_rest_client(),
                )
                break
            except Exception as exc:
                if attempt == attempts - 1:
                    raise DevError(
                        f"could not read {what} of {self.app}: {exc}"
                    ) from exc
                time.sleep(2)
        if response.status_code == 404:
            return None
        if response.status_code != 200 or response.parsed is None:
            raise DevError(
                f"could not read {what} of {self.app} "
                f"(HTTP {int(response.status_code)})"
            )
        return response.parsed.additional_properties.get("annotations") or {}

    def stored_owner(self, attempts: int = 3) -> str | None:
        """The owner stamped on the box's current deployment; None if there is none."""
        from fal.dev.guard import clean

        annotations = self._stored_annotations(attempts, what="the owner")
        owner = annotations.get(config.OWNER_ANNOTATION) if annotations else None
        return (clean(owner) or None) if owner else None

    def stored_kind(self) -> str | None:
        """`project` for a project sandbox, read from the live app; else None."""
        annotations = self._stored_annotations()
        kind = annotations.get(config.KIND_ANNOTATION) if annotations else None
        return kind if isinstance(kind, str) else None

    def check_is_sandbox(self, owner: str | None) -> None:
        """Refuse a `sandbox-<name>` app with no owner stamp: not one of ours.

        The prefix is one a team may use for an app of its own, and every box
        deployed under it carries the stamp. `owner` is what `stored_owner` read.
        """
        if owner:
            return
        if config.box_name_of(self.app) is None:
            return
        if self.app_info() is None:
            return
        if not self.account.team:
            # Annotations are read per account name; without one the owner stamp
            # cannot be checked, and an unchecked app may be a team's own.
            raise DevError(
                f"cannot confirm that {self.app} is a sandbox: the account has no "
                "name, so its owner stamp cannot be read",
                title="could not verify the sandbox",
                fixes=[
                    (
                        "fal auth login",
                        "use a user login, or a key allowed to read its account",
                    )
                ],
                code=EXIT_USAGE,
            )
        raise DevError(
            f"{self.app} is an app that `fal sandbox` did not deploy",
            title="not a sandbox",
            fixes=[("--name <other>", "pick another sandbox name")],
            code=EXIT_USAGE,
        )

    def ensure_sandbox(self, fresh: bool = False) -> None:
        """`check_is_sandbox` before acting on the app, remembered once it passed.

        Every command that scales, stops or runs code on the app goes through
        here, so a team's own `sandbox-<name>` app is never touched. `fresh`
        ignores the remembered pass and asks the live app: for a command that
        destroys it, since an alias can be deleted and reused after the pass.
        """
        if config.box_name_of(self.app) is None:
            return
        # Remembered per account: another team may own an app of the same name.
        stamp = f"{self.account.team}/{self.app}"
        if (
            self.account.team
            and not fresh
            and state.load_box(self.app, self.host).get("stamped") == stamp
        ):
            return
        owner = self.stored_owner()
        self.check_is_sandbox(owner)
        if owner:
            with contextlib.suppress(OSError):
                state.update_box(self.app, self.host, stamped=stamp)

    @property
    def known_owner(self) -> str | None:
        """The owner if `owner()` already read it; never touches the network."""
        return self._owner

    def owner(self) -> str | None:
        """The stored owner for display, read once per session; None if unknown."""
        if not self._owner_read:
            if time.time() < self._owner_retry_at:
                return None
            try:
                self._owner = self.stored_owner(attempts=1)
            except Exception:
                # Not remembered, but not retried on every poll either.
                self._owner_retry_at = time.time() + OWNER_RETRY_SECONDS
                return None
            self._owner_read = True
        return self._owner

    def armed(self) -> bool:
        info = self.app_info()
        return bool(info and info.min_concurrency)

    def state(self) -> BoxState:
        app = self.app_info()
        if app is None:
            return BoxState("stopped", None, None)
        code, runner = derive_state(app, self.runners(), live_code(app))
        return BoxState(code, app, runner)

    def require_runner(self) -> str:
        """The live runner's id."""
        runners = self.runners()
        live = newest_live(runners)
        if not live:
            if any(r.state not in FINAL_STATES for r in runners):
                raise DevError(
                    f"the sandbox is starting, not ready yet: {self.app}",
                    title="the sandbox is not ready",
                    fixes=[("fal sandbox status", "see how far it is")],
                    code=EXIT_NO_BOX,
                )
            raise DevError(
                f"sandbox {self.name} is stopped",
                title="the sandbox is stopped",
                fixes=[(f"fal sandbox up --name {self.name}", "start it")],
                code=EXIT_NO_BOX,
            )
        if not self.armed():
            raise DevError(
                f"sandbox {self.name} is shutting down",
                title="the sandbox is shutting down",
                fixes=[(f"fal sandbox up --name {self.name}", "start it again")],
                code=EXIT_NO_BOX,
            )
        return live[0].runner_id

    def run(
        self,
        runner_id: str,
        command: list[str],
        *,
        timeout: float = RUN_TIMEOUT_SECONDS,
        until: bytes | None = None,
    ) -> tuple[int, str]:
        """Run a command on the runner; its exit code and combined output.

        With `until`, output is read up to that marker rather than up to the exit
        code, which can arrive before the last of the output; the exit code is
        then not meaningful. A command still running after `timeout` seconds is
        given up on.
        """
        out = io.BytesIO()
        for retry in (True, False):
            out.seek(0)
            out.truncate()
            if self._stub is None:
                self._stub = self.client._create_host()._connection.stub
            try:
                code = shell_session(
                    self.client,
                    runner_id,
                    command,
                    interactive=False,
                    remote_tty=False,
                    console=None,
                    stdout=out,
                    stderr=out,
                    timeout=timeout,
                    until=until,
                    stub=self._stub,
                )
                break
            except Exception as exc:
                self._stub = None
                # The cached channel carries the access token it was built with.
                expired = (
                    isinstance(exc, grpc.RpcError)
                    and exc.code() == grpc.StatusCode.UNAUTHENTICATED
                )
                if not (expired and retry):
                    reason = exc.details() if isinstance(exc, grpc.RpcError) else exc
                    raise DevError(
                        f"could not run a command on the sandbox: {reason}"
                    ) from exc
        return code, out.getvalue().decode(errors="replace")

    def logs(self, runner_id: str, count: int, since: datetime) -> list[dict]:
        """The newest `count` log lines of a runner since `since`, oldest first."""
        return recent_logs(self.client, runner_id, since, count)

    def scale(self, min_concurrency: int, machine_type: str | None = None) -> None:
        self.client.apps.scale(
            self.app,
            min_concurrency=min_concurrency,
            machine_types=[machine_type] if machine_type else None,
        )

    def stop(self) -> bool:
        """Scale to zero and stop every runner. True once none are left running."""
        self.scale(0)
        for runner in self.runners():
            if runner.state not in FINAL_STATES:
                # Best effort: a runner still starting may refuse; scale 0 releases it.
                with contextlib.suppress(Exception):
                    self.client.runners.stop(runner.runner_id)
        for _ in range(6):
            if all(r.state in FINAL_STATES for r in self.runners()):
                return True
            time.sleep(POLL_SECONDS)
        return False

    def wait_until_stopped(self, timeout: int) -> bool:
        """Wait, without stopping anything, until no runner is left; True if so."""
        deadline = time.time() + timeout
        while any(r.state not in FINAL_STATES for r in self.runners()):
            if time.time() > deadline:
                return False
            log("waiting for the last runner to finish saving ...")
            time.sleep(POLL_SECONDS)
        return True

    def save_work(self) -> str | None:
        """Save /work on a running box; raise, leaving the box up, if that fails.

        Returns the save script's one-line report, None when no runner is up.
        During a restart the newest runner may not have /work yet; the save then
        runs on the older one that still has it.
        """
        live = newest_live(self.runners())
        if not live:
            return None
        log(f"saving {config.LOCAL_WORK} ...")
        guidance = (
            "the sandbox is still running and the save may still be in progress. "
            "Retry, "
            "or to stop anyway and lose changes since the last save, add --no-save"
        )
        output = ""
        for runner in live:
            try:
                code, output = self.run(
                    runner.runner_id,
                    [config.SAVE_COMMAND, "--final"],
                    timeout=SAVE_TIMEOUT_SECONDS,
                )
            except DevError as exc:
                raise DevError(
                    f"could not save {config.LOCAL_WORK} ({exc}); {guidance}"
                ) from exc
            output = " ".join(output.split())
            if code == config.SAVE_PENDING_EXIT:
                continue
            if code != 0:
                raise DevError(
                    f"could not save {config.LOCAL_WORK} "
                    f"({output or f'exit {code}'}); {guidance}"
                )
            break
        else:
            if any(r.state in SAVING_STATES for r in self.runners()):
                raise DevError(
                    f"an older runner is still saving {config.LOCAL_WORK} while it "
                    "stops; rerun in a minute, or to stop anyway, add --no-save"
                )
            output = f"nothing to save: no runner has restored {config.LOCAL_WORK} yet"
        log(output)
        return output

    def check_admin_key(self) -> None:
        """Warn when the idle watchdog's key is missing or exposed to every app."""
        try:
            secrets = self.client.secrets.list()
        except Exception:
            return  # a warning must never block the command
        found = [s for s in secrets if s.name == config.ADMIN_KEY_SECRET]
        if not found:
            self._say(
                f"warning: the {config.ADMIN_KEY_SECRET} secret is not set, "
                "so this sandbox will not shut itself down when idle. "
                "Remember to run: fal sandbox down"
            )
        for entry in found:
            if entry.default_exposed is not False:
                self._say(
                    f"warning: {entry.name} is exposed to every app on the "
                    "team. Set it again with: fal secrets set "
                    f"--not-exposed-by-default {entry.name}=<admin key>"
                )

    def check_secrets_exist(self, names: list[str]) -> None:
        """Refuse names that are not secrets of this team: the box would not start."""
        if not names:
            return
        try:
            known = {s.name for s in self.client.secrets.list()}
        except Exception:
            return  # the deploy itself reports a missing secret
        missing = [n for n in names if n not in known]
        if missing:
            raise DevError(
                f"no such secret: {', '.join(missing)}. Secrets belong to the team; "
                f"create one with: fal secrets set {missing[0]}=<value>, or stop "
                f"asking for it with: fal sandbox update --unset-secret {missing[0]}",
                title="unknown secret",
            )

    def deploy(
        self,
        *,
        machine_type: str | None = None,
        num_gpus: int | None = None,
        idle_minutes: int | None = None,
        claude: bool = False,
        no_save: bool = False,
        dockerfile: str | None = None,
        team_data: bool = False,
        hint: bool = True,
        take_over: bool = False,
        secrets: list[str] | None = None,
        set_env: dict[str, str] | None = None,
        unset_secrets: list[str] | None = None,
        unset_env: list[str] | None = None,
    ) -> str:
        from fal._version import __version__
        from fal.dev.guard import check_limits, check_owner

        remembered = state.load_box(self.app, self.host)
        team = self.account.team
        if not team or remembered.get("account", team) != team:
            # Same box name on another account, or an API key with no name to tell
            # accounts apart: env values and secrets saved earlier are not passed on.
            remembered = {}
        # Like secrets and the image: an update that does not name a setting keeps
        # the box's own, remembered from its last deploy, else the default.
        idle_minutes = idle_minutes or _remembered_int(
            remembered, "idle_minutes", config.DEFAULT_IDLE_MINUTES
        )
        if dockerfile == DEFAULT_IMAGE:
            dockerfile = None
        elif dockerfile is None and remembered.get("dockerfile"):
            # Like secrets: a deploy that does not name an image keeps the box's own.
            dockerfile = remembered["dockerfile"]
            if not Path(dockerfile).is_file():
                raise DevError(
                    f"the sandbox's Dockerfile is gone: {dockerfile}. Pass "
                    "--agent-dockerfile "
                    f"<path>, or --agent-dockerfile {DEFAULT_IMAGE} "
                    "for the default image"
                )
        python = local_python()
        if not dockerfile and not SUPPORTED_PYTHON[0] <= python <= SUPPORTED_PYTHON[1]:
            low, high = (".".join(map(str, v)) for v in SUPPORTED_PYTHON)
            raise DevError(
                "the sandbox runs your Python version, and the default image supports "
                f"Python {low} to {high}; run fal with one of those, or pass "
                "--agent-dockerfile"
            )
        if dockerfile and not Path(dockerfile).is_file():
            raise DevError(f"no such Dockerfile: {dockerfile}")
        # Before anything is created or stopped: a lookup that fails fails here.
        self.owner_identity()
        check_owner(self, take_over=take_over)
        existing = self.app_info()
        current_type = (
            existing.machine_types[0] if existing and existing.machine_types else None
        )
        target_type = machine_type or current_type or config.DEFAULT_MACHINE_TYPE
        # A remembered GPU count belongs to a GPU machine: a CPU update uses 1.
        num_gpus = num_gpus or (
            _remembered_int(remembered, "num_gpus", config.DEFAULT_NUM_GPUS)
            if config.is_gpu(target_type)
            else config.DEFAULT_NUM_GPUS
        )
        check_limits(target_type, num_gpus)
        paths = check_classic_env(self.name, secrets, set_env)
        secret_names, user_env = merge_user_env(
            remembered,
            secrets,
            set_env,
            unset_secrets,
            unset_env,
        )
        # Earlier clients accepted these settings. Keep them recoverable locally
        # without sending unused secrets to the runner or blocking an update.
        saved_names = secret_names.copy()
        saved_env = user_env.copy()
        for name in paths:
            if name in secret_names:
                secret_names.remove(name)
                flag = "--unset-secret"
            elif name in user_env:
                del user_env[name]
                flag = "--unset-env"
            else:
                continue
            self._say(
                f"Ignoring saved {name} because the sandbox sets it. "
                f"Remove it with {flag} {name}."
            )
        self.check_secrets_exist(secret_names)
        volume = None
        if not team_data:
            self._begin("volume")
            volume = self.ensure_volume()
            self._finish(
                "volume", "created, starts empty" if self.volume_created else "exists"
            )
        app = self.app_info()
        was_stopped = not (app and app.min_concurrency)
        if not was_stopped:
            # Stop first: a rolling deploy keeps the old runner, and its /work, alive
            # until the new one is ready, so both would write the snapshot.
            if not no_save:
                self.save_work()
            try:
                stopped = self.stop()
            except BaseException:
                self._say(
                    "the sandbox may be stopping; start it again with: fal sandbox up"
                )
                raise
            if not stopped:
                raise DevError(
                    "the sandbox is still shutting down; run `fal sandbox update` "
                    "again, "
                    "then `fal sandbox up`"
                )
        elif app and not self.wait_until_stopped(config.LEASE_WAIT_SECONDS):
            # A runner stopped moments ago may still be saving /work; the new
            # revision must start from that save.
            raise DevError(
                "the sandbox is still saving and shutting down; run `fal sandbox "
                "update` "
                "again in a few minutes"
            )
        current = app.machine_types[0] if app and app.machine_types else None
        machine_type = machine_type or current or config.DEFAULT_MACHINE_TYPE
        settings = {
            config.ENV_NAME: self.name,
            config.ENV_APP: self.app,
            config.ENV_MACHINE_TYPE: machine_type,
            config.ENV_NUM_GPUS: str(num_gpus),
            config.ENV_IDLE_MINUTES: str(idle_minutes),
            config.ENV_CLAUDE: "1" if claude else "",
            # Account.team is also set for a personal account; unknown stays team-safe.
            config.ENV_TEAM_BOX: "" if self.account.personal else "1",
            config.ENV_ACCOUNT: self.account.team or "",
            config.ENV_DOCKERFILE: str(Path(dockerfile).resolve())
            if dockerfile
            else "",
            config.ENV_PYTHON_VERSION: ".".join(map(str, local_python())),
            config.ENV_FAL_SPEC: fal_spec(__version__),
            config.ENV_VOLUME: volume or "",
            config.ENV_SECRETS: ",".join(secret_names),
            config.ENV_USER_ENV: json.dumps(user_env) if user_env else "",
        }
        # Must match the image box_app.py picks (DEFAULT_IMAGE_ARGS).
        image = (
            config.IMAGE_LEAN
            if not dockerfile and not config.is_gpu(machine_type)
            else config.IMAGE_FULL
        )
        # box_app.py reads these when the deploy loads it.
        self._begin("build")
        try:
            with _environ(settings):
                self.client.deploy(
                    (str(BOX_APP), "Sandbox"),
                    app_name=self.app,
                    auth="private",
                    annotations=config.box_annotations(
                        self.owner_identity(),
                        secret_names,
                        image=image,
                    ),
                    # Without this the app's termination grace period, which gives
                    # teardown() time to save /work, is never set.
                    reset_scale=True,
                    **self._deploy_handlers(),
                )
            if not was_stopped:
                # reset_scale applies the app's min_concurrency of 0; start it again.
                self.scale(1)
        except BaseException:
            if not was_stopped:
                self._say(
                    "the sandbox was stopped for the update; start it with: fal "
                    "sandbox up"
                )
            raise
        if was_stopped and not self.stop():
            # The deploy starts a runner to check the new image; a stopped box should
            # not keep it.
            self._say(
                "the deploy's check runner is still shutting down; "
                "if it lingers, run: fal sandbox down"
            )
        self._owner, self._owner_read = self.owner_identity(), True
        self._finish("build")  # a deploy that logged nothing still built
        self._finish("deploy")
        # Remembered, so that later deploys keep them. Best effort: a read-only
        # home must not fail a deploy that worked.
        with contextlib.suppress(OSError):
            state.update_box(
                self.app,
                self.host,
                secrets=saved_names,
                env=saved_env,
                dockerfile=str(Path(dockerfile).resolve()) if dockerfile else None,
                num_gpus=num_gpus,
                idle_minutes=idle_minutes,
                # "" for an unnamed key: None would drop the key, which reads as
                # state from before settings were tied to an account.
                account=self.account.team or "",
            )
        next_step = (
            "Start it with: fal sandbox up"
            if was_stopped
            else (
                "The sandbox is restarting on the new image; check with: fal sandbox "
                "status"
            )
        )
        storage = f"volume {volume}" if volume else "the team-shared /data"
        machine = (
            f"{num_gpus}x {machine_type}"
            if config.is_gpu(machine_type)
            else machine_type
        )
        summary = (
            f"deployed {self.app} on {machine} with {storage} at "
            f"/data, image: {dockerfile or 'default'}, "
            f"idle shutdown after {idle_minutes} min, "
            f"secrets: {', '.join(secret_names) or 'none'}, "
            f"env vars: {', '.join(user_env) or 'none'}."
        )
        return f"{summary} {next_step}" if hint else summary

    def ensure_volume(self, *, workspace: bool = False) -> str:
        """Create the box's volume if needed; its name."""
        from fal.exceptions.volumes import (
            VolumeAccountNotEligibleError,
            VolumeAlreadyExistsError,
        )

        volume = self.volume
        mount = config.VOLUME_MOUNT
        if workspace:
            volume = self.work_volume
            mount = config.LOCAL_WORK
        try:
            retry_connect(
                lambda: self.client.volumes.create(
                    volume, connect_timeout=CONNECT_TIMEOUT
                ),
                host=host_of(str(self.client._rest_url)),
                step="creating the volume",
            )
        except VolumeAlreadyExistsError:
            return volume
        except VolumeAccountNotEligibleError as exc:
            raise DevError(
                f"This account cannot use volumes ({exc}). Project sandboxes require "
                "volumes. Classic sandboxes can opt into shared storage with "
                "--team-data."
            ) from exc
        self.volume_created = True
        self._say(
            f"created volume {volume} for the sandbox at {mount}. It starts empty."
        )
        return volume

    def wait_until_ready(
        self, timeout: int, on_wait: Callable[[str], None] | None = None
    ) -> RunnerInfo | None:
        """Poll until a runner is ready; None on timeout. Raises if the start fails.

        `on_wait` gets the runner state on each change (default: a log line).
        """
        deadline = time.time() + timeout
        last_state = None
        while time.time() < deadline:
            try:
                runners = self.poll_runners()
            except Exception as exc:
                # The deploy is done and the runner is coming up: a poll that
                # cannot connect is skipped, not a reason to give up the box.
                if not is_network_error(exc):
                    raise
                self.poll_failures += 1
                self.poll_error = exc
                time.sleep(POLL_SECONDS)
                continue
            self.poll_error = None
            ready = newest_live(runners)
            if ready:
                return ready[0]
            states = {r.state for r in runners}
            # setup() or the image failed and the platform is backing off retries.
            if RunnerState.CRASH_BACKOFF in states:
                raise DevError(
                    "setup() or the image failed, and the platform is retrying it",
                    title="the sandbox failed to start",
                    fixes=[
                        ("fal sandbox logs --all", "see why"),
                        ("fal sandbox down", "if it is still retrying"),
                    ],
                )
            pending = sorted(s.value.lower() for s in states - FINAL_STATES)
            state = ", ".join(pending) or "requested"
            if state != last_state:
                if on_wait:
                    on_wait(state)
                else:
                    log(f"waiting: {state}")
                last_state = state
            time.sleep(POLL_SECONDS)
        return None

    def start(
        self,
        timeout: int,
        machine_type: str | None = None,
        on_wait: Callable[[str], None] | None = None,
    ) -> RunnerInfo:
        """Scale to 1 and wait for a ready runner; cancel the start if none comes up."""
        # Only cancel a start this call made: never stop a box that was already up.
        was_live = bool(newest_live(self.runners()))
        self._begin("runner", "requesting a machine")
        self.was_live = was_live
        # After a start that did not come up: True if it was scaled back to 0,
        # False if that failed, None if the box was already up (left running).
        self.start_cancelled = None
        self.poll_failures = 0
        self.poll_error = None
        runner = None
        timed_out = False
        try:
            self.scale(1, machine_type)
            runner = self.wait_until_ready(timeout, on_wait)
            timed_out = runner is None
        finally:
            # Any way out without a ready box (timeout, failed start, Ctrl-C) cancels
            # the start.
            if runner is None and not was_live:
                self.start_cancelled = False  # until the stop is confirmed
                try:
                    stopped = self.stop()
                except Exception:
                    stopped = False
                self.start_cancelled = bool(stopped)
                if not stopped:
                    self._say(
                        "the sandbox may still be starting; run: fal sandbox down"
                    )
                elif timed_out and self.poll_error is not None:
                    self._say(
                        f"stopped sandbox {self.app}: could not reach it after "
                        f"{self.poll_failures} failed polls"
                    )
        if runner is not None:
            self._finish("runner")
        if runner is None:
            fixes = [(f"fal sandbox up --timeout {timeout * 2}", "wait longer")]
            gpu = machine_type and config.is_gpu(machine_type)
            if gpu and machine_type != "GPU-RTXPRO6000":
                fixes.append(
                    ("fal sandbox up --machine-type GPU-RTXPRO6000", "another GPU type")
                )
            if self.start_cancelled:
                outcome = "the start was cancelled and the sandbox scaled back to 0"
            elif was_live:
                outcome = "the sandbox was already up and is still running"
            else:
                outcome = "the sandbox may still be starting, and billing"
                fixes.insert(0, ("fal sandbox down", "make sure it stops"))
            unreachable = (
                f"; the last readiness poll could not connect ({self.poll_error}), "
                f"{self.poll_failures} failed in all"
                if self.poll_error is not None
                else ""
            )
            raise DevError(
                f"no machine became ready within {timeout}s{unreachable}; {outcome}",
                title="no machine came free",
                fixes=fixes,
                code=EXIT_TIMEOUT,
            )
        return runner

    def _check_image_fits(self, machine_type: str, explicit: bool = True) -> None:
        """`up` rescales without rebuilding, so a box built on the lean CPU image
        (no CUDA or torch) cannot be moved to a GPU type that way. The image is
        what the deploy stamped, not the machine type the box is scaled to now: a
        GPU box scaled down to XS still has CUDA. A box with no stamp predates the
        lean image, so it has CUDA. `explicit` is False when the type is the one
        the box is already scaled to: only a definite lean stamp refuses then, so a
        failed lookup does not block a plain `up`."""
        if not config.is_gpu(machine_type):
            return
        # The mount choice is not stored, and update defaults to the private volume.
        rebuild = (
            f"(repeat --team-data if it uses the team-shared /data): "
            f"fal sandbox update --classic --machine-type {machine_type}"
        )
        try:
            annotations = self._stored_annotations(what="the image")
        except DevError:
            if explicit:
                raise
            return
        if annotations is None:
            if not explicit:
                return
            # No team to look under, or no metadata yet: unknown, not a legacy box.
            raise DevError(
                "could not tell which image the sandbox was built with, so it may "
                f"lack CUDA. Rebuild it for {machine_type} {rebuild}"
            )
        if annotations.get(config.IMAGE_ANNOTATION) == config.IMAGE_LEAN:
            raise DevError(
                "the sandbox was built on the lean CPU image, without CUDA. "
                f"Rebuild it for {machine_type} {rebuild}"
            )

    def up(
        self,
        timeout: int,
        machine_type: str | None = None,
        on_wait: Callable[[str], None] | None = None,
        take_over: bool = False,
        secrets: list[str] | None = None,
        set_env: dict[str, str] | None = None,
    ) -> RunnerInfo:
        from fal.dev.guard import check_limits

        check_limits(machine_type)
        app = self.app_info()
        exists = app is not None
        if exists and (secrets or set_env):
            check_classic_env(self.name, secrets, set_env)
            raise DevError(
                "--secret and --set-env apply only when the sandbox is created. "
                "Apply them with: fal sandbox update"
            )
        # Without --machine-type, scale() keeps the app's configured type, which a
        # lean box may have been scaled to by an older CLI.
        configured = app.machine_types[0] if app and app.machine_types else None
        target = machine_type or configured
        if exists and target:
            self._check_image_fits(
                target, explicit=machine_type not in (None, configured)
            )
        if not exists:
            if self.progress is None:
                log(
                    f"{self.app} does not exist yet; "
                    "creating it with the default image ..."
                )
            summary = self.deploy(
                machine_type=machine_type,
                hint=False,
                take_over=take_over,
                secrets=secrets,
                set_env=set_env,
            )
            if self.progress is None:
                log(summary)
        live = newest_live(self.runners())
        if live and machine_type and live[0].machine_type != machine_type:
            raise DevError(
                f"the sandbox is running on {live[0].machine_type}. "
                f"Run `fal sandbox down` first to switch to {machine_type}."
            )
        self.check_admin_key()
        runner = self.start(timeout, machine_type, on_wait)
        self.wait_work_restored(runner.runner_id, timeout)
        return runner

    def wait_work_restored(self, runner_id: str, timeout: float) -> bool:
        """Wait until the runner has restored /work, or given up on it.

        A runner is "ready" before its snapshot is unpacked, so reporting ready
        then would hand over an empty /work. True once restored; False, with a
        warning, when the snapshot could not be restored (the box is usable and
        saves go beside it). Raises if it is still restoring after `timeout`.
        """
        script = (
            f"if [ -f {config.WORK_PENDING_FILE} ]; then echo pending; "
            f"elif [ -f {config.SAVES_BLOCKED_FILE} ]; then echo blocked; "
            "else echo restored; fi"
        )
        deadline = time.time() + timeout
        announced = False
        # The runner touches the pending marker in setup(), before it is ready, so
        # a ready runner with no marker has nothing to restore.
        while True:
            try:
                _, output = self.run(
                    runner_id,
                    ["sh", "-c", script],
                    timeout=min(RUN_TIMEOUT_SECONDS, max(1.0, deadline - time.time())),
                )
                status = output.strip().splitlines()[-1] if output.strip() else ""
            except DevError:
                # A runner that just came up may not accept a command yet, but one
                # that is gone never will: say so instead of waiting it out.
                try:
                    gone = not newest_live(self.runners())
                except Exception:
                    gone = False
                if gone:
                    raise DevError(
                        f"the sandbox runner stopped while {config.LOCAL_WORK} was "
                        "being restored",
                        title="the sandbox stopped",
                        fixes=[("fal sandbox logs --all", "see why")],
                    ) from None
                status = "pending"
            if status == "restored":
                return True
            if status == "blocked":
                self._say(
                    f"warning: {config.LOCAL_WORK} could not be restored from its "
                    "snapshot; it is kept, and saves go beside it. See "
                    "`fal sandbox logs` and `sandbox-save --overwrite`"
                )
                return False
            if time.time() >= deadline:
                raise DevError(
                    f"the sandbox is up and billing, but {config.LOCAL_WORK} is "
                    f"still being restored after {timeout}s",
                    title=f"{config.LOCAL_WORK} is not restored yet",
                    fixes=[
                        (f"fal sandbox up --timeout {int(timeout) * 2}", "wait longer"),
                        ("fal sandbox down --no-save", "stop it without saving"),
                    ],
                    code=EXIT_TIMEOUT,
                )
            if not announced:
                self._say(f"restoring {config.LOCAL_WORK} ...")
                announced = True
            time.sleep(POLL_SECONDS)

    def down(self, no_save: bool = False) -> str | None:
        """Save /work (unless `no_save`) and stop; the save's report, if it ran."""
        saved = None if no_save else self.save_work()
        if not self.stop():
            raise DevError(
                "a runner is still shutting down; check again with `fal sandbox "
                "status` "
                "or rerun `fal sandbox down`"
            )
        return saved

    def hold(self, hours: float) -> bool:
        """Keep the box up past the idle timeout; False if a longer hold was kept."""
        if not 0 < hours <= config.MAX_HOLD_HOURS:
            raise DevError(
                f"a hold is more than 0 and at most {config.MAX_HOLD_HOURS} hours "
                f"({config.MAX_HOLD_HOURS // 24} days); got {hours:g}",
                code=EXIT_USAGE,
            )
        live = newest_live(self.runners())
        if not live:
            raise DevError(
                f"{self.app} is not running",
                title="the sandbox is not running",
                fixes=[("fal sandbox up", "start it")],
                code=EXIT_NO_BOX,
            )
        # Re-arm the box in case the watchdog has just started shutting it down.
        self.scale(1)
        until = int(time.time() + hours * 3600)
        script = (REMOTE / "scripts" / "hold.sh").read_text()
        kept = str(config.HOLD_KEPT_EXIT)
        code, output = self.run(
            live[0].runner_id,
            ["sh", "-c", script, "sh", config.HOLD_FILE, str(until), kept],
        )
        if code not in (0, config.HOLD_KEPT_EXIT):
            raise DevError(
                f"could not set the hold: {output.strip() or f'exit {code}'}"
            )
        # An idle shutdown that was already under way may have landed after the re-arm.
        if not self.armed():
            self.scale(1)
        return code == 0

    def clear_hold(self) -> bool:
        """Drop an active hold so idle shutdown applies again; False if none was set."""
        live = newest_live(self.runners())
        if not live:
            raise DevError(
                f"{self.app} is not running",
                title="the sandbox is not running",
                fixes=[("fal sandbox up", "start it")],
                code=EXIT_NO_BOX,
            )
        # Exits HOLD_KEPT_EXIT when no hold was in effect (missing or expired file).
        script = (
            'old=$(cat "$0" 2>/dev/null || echo 0); rm -f "$0"; '
            f'[ "${{old%.*}}" -gt "$(date +%s)" ] 2>/dev/null '
            f"|| exit {config.HOLD_KEPT_EXIT}"
        )
        code, output = self.run(
            live[0].runner_id, ["sh", "-c", script, config.HOLD_FILE]
        )
        if code not in (0, config.HOLD_KEPT_EXIT):
            raise DevError(
                f"could not clear the hold: {output.strip() or f'exit {code}'}"
            )
        return code == 0

    def hold_until(self, timeout: float = 10) -> float | None:
        """When the active hold ends (epoch seconds); None if there is none.

        Reads the hold file on the live runner, so a box that is not up has none.
        """
        live = newest_live(self.runners())
        if not live:
            return None
        script = 'cat "$0" 2>/dev/null || echo 0'
        code, output = self.run(
            live[0].runner_id,
            ["sh", "-c", script, config.HOLD_FILE],
            timeout=timeout,
        )
        try:
            if code != 0:
                raise ValueError(output)
            until = float(output.strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise DevError(
                f"could not read the hold: {output.strip()[:100]!r}"
            ) from None
        return until if until > time.time() else None

    def delete(self) -> tuple[list[str], bool]:
        """Kill the runners and delete the app. Its volume is kept: there is no API.

        Returns the killed runner ids and whether the app still existed.
        """
        if config.box_name_of(self.app) is None:
            raise DevError(f"refusing to delete {self.app!r}: not a sandbox")
        # The remembered pass may predate a reused alias: ask the live app now.
        self.ensure_sandbox(fresh=True)
        return _delete_app(self.app, self.host, self.account.fal_team)

    def ssh_proxy(self, timeout: int) -> int:
        """SSH ProxyCommand: carry the SSH connection over runner exec.

        The exec stream is a plain pipe, which carries SSH's binary protocol as
        is. The box prints a marker once sshd is about to start, so setup errors
        can be reported instead of handed to the SSH client. A stopped (or
        stopping) box is started first, so connecting wakes it.
        """
        from rich.console import Console

        from fal.dev.project_box import prepare_ssh, saved_project

        if _is_windows():
            # Checked before anything starts: a box woken here would bill unused.
            raise DevError("ssh needs an interactive shell, which Windows lacks")
        project = saved_project(self)
        if project and not project.get("ssh"):
            raise DevError(
                "Enable ssh = true in [features] and run fal sandbox update."
            )
        # Checked before waking: without local state a project sandbox looks classic,
        # and its SSH opt-in and setup would be skipped on a runner left billing.
        if not project and self.stored_kind() == config.KIND_PROJECT:
            raise DevError(
                f"{self.name} is a project sandbox created on another machine, and "
                "ssh needs its project state. Connect from that machine, or create "
                "a new sandbox from this folder with --name."
            )

        # Start and restore share one deadline, which ConnectTimeout must cover.
        deadline = time.monotonic() + timeout
        # Editors give up on a failed connect, so ride out brief fal API errors.
        for attempt in range(3):
            try:
                state = self.state()
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(5)
        if state.runner and state.runner.state in LIVE_STATES:
            if state.code == "stopping":
                self.scale(1)
            runner_id = state.runner.runner_id
        else:
            if not project:
                # `up` refuses a lean box configured to a GPU type; a wake must too.
                app = state.app
                if app and app.machine_types:
                    self._check_image_fits(app.machine_types[0], explicit=False)
            log(
                f"fal sandbox: starting sandbox {self.app} (about {COLD_START_MINUTES} "
                "min)"
            )
            left = math.ceil(deadline - time.monotonic())
            runner_id = self.start(max(1, left)).runner_id
        if not project:
            # A runner is ready before /work is restored, and editors open several
            # connections at once; a copy in now would be renamed away.
            left = math.ceil(deadline - time.monotonic())
            self.wait_work_restored(runner_id, max(1, left))
        sshd_log = posixpath.join(posixpath.dirname(config.SSHD_CONFIG), "sshd.log")
        # Authorize this laptop's keys on every connect: nothing else installs them,
        # and the file lives on /data, so duplicates are skipped.
        remote = (
            f"test -f {config.SSHD_CONFIG} "
            f"&& {AUTHORIZE_KEYS} "
            f"&& printf '%s\\n' {SSH_READY_MARKER.decode().strip()} "
            f"&& exec /usr/sbin/sshd -i -f {config.SSHD_CONFIG} -E {sshd_log}"
        )
        out = _HoldUntilMarker(sys.stdout.buffer)
        if project:
            prepare_ssh(self, runner_id, project)
        code = shell_session(
            self.client,
            runner_id,
            ["sh", "-c", remote, "sh", *local_public_keys()],
            interactive=True,
            remote_tty=False,
            # Errors go to stderr: stdout is the SSH connection.
            console=Console(stderr=True),
            stdout=out,
        )
        if not out.ready:
            sys.stderr.write(out.seen.decode(errors="replace"))
            raise DevError(
                "could not start SSH on the sandbox (redeploy it with `fal sandbox "
                "update`): "
                f"exit {code}"
            )
        return code


def ssh_config(
    name: str,
    fal_command: str,
    host: str | None = None,
    team: str | None = None,
    note: str | None = None,
) -> str:
    """An ~/.ssh/config entry for Tern, Cursor or VS Code Remote-SSH.

    `note` is one comment line placed above the ProxyCommand. The ssh host name is
    the box's app name.
    """
    alias = config.app_name(name)
    proxy = f"{shlex.quote(fal_command)} sandbox ssh-proxy --name {name}"
    if host:
        proxy += f" --host {shlex.quote(host)}"
    if team:
        proxy += f" --team {shlex.quote(team)}"
    lines = [
        f"Host {alias}",
        f"    HostName {alias}",
        "    User root",
    ]
    if note:
        lines.append(f"    # {note}")
    lines += [
        f"    ProxyCommand {proxy}",
        # Comment lines stay under 100 columns.
        "    # A stopped sandbox starts on connect (~3 min, hence ConnectTimeout).",
        "    # Connecting also authorizes your ~/.ssh public keys on the sandbox.",
        "    # ControlMaster: one connection serves the next ones (each new one "
        "costs ~6 s).",
        "    ConnectTimeout 960",
        "    ServerAliveInterval 30",
        "    ControlMaster auto",
        "    ControlPath ~/.ssh/fal-dev-%C",
        "    ControlPersist 2m",
        "    StrictHostKeyChecking accept-new",
    ]
    return "\n".join(lines)


def ssh_config_markers(name: str) -> tuple[str, str]:
    """The comment lines that fence a box's block in ~/.ssh/config."""
    return f"# >>> fal sandbox {name} >>>", f"# <<< fal sandbox {name} <<<"


def install_ssh_config(path: Path, name: str, entry: str) -> tuple[str, Path | None]:
    """Add or replace the box's fenced block in the ssh config file at `path`.

    Returns "added", "updated" or "unchanged", and the backup of the previous file
    (None when there was nothing to back up or nothing changed). Text outside the
    markers is never touched.
    """
    # A dotfiles-managed config is a symlink: write through it, not over it.
    path = path.resolve()
    begin, end = ssh_config_markers(name)
    block = f"{begin}\n{entry}\n{end}\n"
    try:
        text = path.read_text()
    except FileNotFoundError:
        text = None
    current = text or ""
    start = current.find(begin)
    stop = current.find(end, start) if start >= 0 else -1
    if (start >= 0) != (stop >= 0) or (start < 0 and end in current):
        raise DevError(
            f"{path} has only one of the ssh config markers for {name}",
            title="ssh config needs a hand edit",
            fixes=[
                (f"open {path}", f"remove the half {begin} / {end} block"),
                (f"fal sandbox ssh-config --name {name}", "print the entry to paste"),
            ],
        )
    if start >= 0 and stop >= 0:
        stop += len(end)
        if current[stop : stop + 1] == "\n":
            stop += 1
        updated = current[:start] + block + current[stop:]
        action = "updated"
    else:
        if current and not current.endswith("\n"):
            current += "\n"
        updated = current + ("\n" if current else "") + block
        action = "added"
    if updated == (text or ""):
        return "unchanged", None
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    backup = None
    if text is not None:
        backup = path.with_name(path.name + ".fal-dev.bak")
        shutil.copy2(path, backup)
    mode = path.stat().st_mode & 0o777 if text is not None else 0o600
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "w") as f:
        f.write(updated)
    os.chmod(tmp, mode)
    tmp.replace(path)
    return action, backup


def _delete_app(
    name: str, host: str | None, team: str | None
) -> tuple[list[str], bool]:
    """Kill the app's runners and delete it, with the same calls as `fal apps delete`.

    Returns the killed runner ids and whether the app still existed. The caller
    checks that the app is a dev box.
    """
    from fal.cli._utils import get_client
    from fal.flags import GRPC_HOST

    client = get_client(host or GRPC_HOST, team)
    killed = []
    with client.connect() as connection:
        try:
            runners = connection.list_alias_runners(name)
        except grpc.RpcError as exc:
            if exc.code() != grpc.StatusCode.NOT_FOUND:
                raise
            runners = []
        for runner in runners:
            connection.kill_runner(runner.runner_id)
            killed.append(runner.runner_id)
        # The SDK client has no app delete yet.
        revision = connection.delete_alias(name)
    return killed, revision is not None
