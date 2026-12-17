"""A persistent GPU dev box running as a fal serverless app.

One app per developer (`devbox-<name>`), deployed and driven by `fal dev`. Its
endpoints are only a wake-up call and the routes of `fal dev hot`; the app
exists so that `min_concurrency=1` keeps one GPU runner alive that you shell into.

Everything under /data survives a restart: the box's own volume, or with
--team-data the team-shared /data. The container's local disk is fresh on every
start, so the workspace, dotfiles and shell history live in
/data/devboxes/<name>. /work is on the fast local disk and is kept in the
workspace as one snapshot file.
"""

import asyncio
import contextlib
import hmac
import json
import os
import secrets as token_secrets
import shlex
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from string import Template
from typing import Iterator

from fastapi import Request, Response

import fal
from fal.api.client import SyncServerlessClient
from fal.container import ContainerImage
from fal.dev import config
from fal.dev.remote import agent_login, signals, ssh_setup

# Evaluated on your laptop during `fal dev deploy` (see config.py) and shipped
# with the app (fal itself ships by value). Always deploy through `fal dev deploy`,
# not `fal deploy`.
BOX_NAME = os.environ.get(config.ENV_NAME, "default")
IDLE_MINUTES = int(os.environ.get(config.ENV_IDLE_MINUTES, config.DEFAULT_IDLE_MINUTES))
CLAUDE_ENABLED = os.environ.get(config.ENV_CLAUDE) == "1"
# On a team, only the box token (admins) may sign the agent in.
TEAM_BOX = os.environ.get(config.ENV_TEAM_BOX) == "1"
# The box's volume, mounted at /data; None for the team-shared /data.
VOLUME = os.environ.get(config.ENV_VOLUME) or None
# Your starship.toml, when deployed with --starship.
STARSHIP_TOML = os.environ.get(config.ENV_STARSHIP) or None
# The fal secrets (by name) and plain variables that reach your shells and jobs.
# Never the watchdog's ADMIN key, even if listed.
SECRET_NAMES = [
    name
    for name in (os.environ.get(config.ENV_SECRETS) or "").split(",")
    if name and name != config.ADMIN_KEY_SECRET
]
USER_ENV = json.loads(os.environ.get(config.ENV_USER_ENV) or "{}")

APP_NAME = config.app_name(BOX_NAME)
WORKSPACE = Path(config.WORKSPACE_ROOT) / BOX_NAME
LOCAL_WORK = Path(config.LOCAL_WORK)
SNAPSHOT = WORKSPACE / config.SNAPSHOT_FILE
LEASE = WORKSPACE / config.LEASE_FILE
# Serializes this runner's lease writes (heartbeat vs. release).
LEASE_LOCK = Path("/tmp/devbox-lease.lock")
SAVE_STAMP = Path(config.SAVE_STAMP)
WARNING_FILE = Path(config.WARNING_FILE)
WORK_PENDING = Path(config.WORK_PENDING_FILE)
SAVES_BLOCKED = Path(config.SAVES_BLOCKED_FILE)
# Set once /work is restored and this runner owns it.
WORK_READY = threading.Event()
# Dotfiles and config directories that live in the workspace and get
# symlinked into $HOME on start.
PERSISTED_HOME_FILES = [".gitconfig"]
PERSISTED_HOME_DIRS = [
    ".ssh",
    ".config/gh",
    ".cursor-server/extensions",
    ".vscode-server/extensions",
]
SHUTDOWN_RETRY_SECONDS = 600
GPU_FAILURES_BEFORE_WARNING = 3
CLAUDE_CONFIG_DIR = WORKSPACE / config.CLAUDE_CONFIG_SUBDIR
# The last screen of `claude remote-control` when it exits, for the box's logs.
CLAUDE_EXIT_LOG = Path("/tmp/devbox-claude-exit.log")
# A server that exits sooner than this (not logged in, setup prompt refused) is
# retried slowly.
CLAUDE_QUICK_EXIT_SECONDS = 60
CLAUDE_RETRY_SECONDS = 300
# Set by a new login: restart Remote Control now instead of after the retry wait.
CLAUDE_RESTART = threading.Event()
CLAUDE_LOGIN = agent_login.ClaudeLogin(
    CLAUDE_CONFIG_DIR,
    config.CLAUDE_WORKDIR,
    config.CLAUDE_TMUX_SESSION,
    on_signed_in=CLAUDE_RESTART.set,
    env=lambda: _user_env(),  # noqa: PLW0108 (defined further down)
)
AGENT_ACTIONS = {
    "state": lambda body: CLAUDE_LOGIN.state(),
    "start": lambda body: CLAUDE_LOGIN.start(),
    "code": lambda body: CLAUDE_LOGIN.submit(str(body.get("code", ""))),
    "cancel": lambda body: CLAUDE_LOGIN.cancel(),
}
JSON_TYPE = "application/json"

DOCKERFILE = Path(
    os.environ.get(config.ENV_DOCKERFILE) or Path(__file__).with_name("Dockerfile")
)
# cloudpickle needs the box's Python to match the one that deploys.
PYTHON_VERSION = os.environ.get(config.ENV_PYTHON_VERSION, "3.11")
FAL_SPEC = os.environ.get(config.ENV_FAL_SPEC, "fal")

# Read on your laptop at deploy time and written to the box by setup().
HOT_SERVER_SOURCE = Path(__file__).with_name("hot_server.py").read_text()
PROBE_FILES = {
    "probe.py": Path(__file__).with_name("probe.py").read_text(),
    "signals.py": Path(signals.__file__).read_text(),
    "config.py": Path(config.__file__).read_text(),
}
SCRIPTS = Path(__file__).with_name("scripts")
SAVE_SCRIPT = (SCRIPTS / "devbox-save.sh").read_text()
HOT_SCRIPT = (SCRIPTS / "devbox-hot.sh").read_text()
BASHRC_BLOCK = (SCRIPTS / "bashrc.sh").read_text()
BASHRC_ENV_BLOCK = (SCRIPTS / "bashrc_env.sh").read_text()
SSHD_TEMPLATE = (SCRIPTS / "sshd_config").read_text()
# Last request to a /hot route; counts as activity for idle shutdown.
_last_hot_request = 0.0


def _fill(template: str, **values: object) -> str:
    """The template with its `$NAME` placeholders filled in; other `$` stay."""
    return Template(template).safe_substitute(values)


def _write_atomic(path: Path, text: str) -> None:
    """Replace a file so that no reader sees it half written."""
    tmp = path.with_name(f".{path.name}.{socket.gethostname()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _install_script(path: str, text: str) -> None:
    script = Path(path)
    script.write_text(text)
    script.chmod(0o755)


def _user_env() -> dict[str, str]:
    """The environment for what runs your code, without the watchdog's ADMIN key.

    Only a speed bump: everything on the box runs as root and can read the app's
    environment from /proc, so the box is one trust domain.
    """
    return {k: v for k, v in os.environ.items() if k != config.ADMIN_KEY_SECRET}


def _prepare_user_env() -> None:
    """Make your secrets and variables part of the box's environment.

    They go into this process's environment (for `hot` and Claude sessions, via
    `_user_env`) and into a root-only file that shells, `fal dev exec` and ssh
    sessions source, since those do not all inherit this process's environment.
    A second file lists the names alone, for `fal dev status`.
    """
    try:
        env = {k: os.environ[k] for k in SECRET_NAMES if k in os.environ}
        env.update(USER_ENV)
        env.pop(config.ADMIN_KEY_SECRET, None)
        os.environ.update(env)
        _write_private(Path(config.USER_ENV_FILE), config.user_env_script(env))
        names = {
            "secrets": [k for k in SECRET_NAMES if k in env],
            "env": sorted(USER_ENV),
        }
        _write_private(Path(config.USER_ENV_NAMES_FILE), json.dumps(names))
    except Exception as exc:
        _warn(f"your secrets and environment variables are unavailable ({exc})")


def _write_private(path: Path, text: str) -> None:
    """Write a file only root can read, never readable even for a moment."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)  # before the write, for a file that already existed
    with os.fdopen(fd, "w") as f:
        f.write(text)


def _kill_tmux(session: str) -> None:
    subprocess.run(
        ["tmux", "kill-session", "-t", session], capture_output=True, check=False
    )


def _held() -> bool:
    """True while a `fal dev hold` is in effect."""
    return (signals.hold_until(config.HOLD_FILE) or 0) > time.time()


_gpu_failures = 0


def _gpu_activity() -> str | None:
    """Why the GPUs count as activity, if they do.

    A busy GPU is an unattended training run. A failed query counts too: it must
    never be what shuts down a busy box. Failing for a while is warned about once,
    since the box then never idles out.
    """
    global _gpu_failures  # noqa: PLW0603
    readings, error = signals.gpus()
    if error:
        _gpu_failures += 1
        if _gpu_failures == GPU_FAILURES_BEFORE_WARNING:
            _warn(
                f"GPU status is unknown ({error}), so idle shutdown is off until "
                "it can be read. Run `fal dev down` when done."
            )
        return "GPU status unknown"
    if _gpu_failures >= GPU_FAILURES_BEFORE_WARNING:
        _clear_warning("GPU status is unknown")
    _gpu_failures = 0
    return "GPU busy" if signals.gpu_busy(readings, config.GPU_BUSY_PCT) else None


def _claude_server() -> None:
    """Keep `claude remote-control` running in tmux, listing the box in the Claude app.

    It runs in server mode, so new sessions can be started from the app. It needs
    a full Claude login (the token secret is refused), so it waits for one, from
    the dashboard or `fal dev login claude`; a new login restarts it at once. It
    exits on its own after a long network outage, so it is restarted.
    """
    # Its folder is under /work: anything written there before the restore would
    # be moved aside and never saved.
    WORK_READY.wait()
    session = config.CLAUDE_TMUX_SESSION
    # No pre-created session: after a restart it tries to reconnect the previous
    # runner's session, which the server side has already dropped, and fails.
    # Sessions are started from the Claude app instead.
    server = (
        f"{CLAUDE_LOGIN.env_prefix()} "
        f"claude remote-control --name {shlex.quote(f'devbox {BOX_NAME}')} "
        "--spawn same-dir --no-create-session-in-dir"
    )
    # The pane saves its own last screen when the server exits, to explain why.
    # The server is restarted by stopping claude, never by killing the tmux
    # session: that orphans claude, and nothing in the container reaps it.
    command = (
        f"{server}; code=$?; tmux capture-pane -p -S -40 > {CLAUDE_EXIT_LOG}; "
        f"echo exit $code >> {CLAUDE_EXIT_LOG}"
    )
    started = None
    restart_sent = None  # when Ctrl-C was sent for a restart that is still pending
    restarted = False  # the last exit was our own restart, not a crash
    while True:
        try:
            # Finishes a login a client stopped polling (fires on_signed_in).
            if CLAUDE_LOGIN.has_session(agent_login.LOGIN_SESSION):
                CLAUDE_LOGIN.state()
            if CLAUDE_RESTART.is_set():
                CLAUDE_RESTART.clear()
                if signals.tmux_session(session):
                    # Ctrl-C stops claude; the pane then exits and is restarted.
                    CLAUDE_LOGIN.keys(session, "C-c")
                    restart_sent = time.time()
                restarted = True
            elif restart_sent is not None and signals.tmux_session(session):
                # claude can ignore Ctrl-C; escalate rather than stay on a stale login.
                waited = time.time() - restart_sent
                if waited > 20:
                    _kill_tmux(session)
                elif waited > 5:
                    CLAUDE_LOGIN.keys(session, "C-c")
            if restart_sent is not None and not signals.tmux_session(session):
                restart_sent = None
            if signals.tmux_session(session):
                CLAUDE_LOGIN.answer_prompts()
                if (
                    started is not None
                    and time.time() - started > CLAUDE_QUICK_EXIT_SECONDS
                ):
                    # Up for a while: drop a stale "exits right away" warning.
                    _clear_warning("claude remote-control exits right away")
            elif not CLAUDE_LOGIN.signed_in():
                _warn(
                    "Claude Code is not signed in: sign in from the dashboard or "
                    "with `fal dev login claude`"
                )
                CLAUDE_RESTART.wait(CLAUDE_RETRY_SECONDS)
                continue
            else:
                _clear_warning("Claude Code is not signed in")
                if started is not None:
                    log = (
                        CLAUDE_EXIT_LOG.read_text().strip()
                        if CLAUDE_EXIT_LOG.exists()
                        else ""
                    )
                    print(
                        f"[devbox] claude remote-control stopped:\n{log[-1500:]}",
                        flush=True,
                    )
                    # Only the server's own exit writes the log; a killed tmux
                    # session or a restart for a new login starts again at once.
                    exited_itself = (
                        CLAUDE_EXIT_LOG.exists()
                        and CLAUDE_EXIT_LOG.stat().st_mtime >= started
                    )
                    if (
                        exited_itself
                        and not restarted
                        and time.time() - started < CLAUDE_QUICK_EXIT_SECONDS
                        and not CLAUDE_RESTART.is_set()
                    ):
                        _warn(
                            "claude remote-control exits right away; see "
                            "`fal dev logs`, or sign in again"
                        )
                        CLAUDE_RESTART.wait(CLAUDE_RETRY_SECONDS)
                        CLAUDE_RESTART.clear()
                Path(config.CLAUDE_WORKDIR).mkdir(parents=True, exist_ok=True)
                agent_login.trust_folder(CLAUDE_CONFIG_DIR, config.CLAUDE_WORKDIR)
                subprocess.run(
                    [
                        "tmux",
                        "new-session",
                        "-d",
                        "-s",
                        session,
                        "-c",
                        config.CLAUDE_WORKDIR,
                        command,
                    ],
                    env=_user_env(),
                    check=True,
                )
                started = time.time()
                restarted = False
                CLAUDE_LOGIN.server_started = started
        except Exception as exc:  # never let the supervisor die silently
            print(f"[devbox] claude supervisor error: {exc!r}", flush=True)
        time.sleep(5)


def _admin_client() -> SyncServerlessClient | None:
    """A fal client signed in with the ADMIN key; None if the key is not set.

    The key the runtime gives the app is not allowed to scale apps.
    """
    admin_key = os.environ.get(config.ADMIN_KEY_SECRET)
    if not admin_key:
        return None
    return SyncServerlessClient(api_key=admin_key)


def _scale_self(min_concurrency: int) -> str | None:
    """Set this box's min_concurrency with the ADMIN key; the error, if any."""
    client = _admin_client()
    if client is None:
        return f"the {config.ADMIN_KEY_SECRET} secret is not set"
    try:
        client.apps.scale(APP_NAME, min_concurrency=min_concurrency)
    except Exception as exc:
        return str(exc)[-500:] or repr(exc)
    return None


def _warn(message: str) -> None:
    print(f"[devbox] {message}", flush=True)
    line = f"devbox: {message}\n"
    # Repeated warnings (shutdown retries) are shown once.
    if line not in (WARNING_FILE.read_text() if WARNING_FILE.exists() else ""):
        with WARNING_FILE.open("a") as f:
            f.write(line)


def _clear_warning(prefix: str) -> None:
    """Remove the warnings starting with `prefix` once their cause is gone."""
    if not WARNING_FILE.exists():
        return
    lines = WARNING_FILE.read_text().splitlines(keepends=True)
    kept = [line for line in lines if not line.startswith(f"devbox: {prefix}")]
    if kept != lines:
        WARNING_FILE.write_text("".join(kept))


def _check_admin_key() -> None:
    """At start, confirm the watchdog's key can see this app; warn shells if not."""
    client = _admin_client()
    if client is None:
        _warn(
            f"{config.ADMIN_KEY_SECRET} is not set, so idle shutdown is off. "
            "Run `fal dev down` when done."
        )
        return
    try:
        aliases = {app.alias for app in client.apps.list()}
    except Exception as exc:
        _warn(
            f"{config.ADMIN_KEY_SECRET} is invalid or could not be checked ({exc}); "
            "idle shutdown may not work."
        )
        return
    if APP_NAME not in aliases:
        _warn(
            f"{config.ADMIN_KEY_SECRET} belongs to another team, "
            "so idle shutdown is off."
        )


def _scale_to_zero() -> bool:
    """Drop min_concurrency to 0; keep_alive then reaps this idle runner."""
    error = _scale_self(0)
    if error:
        print(f"[devbox] idle, but could not stop itself: {error}", flush=True)
    return error is None


def _publish_idle_state(last_active: float, reasons: list[str]) -> None:
    """Write the watchdog's view for `fal dev dash`, which cannot see all of it."""
    state = {
        "last_active": last_active,
        "idle_minutes": IDLE_MINUTES,
        "reasons": reasons,
    }
    _write_atomic(Path(config.IDLE_STATE_FILE), json.dumps(state))


def _idle_watchdog() -> None:
    """Scale the box to zero after IDLE_MINUTES without terminal or GPU activity.

    Keeps running after a shutdown so that a box restarted before this runner
    is reaped is still watched.
    """
    last_active = time.time()
    while True:
        time.sleep(config.WATCHDOG_INTERVAL_SECONDS)
        try:
            now = time.time()
            checks = (
                ("hold", _held),
                ("SSH session", lambda: signals.ssh_sessions() > 0),
                ("exec command", lambda: signals.exec_commands() > 0),
            )
            active = [name for name, check in checks if check()]
            if gpu := _gpu_activity():
                active.insert(0, gpu)
            seen = {
                "terminal input": signals.last_tty_input(),
                "hot request": _last_hot_request,
            }
            if CLAUDE_ENABLED:
                # A message from the Claude app or a running turn: Remote Control
                # sessions take no terminal input, so they need their own signal.
                seen["Claude session"] = signals.claude_activity(str(CLAUDE_CONFIG_DIR))
            latest = max(seen, key=lambda name: seen[name])
            if active:
                last_active = now
            elif seen[latest] > last_active:
                active = [latest]
            last_active = max(last_active, seen[latest])
            # Only for the dashboard: never let it get in the way of shutting down.
            with contextlib.suppress(OSError):
                _publish_idle_state(last_active, active)
            idle_for = now - last_active
            if idle_for < IDLE_MINUTES * 60:
                continue
            print(
                f"[devbox] idle for {int(idle_for // 60)} min, shutting down",
                flush=True,
            )
            # Never stop with unsaved work: a failed save is retried like a failed
            # shutdown.
            if _save_work() and _scale_to_zero():
                last_active = now
            else:
                retry_min = SHUTDOWN_RETRY_SECONDS // 60
                _warn(
                    f"idle shutdown failed, retrying every {retry_min} min. "
                    "Run `fal dev down` when done"
                )
                # Count as idle again SHUTDOWN_RETRY_SECONDS from now.
                last_active = now - IDLE_MINUTES * 60 + SHUTDOWN_RETRY_SECONDS
        except Exception as exc:  # never let the watchdog die silently
            print(f"[devbox] watchdog error: {exc!r}", flush=True)


def _lease_owner() -> str:
    """This runner's lease identity: the container hostname, unique per runner."""
    return socket.gethostname()


def _write_lease(state: str) -> None:
    _write_atomic(LEASE, f"{_lease_owner()} {state} {time.time():.0f}\n")


def _claim_lease() -> None:
    """Wait for the previous runner to release the lease or stop heartbeating; take it.

    Never takes over from a runner that is still heartbeating. A replace-before-stop
    (consolidation, `fal runners stop --replace`) keeps the old runner alive until
    this one is ready, so this runs after setup() returns, not inside it.
    """
    announced = False
    while True:
        if _lease_is_free():
            _write_lease("active")
            # Another runner may have written at the same moment; one name survives.
            time.sleep(config.LEASE_CONFIRM_SECONDS)
            lease = signals.read_lease(LEASE)
            if lease and lease[0] == _lease_owner() and lease[1] == "active":
                break
            print(f"[devbox] lost the race for {LEASE} ({lease}); waiting", flush=True)
        if not announced:
            _warn(
                f"waiting for the previous runner to save {LOCAL_WORK}; "
                "it is restored here once that runner stops"
            )
            announced = True
        time.sleep(5)
    _clear_warning("waiting for the previous runner")
    _clear_warning(f"{LEASE} is unreadable")


def _lease_is_free() -> bool:
    """True when the lease is released, stale, ours, or has never existed.

    A missing or unreadable lease is re-read a few times first: on the shared
    volume a read can land while another runner replaces the file.
    """
    for attempt in range(config.LEASE_READ_ATTEMPTS):
        if attempt:
            time.sleep(2)
        lease = signals.read_lease(LEASE)
        if lease is not None:
            owner, state, at = lease
            return (
                owner == _lease_owner()
                or state == "released"
                or time.time() - at > config.LEASE_STALE_SECONDS
            )
    if LEASE.exists():
        _warn(f"{LEASE} is unreadable; delete it if no other runner of this box runs")
        return False
    return True


@contextlib.contextmanager
def _lease_lock() -> Iterator[None]:
    # Imported here: the laptop loads this module to deploy it, and fcntl is POSIX only.
    import fcntl

    with LEASE_LOCK.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _lease_heartbeat() -> None:
    """Keep the lease fresh while this runner owns it; stop once released or lost."""
    while True:
        time.sleep(config.LEASE_HEARTBEAT_SECONDS)
        try:
            with _lease_lock():
                lease = signals.read_lease(LEASE)
                if lease is None:  # a read that failed on the shared volume
                    print(f"[devbox] could not read {LEASE}; retrying", flush=True)
                    continue
                if lease[0] != _lease_owner():
                    _warn(
                        f"another runner took over {LOCAL_WORK}; "
                        "this runner no longer saves it"
                    )
                    return
                if lease[1] != "active":
                    return
                _write_lease("active")
        except OSError as exc:
            print(f"[devbox] lease heartbeat failed: {exc}", flush=True)


def _release_lease() -> None:
    """Let a waiting runner start: called after the final save."""
    try:
        with _lease_lock():
            lease = signals.read_lease(LEASE)
            if lease and lease[0] == _lease_owner():
                _write_lease("released")
    except OSError as exc:
        print(f"[devbox] could not release {LEASE}: {exc}", flush=True)


def _install_save_script() -> None:
    _install_script(
        config.SAVE_COMMAND,
        _fill(
            SAVE_SCRIPT,
            WORK=LOCAL_WORK,
            WORK_PARENT=LOCAL_WORK.parent,
            WORK_NAME=LOCAL_WORK.name,
            SNAPSHOT=shlex.quote(str(SNAPSHOT)),
            LEASE=shlex.quote(str(LEASE)),
            STAMP=SAVE_STAMP,
            INTERVAL=config.SAVE_INTERVAL_MINUTES,
            WORK_PENDING=WORK_PENDING,
            PENDING_EXIT=config.SAVE_PENDING_EXIT,
            SAVES_BLOCKED=SAVES_BLOCKED,
        ),
    )


def _extract_snapshot(into: Path) -> str | None:
    """Unpack the snapshot into `into`; the error text if it could not be read."""
    extract = f"zstd -dc {shlex.quote(str(SNAPSHOT))} | tar -C {into} -xpf -"
    result = subprocess.run(
        ["bash", "-o", "pipefail", "-c", extract],
        capture_output=True,
        text=True,
        check=False,
    )
    return None if result.returncode == 0 else result.stderr.strip()[-200:]


def _restore_work() -> None:
    """Restore /work from the snapshot into a staging directory, then move it in.

    A failed read is retried, since the snapshot may have just been replaced from
    another node. The snapshot is never renamed; if it stays unreadable, saves go
    to a copy beside it so the next one cannot overwrite it.
    """
    staging = LOCAL_WORK.with_name(f"{LOCAL_WORK.name}.restoring")
    if SNAPSHOT.exists():
        error: str | None = None
        for attempt in range(1, config.RESTORE_ATTEMPTS + 1):
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True)
            start = time.time()
            error = _extract_snapshot(staging)
            if error is None:
                print(
                    f"[devbox] restored {LOCAL_WORK} in {time.time() - start:.0f}s",
                    flush=True,
                )
                break
            print(f"[devbox] restore attempt {attempt} failed: {error}", flush=True)
            if attempt < config.RESTORE_ATTEMPTS:
                time.sleep(config.RESTORE_RETRY_SECONDS)
        if error is not None:
            shutil.rmtree(staging, ignore_errors=True)
            _block_saves(f"could not restore {LOCAL_WORK} from {SNAPSHOT} ({error})")
            return
        # Anything written to /work while this runner waited is kept beside it.
        if LOCAL_WORK.exists():
            if any(LOCAL_WORK.iterdir()):
                aside = LOCAL_WORK.with_name(
                    f"{LOCAL_WORK.name}.before-restore-{int(time.time())}"
                )
                LOCAL_WORK.rename(aside)
                _warn(
                    f"files written to {LOCAL_WORK} before the restore are in {aside}"
                )
            else:
                LOCAL_WORK.rmdir()
        (staging / LOCAL_WORK.name).rename(LOCAL_WORK)
        staging.rmdir()
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)


def _block_saves(reason: str) -> None:
    """Keep the snapshot as it is: saves go to a copy beside it from now on."""
    SAVES_BLOCKED.touch()
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    _warn(
        f"{reason}; it is kept and saves go beside it. Restore it by hand, then "
        "run devbox-save --overwrite"
    )


def _bring_up_work() -> None:
    """Take the lease, restore /work, then start saving it."""
    while True:
        try:
            _claim_lease()
            break
        except Exception as exc:  # the shared volume can fail a write; try again
            print(f"[devbox] could not take {LEASE}: {exc!r}", flush=True)
            time.sleep(config.LEASE_HEARTBEAT_SECONDS)
    threading.Thread(target=_lease_heartbeat, daemon=True).start()
    try:
        _restore_work()
    except Exception as exc:
        with contextlib.suppress(Exception):
            _block_saves(f"could not restore {LOCAL_WORK} ({exc!r})")
    finally:
        # Whatever happened, /work is this runner's now: saves and teardown must
        # see it, or a stop would drop what the user writes there. Clear PENDING
        # first so a teardown that sees WORK_READY never gets a no-op save.
        with contextlib.suppress(OSError):
            SAVE_STAMP.touch()
        WORK_PENDING.unlink(missing_ok=True)
        WORK_READY.set()
        threading.Thread(target=_save_loop, daemon=True).start()


def _save_work() -> bool:
    """Run `devbox-save`; True once /work is saved, unchanged, or not ours yet."""
    try:
        result = subprocess.run(
            [config.SAVE_COMMAND],
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _warn(f"could not save {LOCAL_WORK} ({exc})")
        return False
    output = f"{result.stdout} {result.stderr}".strip()
    if result.returncode not in (0, config.SAVE_PENDING_EXIT):
        _warn(f"could not save {LOCAL_WORK}: {output[-300:]}")
        return False
    print(f"[devbox] {output}", flush=True)
    return True


def _save_loop() -> None:
    """Save /work every few minutes, so a crash loses at most that much work."""
    while True:
        time.sleep(config.SAVE_INTERVAL_MINUTES * 60)
        _save_work()


def _prepare_home() -> None:
    """Point dotfiles and shell history at the workspace, and start shells there."""
    home = Path.home()
    persisted_home = WORKSPACE / ".home"
    # Set here so every shell, SSH session and the Claude server share one login
    # and history.
    CLAUDE_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["CLAUDE_CONFIG_DIR"] = str(CLAUDE_CONFIG_DIR)
    for rel in PERSISTED_HOME_DIRS:
        (persisted_home / rel).mkdir(parents=True, exist_ok=True)
    (persisted_home / ".ssh").chmod(0o700)
    for rel in PERSISTED_HOME_FILES:
        # Else the link dangles until something writes the file, and git cannot
        # tell a missing config from a broken one.
        (persisted_home / rel).touch()
    for rel in PERSISTED_HOME_FILES + PERSISTED_HOME_DIRS:
        target = persisted_home / rel
        link = home / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        # Leave anything the image itself put there alone.
        if link.is_symlink() or not link.exists():
            link.unlink(missing_ok=True)
            link.symlink_to(target)

    # Easy to find: the real file lives with the box on /data.
    (WORKSPACE / ".devboxrc").touch()
    rc_link = home / ".devboxrc"
    if rc_link.is_symlink() or not rc_link.exists():
        rc_link.unlink(missing_ok=True)
        rc_link.symlink_to(WORKSPACE / ".devboxrc")

    bashrc = home / ".bashrc"
    existing = bashrc.read_text() if bashrc.exists() else ""
    if "# >>> devbox-env >>>" not in existing:
        # At the top: stock .bashrc files return early for non-interactive shells.
        env_block = _fill(
            BASHRC_ENV_BLOCK,
            WORKSPACE=WORKSPACE,
            WORK=LOCAL_WORK,
            CLAUDE_DIR=CLAUDE_CONFIG_DIR,
            USER_ENV_FILE=config.USER_ENV_FILE,
            ADMIN_KEY=config.ADMIN_KEY_SECRET,
        )
        existing = f"{env_block}\n{existing}"
        bashrc.write_text(existing)
    if "# >>> devbox >>>" not in existing:
        block = _fill(
            BASHRC_BLOCK,
            WORKSPACE=WORKSPACE,
            WORK=LOCAL_WORK,
            CLAUDE_DIR=CLAUDE_CONFIG_DIR,
            WARNING_FILE=WARNING_FILE,
            WORK_PENDING=WORK_PENDING,
            BOX_NAME=BOX_NAME,
        )
        bashrc.write_text(f"{existing}\n{block}")
    if STARSHIP_TOML:
        # Off the startup path: a slow download must not delay the box. Shells that
        # open before it finishes get the default prompt.
        threading.Thread(
            target=_setup_starship, args=(home, STARSHIP_TOML), daemon=True
        ).start()


def _setup_starship(home: Path, toml: str) -> None:
    """Install starship and your config; the default prompt stays if that fails."""
    try:
        subprocess.run(
            [
                "sh",
                "-c",
                "command -v starship >/dev/null 2>&1 || "
                f"curl -fsSL {config.STARSHIP_INSTALL_URL} | sh -s -- -y",
            ],
            check=True,
            capture_output=True,
            # Not the watchdog's ADMIN key; the installer is an unpinned script.
            env=_user_env(),
            timeout=config.STARSHIP_INSTALL_TIMEOUT_SECONDS,
        )
        (home / ".config").mkdir(parents=True, exist_ok=True)
        _write_atomic(home / ".config" / "starship.toml", toml)
    except Exception as exc:
        _warn(f"starship is unavailable, using the default prompt ({exc})")


def _sshd_config(host_key: Path) -> str:
    return ssh_setup.config_text(SSHD_TEMPLATE, host_key, config.ADMIN_KEY_SECRET)


def _prepare_ssh() -> None:
    try:
        host_key = WORKSPACE / ".home" / ".ssh" / "devbox_host_ed25519"
        ssh_setup.prepare(host_key, Path(config.SSHD_CONFIG), _sshd_config(host_key))
    except Exception as exc:
        _warn(f"SSH access is unavailable ({exc})")


def _prepare_tools() -> None:
    """Install the hot server and the dashboard probe; write the runner's /hot token."""
    server = Path(config.HOT_SERVER)
    server.parent.mkdir(parents=True, exist_ok=True)
    server.write_text(HOT_SERVER_SOURCE)
    probe_dir = Path(config.PROBE_DIR)
    probe_dir.mkdir(parents=True, exist_ok=True)
    for name, source in PROBE_FILES.items():
        (probe_dir / name).write_text(source)
    _install_script(
        config.HOT_COMMAND,
        _fill(
            HOT_SCRIPT,
            SERVER=config.HOT_SERVER,
            PORT=config.HOT_PORT,
            RESTART_CODE=config.HOT_RESTART_EXIT_CODE,
        ),
    )
    token = Path(config.HOT_TOKEN_FILE)
    token.touch(mode=0o600)
    token.write_text(token_secrets.token_urlsafe(32))


def _hot_dir(value) -> Path:
    """A project folder under /work; anything else is refused."""
    if WORK_PENDING.exists():
        raise ValueError(f"{LOCAL_WORK} is still being restored; try again shortly")
    path = Path(str(value or "")).resolve()
    if path != LOCAL_WORK and LOCAL_WORK not in path.parents:
        raise ValueError(f"the project folder must be under {LOCAL_WORK}")
    return path


def _hot_log(lines: int = 60) -> list[str]:
    try:
        return Path(config.HOT_LOG).read_text(errors="replace").splitlines()[-lines:]
    except OSError:
        return []


def _hot_start(body: dict) -> dict:
    project = _hot_dir(body.get("dir"))
    if not (project / "load.py").exists() or not (project / "infer.py").exists():
        raise ValueError(
            f"{project} needs a load.py and an infer.py (see `fal dev hot --help`)"
        )
    session = config.HOT_TMUX_SESSION
    _kill_tmux(session)
    Path(config.HOT_LOG).write_text("")
    project_arg = shlex.quote(str(project))
    command = f"{config.HOT_COMMAND} {project_arg} 2>&1 | tee -a {config.HOT_LOG}"
    subprocess.run(
        ["tmux", "new-session", "-d", "-s", session, "-c", str(project), command],
        env=_user_env(),
        check=True,
    )
    return {"started": str(project), "tmux_session": session}


def _hot_stop(body: dict) -> dict:
    _kill_tmux(config.HOT_TMUX_SESSION)
    return {"stopped": True}


def _hot_write_files(body: dict) -> dict:
    """Write text files sent from your laptop into a project folder.

    Unchanged files are left alone: rewriting load.py would restart the server.
    """
    project = _hot_dir(body.get("dir"))
    written = []
    for rel, content in (body.get("files") or {}).items():
        target = (project / rel).resolve()
        if project not in target.parents:
            raise ValueError(f"{rel} is outside {project}")
        try:
            if target.read_text() == content:
                continue
        except (OSError, UnicodeDecodeError):
            pass
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(target, content)  # the server never sees a half-written file
        written.append(rel)
    return {"written": written}


# The /hot actions that run on the box itself; any other goes to the hot server.
HOT_ACTIONS = {
    "start": _hot_start,
    "stop": _hot_stop,
    "files": _hot_write_files,
    "log": lambda body: {"log": _hot_log(200)},
}


def _hot_forward(action: str, body: bytes) -> tuple[int, dict, bytes]:
    """Send a request to the hot server on this box."""
    req = urllib.request.Request(
        f"http://127.0.0.1:{config.HOT_PORT}/{action}",
        data=body or b"{}",
        headers={"Content-Type": JSON_TYPE},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()
    except OSError:
        detail = {
            "error": (
                "the hot server is not running (fal dev hot start), or is restarting"
            ),
            "log": _hot_log(200),
        }
        # Not 503: fal takes a runner that answers 503 out of service and replaces it.
        return 409, {"Content-Type": JSON_TYPE}, json.dumps(detail).encode()


class DevBox(fal.App):
    image = ContainerImage.from_dockerfile(
        str(DOCKERFILE),
        build_args={"PYTHON_VERSION": PYTHON_VERSION, "FAL_SPEC": FAL_SPEC},
    )
    machine_type = os.environ.get(config.ENV_MACHINE_TYPE, config.DEFAULT_GPU)
    num_gpus = int(os.environ.get(config.ENV_NUM_GPUS, config.DEFAULT_NUM_GPUS))
    # Opt in to the watchdog's key, set with --not-exposed-by-default so that only
    # apps listing it receive it, and to the secrets you listed (--secret).
    secrets = [config.ADMIN_KEY_SECRET, *SECRET_NAMES]
    # The box's own volume replaces the team-shared /data.
    volumes = {config.VOLUME_MOUNT: fal.Volume(VOLUME)} if VOLUME else None

    # Scaled to 1 by `fal dev up`, to 0 by `fal dev down` or the idle watchdog.
    min_concurrency = 0
    max_concurrency = 1
    # How long the runner lingers after min_concurrency drops to 0.
    keep_alive = 120
    # Room for teardown() to save /work when the runner is stopped.
    termination_grace_period_seconds = 300

    def setup(self) -> None:
        WORKSPACE.mkdir(parents=True, exist_ok=True)
        WORK_PENDING.touch()
        _install_save_script()
        # In the background: the previous runner may only stop once this one is ready.
        threading.Thread(target=_bring_up_work, daemon=True).start()
        _prepare_user_env()
        _prepare_home()
        _check_admin_key()
        _prepare_ssh()
        _prepare_tools()
        threading.Thread(target=_idle_watchdog, daemon=True).start()
        if CLAUDE_ENABLED:
            threading.Thread(target=_claude_server, daemon=True).start()
        print(
            f"[devbox] ready: workspace={WORKSPACE} "
            f"storage={f'volume {VOLUME}' if VOLUME else 'team /data'} "
            f"idle_minutes={IDLE_MINUTES} "
            f"claude={CLAUDE_ENABLED}",
            flush=True,
        )

    def teardown(self) -> None:
        # Last chance on a graceful stop; `fal dev down` and the watchdog save first.
        # A runner stopped before it restored /work has nothing to save; it still
        # releases a lease it took, so the next runner need not wait for it to go stale.
        if WORK_READY.is_set():
            _save_work()
        _release_lease()

    # fal apps need at least one endpoint.
    @fal.endpoint("/")
    def status(self) -> dict:
        return {"name": BOX_NAME}

    @fal.endpoint("/wake")
    def wake(self) -> dict:
        """Start the box from anywhere, e.g. a phone shortcut.

        A request to a stopped box starts a runner to serve it; this keeps that
        runner as the box. Send it through queue.fal.run, since a cold start can
        take longer than a direct request waits.
        """
        error = _scale_self(1)
        if error:
            return {"awake": False, "error": error}
        return {"awake": True, "name": BOX_NAME}

    @fal.endpoint("/agent/{agent}/{action}")
    async def agent(self, agent: str, action: str, request: Request) -> Response:
        """Sign the box's coding agent in: the dashboard and `fal dev login`."""
        try:
            token = Path(config.HOT_TOKEN_FILE).read_text().strip()
        except OSError:
            token = ""
        if not agent_login.caller_allowed(
            request.headers.get("X-Fal-Authorization-Method", ""),
            request.headers.get(config.HOT_TOKEN_HEADER, ""),
            token,
            sessions=not TEAM_BOX,
        ):
            detail = {
                "error": (
                    "on a team, sign the agent in with `fal dev login claude` "
                    "(team admins)"
                    if TEAM_BOX
                    else "sign in to fal (dashboard or `fal auth login`); "
                    "an API key cannot sign the box's agent in"
                )
            }
            return Response(json.dumps(detail).encode(), 403, media_type=JSON_TYPE)
        handler = AGENT_ACTIONS.get(action)
        if agent != "claude" or handler is None:
            return Response(
                b'{"error": "unknown agent or action"}', 404, media_type=JSON_TYPE
            )
        if not CLAUDE_ENABLED:
            return Response(
                b'{"error": "this box has no agent host; redeploy with --claude"}',
                409,
                media_type=JSON_TYPE,
            )
        try:
            body = json.loads(await request.body() or b"{}")
        except ValueError:
            body = {}
        result = await asyncio.to_thread(
            handler, body if isinstance(body, dict) else {}
        )
        return Response(json.dumps(result).encode(), media_type=JSON_TYPE)

    @fal.endpoint("/hot/{action}")
    async def hot(self, action: str, request: Request) -> Response:
        """`fal dev hot`: start the hot server, sync files to it, send it requests."""
        global _last_hot_request  # noqa: PLW0603
        try:
            token = Path(config.HOT_TOKEN_FILE).read_text().strip()
        except OSError:
            token = ""
        given = request.headers.get(config.HOT_TOKEN_HEADER, "").encode()
        if not token or not hmac.compare_digest(given, token.encode()):
            return Response(
                b'{"error": "bad or missing hot token"}', 403, media_type=JSON_TYPE
            )
        _last_hot_request = time.time()
        body = await request.body()
        handler = HOT_ACTIONS.get(action)
        if handler is None:
            status, headers, content = await asyncio.to_thread(
                _hot_forward, action, body
            )
            keep = {k: v for k, v in headers.items() if k.lower().startswith("x-hot-")}
            return Response(
                content,
                status,
                headers=keep,
                media_type=headers.get("Content-Type", JSON_TYPE),
            )
        try:
            result = await asyncio.to_thread(handler, json.loads(body or b"{}"))
        except (
            ValueError,
            TypeError,
            AttributeError,
            OSError,
            subprocess.CalledProcessError,
        ) as exc:
            return Response(
                json.dumps({"error": str(exc)}).encode(), 400, media_type=JSON_TYPE
            )
        return Response(json.dumps(result).encode(), media_type=JSON_TYPE)
