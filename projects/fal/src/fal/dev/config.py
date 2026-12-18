"""Names and settings shared by `fal sandbox` on your laptop and on the box.

Standard library only: the dashboard's probe imports this file on the box.
"""

from __future__ import annotations

import hashlib
import re
import shlex

# Box apps are named `sandbox-<name>` and keep their workspace in
# /data/devboxes/<name>. /data is the box's own volume (also `sandbox-<name>`);
# with --team-data it is the team-shared /data instead. Boxes made before the
# rename keep their `devbox-<name>` app and volume: renaming either would orphan
# the box or start it on an empty /data.
APP_PREFIX = "sandbox-"
LEGACY_APP_PREFIX = "devbox-"
APP_PREFIXES = (APP_PREFIX, LEGACY_APP_PREFIX)
# The persistent /work volume of a project sandbox, per app prefix. Not
# "sandbox-work-": that is also the app of a sandbox named "work-<name>".
WORK_VOLUME_PREFIXES = {APP_PREFIX: "sandboxwork-", LEGACY_APP_PREFIX: "devwrk-"}
# Same as `fal deploy` (fal.api.api.FAL_SERVERLESS_DEFAULT_MACHINE_TYPE); mirrored so
# the box image does not import it, and a unit test keeps them equal.
DEFAULT_MACHINE_TYPE = "XS"
DEFAULT_NUM_GPUS = 1


def is_gpu(machine_type: str) -> bool:
    """GPU machine types are named GPU-*; the rest (XS, S, M, L) are CPU only."""
    return machine_type.upper().startswith("GPU")


def machine_type_name(value: str) -> str:
    """The platform's spelling of a machine type: it only knows upper case."""
    return value.strip().upper()


DEFAULT_IDLE_MINUTES = 60
# A GPU above this utilization counts as activity (an unattended job).
GPU_BUSY_PCT = 10

# Team secret holding an ADMIN key, used only by the idle watchdog and /wake:
# the key the runtime gives an app is not allowed to scale apps. Teams that set
# the old name keep working: the box reads it when the new one is not set.
ADMIN_KEY_SECRET = "FAL_SANDBOX_ADMIN_KEY"
LEGACY_ADMIN_KEY_SECRET = "DEVBOX_ADMIN_KEY"
ADMIN_KEY_SECRETS = (ADMIN_KEY_SECRET, LEGACY_ADMIN_KEY_SECRET)

# Settings read from the environment; fal.dev.envvars also reads their old
# FAL_DEV_* names. The default sandbox name when --name is not given (else your
# OS username).
ENV_DEFAULT_NAME = "FAL_SANDBOX_NAME"

# Guardrails for teams sharing one account. The owner is stamped on each deploy
# as a revision annotation, which the next deployer reads back from the app's
# metadata. FAL_SANDBOX_OWNER overrides who you are (for CI, or to test the guard).
OWNER_ANNOTATION = "devbox_owner"
ENV_OWNER = "FAL_SANDBOX_OWNER"


# The names (never values) of the secrets a box lists, so the dashboard can tell
# whether it has the Claude token without asking the box, which may be stopped.
SECRETS_ANNOTATION = "devbox_secrets"


# Asks the server to treat the box as a sandbox: it assigns the reserved
# SANDBOX_TAG (the dashboard's Sandboxes list) to such private apps.
REQUESTED_APP_TYPE = "sandbox"
SANDBOX_TAG = "_fal-type:sandbox"


def box_annotations(owner: str, secrets: list[str] | None = None) -> dict[str, str]:
    # Annotations are client-writable. Only the controller can grant a
    # protected type and the associated scheduling policy.
    annotations = {OWNER_ANNOTATION: owner, "requested_app_type": REQUESTED_APP_TYPE}
    if secrets:
        annotations[SECRETS_ANNOTATION] = ",".join(secrets)
    return annotations


# Client-side limits on deploy: a comma list of machine types, and a GPU count.
ENV_ALLOWED_MACHINES = "FAL_SANDBOX_ALLOWED_MACHINES"
ENV_MAX_GPUS = "FAL_SANDBOX_MAX_GPUS"
ENV_CONNECT_TIMEOUT = "FAL_SANDBOX_CONNECT_TIMEOUT"

# Written by the box at start; `fal sandbox ssh-proxy` runs `sshd -i` with it.
SSHD_CONFIG = "/tmp/devbox-ssh/sshd_config"

# `fal sandbox update` passes its settings to box_app.py through these environment
# variables, because fal evaluates the app's module and class attributes on the
# machine that runs the deploy.
ENV_NAME = "DEVBOX_NAME"
# The box's app name: `sandbox-<name>`, or `devbox-<name>` for an older box.
ENV_APP = "DEVBOX_APP"
ENV_MACHINE_TYPE = "DEVBOX_MACHINE_TYPE"
ENV_NUM_GPUS = "DEVBOX_NUM_GPUS"
ENV_IDLE_MINUTES = "DEVBOX_IDLE_MINUTES"
ENV_CLAUDE = "DEVBOX_CLAUDE"
ENV_TEAM_BOX = "DEVBOX_TEAM"
ENV_DOCKERFILE = "DEVBOX_DOCKERFILE"
ENV_PYTHON_VERSION = "DEVBOX_PYTHON_VERSION"
ENV_FAL_SPEC = "DEVBOX_FAL_SPEC"
# The box's volume name; empty for the team-shared /data.
ENV_VOLUME = "DEVBOX_VOLUME"
# The fal secrets the box receives (comma-separated names, never values) and the
# plain environment variables it sets (a JSON object).
ENV_SECRETS = "DEVBOX_SECRETS"
ENV_USER_ENV = "DEVBOX_USER_ENV"
# Written by the box at start (root only): `export NAME='value'` for every secret
# and variable above. New shells, `fal sandbox exec` and ssh sessions source it.
USER_ENV_FILE = "/tmp/devbox-user-env"
# The names in that file, as JSON, for `fal sandbox status`.
USER_ENV_NAMES_FILE = "/tmp/devbox-user-env.json"
ENV_VAR_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Claude Code's config, login and transcripts, under the workspace's persisted home.
CLAUDE_CONFIG_SUBDIR = ".home/.claude"
# tmux session running `claude remote-control` when the Claude app connection is on.
CLAUDE_TMUX_SESSION = "claude"
# Where its sessions start; the Claude app names the box after this folder.
# A box whose /work already has the old folder keeps it, with its sessions.
CLAUDE_WORKDIR = "/work/fal-sandbox"
LEGACY_CLAUDE_WORKDIR = "/work/fal-devbox"

WORKSPACE_ROOT = "/data/devboxes"
VOLUME_MOUNT = "/data"
# The controller's limit on volume names.
VOLUME_NAME_MAX = 32
HOLD_FILE = "/tmp/devbox-hold-until"
# Touched after each restore and save; a file under /work newer than it (by mtime
# or ctime) is a change.
SAVE_STAMP = "/tmp/devbox-save-stamp"
# Shown by every new shell when idle shutdown cannot work.
WARNING_FILE = "/tmp/devbox-idle-shutdown-warning"
# The idle watchdog's state each tick, for `fal sandbox status`.
IDLE_STATE_FILE = "/tmp/fal-dev-idle.json"
WATCHDOG_INTERVAL_SECONDS = 60
MAX_HOLD_HOURS = 168
# Exit status of the hold script when a longer hold is already in place.
HOLD_KEPT_EXIT = 3

# Fast working directory on the container's local disk. /data is slow for
# thousands of small files (git repos), so /work is saved to the workspace as a
# single snapshot file and restored on start.
LOCAL_WORK = "/work"
SNAPSHOT_FILE = "work.tar.zst"
SAVE_INTERVAL_MINUTES = 15
# Written by the box at start as `sandbox-save`, with `devbox-save` beside it.
# `fal sandbox down` and `fal sandbox update` run it first, by the old name,
# which boxes deployed before the rename also have.
SAVE_COMMAND_NAME = "sandbox-save"
SAVE_COMMAND = "/usr/local/bin/devbox-save"
SAVE_COMMANDS = ("/usr/local/bin/sandbox-save", SAVE_COMMAND)
# Present until this runner owns the lease and has restored /work; `sandbox-save`
# exits SAVE_PENDING_EXIT meanwhile, so `fal sandbox down` saves on the runner that
# still has /work.
WORK_PENDING_FILE = "/tmp/devbox-work-pending"
SAVE_PENDING_EXIT = 75
# Present when the snapshot could not be restored; saves go to a copy beside it
# so they cannot overwrite it, until `sandbox-save --overwrite`.
SAVES_BLOCKED_FILE = "/tmp/devbox-saves-blocked"
# Names the one runner that may write the snapshot. A runner that starts while
# the previous one is still running (a quick restart, a replace-before-stop
# move) waits, without a deadline, for it to release the lease or stop
# heartbeating.
LEASE_FILE = "work.lease"
LEASE_HEARTBEAT_SECONDS = 15
LEASE_STALE_SECONDS = 60
# A missing or unreadable lease is re-read this many times before it counts as free.
LEASE_READ_ATTEMPTS = 3
# After claiming, re-read once this much later to make sure no other runner did too.
LEASE_CONFIRM_SECONDS = 3
# A snapshot that fails to read is retried before saves are turned off.
RESTORE_ATTEMPTS = 3
RESTORE_RETRY_SECONDS = 10
# How long `fal sandbox update` waits for a stopping runner; longer than the app's
# termination grace period, so it can finish its save.
LEASE_WAIT_SECONDS = 360

# The box's /agent routes need a per-runner token, read over runner exec (an
# admin-only path), so a plain API key that can call the app cannot run code on
# the box. The values are what boxes already deployed use; keep them.
BOX_TOKEN_FILE = "/tmp/devbox-hot-token"
BOX_TOKEN_HEADER = "X-Devbox-Hot-Token"

# fal-box: the box-local CLI and MCP server (remote/fal_box.py). It is installed
# here, with config.py and signals.py beside it; BOX_TOOL_COMMAND is a wrapper.
BOX_TOOL_DIR = "/usr/local/lib/fal-box"
BOX_TOOL_COMMAND = "/usr/local/bin/fal-box"
BOX_TOOL_MCP_NAME = "fal-box"
# This runner's display label, as JSON {"name", "set_by", "set_at"}. Per runner, so
# in /tmp: a new runner restores /work but starts unnamed.
RUNNER_NAME_FILE = "/tmp/fal-box-name.json"
RUNNER_NAME_MAX = 40
RUNNER_NAME_PATTERN = re.compile(
    rf"^[A-Za-z0-9][A-Za-z0-9._-]{{0,{RUNNER_NAME_MAX - 1}}}$"
)
# Files an agent publishes with `fal-box outputs publish`, under /work so they are
# saved when the box stops. OUTPUTS_EVENTS_FILE gets one JSON line per publish.
OUTPUTS_DIR = "/work/outputs"
OUTPUTS_EVENTS_FILE = ".events.jsonl"
# The idle state file is rewritten every watchdog tick; older than this many ticks
# and the watchdog is not running.
IDLE_STATE_STALE_TICKS = 3

# What `fal sandbox status` runs on the box: probe.py, with the files it imports.
PROBE_DIR = "/usr/local/lib/devbox-probe"
PROBE_END = "__fal_dev_dash_end__"
# What the dashboard's probe command prints when probe.py is not installed.
PROBE_MISSING = "__fal_dev_probe_missing__"

NAME_MAX = 40
NAME_PATTERN = re.compile(rf"^[a-z0-9][a-z0-9-]{{0,{NAME_MAX - 1}}}$")


# Lines the box writes for shells and the dashboard start with this; boxes
# deployed before the rename write the old one.
LOG_PREFIX = "sandbox: "
LOG_PREFIXES = (LOG_PREFIX, "devbox: ")


def app_name(name: str, prefix: str = APP_PREFIX) -> str:
    return f"{prefix}{name}"


def prefix_of(app: str) -> str:
    """The prefix of box app `app`: the old one for a `devbox-` app."""
    return LEGACY_APP_PREFIX if app.startswith(LEGACY_APP_PREFIX) else APP_PREFIX


def box_name_of(app: str) -> str | None:
    """The box name of app `app`; None for an app that is not a box."""
    for prefix in APP_PREFIXES:
        if app.startswith(prefix) and len(app) > len(prefix):
            return app[len(prefix) :]
    return None


def volume_name(name: str, prefix: str = APP_PREFIX) -> str:
    """The box's volume: `<prefix><name>`, shortened with a hash past the limit."""
    full = app_name(name, prefix)
    if len(full) <= VOLUME_NAME_MAX:
        return full
    digest = hashlib.sha1(name.encode()).hexdigest()[:6]
    keep = VOLUME_NAME_MAX - len(prefix) - len(digest) - 1
    return f"{prefix}{name[:keep].rstrip('-')}-{digest}"


def work_volume_name(name: str, prefix: str = APP_PREFIX) -> str:
    """The /work volume of a persistent project box with app prefix `prefix`."""
    return volume_name(name, WORK_VOLUME_PREFIXES[prefix])


def check_env_name(name: str, what: str) -> str:
    """`name` if the box can export it; else a ValueError saying why."""
    if not ENV_VAR_PATTERN.fullmatch(name):
        raise ValueError(f"{what} {name!r} is not a valid environment variable name")
    if name in ADMIN_KEY_SECRETS:
        raise ValueError(
            f"{name} is the idle watchdog's key and never reaches your code"
        )
    return name


def user_env_script(env: dict[str, str]) -> str:
    """Shell lines that export `env`, for sh and bash; never the ADMIN key."""
    return "".join(
        f"export {name}={shlex.quote(value)}\n"
        for name, value in env.items()
        if name not in ADMIN_KEY_SECRETS and ENV_VAR_PATTERN.fullmatch(name)
    )
