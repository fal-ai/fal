"""Project-backed boxes share the normal deploy pipeline and box lifecycle."""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

from fal.api.api import FAL_SERVERLESS_DEFAULT_MACHINE_TYPE
from fal.api.deploy import execute_prepared_deployment
from fal.console.icons import get_inline_separator_icon as sep
from fal.dev import config, state
from fal.dev.box import newest_live
from fal.dev.errors import DevError
from fal.dev.guard import check_limits, check_owner
from fal.dev.project import Project, resolve_project
from fal.volumes import Volume


def saved_project(box) -> dict:
    name = getattr(box, "name", None)
    if not isinstance(name, str):
        return {}
    record = state.load_box(
        getattr(box, "app", None) or config.app_name(name), getattr(box, "host", None)
    )
    data = record.get("project")
    if isinstance(data, dict) and data.get("team") == box.account.team:
        return data
    return {}


def stopping_project(box, no_save: bool = False) -> dict:
    """The project record to stop a box by: local state, else the live app's kind.

    With no local state (another machine, a cleared state dir) a project sandbox
    would be taken for a classic one, whose stop saves /work with a script it
    lacks and then leaves it running and billing. The server knows the kind; if
    it cannot be read, refuse rather than guess.
    """
    saved = saved_project(box)
    if saved:
        return saved
    if no_save:
        # The stop is the same for both kinds: never block it on a lookup.
        return {}
    try:
        kind = box.stored_kind()
    except DevError as exc:
        raise DevError(
            f"could not tell whether {box.name} is a project or a classic sandbox "
            f"({exc}); it was not stopped and may still be billing. Retry "
            "`fal sandbox down`, or pass --no-save to stop it without the lookup."
        ) from exc
    if kind == config.KIND_PROJECT:
        return {"source": None, "persistent": False, "remote": True}
    return {}


def exec_project(box) -> dict:
    """The project record exec wraps by: local state, else the live app's kind.

    Shell takes the Claude dir from ~/.bashrc, which a project image lacks, so
    exec must not export it for a project sandbox whose local state is gone.
    An unreadable kind falls back to classic rather than blocking the command.
    """
    saved = saved_project(box)
    if saved:
        return saved
    kind = _remembered_kind(box)
    return (
        {"source": None, "persistent": False, "remote": True}
        if (kind == config.KIND_PROJECT)
        else {}
    )


def _remembered_kind(box) -> str | None:
    # Classic sandboxes keep no project record, so without this every exec would
    # hit REST. Keyed by account: another team may own an app of the same name.
    prefix = f"{box.account.team}/{box.app}:"
    if box.account.team:
        cached = state.load_box(box.app, box.host).get("kind")
        if isinstance(cached, str) and cached.startswith(prefix):
            return cached[len(prefix) :] or None
    try:
        annotations = box._stored_annotations()
    except DevError:
        return None
    kind = annotations.get(config.KIND_ANNOTATION) if annotations else None
    kind = kind if isinstance(kind, str) else None
    # Not cached for a missing app: it may yet be created as either kind.
    # Deploys from this machine drop the entry; a recreate elsewhere does not.
    if box.account.team and annotations is not None:
        with contextlib.suppress(OSError):
            state.update_box(box.app, box.host, kind=f"{prefix}{kind or ''}")
    return kind


def selection(args) -> Project | None:
    if getattr(args, "agent_dockerfile", None) or getattr(args, "classic", False):
        if getattr(args, "app", None) or getattr(args, "dockerfile", None):
            raise DevError("choose a project app or a classic sandbox, not both")
        return None
    host = getattr(args, "host", None)
    name = getattr(args, "name", None) or state.load(Path.cwd(), host).get("name")
    previous: dict = {}
    if name:
        previous = state.load_box(config.app_name(name), host).get("project") or {}
    last_app = None
    if previous.get("directory") == str(Path.cwd()):
        last_app = previous.get("app")
    app = getattr(args, "app", None)
    project = resolve_project(
        Path.cwd(),
        # `.` reads like `fal deploy .`: this folder's app, as if none was passed.
        app=None if app == "." else app,
        dockerfile=getattr(args, "dockerfile", None),
        previous_app=last_app,
    )
    if project is None:
        return None
    unsupported = [
        option
        for option, enabled in (
            ("--team-data", getattr(args, "team_data", False)),
            ("--set-env", getattr(args, "set_env", None)),
            ("--unset-env", getattr(args, "unset_env", None)),
            ("--idle-minutes", getattr(args, "idle_minutes", None) is not None),
        )
        if enabled
    ]
    if unsupported:
        raise DevError(
            f"Project sandboxes do not support {', '.join(unsupported)} yet. "
            "Remove those options or use --classic for the default sandbox image."
        )
    return project


def describe(project: Project) -> dict:
    return {
        "mode": "workspace",
        "source": project.app or str(project.dockerfile),
        "persistent": project.persistent,
        "ssh": project.ssh,
    }


def preview(project: Project | None, args, name: str) -> dict:
    machine = FAL_SERVERLESS_DEFAULT_MACHINE_TYPE
    if project:
        inherited = "from app"
        if project.dockerfile:
            inherited = FAL_SERVERLESS_DEFAULT_MACHINE_TYPE
        machine = project.machine_type or inherited
    return {
        "app": config.app_name(name),
        "auth": "private",
        "machine_type": args.machine_type or machine,
        **(describe(project) if project else {"mode": "classic"}),
    }


def check_selection(box, project: Project | None, args) -> dict:
    saved = saved_project(box)
    if project is not None and saved.get("fingerprint") != project.fingerprint():
        raise DevError(
            f"{box.name} already exists with different or unknown settings. "
            "Use a new --name or run fal sandbox update with the desired source and "
            "mode."
        )
    return saved


@contextlib.contextmanager
def _project_root(root):
    # The deployment loader and Docker build context both resolve relative to cwd.
    previous = Path.cwd()
    try:
        os.chdir(root)
        yield
    finally:
        os.chdir(previous)


def deploy_project(box, project: Project, args) -> None:
    from fal.dev.box import merge_user_env
    from fal.dev.deployment import prepare_box

    check_owner(box, take_over=args.take_over)
    existing = box.app_info()
    if existing and not saved_project(box):
        raise DevError(
            f"{box.name} is not a known project sandbox on this account. "
            "Choose a new --name to keep the existing sandbox intact."
        )
    directory = str(Path.cwd())
    with _project_root(project.root):
        try:
            prepared = prepare_box(
                box.client,
                app=project.app,
                dockerfile=project.dockerfile,
                name=box.app,
                owner=box.owner_identity(),
                machine_type=args.machine_type or project.machine_type,
                num_gpus=getattr(args, "num_gpus", None),
            )
        except (ValueError, OSError, ImportError) as exc:
            source = project.app or project.dockerfile
            raise DevError(f"Could not prepare {source}: {exc}") from exc
        loaded = prepared.loaded
        if loaded.app_name != box.app or loaded.app_auth != "private":
            raise DevError("refusing to deploy outside the private sandbox")
        host = loaded.function.options.host
        remembered = state.load_box(box.app, box.host) if existing else {}
        secrets, _ = merge_user_env(
            remembered, args.secret, unset_secrets=getattr(args, "unset_secret", None)
        )
        if secrets:
            box.check_secrets_exist(secrets)
            host["secrets"] = secrets
        machines = host.get("machine_type") or FAL_SERVERLESS_DEFAULT_MACHINE_TYPE
        if isinstance(machines, str):
            machines = [machines]
        for machine in machines:
            check_limits(machine, host.get("num_gpus") or 1)
        box._say(
            f"{box.app} {sep()} {box.account} {sep()} "
            f"{', '.join(machines)} {sep()} private"
        )
        # With no volume mapping the platform can mount account-wide /data.
        volumes = {config.VOLUME_MOUNT: Volume(box.ensure_volume())}
        if project.persistent:
            volumes[config.LOCAL_WORK] = Volume(box.ensure_volume(workspace=True))
        host["volumes"] = volumes
        running = bool(existing and newest_live(box.runners()))
        if existing and not box.stop():
            raise DevError("Runner still stopping. Retry fal sandbox update.")
        box._begin("build")
        try:
            with contextlib.redirect_stdout(sys.stderr):
                execute_prepared_deployment(prepared, **box._deploy_handlers())
        except BaseException:
            if running:
                box._say(
                    "Old sandbox stopped. Check fal sandbox status before restarting."
                )
            raise
        state.update_box(
            box.app,
            box.host,
            kind=None,
            project={
                "team": box.account.team,
                "directory": directory,
                "app": project.app,
                "environment": loaded.function.options.environment.get("kind"),
                "fingerprint": project.fingerprint(),
                **describe(project),
            },
            env=None,
            secrets=secrets,
            dockerfile=None,
        )
        if running:
            box.scale(1)
        elif not box.stop():
            raise DevError(
                "Check runner still active. Run fal sandbox down to stop it."
            )


def claude_config_dir(name: str) -> str:
    """Where the box app keeps the Claude login (box_app.CLAUDE_CONFIG_DIR)."""
    return f"{config.WORKSPACE_ROOT}/{name}/{config.CLAUDE_CONFIG_SUBDIR}"


def runtime_command(
    project: dict, command: list[str] | None, name: str | None = None
) -> list[str] | None:
    """Runner exec starts outside the app process env and reads no ~/.bashrc, so
    a classic box's Claude login dir is exported here; `name` is the box name.
    Project sandboxes run the user's app, which keeps no such login, so both
    exec and shell leave it unset there."""
    in_venv = project.get("environment") == "virtualenv"
    claude_dir = claude_config_dir(name) if name and not project else ""
    if not in_venv and (command is None or not claude_dir):
        return command
    script = """
if [ -n "$1" ]; then export CLAUDE_CONFIG_DIR="$1"; fi
shift
"""
    if in_venv:
        script += """
venv=
for candidate in /root/.cache/isolate/virtualenv/*/bin/python; do
    [ -x "$candidate" ] || continue
    if [ -n "$venv" ]; then
        echo 'Multiple app environments found. Cannot select Python.' >&2
        exit 1
    fi
    venv=${candidate%/bin/python}
done
if [ -z "$venv" ]; then
    echo 'The app Python environment is unavailable.' >&2
    exit 1
fi
export VIRTUAL_ENV="$venv" PATH="$venv/bin:$PATH"
"""
    # Not exec for a classic box: exec cannot run shell builtins (`command -v`).
    run = 'exec "$@"' if in_venv else '"$@"; exit $?'
    script += f"""
if [ "$#" -gt 0 ]; then {run}; fi
if [ -x /bin/bash ]; then exec /bin/bash --norc -i; fi
exec /bin/sh -i
"""
    # Absolute: the sandbox's user env (PATH) is sourced before this runs.
    return ["/bin/sh", "-c", script, "sh", claude_dir, *(command or [])]


def prepare_ssh(box, runner_id: str, project: dict) -> None:
    """Install the existing sshd configuration on demand, without an image rebuild."""
    remote = Path(__file__).parent / "remote"
    source = (remote / "ssh_setup.py").read_text()
    template = (remote / "scripts" / "sshd_config").read_text()
    source += """
import sys
if os.geteuid() != 0 or not Path("/usr/sbin/sshd").is_file():
    sys.exit("Project SSH requires root, openssh-server and ssh-keygen.")
key = Path("/data/.devbox/host_ed25519")
prepare(key, Path(sys.argv[1]), config_text(sys.argv[2], key, sys.argv[3].split(",")))
"""
    command = [
        "python3",
        "-c",
        source,
        config.SSHD_CONFIG,
        template,
        config.ADMIN_KEY_SECRET,
    ]
    code, output = box.run(runner_id, runtime_command(project, command))
    if code:
        detail = " ".join(output.split())
        detail = "".join(char if char.isprintable() else "?" for char in detail)[:300]
        reason = f" ({detail})" if detail else ""
        raise DevError(
            "SSH setup failed"
            f"{reason}. The image needs root, python3, ssh-keygen and /usr/sbin/sshd. "
            "Try fal sandbox shell."
        )
